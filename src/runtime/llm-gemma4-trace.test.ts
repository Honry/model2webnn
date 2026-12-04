import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { Gemma4LLM } from './llm-gemma4.js';
import type { LoadOptions } from './llm.js';
import { decodeHost } from './kv-protocol.js';
import type { PackageSource } from './package.js';
import { decodeMaskInto, decodeMasks, decodeSelectors, headDimOf, layerTypesOf, newHalf, ropeTables } from './protocol.js';
import { cosSinRowInto, invFreqFor } from './rope.js';
import { installMockBuilder, MockContext } from './mock-ml.js';

// The host side of a Gemma 4 decode step must not change when it is made cheaper (cached per-layer embedding rows, reused buffers, bindings kept between steps): everything the runtime hands to WebNN is
// hashed (every writeTensor: tensor + the bytes; every dispatch: graph + the tensor bound to every input / output name; every read) per phase (prefill, decode step) and compared with a golden file that
// the runtime BEFORE that change produced (tests/golden/gemma4-host-trace.json; M2W_WRITE_GOLDEN=<path> rewrites it); the second half recomputes the decode inputs of every step from the protocol
// functions and the weight files, independently of the runtime. The per-layer embedding row cache has to be invisible: the same trace with the cache off, tiny (constant eviction) and default.
const goldenPath = new URL('../../tests/golden/gemma4-host-trace.json', import.meta.url);
const sourceOf = (name: string): PackageSource => {
  const root = new URL(`../../tests/golden/${name}/`, import.meta.url);
  return {
    id: name,
    text: async (path) => readFileSync(new URL(path, root), 'utf8'),
    bytes: async (path) => { const b = readFileSync(new URL(path, root)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); },
    slice: async (path, start, end) => { const b = readFileSync(new URL(path, root)); return b.buffer.slice(b.byteOffset + start, b.byteOffset + end); },
  };
};
const prompt: number[] = JSON.parse(readFileSync(new URL('../../tests/golden/tiny-gemma4-package/verification.json', import.meta.url), 'utf8')).prompt_ids;   // 45 tokens
const sha = (parts: string[]) => createHash('sha1').update(parts.join('|')).digest('hex').slice(0, 12);
const bytesOf = (d: ArrayBufferView) => createHash('sha1').update(new Uint8Array(d.buffer, d.byteOffset, d.byteLength)).digest('hex').slice(0, 12);

/** A mock that hashes what it is given; a read ends a phase (the logits are read once per prefill and per decode step). Writes between two dispatches are independent of each other: their order does not count. */
class TraceContext extends MockContext {
  phases: string[] = []; private events: string[] = []; private run: string[] = []; private graphs = new Map<unknown, number>();
  private settle() { this.events.push(...this.run.sort()); this.run = []; }
  override writeTensor(tensor: any, data: ArrayBufferView) { super.writeTensor(tensor, data); this.run.push(`w${tensor.id}:${bytesOf(data)}`); }
  override dispatch(graph: any, inputs: any, outputs: any) {
    super.dispatch(graph, inputs, outputs);
    this.settle();
    if (!this.graphs.has(graph)) this.graphs.set(graph, this.graphs.size);
    const side = (record: Record<string, any>) => Object.entries(record).sort(([a], [b]) => (a < b ? -1 : 1)).map(([name, t]) => `${name}=${t.id}`).join(',');
    this.events.push(`d${this.graphs.get(graph)}(${side(inputs)})(${side(outputs)})`);
  }
  override async readTensor(tensor: any, destination: any) {
    await super.readTensor(tensor, destination);
    this.settle(); this.events.push(`r${tensor.id}`);
    this.phases.push(`${this.events.length}:${sha(this.events)}`); this.events = [];
  }
}

interface Config { name: string; pkg: string; options: LoadOptions }
const CONFIGS: Config[] = [
  { name: 'staged-single', pkg: 'tiny-gemma4-package', options: { blocksPerGraph: 1 } },
  { name: 'staged-groups3', pkg: 'tiny-gemma4-package', options: { blocksPerGraph: 3 } },
  { name: 'staged-float16-groups2', pkg: 'tiny-gemma4-package', options: { blocksPerGraph: 2, computeType: 'float16' } },
  { name: 'onehot', pkg: 'tiny-gemma4-package', options: { blocksPerGraph: 1, kvStyle: 'onehot' } },
  { name: 'scatterND', pkg: 'tiny-gemma4-package', options: { blocksPerGraph: 1, kvStyle: 'scatterND' } },
  { name: 'tensorScatter', pkg: 'tiny-gemma4-package', options: { blocksPerGraph: 1, kvStyle: 'tensorScatter' } },
  { name: 'window-single', pkg: 'tiny-gemma4-window-package', options: { blocksPerGraph: 1, maxLength: 128 } },
  { name: 'window-groups3', pkg: 'tiny-gemma4-window-package', options: { blocksPerGraph: 3, maxLength: 128 } },
];

/** three generations on one model: a cold prompt, a continuation of it (reuse: only the new tokens are prefilled), the same prompt again without reuse; the tokens the mock "samples" cycle through 13 values (rows of the per-layer embedding table repeat) */
async function trace(config: Config, extra: LoadOptions = {}) {
  installMockBuilder();
  const context = new TraceContext();
  const llm = await Gemma4LLM.load(sourceOf(config.pkg), { context, cache: false, lmHead: 'constant', chunkSizes: [8, 16], ...config.options, ...extra });
  let counter = 0, next = 20;
  context.onRead = (_t, d) => { d.fill(0); d[next] = 5; next = 20 + ((counter++ * 7) % 13); };
  const tokens: number[][] = [];
  const run = async (input: number[], max: number, reuse: boolean) => {
    const out: number[] = [];
    for await (const token of llm.generate(input, { maxNewTokens: max, stopTokens: [], temperature: 0, reuse })) out.push(token);
    tokens.push(out);
    return out;
  };
  const first = await run(prompt.slice(0, 21), 10, true);
  await run([...prompt.slice(0, 21), ...first, 31, 32, 33], 12, true);
  await run(prompt.slice(0, 33), 5, false);
  return { phases: context.phases, tokens, llm };
}

describe('Gemma 4 host trace: what the runtime writes and dispatches is what it was before the host side was made cheaper', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });

  if (process.env.M2W_WRITE_GOLDEN) {
    it('writes the golden file', async () => {
      const golden: Record<string, { tokens: number[][]; phases: string[] }> = {};
      for (const config of CONFIGS) { const { phases, tokens } = await trace(config); golden[config.name] = { tokens, phases }; }
      writeFileSync(process.env.M2W_WRITE_GOLDEN as string, JSON.stringify(golden, null, 0) + '\n');
    }, 120000);
    return;
  }
  const golden = existsSync(goldenPath) ? JSON.parse(readFileSync(goldenPath, 'utf8')) : {};

  it.each(CONFIGS.map((c) => [c.name, c] as const))('%s: every phase of three generations (cold, reused continuation, no reuse) hashes like the golden trace', async (name, config) => {
    const { phases, tokens } = await trace(config);
    expect(golden[name], `no golden entry for ${name}`).toBeTruthy();
    expect(tokens).toEqual(golden[name].tokens);
    expect(phases).toEqual(golden[name].phases);
  }, 60000);

  it.each([['off', 0], ['two rows', 2 * 768 * 2 / 2 ** 20]] as const)('the per-layer embedding row cache is invisible: %s gives the same trace', async (_label, pleCacheMiB) => {
    for (const config of [CONFIGS[0], CONFIGS[1], CONFIGS[3]]) {
      const { phases } = await trace(config, { pleCacheMiB });
      expect(phases).toEqual(golden[config.name].phases);
    }
  }, 60000);
});

describe('Gemma 4 decode inputs recomputed from the protocol functions and the weight files', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  const F16: any = (globalThis as any).Float16Array;
  const root = new URL('../../tests/golden/tiny-gemma4-package/', import.meta.url);
  const manifest = JSON.parse(readFileSync(new URL('weights/manifest.json', root), 'utf8'));
  const part = (role: string, name: string) => {
    const file = manifest.files.find((f: any) => f.role === role && f.tensors.some((t: any) => t.name === name)), entry = file.tensors.find((t: any) => t.name === name);
    const b = readFileSync(new URL(`weights/${file.file}`, root));
    return { bytes: new Uint8Array(b.buffer.slice(b.byteOffset + entry.offset, b.byteOffset + entry.offset + entry.bytes)), shape: entry.shape as number[] };
  };
  const half = (b: Uint8Array) => new F16(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  const embed = part('embedding', 'lm_head_weight'), embedScale = half(part('embedding', 'lm_head_scale').bytes), pleW = part('ple_table', 'ple_weight'), pleScale = half(part('ple_table', 'ple_scale').bytes);
  const asHalf = (d: ArrayBufferView) => Array.from(new F16(d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength)), Number);
  const asInts = (d: any) => Array.from(d, Number);
  const rowOf = (token: number) => {
    const hidden = embed.shape[1], scale = embedScale[token] * 11.313708498984761, out = new F16(hidden);
    for (let i = 0; i < hidden; i++) out[i] = new Int8Array(embed.bytes.buffer, embed.bytes.byteOffset, embed.bytes.byteLength)[token * hidden + i] * scale;
    return Array.from(out as ArrayLike<number>, Number);
  };
  const pleOf = (token: number) => {
    const width = pleW.shape[1], q = new Int8Array(pleW.bytes.buffer, pleW.bytes.byteOffset + token * width, width), out = new F16(width), s = pleScale[token];
    for (let j = 0; j < width; j++) out[j] = q[j] * s;
    return Array.from(out as ArrayLike<number>, Number);
  };

  it.each(['staged', 'onehot', 'scatterND', 'tensorScatter'] as const)('%s: hidden / per-layer embedding / rope / masks / selectors written for every decode step', async (style) => {
    installMockBuilder();
    const context = new MockContext();
    const llm = await Gemma4LLM.load(sourceOf('tiny-gemma4-package'), { context, cache: false, lmHead: 'constant', blocksPerGraph: 3, chunkSizes: [8, 16], kvStyle: style });
    const x = llm as any, spec = x.pkg.model, P = x.P, R = x.R, types = layerTypesOf(spec), a = x.dec;
    let next = 20, counter = 0;
    const checks: { step: number; pos: number; base: number; filled: number; pad: number; token: number; from: number }[] = [];
    let readsBeforeDecode = 0;
    context.onRead = (_t, d) => {
      d.fill(0); d[next] = 5;
      if (readsBeforeDecode++ > 0) checks.push({ step: checks.length, pos: x.position - 1, base: x.base, filled: x.filled - 1, pad: x.pad, token: x.lastFed, from: context.writes.length });
      next = 20 + ((counter++ * 7) % 13);
    };
    const fed: number[] = [];
    const orig = x.cache.feed.bind(x.cache);
    x.cache.feed = (t: number) => { fed.push(t); x.lastFed = t; orig(t); };
    const out: number[] = [];
    for await (const token of llm.generate(prompt.slice(0, 21), { maxNewTokens: 12, stopTokens: [], temperature: 0 })) out.push(token);
    expect(checks.length).toBe(11);
    // the writes of step k are the ones between the end of step k - 1 and the read of step k
    const writes = (from: number, to: number, tensor: any) => context.writes.slice(from, to).filter((w) => w.tensor === tensor).map((w) => w.data);
    const startOf = (k: number) => (k === 0 ? 0 : checks[k - 1].from);
    for (const c of checks.slice(1)) {   // step 0 starts after the prefill's writes: steps 1.. are compared
      const lo = startOf(c.step), hi = c.from;
      const one = (tensor: any) => { const list = writes(lo, hi, tensor); expect(list.length).toBe(1); return list[0]; };
      expect(asHalf(one(a.hidden))).toEqual(rowOf(c.token));
      expect(asHalf(one(a.pleToken))).toEqual(pleOf(c.token));
      const rope = ropeTables(spec, [c.pos], 1, 0);
      for (const t of types) { expect(asHalf(one(a.ropeCos[t]))).toEqual(asHalf(rope[t].cos)); expect(asHalf(one(a.ropeSin[t]))).toEqual(asHalf(rope[t].sin)); }
      if (style === 'staged') {
        const masks = decodeMasks(spec, P, R, c.pos, c.base, c.filled, x.ring), sel = decodeSelectors(R, c.filled);
        for (const t of types) expect(asHalf(one(a.mask[t]))).toEqual(asHalf(masks[t]));
        expect(asHalf(one(x.decodeSel.keep))).toEqual(asHalf(sel.rowsToKeep)); expect(asHalf(one(x.decodeSel.select))).toEqual(asHalf(sel.rowSelector));
      } else {
        const host = decodeHost(spec, style, P, c.pos, c.pad, x.dims(types[0]).kvHeads);
        for (const t of types) {
          expect(asHalf(one(a.mask[t]))).toEqual(asHalf(host.masks[t]));
          if (a.maskShared[t] !== a.mask[t]) expect(asHalf(one(a.maskShared[t]))).toEqual(asHalf(host.sharedMasks[t]));
        }
        if (host.selectors) { expect(asHalf(one(x.decodeSel.keep))).toEqual(asHalf(host.selectors.rowsToKeep)); expect(asHalf(one(x.decodeSel.select))).toEqual(asHalf(host.selectors.rowSelector)); }
        if (host.indices) expect(asInts(one(x.decodeIndices))).toEqual(asInts(host.indices));
        if (host.writeIndex !== undefined) expect(asInts(one(x.writeIndexTensor))).toEqual([host.writeIndex]);
      }
    }
    expect(fed.length).toBe(11);
  });
});

describe('the buffer-reusing variants equal the allocating functions', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  const model = JSON.parse(readFileSync(new URL('../../tests/golden/tiny-gemma4-package/model.json', import.meta.url), 'utf8'));
  const window = JSON.parse(readFileSync(new URL('../../tests/golden/tiny-gemma4-window-package/model.json', import.meta.url), 'utf8'));
  const bits = (h: any) => Array.from(new Uint16Array(h.buffer, h.byteOffset, h.length));

  it('cosSinRowInto = ropeTables for a row (positions from 0 to far beyond the window, every layer type incl. the proportional full-attention rope)', () => {
    for (const spec of [model, window]) for (const pos of [0, 1, 2, 7, 63, 64, 127, 1000, 4095, 32767, 131071]) {
      const want = ropeTables(spec, [pos], 1, 0);
      for (const type of layerTypesOf(spec)) {
        const dim = headDimOf(spec, type), { invFreq, attentionFactor } = invFreqFor(spec.rope[type], dim), cos = newHalf(dim), sin = newHalf(dim);
        cosSinRowInto(pos, invFreq.map(Math.fround), attentionFactor, cos, sin);
        expect(bits(cos)).toEqual(bits(want[type].cos)); expect(bits(sin)).toEqual(bits(want[type].sin));
      }
    }
  });

  it('decodeMaskInto = decodeMasks into a dirty buffer, with and without a ring', () => {
    for (const [spec, P, ring] of [[model, 127, 0], [window, 127, 64], [model, 255, 0]] as const) for (const [pos, base, filled] of [[0, 0, 0], [5, 0, 5], [70, 64, 6], [126, 120, 6], [100, 64, 36], [20, 8, 12]] as const) {
      const R = 8, want = decodeMasks(spec, P, R, pos, base, filled, ring);
      for (const type of layerTypesOf(spec)) {
        const mask = newHalf(want[type].length).fill(3);   // stale values from an earlier step
        expect(bits(decodeMaskInto(spec, type, mask, P, pos, base, filled, ring))).toEqual(bits(want[type]));
      }
    }
  });
});
