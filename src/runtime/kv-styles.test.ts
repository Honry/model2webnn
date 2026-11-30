import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { Gemma4LLM } from './llm-gemma4.js';
import { Qwen35LLM } from './llm-qwen35.js';
import type { LoadOptions } from './llm.js';
import { chunkRows, decodeHost, maskColumns, prefillHost, promptPadding } from './kv-protocol.js';
import type { PackageSource } from './package.js';
import { planPrefill, scatterNDDecodeIndices } from './protocol.js';
import { installMockBuilder, MockContext } from './mock-ml.js';

// Every KV protocol on the committed tiny packages of the hybrid families (tests/golden/tiny-gemma4-package, tiny-qwen35-package: variants {staged r8, onehot, tensorScatter, scatterND} x {float32,
// float16}) on the validating mock: bindings of every dispatch (names, dtypes, shapes), the cache / mask / selector tensors, what is written into them, the dispatches of a step.
const STYLES = ['staged', 'onehot', 'tensorScatter', 'scatterND'] as const;
const id = (style: string, compute = 'float32') => (style === 'staged' ? `staged-r8-${compute}` : `${style}-${compute}`);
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
const P = 127, R = 8;

async function gemma(options: LoadOptions = {}) {
  installMockBuilder();
  const context = new MockContext();
  const llm = await Gemma4LLM.load(sourceOf('tiny-gemma4-package'), { context, cache: false, blocksPerGraph: 1, chunkSize: 16, ...options });
  context.onRead = (_t, destination) => { destination.fill(0); destination[7] = 5; };
  return { llm, context, x: llm as any };
}
async function qwen(options: LoadOptions = {}) {
  installMockBuilder();
  const context = new MockContext();
  const llm = await Qwen35LLM.load(sourceOf('tiny-qwen35-package'), { context, cache: false, blocksPerGraph: 1, chunkSize: 16, ...options });
  context.onRead = (_t, destination) => { destination.fill(0); destination[7] = 5; };
  return { llm, context, x: llm as any };
}
async function run(llm: { generate: Gemma4LLM['generate'] }, tokens: number[], maxNewTokens: number) {
  const out: number[] = [];
  for await (const token of llm.generate(tokens, { maxNewTokens, stopTokens: [], temperature: 0 })) out.push(token);
  return out;
}
const last = <T>(list: T[]): T => list[list.length - 1];
const written = (context: MockContext, tensor: any) => context.writes.filter((w) => w.tensor === tensor).map((w) => Array.from(w.data as unknown as ArrayLike<number | bigint>, Number));

describe('the host side of the styles (kv-protocol.ts)', () => {
  it('pads the prompt in front for tensorScatter only; chunks of such a prompt can be all padding', () => {
    expect([promptPadding('staged', [16, 16, 16], 45), promptPadding('scatterND', [16, 16, 16], 45), promptPadding('tensorScatter', [16, 16, 16], 45)]).toEqual([0, 0, 3]);
    expect(chunkRows('staged', 16, 32, 45, 0)).toEqual({ valid: 13, pad: 3, first: 32 });
    expect(chunkRows('tensorScatter', 16, 0, 45, 3)).toEqual({ valid: 13, pad: 3, first: 0 });
    expect(chunkRows('tensorScatter', 16, 16, 45, 3)).toEqual({ valid: 16, pad: 0, first: 13 });
    expect([0, 8, 16].map((start) => chunkRows('tensorScatter', 8, start, 20, 20))).toEqual([{ valid: 0, pad: 8, first: 0 }, { valid: 0, pad: 8, first: 0 }, { valid: 4, pad: 4, first: 0 }]);   // a pad of 20 rows spans two chunks
  });
  it('mask columns of a layer that owns a cache and of one that shares it, by style', () => {
    const cols = (style: any, shared: boolean, decode: boolean) => maskColumns(style, shared, decode, 127, decode ? 8 : 16);
    expect(STYLES.map((s) => [cols(s, false, true), cols(s, true, true), cols(s, false, false), cols(s, true, false)])).toEqual([
      [135, 135, 143, 127],    // staged: cache + staging rows | cache + chunk rows (shared: the updated cache)
      [128, 127, 143, 127],    // onehot: cache + the new row, a shared layer reads the updated cache
      [127, 127, 127, 127],    // tensorScatter: the updated cache
      [127, 127, 127, 127],    // scatterND
    ]);
  });
  it('decode of the scatter styles: indices / write index of the row of the position, masks over the cache rows', () => {
    const spec = { layer_types: ['sliding_attention', 'full_attention'], sliding_window: 16, head_dim: 32, rope: {} } as any;
    expect(Array.from(decodeHost(spec, 'scatterND', 127, 30, 0, 2).indices as Int32Array)).toEqual(Array.from(scatterNDDecodeIndices(2, 30)));
    expect(decodeHost(spec, 'tensorScatter', 127, 30, 3, 2).writeIndex).toBe(33);
    expect(prefillHost(spec, 'tensorScatter', 127, 16, 16, 45, 3, 2).writeIndex).toBe(16);
    expect(() => decodeHost(spec, 'staged', 127, 30, 0, 2)).toThrow(/staged/);
  });
});

describe('Gemma 4 in every KV style', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });

  it('picks the recommended style when the caller does not choose, and the variant of the options', async () => {
    expect((await gemma()).llm.variant.id).toBe('staged-r8-float32');
    for (const style of STYLES) expect((await gemma({ kvStyle: style })).llm.variant.id).toBe(id(style));
    expect((await gemma({ kvStyle: 'tensorScatter', computeType: 'float16' })).llm.variant.id).toBe('tensorScatter-float16');
    expect((await gemma({ variant: 'scatterND-float32' })).llm.variant.id).toBe('scatterND-float32');
  });

  it.each(STYLES)('%s: caches, masks and selectors of the style, valid bindings through prefill and decode', async (style) => {
    const { llm, context, x } = await gemma({ kvStyle: style });
    const generated = await run(llm, prompt, 20);
    expect(generated).toEqual(Array(20).fill(7));
    // KV caches only for the layers that own one (the shared layers 4 and 5 read the cache of layers 2 and 3); a staging buffer only in the staged protocol
    expect([...x.kv.keys()]).toEqual([0, 1, 2, 3]);
    expect(x.stg.size).toBe(style === 'staged' ? 4 : 0);
    expect(llm.stats.flushes).toBe(style === 'staged' ? 2 : 0);
    expect(x.decodeSet.flush.size).toBe(style === 'staged' ? 2 : 0);
    // the masks: own layers / layers that share K / V, decode / prefill
    const dec = x.dec, pre = x.prefillSets.get(16).act;
    const own = { staged: [P + R, P + 16], onehot: [P + 1, P + 16], tensorScatter: [P, P], scatterND: [P, P] }[style];
    const shared = { staged: [P + R, P], onehot: [P, P], tensorScatter: [P, P], scatterND: [P, P] }[style];
    for (const type of ['sliding_attention', 'full_attention']) {
      expect([dec.mask[type].shape[3], pre.mask[type].shape[3]]).toEqual(own);
      expect([dec.maskShared[type].shape[3], pre.maskShared[type].shape[3]]).toEqual(shared);
    }
    const plan = planPrefill([16], 45, 200), steps = 19, prefillDispatches = (plan.length - 1) * 6 + 8;
    expect(context.dispatches.length).toBe(prefillDispatches + steps * 8 + llm.stats.flushes * 4);
    // the first decode step: HEAD, 5 blocks, TAIL, lm_head; a shared layer reads the cache its producer's graph UPDATED (not staged: the main cache + the staging buffer after the update)
    const step = context.dispatches.slice(prefillDispatches, prefillDispatches + 8);
    for (const [layer, producer] of [[4, 2], [5, 3]]) {
      if (style === 'staged') {
        expect(step[layer].inputs.past_key).toBe(step[producer].inputs.past_key);
        expect(step[layer].inputs.staging_key).toBe(step[producer].outputs.updated_key);
      } else {
        expect(step[layer].inputs.past_key).toBe(step[producer].outputs.updated_key);   // the updated main cache
        expect('staging_key' in step[layer].inputs).toBe(false);
        expect(step[layer].inputs.past_key).not.toBe(step[producer].inputs.past_key);
      }
      expect('updated_key' in step[layer].outputs).toBe(false);
    }
    // the selectors of the style in HEAD of the decode step
    const names = Object.keys(step[0].inputs);
    expect(names.includes('kv_indices')).toBe(style === 'scatterND');
    expect(names.includes('kv_write_index')).toBe(style === 'tensorScatter');
    expect(names.includes('staging_row_selector')).toBe(style === 'staged');
    expect(names.includes('row_selector')).toBe(style === 'onehot');
  });

  it('tensorScatter: the write index is the first cache row of every dispatch (the padding of the prompt is in front), scatterND: the indices of the rows; onehot: the selectors of the position', async () => {
    const t = await gemma({ kvStyle: 'tensorScatter' });
    await run(t.llm, prompt, 5);
    expect(written(t.context, t.x.writeIndexTensor)).toEqual([[0], [16], [32], [48], [49], [50], [51]]);   // 3 chunks of 16 (3 pad rows), then the rows pad + position = 48 ..
    const n = await gemma({ kvStyle: 'scatterND' });
    await run(n.llm, prompt, 5);
    const decodeIndices = written(n.context, n.x.decodeIndices);
    expect(last(decodeIndices)).toEqual(Array.from(scatterNDDecodeIndices(2, 48)));   // position 48 = the 4th decode step: cache row 48 of every head
    expect(written(n.context, n.x.prefillSets.get(16).indices).length).toBe(3);
    const o = await gemma({ kvStyle: 'onehot' });
    await run(o.llm, prompt, 3);
    const keep = last(written(o.context, o.x.decodeSel.keep)), select = last(written(o.context, o.x.decodeSel.select));
    expect(keep.length).toBe(P);
    expect(keep.indexOf(0)).toBe(46);   // the last step wrote position 46 (45 prompt tokens + 2 steps: positions 45, 46)
    expect(select.indexOf(1)).toBe(46);
  });

  it.each(STYLES)('%s: block groups of 3 bind by name (selectors, the second mask of a shared reader in the one-hot style)', async (style) => {
    const { llm, context, x } = await gemma({ kvStyle: style, blocksPerGraph: 3 });
    expect(await run(llm, prompt, 12)).toEqual(Array(12).fill(7));
    const groupGraphs = new Set(x.decodeSet.groups.map((g: any) => g.built.graph));
    const dispatched = context.dispatches.filter((d) => groupGraphs.has(d.graph));
    expect(dispatched.length).toBe(11 * x.decodeSet.groups.length);
    if (style === 'onehot') expect(dispatched.some((d) => Object.keys(d.inputs).some((n) => n.endsWith('_attention_mask_shared')))).toBe(true);
    else expect(dispatched.some((d) => Object.keys(d.inputs).some((n) => n.endsWith('_attention_mask_shared')))).toBe(false);
  });

  it('a window package refuses a style other than staged', async () => {
    installMockBuilder();
    await expect(Gemma4LLM.load(sourceOf('tiny-gemma4-window-package'), { context: new MockContext(), cache: false, kvStyle: 'scatterND' })).rejects.toThrow(/no variant|staged/);
  });
});

describe('Qwen3.5 in every KV style', () => {
  it('picks the recommended style when the caller does not choose', async () => {
    expect((await qwen()).llm.variant.id).toBe('staged-r8-float32');
    for (const style of STYLES) expect((await qwen({ kvStyle: style })).llm.variant.id).toBe(id(style));
  });

  it.each(STYLES)('%s: caches only for the full attention layers, valid bindings, states untouched by the style', async (style) => {
    const { llm, context, x } = await qwen({ kvStyle: style, chunkSizes: [16, 32] });
    expect(await run(llm, prompt, 20)).toEqual(Array(20).fill(7));
    expect([...x.kv.keys()]).toEqual([2, 5]);
    expect([...x.state.keys()]).toEqual([0, 1, 3, 4]);
    expect(x.stg.size).toBe(style === 'staged' ? 2 : 0);
    expect(llm.stats.flushes).toBe(style === 'staged' ? 2 : 0);
    const own = { staged: [P + R, P + 16], onehot: [P + 1, P + 16], tensorScatter: [P, P], scatterND: [P, P] }[style];
    expect([x.dec.mask.shape[3], x.prefillSets.get(16).act.mask.shape[3]]).toEqual(own);
    const plan = llm.stats.prefillPlan, prefillDispatches = (plan.length - 1) * 6 + 8;
    expect(context.dispatches.length).toBe(prefillDispatches + 19 * 8 + llm.stats.flushes * 2);
    const step = context.dispatches.slice(prefillDispatches, prefillDispatches + 8);
    expect(Object.keys(step[2].inputs).includes('staging_key')).toBe(style === 'staged');   // layer 2: the first full attention layer
    expect(Object.keys(step[2].inputs).includes('kv_indices')).toBe(style === 'scatterND');
    expect(Object.keys(step[2].inputs).includes('kv_write_index')).toBe(style === 'tensorScatter');
  });

  it('tensorScatter: the padding in front of the prompt: valid_mask / conv_perm of every chunk are those of its real rows', async () => {
    const { llm, context, x } = await qwen({ kvStyle: 'tensorScatter', chunkSizes: [32] });
    await run(llm, prompt.slice(0, 35), 2);   // 35 tokens: the plan [32, 32] pads 29 rows in front: the first chunk has 3 real rows
    expect(llm.stats.prefillPlan).toEqual([32, 32]);
    const set = x.prefillSets.get(32);
    expect(written(context, set.validMask).map((m) => m.reduce((a, b) => a + b, 0))).toEqual([3, 32]);
    expect(written(context, x.writeIndexTensor).slice(0, 2)).toEqual([[0], [32]]);
  });

  it('a package with only the staged protocol (older packages) still loads: no recommended style needed', async () => {
    const { llm } = await qwen({ variant: 'staged-r8-float16' });
    expect(llm.variant.compute_type).toBe('float16');
  });
});
