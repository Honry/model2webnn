import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { buildPrompt, Conversation, type Tokenizer } from './chat.js';
import { Gemma4LLM } from './llm-gemma4.js';
import { LLM, type LoadOptions } from './llm.js';
import { Qwen35LLM } from './llm-qwen35.js';
import { commonPrefix, PromptCache, visionKey, visionRuns } from './kv-reuse.js';
import type { ChatFormat, PackageSource } from './package.js';
import { planPrefill, prefillMasks, ropeTables, type Grid, type LayoutSpec } from './protocol.js';
import { installMockBuilder, MockContext } from './mock-ml.js';
import { videoFromPixels, withoutPixels, type PreparedImage } from './vision.js';

// KV cache reuse across turns on the validating mock of WebNN (the numbers: python/tests/test_kv_reuse.py, which runs the same policy on the reference runners): what is prefilled, what is rolled back, the
// states of the Gated DeltaNet layers, the pictures / videos whose tower run is skipped, what an abort or an error leaves behind. The mock returns scripted tokens (the argmax of the logits it fills in).
const sourceOf = (name: string): PackageSource => {
  const root = new URL(`../../tests/golden/${name}/`, import.meta.url);
  return {
    id: name,
    text: async (path) => readFileSync(new URL(path, root), 'utf8'),
    bytes: async (path) => { const b = readFileSync(new URL(path, root)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); },
    slice: async (path, start, end) => { const b = readFileSync(new URL(path, root)); return b.buffer.slice(b.byteOffset + start, b.byteOffset + end); },
  };
};
const prompt1: number[] = JSON.parse(readFileSync(new URL('../../tests/golden/tiny-package/verification.json', import.meta.url), 'utf8')).prompt_ids;   // 45 tokens
const R = 8;

type Kind = 'generic' | 'gemma4' | 'qwen35';
const KINDS: { kind: Kind; name: string; cacheLayers: number; chunks: number[] }[] = [
  { kind: 'generic', name: 'tiny-package', cacheLayers: 3, chunks: [16] },
  { kind: 'gemma4', name: 'tiny-gemma4-package', cacheLayers: 4, chunks: [16] },
  { kind: 'qwen35', name: 'tiny-qwen35-package', cacheLayers: 2, chunks: [16] },
];

async function load(kind: Kind, name: string, options: LoadOptions = {}, chunks = [16]) {
  installMockBuilder();
  const context = new MockContext();
  const opts = { context, cache: false, blocksPerGraph: 1, chunkSizes: chunks, ...options };
  const llm: any = await (kind === 'generic' ? LLM : kind === 'gemma4' ? Gemma4LLM : Qwen35LLM).load(sourceOf(name), opts);
  let counter = 0, failAt = -1, reads = 0;
  const script = { next: () => 20 + (counter++ % 30), fail: (n: number) => { failAt = reads + n; } };
  context.onRead = (tensor: any, d: any) => {
    if (tensor !== llm.logitsTensor) { d.fill(0.25); return; }   // the tokens of a picture / group
    if (reads++ === failAt) throw new Error('device lost');
    d.fill(0); d[script.next()] = 5;
  };
  return { llm, context, script };
}
async function run(llm: any, tokens: number[], options: Record<string, unknown> = {}) {
  const out: number[] = [];
  for await (const token of llm.generate(tokens, { stopTokens: [], temperature: 0, maxNewTokens: 5, ...options })) out.push(token);
  return out;
}
const flushGraphs = (x: any) => new Set<any>([x.decodeSet.flush, ...(x.decodeSet.flush?.values?.() ?? [])].flatMap((g) => (g?.graph ? [g.graph] : g?.values ? [...g.values()].map((b: any) => b.graph) : [])));
const countFlushes = (context: MockContext, x: any, from: number) => { const graphs = flushGraphs(x); return context.dispatches.slice(from).filter((d) => graphs.has(d.graph)).length; };
const spec = (llm: any) => llm.pkg.model as LayoutSpec;

describe('the bookkeeping', () => {
  it('PromptCache: common prefix, the last token is always prefilled, a vision run of another picture cuts the prefix back', () => {
    const cache = new PromptCache();
    expect(cache.match([1, 2, 3])).toBe(0);
    cache.commit([1, 2, 3, 4, 5]); cache.feed(6);
    expect(cache.tokens).toEqual([1, 2, 3, 4, 5, 6]);
    expect([commonPrefix([1, 2, 3], [1, 2, 4]), cache.match([1, 2, 3, 4, 5, 6, 7, 8]), cache.match([1, 2, 3, 4, 5, 6]), cache.match([1, 2, 9, 9]), cache.match([9, 2]), cache.match([1])]).toEqual([2, 6, 5, 2, 0, 0]);
    const runs = (tokens: number[], key: string) => visionRuns(tokens, 7, undefined, { image: [key], video: [] });
    cache.commit([1, 7, 7, 7, 7, 2, 3], runs([1, 7, 7, 7, 7, 2, 3], 'aa'));
    const next = [1, 7, 7, 7, 7, 2, 3, 4];
    expect([cache.match(next, runs(next, 'aa')), cache.match(next, runs(next, 'bb'))]).toEqual([7, 1]);
    expect(cache.match([1, 7, 7, 7, 7, 2, 3, 4], [])).toBe(1);   // text that holds the same token ids as a cached picture is not that picture
    const half = new (globalThis as any).Float16Array([1, 2, 3]);
    expect(visionKey(half)).toBe(visionKey(new (globalThis as any).Float16Array([1, 2, 3])));
    expect(visionKey(half)).not.toBe(visionKey(new (globalThis as any).Float16Array([1, 2, 4])));
  });
});

describe.each(KINDS)('KV reuse across turns: $kind', ({ kind, name, cacheLayers, chunks }) => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  const chunkSet = kind === 'qwen35' ? [16] : chunks;

  it.each(['staged', 'onehot', 'scatterND'] as const)('%s: a continuation prefills only the new tokens (the history as it was fed, the sampled token that was not fed, a new user turn)', async (kvStyle) => {
    const { llm, context } = await load(kind, name, { kvStyle });
    const answer = await run(llm, prompt1, { maxNewTokens: 10 });   // 9 tokens fed, the 10th sampled
    expect(llm.stats).toMatchObject({ cachedTokens: 0, reusedTokens: 0, prefillTokens: 45, promptTokens: 45 });
    const turn2 = [...prompt1, ...answer, ...prompt1.slice(0, 9)];
    const before = context.dispatches.length;
    const answer2 = await run(llm, turn2, { maxNewTokens: 3 });
    expect(llm.stats).toMatchObject({ cachedTokens: 54, reusedTokens: 54, prefillTokens: 10, promptTokens: 64 });
    expect(llm.stats.prefillPlan).toEqual(planPrefill(chunkSet, 10, 200));   // one chunk for the 10 new tokens instead of four for 64
    // staged: the newest rows are in the staging buffer (1 row after the flush at the 9th step): flushed into the main cache before the suffix is prefilled; the other styles have nothing to flush
    expect(countFlushes(context, llm, before)).toBe(kvStyle === 'staged' ? cacheLayers : 0);
    const third = [...turn2, ...answer2, ...prompt1.slice(0, 4)];
    await run(llm, third, { maxNewTokens: 2 });
    expect(llm.stats.reusedTokens).toBe(turn2.length + 2);   // turn 2's prompt + the 2 tokens its decode fed (3 sampled); a continuation needs no snapshot
  });

  it.each([1, 4, 7, 8, 9, 12])('staged: %i decode steps before the next turn (the staging buffer holds %i rows modulo the flush)', async (steps) => {
    const { llm, context } = await load(kind, name);
    const answer = await run(llm, prompt1, { maxNewTokens: steps + 1 });
    const turn2 = [...prompt1, ...answer, 5, 6, 7];
    const before = context.dispatches.length;
    await run(llm, turn2, { maxNewTokens: 2 });
    expect(llm.stats.reusedTokens).toBe(45 + steps);
    const filled = steps <= R ? steps : steps - R, base = steps <= R ? 45 : 45 + R;
    expect(countFlushes(context, llm, before)).toBe(filled > 0 && 45 + steps > base ? cacheLayers : 0);
  });

  it('regenerate (the same prompt) prefills the last chunk only; reuse can be switched off; resetCache forgets', async () => {
    const { llm } = await load(kind, name);
    await run(llm, prompt1);
    await run(llm, prompt1);
    // the plan of 45 tokens in chunks of 16 is [16, 16, 16], the last chunk holds 13: the KV families keep all but the LAST token, the linear states of Qwen3.5 exist before the last chunk (a snapshot)
    expect(llm.stats.reusedTokens).toBe(kind === 'qwen35' ? 32 : 44);
    expect(llm.stats.prefillTokens).toBe(kind === 'qwen35' ? 13 : 1);
    await run(llm, prompt1, { reuse: false });
    expect(llm.stats).toMatchObject({ reusedTokens: 0, prefillTokens: 45 });
    await run(llm, prompt1);   // Qwen3.5: a run without reuse takes no snapshots, so this one is a full prefill (it takes them)
    await run(llm, prompt1);
    expect(llm.stats.reusedTokens).toBeGreaterThan(0);
    llm.resetCache();
    await run(llm, prompt1);
    expect(llm.stats.reusedTokens).toBe(0);
  });

  it('editing the last user message resumes from the common prefix (Qwen3.5: from the snapshot at the start of the last suffix)', async () => {
    const { llm } = await load(kind, name);
    const answer = await run(llm, prompt1, { maxNewTokens: 10 });
    const user = [11, 12, 13, 14, 15, 16, 17];
    const turn2 = [...prompt1, ...answer, ...user];
    await run(llm, turn2, { maxNewTokens: 4 });
    const edited = [...prompt1, ...answer, 99, ...user.slice(1), 5, 5];
    await run(llm, edited, { maxNewTokens: 2 });
    // the first different token is at 55; Qwen3.5: snapshots exist at 54 (the start of turn 2's suffix: its one chunk has no earlier boundary) -> 54
    expect(llm.stats.reusedTokens).toBe(kind === 'qwen35' ? 54 : 55);
    expect(llm.stats.reusedTokens + llm.stats.prefillTokens).toBe(edited.length);
    // an edit deep in the history (older than every snapshot) is a full prefill for Qwen3.5 and a rollback for the others
    const deep = [...prompt1.slice(0, 20), 3, ...prompt1.slice(21), ...answer, ...user];
    await run(llm, deep, { maxNewTokens: 2 });
    expect(llm.stats.reusedTokens).toBe(kind === 'qwen35' ? 0 : 20);
  });

  it('the suffix chunk is built for the position it starts at: mask columns, rope tables, hidden rows', async () => {
    const { llm, context } = await load(kind, name);
    const answer = await run(llm, prompt1, { maxNewTokens: 10 });
    const turn2 = [...prompt1, ...answer, 5, 6, 7, 8, 9, 10, 11, 12, 13];   // 45 + 10 + 9 = 64: 10 new tokens from position 54
    const x = llm as any, set = x.prefillSets.get(16), act = set.act;
    const wrote = (tensor: any) => context.writes.filter((w) => w.tensor === tensor);
    const masksBefore = wrote(kind === 'generic' ? act.mask.sliding_attention : kind === 'gemma4' ? act.mask.sliding_attention : act.mask).length, ropeBefore = wrote(kind === 'qwen35' ? act.ropeCos : act.ropeCos.sliding_attention ?? act.ropeCos).length;
    await run(llm, turn2, { maxNewTokens: 1 });
    const maskTensor = kind === 'qwen35' ? act.mask : act.mask.sliding_attention, P = llm.maxLength - 1;
    const type = kind === 'qwen35' ? 'full_attention' : 'sliding_attention';
    const mask = wrote(maskTensor)[masksBefore].data as unknown as ArrayLike<number>;
    expect(Array.from(mask as any)).toEqual(Array.from(prefillMasks(spec(llm), P, 16, 54, 10)[type] as ArrayLike<number>));
    const cos = wrote(kind === 'qwen35' ? act.ropeCos : act.ropeCos.sliding_attention)[ropeBefore].data as unknown as ArrayLike<number>;
    const positions = Array.from({ length: 10 }, (_, i) => 54 + i);
    const want = (ropeTables(spec(llm), positions, 16, 6) as any)[type].cos as ArrayLike<number>;
    expect(Array.from(cos)).toEqual(Array.from(want));
  });

  it('tensorScatter pads the prompt in front: not reusable, a full prefill, no error', async () => {
    const { llm } = await load(kind, name, { kvStyle: 'tensorScatter' });
    const answer = await run(llm, prompt1, { maxNewTokens: 6 });
    await run(llm, [...prompt1, ...answer, 5, 6]);
    expect(llm.stats).toMatchObject({ reusedTokens: 0, prefillTokens: 53 });
  });

  it('a stop in the middle of the decode leaves exactly the fed tokens in the cache', async () => {
    const { llm } = await load(kind, name);
    const controller = new AbortController(), seen: number[] = [];
    for await (const token of llm.generate(prompt1, { stopTokens: [], temperature: 0, maxNewTokens: 20, signal: controller.signal })) {
      seen.push(token);
      if (seen.length === 6) controller.abort();   // the 6th token is yielded, not fed: 5 were
    }
    expect(seen.length).toBe(6);
    await run(llm, [...prompt1, ...seen, 5, 6, 7]);
    expect(llm.stats.reusedTokens).toBe(45 + 5);
  });

  it('a stop between two prefill chunks keeps the finished chunks; the next prompt continues there', async () => {
    const { llm } = await load(kind, name);
    const controller = new AbortController();
    const out = await run(llm, prompt1, { signal: controller.signal, onProgress: (e: any) => { if (e.stage === 'prefill' && e.loaded === 1) controller.abort(); } });
    expect(out).toEqual([]);   // aborted during the prefill: nothing was yielded
    await run(llm, prompt1);
    expect(llm.stats).toMatchObject({ cachedTokens: 16, reusedTokens: 16, prefillTokens: 29 });
  });

  it('an error in the middle of a generation empties the cache: the next prompt is prefilled in full', async () => {
    const { llm, script } = await load(kind, name);
    await run(llm, prompt1, { maxNewTokens: 3 });
    script.fail(2);   // the 2nd logits read of the next generation (a decode step) fails
    await expect(run(llm, [...prompt1, 5, 6, 7], { maxNewTokens: 4 })).rejects.toThrow(/device lost/);
    await run(llm, [...prompt1, 5, 6, 7, 8]);
    expect(llm.stats).toMatchObject({ cachedTokens: 0, reusedTokens: 0, prefillTokens: 49 });
  });

  it('a different max length / option starts empty (reconfigure)', async () => {
    const { llm } = await load(kind, name);
    await run(llm, prompt1);
    await llm.reconfigure({ chunkSize: 16, kvStyle: 'onehot' });
    await run(llm, prompt1);
    expect(llm.stats.reusedTokens).toBe(0);
  });
});

describe('the default prefill chunks (plan.recommended.prefill_chunks): a short suffix of a later turn runs a small chunk', () => {
  const withRecommended = (name: string, recommended: object): PackageSource => {
    const base = sourceOf(name);
    return { ...base, id: `${name}-recommended`, text: async (path) => (path === 'plan.json' ? JSON.stringify({ ...JSON.parse(await base.text(path)), recommended }) : base.text(path)) };
  };
  it.each([['generic', 'tiny-package'], ['gemma4', 'tiny-gemma4-package']] as const)('%s', async (kind, name) => {
    const sizes = async (source: PackageSource, extra: LoadOptions = {}) => {
      installMockBuilder();
      const llm: any = await (kind === 'generic' ? LLM : Gemma4LLM).load(source, { context: new MockContext(), cache: false, blocksPerGraph: 1, ...extra });
      return llm.chunkSizes;
    };
    expect(await sizes(sourceOf(name))).toEqual([8]);                                                                  // no recommendation: the smallest chunk
    expect(await sizes(withRecommended(name, { prefill_chunks: [8, 16] }))).toEqual([8, 16]);                         // the recommended set
    expect(await sizes(withRecommended(name, { prefill_chunks: [8, 16] }), { chunkSize: 16 })).toEqual([16]);          // the caller chose
    expect(await sizes(withRecommended(name, { prefill_chunks: [8, 16] }), { chunkSizes: [16] })).toEqual([16]);
    expect(await sizes(withRecommended(name, { prefill_chunks: [64, 256] }))).toEqual([8]);                            // the package has neither: no error for a default
  });
});

describe('window caches are not reused', () => {
  it.each([['generic', 'tiny-window-package'], ['gemma4', 'tiny-gemma4-window-package']] as const)('%s', async (kind, name) => {
    const { llm } = await load(kind as Kind, name);
    await run(llm, prompt1);
    await run(llm, prompt1);
    expect(llm.stats).toMatchObject({ reusedTokens: 0, prefillTokens: 45 });
  });
});

describe('Qwen3.5: the linear-attention states', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  const outputsOf = (context: MockContext, tensors: Set<any>) => context.dispatches.filter((d) => Object.values(d.outputs).some((t) => tensors.has(t))).length;
  const frozen = (x: any, position: number) => { const out = new Set<any>(); for (const st of x.snapshots.get(position).values()) { out.add(st.conv); out.add(st.rec); } return out; };

  it('a snapshot is a set of tensors that is never written again: it was the output of exactly the dispatches that made it', async () => {
    const { llm, context } = await load('qwen35', 'tiny-qwen35-package');
    const x = llm as any;
    await run(llm, prompt1, { maxNewTokens: 6 });
    expect([...x.snapshots.keys()]).toEqual([32]);   // before the last chunk of [16, 16, 16]
    const tensors = frozen(x, 32);
    expect(tensors.size).toBe(8);   // 4 linear layers x (conv, recurrent)
    const hold = outputsOf(context, tensors);
    expect(hold).toBe(4);   // each tensor was written by the dispatch of chunk 2 and by nothing after it (the later chunks and the decode steps wrote the spares and the pool tensors)
    await run(llm, prompt1, { maxNewTokens: 6 });   // regenerate: restores the snapshot, then runs one chunk and the decode steps
    expect(llm.stats.reusedTokens).toBe(32);
    expect(x.snapshots.has(32)).toBe(true);
    expect(outputsOf(context, tensors)).toBe(4);   // still not written after the restore
  });

  it('a dispatch that throws during a prefill hands the frozen state tensors back: none is lost (live + pool + the snapshots = every tensor made)', async () => {
    const { llm, context } = await load('qwen35', 'tiny-qwen35-package');
    const x = llm as any;
    let made = 0;
    const makeState = x.makeState.bind(x);
    x.makeState = async () => { made++; return makeState(); };
    const accounted = () => new Set<any>([...x.liveStates(), ...x.pool, ...[...x.snapshots.values()].flatMap((snap: Map<number, any>) => [...snap.values()])]).size;
    await run(llm, prompt1, { maxNewTokens: 3 });
    const before = context.dispatch;
    let armed = true, after = 0;
    context.dispatch = ((graph: any, inputs: any, outputs: any) => { if (armed && x.held.size > 0 && after++ === 5) throw new Error('device lost'); return before.call(context, graph, inputs, outputs); }) as any;
    // a new prompt: it freezes the states before its last chunk, the linear layers of that chunk swap them out of the rotation, then a dispatch fails
    await expect(run(llm, [...prompt1].reverse(), { maxNewTokens: 3 })).rejects.toThrow(/device lost/);
    armed = false;
    expect(x.held.size).toBe(0);
    expect(accounted()).toBe(2 * x.state.size + made);   // every tensor made after the load is live, in the pool or in a snapshot
    await run(llm, prompt1, { maxNewTokens: 3 });   // the next prompt is a full prefill and works
    expect(llm.stats.reusedTokens).toBe(0);
    expect(accounted()).toBe(2 * x.state.size + made);
  });

  it('a continuation needs no snapshot: the states are the live ones', async () => {
    const { llm } = await load('qwen35', 'tiny-qwen35-package');
    const x = llm as any;
    const answer = await run(llm, prompt1, { maxNewTokens: 7 });
    x.snapshots.clear();   // even without any snapshot
    x.held.clear();
    await run(llm, [...prompt1, ...answer, 5, 6]);
    expect(llm.stats.reusedTokens).toBe(51);
  });

  it('no snapshot at the cut: a full prefill from zero states', async () => {
    const { llm } = await load('qwen35', 'tiny-qwen35-package');
    const answer = await run(llm, prompt1, { maxNewTokens: 7 });
    await run(llm, [...prompt1.slice(0, 40), 3, 4, 5, ...answer]);   // the cut is at 40: the only snapshot is at 32 -> 32
    expect(llm.stats.reusedTokens).toBe(32);
    await run(llm, [...prompt1.slice(0, 10), 3, 4, 5, ...answer]);   // the cut is at 10: snapshots exist at 32 (and 54 ...) but none <= 10
    expect(llm.stats.reusedTokens).toBe(0);
  });
});

describe('Qwen3.5: pictures and videos of an earlier turn', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  const START = 288, END = 289, IMAGE = 290, VIDEO = 291;
  const image = (grid: Grid, seed: number): PreparedImage => {
    const patches = new (globalThis as any).Float16Array(grid[0] * grid[1] * 384);
    for (let i = 0; i < patches.length; i++) patches[i] = Math.sin(i * seed) * 0.5;
    return { patches, grid, tokens: (grid[0] * grid[1]) / 4, width: grid[1] * 8, height: grid[0] * 8, key: visionKey(patches) };
  };
  const towerRuns = (context: MockContext, from = 0) => context.dispatches.slice(from).filter((d) => 'image_embeds' in d.outputs).length;

  it('a picture of turn 1 is not encoded again, and its pixel data is not needed', async () => {
    const { llm, context } = await load('qwen35', 'tiny-qwen35-package', { vision: true });
    const picture = image([4, 6], 1);
    const turn1 = [5, 6, START, IMAGE, END, ...prompt1.slice(0, 12)];
    const answer = await run(llm, turn1, { images: [picture], maxNewTokens: 6 });
    expect(towerRuns(context)).toBe(1);
    const turn2 = [...turn1, ...answer, 7, 8, 9];
    const before = context.dispatches.length;
    await run(llm, turn2, { images: [withoutPixels(picture)], maxNewTokens: 2 });
    expect(towerRuns(context, before)).toBe(0);
    expect(llm.stats).toMatchObject({ cachedTokens: 27, imageTokens: 6 });   // turn 1: 17 tokens with the picture's 6 tokens in place of its pad = 22, + the 5 tokens its decode fed
    expect(llm.stats.reusedTokens).toBe(llm.stats.cachedTokens);
    // another picture under the same pad tokens: cut back to the start of its run, and now the pixels ARE needed
    const other = image([4, 6], 5);
    await run(llm, turn2, { images: [other], maxNewTokens: 1 });
    expect(towerRuns(context, before)).toBe(1);
    expect(llm.stats.reusedTokens).toBeLessThan(3);   // the picture starts at token 3: no snapshot that early
    await expect(run(llm, [...turn2, 1], { images: [withoutPixels(picture)], maxNewTokens: 1 })).rejects.toThrow(/picture 1 has no pixel data/);
  });

  it('the grid of a skipped picture still counts: the MRoPE positions and the rope delta are those of the full prompt', async () => {
    const { llm, context } = await load('qwen35', 'tiny-qwen35-package', { vision: true });
    const picture = image([4, 6], 2), x = llm as any;
    const turn1 = [5, START, IMAGE, END, 6, 7];
    const answer = await run(llm, turn1, { images: [picture], maxNewTokens: 4 });
    await run(llm, [...turn1, ...answer, 8, 9], { images: [withoutPixels(picture)], maxNewTokens: 2 });
    const reusedDelta = x.ropeDelta;
    llm.resetCache();
    await run(llm, [...turn1, ...answer, 8, 9], { images: [picture], maxNewTokens: 2 });
    expect(x.ropeDelta).toBe(reusedDelta);
    expect(reusedDelta).not.toBe(0);
    void context;
  });

  it('a video of turn 1: its temporal groups are not encoded again', async () => {
    const { llm, context } = await load('qwen35', 'tiny-qwen35-package', { vision: true });
    const vision = llm.pkg.model.vision!;
    const video = videoFromPixels(Array.from({ length: 4 }, (_, i) => Float32Array.from({ length: 3 * 32 * 32 }, (_, j) => Math.sin(j * (i + 1) * 0.01) * 0.5)), vision, [4, 4], { fps: 2 });
    const group = [20, 21, 22, START, ...Array(4).fill(VIDEO), END];
    const turn1 = [5, 6, ...group, ...group, 7, 8, ...prompt1.slice(0, 12)];
    const answer = await run(llm, turn1, { videos: [video], maxNewTokens: 5 });
    expect(towerRuns(context)).toBe(2);
    const before = context.dispatches.length;
    await run(llm, [...turn1, ...answer, 9, 10], { videos: [withoutPixels(video)], maxNewTokens: 2 });
    expect(towerRuns(context, before)).toBe(0);
    expect(llm.stats.reusedTokens).toBe(turn1.length + 4);
    expect(llm.stats).toMatchObject({ videoGroups: 2, videoTokens: 8 });
  });
});

describe('Conversation: the next prompt is built from the ids that were fed', () => {
  // a tokenizer for the test: every special token <...> is one id, every other character one id
  const specials = ['<|im_start|>', '<|im_end|>', '<think>', '</think>', '<bos>', '<|turn>', '<turn|>'];
  const tokenizer: Tokenizer = {
    encode: (text) => { const out: number[] = []; const re = new RegExp(`(${specials.map((t) => t.replace(/[|<>]/g, (c) => `\\${c}`)).join('|')})|([^])`, 'g'); for (const m of text.matchAll(re)) out.push(m[1] ? 200 + specials.indexOf(m[1]) : 1000 + (m[2] as string).charCodeAt(0)); return out; },
    decode: (ids) => ids.map((i) => (i >= 1000 ? String.fromCharCode(i - 1000) : specials[i - 200])).join(''),
  };
  const qwen: ChatFormat = {
    template_kwargs: { enable_thinking: false }, first_prefix: '<|im_start|>user\n', first_prefix_with_system: '<|im_start|>system\n<<system>><|im_end|>\n<|im_start|>user\n',
    user_suffix_generation_prompt: '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', assistant_suffix: '<|im_end|>\n', next_user_prefix: '<|im_start|>user\n', user_suffix_assistant_prefix: '<|im_end|>\n<|im_start|>assistant\n',
  };
  const gemma: ChatFormat = {
    template_kwargs: {}, first_prefix: '<bos><|turn>user\n', first_prefix_with_system: '<bos><|turn>system\n<<system>><turn|>\n<|turn>user\n', user_suffix_generation_prompt: '<turn|>\n<|turn>model\n',
    assistant_suffix: '<turn|>\n', next_user_prefix: '<|turn>user\n', user_suffix_assistant_prefix: '<turn|>\n<|turn>model\n',
  };
  const answerOf = (text: string, end: string) => [...tokenizer.encode(text), tokenizer.encode(end)[0]];

  it('builds the history from ids; the official re-render drops the think block and breaks the prefix from there', () => {
    const conversation = new Conversation(qwen, tokenizer, { system: 'be brief' });
    const first = conversation.prompt('hello');
    expect(tokenizer.decode(first)).toBe('<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n');
    const answer = answerOf('hi there', '<|im_end|>');
    conversation.commit(first, answer);
    const second = conversation.prompt('and now?');
    // the cache holds the first prompt + the answer without its last (stop) token; the next prompt continues it exactly
    const fed = [...first, ...answer.slice(0, -1)];
    expect(commonPrefix(second, fed)).toBe(fed.length);
    expect(tokenizer.decode(second.slice(first.length))).toBe('hi there<|im_end|>\n<|im_start|>user\nand now?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n');
    // the official template renders the earlier assistant turn without the think block
    const official = tokenizer.encode(buildPrompt(qwen, [{ user: 'hello', assistant: 'hi there' }, { user: 'and now?' }], 'be brief'));
    expect(commonPrefix(official, fed)).toBeLessThan(fed.length);
    expect(commonPrefix(official, fed)).toBe(first.length - tokenizer.encode('<think>\n\n</think>\n\n').length);
    // a third turn, an edit (pop) and a regenerate (the same prompt again)
    conversation.commit(second, answerOf('fine', '<|im_end|>'));
    const third = conversation.prompt('thanks');
    expect(commonPrefix(third, [...second, ...answerOf('fine', '<|im_end|>').slice(0, -1)])).toBe(second.length + 4);
    conversation.pop();
    expect(conversation.prompt('and now?')).toEqual(second);
    expect(conversation.length).toBe(1);
    conversation.clear();
    expect(conversation.prompt('hello')).toEqual(first);   // cleared: the system prompt (an option) starts it again
  });

  it('an answer that did not end with the stop token (max tokens) still gets the whole assistant_suffix; the Gemma format works the same way', () => {
    const conversation = new Conversation(gemma, tokenizer);
    const first = conversation.prompt('hello');
    conversation.commit(first, tokenizer.encode('cut off'));   // no stop token
    expect(tokenizer.decode(conversation.ids)).toBe('<bos><|turn>user\nhello<turn|>\n<|turn>model\ncut off<turn|>\n');
    conversation.pop();
    const answer = answerOf('hi', '<turn|>');
    conversation.commit(first, answer);
    expect(tokenizer.decode(conversation.ids.slice(first.length))).toBe('hi<turn|>\n');
    expect(() => conversation.commit([1, 2, 3], [4])).toThrow(/does not continue/);
  });

  it.each([['generic', 'tiny-package'], ['qwen35', 'tiny-qwen35-package']] as const)('%s: the multi-turn prompt built this way reuses the whole cache (lcp == cachedTokens)', async (kind, name) => {
    const { llm } = await load(kind as Kind, name);
    const conversation = new Conversation(qwen, tokenizer);
    const ids: number[][] = [];
    for (const user of ['hello there', 'tell me more', 'and then?']) {
      const prompt = conversation.prompt(user);
      const cachedBefore = llm.cache.tokens.slice();
      const answer = await run(llm, prompt, { maxNewTokens: 6 });
      // the part of the cache that this turn reused is the whole cache of the last turn
      expect(llm.stats.reusedTokens).toBe(cachedBefore.length);
      expect(commonPrefix(prompt, cachedBefore)).toBe(cachedBefore.length);
      conversation.commit(prompt, answer);
      ids.push(prompt);
    }
    expect(ids[2].length).toBeGreaterThan(ids[1].length);
    // a page that re-renders the history with the official template reuses less
    const official = tokenizer.encode(buildPrompt(qwen, [{ user: 'hello there', assistant: tokenizer.decode(conversation.ids.slice(ids[0].length, ids[0].length + 6)) }, { user: 'tell me more', assistant: 'x' }, { user: 'and then?' }]));
    expect(commonPrefix(official, llm.cache.tokens)).toBeLessThan(llm.cache.tokens.length);
  });
});
