import { closeSync, existsSync, openSync, readFileSync, readSync, statSync } from 'node:fs';
import path from 'node:path';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { Gemma4LLM } from './llm-gemma4.js';
import type { GenerateOptions, LoadOptions } from './llm.js';
import type { PackageSource } from './package.js';
import { layerTypesOf, verifyMasks, verifyRopeTables, verifySelectors, flushSelectors } from './protocol.js';
import { bakedTableConstants, installMockBuilder, lmHeadDispatches, MockBuilder, MockContext, tableTensors } from './mock-ml.js';

// Speculative decoding by prompt lookup in the Gemma 4 runtime, on the validating mock of WebNN (the tiny package has verify graphs of 4 and 8 rows for its staged variants, 8 staging rows: every round that does
// not fit is a PARTIAL flush). Like llm.speculative.test.ts the "model" is a script: the logits of the token at generated index k are a function of k alone (the KV cache length says how many tokens were fed), so a plain
// run and a speculative run see the same distributions and must produce the same tokens, the same cache and, with sampling, consume the random stream in the same way. What the mock cannot check (the numbers a
// verify pass computes) is covered by the Python reference (python/tests/test_speculative_gemma4.py) and by the device.
const tinyDir = new URL('../../tests/golden/tiny-gemma4-package/', import.meta.url);
const manifest = JSON.parse(readFileSync(new URL('weights/manifest.json', tinyDir), 'utf8'));
const pleFile = manifest.files.find((f: any) => f.role === 'ple_table'), pleWeight = pleFile.tensors.find((t: any) => t.name === 'ple_weight');
const modelSpec = JSON.parse(readFileSync(new URL('model.json', tinyDir), 'utf8'));
const V = modelSpec.vocab as number, VP = modelSpec.vocab_padded as number;   // 300, 384

interface SourceOptions { onPle?: (token: number) => void; plan?: (plan: any) => void }
const sourceOf = (dir: URL | string, id: string, o: SourceOptions = {}): PackageSource => {
  const url = (p: string) => (typeof dir === 'string' ? path.join(dir, p) : new URL(p, dir));
  return {
    id,
    text: async (p) => {
      const text = readFileSync(url(p), 'utf8');
      if (p !== 'plan.json' || !o.plan) return text;
      const plan = JSON.parse(text); o.plan(plan);
      return JSON.stringify(plan);
    },
    bytes: async (p) => {
      const file = url(p), size = statSync(file).size, buffer = new Uint8Array(size), fd = openSync(file, 'r');
      try { for (let done = 0; done < size;) done += readSync(fd, buffer, done, Math.min(size - done, 1 << 28), done); } finally { closeSync(fd); }
      return buffer.buffer;
    },
    slice: async (p, start, end) => {
      if (o.onPle && p === `weights/${pleFile.file}` && start >= pleWeight.offset && end <= pleWeight.offset + pleWeight.bytes) o.onPle((start - pleWeight.offset) / pleWeight.shape[1]);   // a row of the per-layer embedding table
      const buffer = new Uint8Array(end - start), fd = openSync(url(p), 'r');
      try { readSync(fd, buffer, 0, end - start, start); } finally { closeSync(fd); }
      return buffer.buffer;
    },
  };
};
const tiny = sourceOf(tinyDir, 'tiny-gemma4');

const internals = (llm: Gemma4LLM) => llm as any;
type Script = { n: number; at: (k: number) => number; extra?: (k: number) => Record<number, number> };   // n: the prompt length of the running generation, at(k): the top token at generated index k

/** the logits of the model: row r of the destination = the distribution at generated index (cache length - n) + r (verify rows: + 1, the pending token is not fed yet); other reads (a residual between chunks) are left alone */
function install(llm: Gemma4LLM, context: MockContext, script: Script, vocabPadded = VP) {
  context.onRead = (tensor, destination) => {
    if (tensor.shape[tensor.shape.length - 1] !== vocabPadded) return;
    const rows = destination.length / vocabPadded, fed = internals(llm).cache.tokens.length - script.n;
    destination.fill(0);
    for (let r = 0; r < rows; r++) {
      const k = fed + (rows > 1 ? 1 : 0) + r;
      destination[r * vocabPadded + script.at(k)] = 5;
      for (const [token, value] of Object.entries(script.extra?.(k) ?? {})) destination[r * vocabPadded + +token] = value;
    }
  };
}

async function load(options: LoadOptions = {}, source: PackageSource = tiny) {
  installMockBuilder();
  const context = new MockContext();
  const llm = await Gemma4LLM.load(source, { context, cache: false, chunkSize: 16, blocksPerGraph: 1, lmHead: 'constant', ...options });   // the plan recommends groups of 3 for decode: verify is single blocks either way
  return { llm, context };
}

async function generate(llm: Gemma4LLM, tokens: number[], options: GenerateOptions) {
  const out: number[] = [];
  for await (const token of llm.generate(tokens, { stopTokens: [], temperature: 0, ...options })) out.push(token);
  return out;
}

// a prompt of distinct tokens (so that every 3-gram is unique) and an answer made of copy blocks: block k copies 3 + k tokens of the prompt (the first three give the lookup its match, the draft is the next 7),
// then one wrong token (the draft is rejected at its row k) and two tokens of noise (no match until the next block)
function scenario(hits: number[]) {
  let state = 12345;
  const rand = () => { state = (Math.imul(state, 1103515245) + 12345) >>> 0; return state / 2 ** 32; };
  const pool = Array.from({ length: 240 }, (_, i) => 10 + i);
  for (let i = pool.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [pool[i], pool[j]] = [pool[j], pool[i]]; }
  const prompt = pool.slice(0, 50), answer: number[] = [];
  let offset = 0, noise = 280;
  hits.forEach((k, block) => {
    answer.push(...prompt.slice(offset, offset + 3 + k), 250 + block, noise++, noise++);
    offset += 4 + k;
  });
  return { prompt, answer, at: (k: number) => answer[k] ?? 200 + (k % 7) };   // past the script: a token that matches nothing
}
const HITS = [0, 1, 2, 3, 4, 5, 6];
const { prompt, answer, at } = scenario(HITS);   // 50 prompt tokens, 63 answer tokens: 113 of the 127 cache rows
const lookup = { method: 'lookup' as const };

describe('Gemma 4 speculative decoding: the answer is the plain answer', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  afterEach(() => vi.restoreAllMocks());

  it('greedy: identical tokens and cache, rejections at every row, tokens per pass above one, partial and full flushes', async () => {
    const plain = await load(), spec = await load();
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    const want = await generate(plain.llm, prompt, { maxNewTokens: answer.length });
    const flushCounts: number[] = [], x = internals(spec.llm), flush = x.flush.bind(x);
    x.flush = (count?: number) => { flushCounts.push(count ?? x.R); return flush(count); };
    const got = await generate(spec.llm, prompt, { maxNewTokens: answer.length, speculative: { method: 'lookup', rows: 8 } });
    expect(want).toEqual(answer);
    expect(got).toEqual(want);
    expect(internals(spec.llm).cache.tokens).toEqual(internals(plain.llm).cache.tokens);
    expect(internals(spec.llm).position).toBe(internals(plain.llm).position);
    expect(x.base + x.filled).toBe(x.position);                               // every flush advanced the base by what it moved
    const s = spec.llm.stats;
    expect(s.specActive).toBe(true); expect(s.specRows).toBe(8);
    expect(s.specRounds).toBe(HITS.length);                                           // one round per copy block
    expect(s.specAccepted).toBe(HITS.reduce((a, b) => a + b, 0));                      // block k accepts exactly k draft tokens
    expect(s.specDrafted).toBeGreaterThan(s.specAccepted as number);
    const perPass = (s.steps as any[]).map((t) => t.tokens as number);   // one entry per pass (round or plain step) with the tokens it produced
    expect([...new Set(perPass)].sort()).toEqual(HITS.map((k) => k + 1).sort());   // rounds of every length 1 .. 7 tokens, plain steps of 1
    expect(perPass.reduce((a, b) => a + b, 0)).toBe(answer.length - 1);
    expect(perPass.filter((t) => t > 1).length).toBe(HITS.length - 1);
    expect(s.specPlainSteps).toBe(answer.length - 1 - HITS.map((k) => k + 1).reduce((a, b) => a + b, 0));
    expect(s.decodeSteps).toBe(answer.length - 1);
    expect(s.tokensPerRound).toBeCloseTo((answer.length - 1) / ((s.specRounds as number) + (s.specPlainSteps as number)), 9);
    expect(s.stepMs.length).toBe((s.specRounds as number) + (s.specPlainSteps as number));
    expect(s.tpotMs).toBeCloseTo((s.decodeMs as number) / (s.decodeSteps as number), 9);
    expect(spec.llm.stats.stepMs.length).toBeLessThan(plain.llm.stats.stepMs.length);   // fewer passes than plain decoding
    // flushes: partial ones (the staging buffer had no room for the pass) and full ones (a plain step with a full buffer)
    expect(flushCounts.length).toBe(s.flushes);
    expect(flushCounts.some((c) => c < 8)).toBe(true);
    expect(flushCounts.some((c) => c === 8)).toBe(true);
    expect(flushCounts.every((c) => c >= 1 && c <= 8)).toBe(true);
    expect((s.steps as any[]).every((t) => t.hostParts && 'ple' in t.hostParts)).toBe(true);
  });

  it('decode block groups for the plain steps do not change the answer (verify is single blocks, the K / V buffers are shared)', async () => {
    const plain = await load({ blocksPerGraph: 3 }), spec = await load({ blocksPerGraph: 3 });
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    const want = await generate(plain.llm, prompt, { maxNewTokens: answer.length });
    expect(await generate(spec.llm, prompt, { maxNewTokens: answer.length, speculative: lookup })).toEqual(want);
    expect(internals(spec.llm).cache.tokens).toEqual(internals(plain.llm).cache.tokens);
    expect(spec.llm.stats.specRounds).toBe(HITS.length);
  });

  it('rows 4: a smaller verify graph, drafts of at most 3 tokens; the row count asked for is rounded to what the package has', async () => {
    const plain = await load(), spec = await load();
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    const want = await generate(plain.llm, prompt, { maxNewTokens: answer.length });
    expect(await generate(spec.llm, prompt, { maxNewTokens: answer.length, speculative: { method: 'lookup', rows: 4 } })).toEqual(want);
    expect(spec.llm.stats.specRows).toBe(4);
    expect((spec.llm.stats.steps as any[]).every((x) => x.tokens <= 4)).toBe(true);
    const ask = async (rows: number) => { const x = await load(); install(x.llm, x.context, { n: prompt.length, at }); await generate(x.llm, prompt, { maxNewTokens: 5, speculative: { method: 'lookup', rows } }); return x.llm.stats.specRows; };
    expect([await ask(16), await ask(6), await ask(2)]).toEqual([8, 4, 4]);   // the largest the package has that is not above the request, else the smallest
  });

  it('maxNewTokens cuts exactly, also inside an accepted run; the cache holds what a plain loop would have fed', async () => {
    const plain = await load(), spec = await load();
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    for (let max = 1; max <= 40; max++) {
      const want = await generate(plain.llm, prompt, { maxNewTokens: max, reuse: false });
      const got = await generate(spec.llm, prompt, { maxNewTokens: max, reuse: false, speculative: lookup });
      expect(got, `max ${max}`).toEqual(want);
      expect(internals(spec.llm).cache.tokens, `max ${max}`).toEqual(internals(plain.llm).cache.tokens);
    }
  });

  it('a stop token inside an accepted run ends the answer at that token; later accepted tokens are not yielded and not fed', async () => {
    const plain = await load(), spec = await load();
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    let checked = 0;
    for (const position of [3, 5, 8, 10, 11, 14, 19, 22, 30]) {
      const stop = answer[position];
      if (answer.indexOf(stop) !== position) continue;
      const want = await generate(plain.llm, prompt, { maxNewTokens: 60, stopTokens: [stop], reuse: false });
      const got = await generate(spec.llm, prompt, { maxNewTokens: 60, stopTokens: [stop], reuse: false, speculative: lookup });
      expect(want[want.length - 1]).toBe(stop);
      expect(got, `stop at ${position}`).toEqual(want);
      expect(internals(spec.llm).cache.tokens, `stop at ${position}`).toEqual(internals(plain.llm).cache.tokens);
      checked++;
    }
    expect(checked).toBeGreaterThan(5);
  });

  it('the next turn reuses exactly what was fed: cachedTokens / reusedTokens as after a plain answer, and the same tokens again', async () => {
    const plain = await load(), spec = await load();
    const run = async (x: { llm: Gemma4LLM; context: MockContext }, speculative: boolean) => {
      install(x.llm, x.context, { n: prompt.length, at });
      const first = await generate(x.llm, prompt, { maxNewTokens: 30, ...(speculative ? { speculative: lookup } : {}) });
      const next = [...prompt, ...first.slice(0, -1), ...prompt.slice(0, 4), 7, 8];   // the conversation continues: the answer as fed, then a new user turn that repeats text
      const script = { n: next.length, at: (k: number) => (k < 12 ? prompt[2 + k] : 200 + (k % 5)) };
      install(x.llm, x.context, script);
      const second = await generate(x.llm, next, { maxNewTokens: 24, ...(speculative ? { speculative: lookup } : {}) });
      return { first, second, stats: { cached: x.llm.stats.cachedTokens, reused: x.llm.stats.reusedTokens, prefilled: x.llm.stats.prefillTokens }, cache: internals(x.llm).cache.tokens };
    };
    const a = await run(plain, false), b = await run(spec, true);
    expect(b.first).toEqual(a.first);
    expect(b.second).toEqual(a.second);
    expect(b.stats).toEqual(a.stats);
    expect(a.stats.reused).toBe(prompt.length + a.first.length - 1);   // the whole answer except its last token was reused
    expect(b.cache).toEqual(a.cache);
  });

  it('abort: the generation ends at a round boundary, nothing breaks, the cache is consistent for the next prompt', async () => {
    const spec = await load(), fresh = await load();
    install(spec.llm, spec.context, { n: prompt.length, at });
    const controller = new AbortController(), seen: number[] = [];
    for await (const token of spec.llm.generate(prompt, { maxNewTokens: 60, stopTokens: [], temperature: 0, signal: controller.signal, speculative: lookup })) {
      seen.push(token);
      if (seen.length === 9) controller.abort();
    }
    expect(seen.length).toBeGreaterThanOrEqual(9);
    expect(seen.length).toBeLessThan(30);
    expect(seen).toEqual(answer.slice(0, seen.length));
    const cache = internals(spec.llm).cache.tokens as number[];
    expect(cache).toEqual([...prompt, ...answer].slice(0, cache.length));   // only fed tokens, in order
    const next = [...prompt, ...answer.slice(0, 5), 9, 9, 9];
    install(spec.llm, spec.context, { n: next.length, at: (k) => 100 + (k % 9) });
    install(fresh.llm, fresh.context, { n: next.length, at: (k) => 100 + (k % 9) });
    const after = await generate(spec.llm, next, { maxNewTokens: 10 }), want = await generate(fresh.llm, next, { maxNewTokens: 10 });
    expect(after).toEqual(want);
  });

  it('an error in a verify pass invalidates the cache like an error in a decode step', async () => {
    const spec = await load();
    install(spec.llm, spec.context, { n: prompt.length, at });
    const real = spec.context.readTensor.bind(spec.context);
    let reads = 0;
    spec.context.readTensor = async (tensor: any, destination: any) => { if (++reads === 12) throw new Error('device lost'); return real(tensor, destination); };
    await expect(generate(spec.llm, prompt, { maxNewTokens: 60, speculative: lookup })).rejects.toThrow(/device lost/);
    expect(internals(spec.llm).cache.tokens).toEqual([]);
    spec.context.readTensor = real;
    install(spec.llm, spec.context, { n: prompt.length, at });
    expect(await generate(spec.llm, prompt, { maxNewTokens: 20, speculative: lookup })).toEqual(answer.slice(0, 20));   // the next prompt is prefilled in full and works
  });

  it('an error while the verify graphs are built (inside generate) invalidates the cache and leaves no graph behind', async () => {
    const spec = await load();
    install(spec.llm, spec.context, { n: prompt.length, at });
    await generate(spec.llm, prompt, { maxNewTokens: 3 });   // a cached prompt
    expect(internals(spec.llm).cache.tokens.length).toBeGreaterThan(0);
    const Base = (globalThis as any).MLGraphBuilder;
    (globalThis as any).MLGraphBuilder = class extends Base { async build(_outputs: any) { throw new Error('compiler crashed'); } };
    await expect(generate(spec.llm, prompt, { maxNewTokens: 5, speculative: lookup })).rejects.toThrow(/compiler crashed/);
    (globalThis as any).MLGraphBuilder = Base;
    expect(internals(spec.llm).verifySets.size).toBe(0);
    expect(internals(spec.llm).cache.tokens).toEqual([]);
    expect(await generate(spec.llm, prompt, { maxNewTokens: 5, speculative: lookup })).toEqual(answer.slice(0, 5));
  });

  it('float16 compute variant', async () => {
    const plain = await load({ variant: 'staged-r8-float16' }), spec = await load({ variant: 'staged-r8-float16' });
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    expect(await generate(spec.llm, prompt, { maxNewTokens: 50, speculative: lookup })).toEqual(await generate(plain.llm, prompt, { maxNewTokens: 50 }));
  });
});

describe('Gemma 4 speculative decoding with sampling: the sampler is consumed like plain decoding', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  afterEach(() => vi.restoreAllMocks());
  const seeded = (seed: number) => { let s = seed >>> 0; return () => { s = (Math.imul(s ^ (s >>> 15), 2246822507) + 3266489917) >>> 0; return (s >>> 8) / 2 ** 24; }; };
  // top token at 5, two more likely tokens: with temperature 0.7 the draws differ from the top token now and then
  const extra = (k: number) => ({ [(at(k) + 1) % V]: 4, [(at(k) + 2) % V]: 3.2 });

  it.each([{}, { presencePenalty: 1.5 }])('the same draws with and without the draft (%j)', async (penalty) => {
    const options = { temperature: 0.7, topK: 20, topP: 0.8, maxNewTokens: 70, ...penalty };
    let plainResult: number[] = [], plainCalls = 0;
    for (const speculative of [false, true]) {
      const { llm, context } = await load();
      install(llm, context, { n: prompt.length, at, extra });
      const random = vi.spyOn(Math, 'random').mockImplementation(seeded(99)), out = await generate(llm, prompt, { ...options, ...(speculative ? { speculative: lookup } : {}) });
      const calls = random.mock.calls.length;
      random.mockRestore();
      if (!speculative) { plainResult = out; plainCalls = calls; continue; }
      expect(out).toEqual(plainResult);
      expect(calls).toBe(plainCalls);                       // one draw per generated token, rows past the first mismatch are never drawn
      expect(llm.stats.specRounds).toBeGreaterThan(0);
      expect(llm.stats.specAccepted).toBeGreaterThan(0);
      expect(out.some((t, i) => t !== answer[i])).toBe(true); // the draws really differ from the greedy answer
    }
  });
});

describe('Gemma 4 speculative decoding is ignored where it does not apply', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  afterEach(() => vi.restoreAllMocks());
  const ignored = async (llm: Gemma4LLM, context: MockContext, note: RegExp) => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {});
    info.mockClear();   // the same spy serves every call of one test
    context.onRead = (t, destination) => { if (t.shape[t.shape.length - 1] === VP) { destination.fill(0); destination[7] = 5; } };
    const plain = await generate(llm, prompt.slice(0, 40), { maxNewTokens: 12 }), speculative = await generate(llm, prompt.slice(0, 40), { maxNewTokens: 12, speculative: lookup });
    expect(speculative).toEqual(plain);
    expect(llm.stats.specActive).toBe(false);
    expect(llm.stats.specNote).toMatch(note);
    expect(info.mock.calls.flat().filter((l) => /speculative decoding\] ignored/.test(String(l))).length).toBe(1);   // one console line per generation that asked
    expect(llm.stats.specRounds).toBeUndefined();
    expect(internals(llm).verifySets.size).toBe(0);
  };

  it('onehot / scatter protocols: the package has verify graphs for staged variants only', async () => {
    for (const variant of ['onehot-float32', 'tensorScatter-float32', 'scatterND-float32']) {
      const { llm, context } = await load({ variant });
      expect(llm.speculativeSupport()).toEqual({ supported: false, rows: [], reason: expect.stringMatching(/staged KV protocol/) });
      await ignored(llm, context, /staged KV protocol/);
    }
  });

  it('a package without verify graphs, a variant whose staging buffer is smaller than every verify row count', async () => {
    const none = await load({}, sourceOf(tinyDir, 'g1', { plan: (plan) => { delete plan.speculative; for (const g of Object.values<any>(plan.graphs)) delete g.verify; } }));
    expect(none.llm.speculativeSupport()).toEqual({ supported: false, rows: [], reason: expect.stringMatching(/no verify graphs/) });
    await ignored(none.llm, none.context, /no verify graphs/);
    const small = await load({}, sourceOf(tinyDir, 'g2', { plan: (plan) => { for (const g of Object.values<any>(plan.graphs)) if (g.verify) for (const L of Object.keys(g.verify)) g.verify[L] = { 16: g.verify[L]['8'] }; } }));   // verify rows 16 > 8 staging rows
    expect(small.llm.speculativeSupport().supported).toBe(false);
    await ignored(small.llm, small.context, /no verify graphs at max length 128/);
  });

  it('sliding window (ring) caches', async () => {
    const dir = new URL('../../tests/golden/tiny-gemma4-window-package/', import.meta.url);
    const { llm, context } = await load({ maxLength: 128 }, sourceOf(dir, 'gw', { plan: (plan) => { plan.speculative = { method: 'lookup', verify_rows: [4, 8] }; } }));   // even a plan that claims verify graphs
    expect(internals(llm).ring).toBeGreaterThan(0);
    expect(llm.speculativeSupport()).toEqual({ supported: false, rows: [], reason: expect.stringMatching(/sliding window caches/) });
    await ignored(llm, context, /sliding window caches/);
    expect(await llm.prepareSpeculative()).toEqual({ supported: false, reason: expect.stringMatching(/sliding window/), cached: false, buildMs: 0, graphs: [] });
  });

  it('the support report of the tiny package; the option is not part of the recommended options', async () => {
    const { llm } = await load();
    expect(llm.speculativeSupport()).toEqual({ supported: true, rows: [4, 8] });
    expect(llm.pkg.plan.speculative).toMatchObject({ method: 'lookup', verify_rows: [4, 8] });
    expect(llm.pkg.plan.recommended).not.toHaveProperty('speculative');
  });

  it('option off (undefined or false) is exactly the plain path: same dispatches, no verify graph built, no speculative stats', async () => {
    const results = [];
    for (const speculative of [undefined, false] as const) {
      const { llm, context } = await load();
      install(llm, context, { n: prompt.length, at });
      const out = await generate(llm, prompt, { maxNewTokens: 30, ...(speculative === undefined ? {} : { speculative }) });
      expect(internals(llm).verifySets.size).toBe(0);
      expect(llm.stats.specActive).toBeUndefined(); expect(llm.stats.specRounds).toBeUndefined(); expect(llm.stats.tokensPerRound).toBeUndefined();
      expect((llm.stats.steps as any[]).some((s) => s.tokens !== undefined)).toBe(false);
      results.push({ out, dispatches: context.dispatches.length, built: llm.stats.graphBuilds.map((g) => g.label) });
    }
    expect(results[1]).toEqual(results[0]);
    expect(results[0].built.some((l: string) => /speculative/.test(l))).toBe(false);
  });
});

describe('Gemma 4 verify chain', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  const N = 6;

  /** a loaded model with the prompt prefilled (one token generated: no decode step ran) and the verify set of `rows` built */
  async function ready(options: LoadOptions = {}, rows = 8) {
    const x = await load(options);
    install(x.llm, x.context, { n: prompt.length, at });
    await generate(x.llm, prompt, { maxNewTokens: 1 });
    await x.llm.prepareSpeculative({ rows });
    const state = internals(x.llm), set = state.verifySets.get(rows);
    // pass(): the dispatches of the pass: the verify chain, preceded by the flush graphs of a partial flush when the staging buffer had no room (a multiple of 4 more: the layers with K / V of their own)
    return { ...x, state, set, pass: async (token: number, draft: number[]) => { const before = x.context.dispatches.length; await state.verifyPass(set, token, draft); return x.context.dispatches.slice(before); } };
  }
  const chainOf = (dispatches: any[]) => dispatches.slice(-(N + 2));

  it('dispatches HEAD, one block per layer with the graph of its kind, TAIL, lm_head (N + 2 in all; 44 for the 42 layers of E4B)', async () => {
    const { state, set, pass } = await ready();
    const chain = await pass(5, [6, 7, 8]);
    expect(chain.length).toBe(N + 2);
    expect(chain[0].graph).toBe(set.head.graph);
    for (let layer = 0; layer < N - 1; layer++) expect(chain[1 + layer].graph, `block ${layer}`).toBe(set.blocks.get(state.kinds[layer + 1]).graph);
    expect(chain[N].graph).toBe(set.tail.graph);
    expect(chain[N + 1].graph).toBe(set.lmHead.graph);
    expect([...set.blocks.keys()].sort()).toEqual(['full_attention_own', 'full_attention_shared', 'sliding_attention_own', 'sliding_attention_shared']);
    expect(new Set(chain.slice(1, N).map((d: any) => d.graph)).size).toBe(4);   // all four kinds are used (sliding / full x own / shared K / V)
    expect(set.head.name).toMatch(/verify_head/); expect(set.tail.name).toMatch(/verify_tail/); expect(set.lmHead.name).toMatch(/verify_lm_head/);
  });

  it('binds C-row activations, the [R, C] selectors and the verify logits; the mask columns of a shared layer are those of an own layer; the lm_head of C rows is the last dispatch', async () => {
    const { state, set, pass } = await ready();
    const chain = await pass(5, [6, 7]);
    const a = set.act, P = state.P, R = state.R;
    expect(chain[0].inputs.hidden_states.shape).toEqual([1, 8, 128]);
    expect(chain[0].inputs.ple_token.shape).toEqual([1, 8, 6 * 128]);
    expect(chain[0].inputs.staging_row_selector).toBe(set.sel.select); expect(set.sel.select.shape).toEqual([1, 1, R, 8]);
    expect(set.sel.keep.shape).toEqual([1, 1, R, 1]);
    expect(a.mask.sliding_attention.shape).toEqual([1, 1, 8, P + R]); expect(a.mask.full_attention.shape).toEqual([1, 1, 8, P + R]);
    expect(a.maskShared.full_attention).toBe(a.mask.full_attention);
    expect(a.ropeCos.full_attention.shape).toEqual([1, 1, 8, 64]); expect(a.ropeCos.sliding_attention.shape).toEqual([1, 1, 8, 32]);
    expect(set.logits.shape).toEqual([1, 8, VP]); expect(set.logits.readable).toBe(true);
    expect(chain[N + 1].outputs.logits).toBe(set.logits);
    expect(chain[N].outputs.final_hidden_states.shape).toEqual([1, 8, 128]);   // the tail keeps ALL rows
    for (const layer of [4, 5]) expect(chain[layer].inputs.attention_mask).toBe(a.maskShared[state.types[layer]]);
    // none of the verify tensors is the decode activation set
    expect(a.hidden).not.toBe(state.dec.hidden); expect(a.residuals[0]).not.toBe(state.dec.residuals[0]);
  });

  it('shared-KV layers read the main cache of their producer and the producer\'s staging buffer AFTER its update in this pass, also after a partial flush swapped the main caches', async () => {
    const { state, set, pass } = await ready();
    const first = chainOf(await pass(5, [6, 7, 8]));   // 4 rows
    state.commitVerify([5, 6, 7, 8]);          // all four kept: filled 4 of 8
    const flushesBefore = state.stats.flushes;
    const all = await pass(9, [10, 11, 12, 13, 14, 15, 16]);   // 8 rows: 4 + 8 > 8: a partial flush of the 4 filled rows first
    const second = chainOf(all);
    expect(state.stats.flushes).toBe(flushesBefore + 1);
    expect(all.length).toBe(4 + (N + 2));      // the flush graphs of the 4 layers with K / V of their own, then the chain
    expect(all.slice(0, 4).map((d: any) => d.graph.name)).toEqual([...state.kv.keys()].map((l: number) => state.decodeSet.flush.get(state.types[l]).graph.name));
    expect(second.length).toBe(N + 2);
    expect(state.base).toBe(prompt.length + 4); expect(state.filled).toBe(0);
    for (const chain of [first, second]) {
      for (const [layer, producer] of [[4, 2], [5, 3]]) {
        const d = chain[layer], p = chain[producer];
        expect(d.inputs.past_key).toBe(p.inputs.past_key); expect(d.inputs.past_value).toBe(p.inputs.past_value);
        expect(d.inputs.staging_key).toBe(p.outputs.updated_key); expect(d.inputs.staging_value).toBe(p.outputs.updated_value);
        expect('updated_key' in d.outputs).toBe(false);
      }
      for (const layer of [0, 1, 2, 3]) expect(chain[layer].inputs.staging_key).not.toBe(chain[layer].outputs.updated_key);   // never in place
    }
    expect(second[2].inputs.past_key).not.toBe(first[2].inputs.past_key);   // the flush swapped the main cache of layer 2
    expect(second[2].inputs.past_key).toBe(state.kv.get(2).key);
    expect(second[2].inputs.past_key.shape).toEqual([1, 2, 127, 64]);
    expect(second[4].inputs.past_key).toBe(state.kv.get(2).key);
    expect(second[0].graph).toBe(set.head.graph);
  });

  it.each([['staged-r8-float32', 4], ['staged-r8-float32', 8], ['staged-r8-float16', 4], ['staged-r8-float16', 8]] as const)('%s, %i rows: every input of every verify graph is bound with the shape and type the graph declares (the mock validates each dispatch); every built graph is dispatched', async (variant, rows) => {
    const { set, context, state, pass } = await ready({ variant }, rows);
    for (const draft of [[], [6], Array.from({ length: rows - 1 }, (_, i) => 6 + i)]) {
      const all = await pass(5, draft), chain = chainOf(all);
      expect(chain.length).toBe(N + 2);
      expect((all.length - (N + 2)) % 4).toBe(0);   // nothing but whole partial flushes in front of the chain
      state.commitVerify([5]);   // one row kept: the next pass finds the staging buffer partly filled
    }
    const used = new Set(context.dispatches.map((d: any) => d.graph));
    for (const built of [set.head, ...set.blocks.values(), set.tail, set.lmHead]) expect(used.has(built.graph), built.name).toBe(true);
    expect(set.rows).toBe(rows);
  });

  it('a pass that does not fit is refused: more rows than the graph has, more than the cache can take', async () => {
    const { state, set } = await ready({}, 4);
    await expect(state.verifyPass(set, 5, [1, 2, 3, 4])).rejects.toThrow(/does not fit the verify graphs of 4 rows/);
    state.position = state.P - 2;
    await expect(state.verifyPass(set, 5, [1, 2, 3])).rejects.toThrow(/no room/);
  });
});

describe('Gemma 4 verify inputs recomputed from the protocol functions and the weight files', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  const F16: any = (globalThis as any).Float16Array;
  const part = (role: string, name: string) => {
    const file = manifest.files.find((f: any) => f.role === role && f.tensors.some((t: any) => t.name === name)), entry = file.tensors.find((t: any) => t.name === name);
    const b = readFileSync(new URL(`weights/${file.file}`, tinyDir));
    return { bytes: new Uint8Array(b.buffer.slice(b.byteOffset + entry.offset, b.byteOffset + entry.offset + entry.bytes)), shape: entry.shape as number[] };
  };
  const half = (b: Uint8Array) => new F16(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  const embed = part('embedding', 'lm_head_weight'), embedScale = half(part('embedding', 'lm_head_scale').bytes), pleW = part('ple_table', 'ple_weight'), pleScale = half(part('ple_table', 'ple_scale').bytes);
  const asHalf = (d: ArrayBufferView) => Array.from(new F16(d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength)), Number);
  const rowOf = (token: number) => {
    const hidden = embed.shape[1], scale = embedScale[token] * modelSpec.embed_scale, out = new F16(hidden);
    for (let i = 0; i < hidden; i++) out[i] = new Int8Array(embed.bytes.buffer, embed.bytes.byteOffset, embed.bytes.byteLength)[token * hidden + i] * scale;
    return Array.from(out as ArrayLike<number>, Number);
  };
  const pleOf = (token: number) => {
    const width = pleW.shape[1], q = new Int8Array(pleW.bytes.buffer, pleW.bytes.byteOffset + token * width, width), out = new F16(width), s = pleScale[token];
    for (let j = 0; j < width; j++) out[j] = q[j] * s;
    return Array.from(out as ArrayLike<number>, Number);
  };

  it('hidden rows (embedding * scale), per-layer rows, rope, masks and selectors of every pass; padding rows repeat the last real row; partial flushes move exactly the filled rows', async () => {
    for (const rows of [8, 4]) {
      const { llm, context } = await load();
      install(llm, context, { n: prompt.length, at });
      await llm.prepareSpeculative({ rows });
      const x = internals(llm), set = x.verifySets.get(rows), a = set.act, P = x.P, R = x.R, C = rows, types = layerTypesOf(modelSpec);
      const passes: { token: number; draft: number[]; position: number; base: number; filled: number; from: number; to: number }[] = [], problems: string[] = [];
      const pass = x.verifyPass.bind(x), flush = x.flush.bind(x);
      x.verifyPass = async (s: any, token: number, draft: number[]) => {
        const entry = { token, draft, position: x.position, base: x.base, filled: x.filled, from: context.writes.length, to: 0 };
        if (x.base + x.filled !== x.position) problems.push(`base + filled != position before a pass (${x.base} + ${x.filled} vs ${x.position})`);
        const out = await pass(s, token, draft);
        entry.to = context.writes.length; passes.push(entry);
        return out;
      };
      x.flush = (count?: number) => {   // the selectors of the flush: the first `count` staging rows only
        const base = x.base, from = context.writes.length, c = count ?? R;
        flush(count);
        const sel = x.flushSel.get(P), want = flushSelectors(P, R, base, false, c);
        const written = (t: any) => context.writes.slice(from).filter((w) => w.tensor === t).map((w) => asHalf(w.data));
        if (JSON.stringify(written(sel.keep)) !== JSON.stringify([asHalf(want.rowsToKeep)]) || JSON.stringify(written(sel.select)) !== JSON.stringify([asHalf(want.rowSelector)])) problems.push(`flush(${c}) at base ${base} wrote other selectors`);
        if (x.base !== base + c) problems.push(`flush(${c}) moved the base from ${base} to ${x.base}`);
        return undefined;
      };
      expect(await generate(llm, prompt, { maxNewTokens: answer.length, speculative: { method: 'lookup', rows } })).toEqual(answer);
      expect(problems).toEqual([]);
      expect(passes.length).toBeGreaterThanOrEqual(HITS.length);
      if (rows === 8) expect(passes.some((p) => p.filled + 1 + p.draft.length > R)).toBe(true);   // a partial flush happened in front of a pass
      for (const p of passes) {
        const valid = 1 + p.draft.length, tokens = [p.token, ...p.draft];
        let { base, filled } = p;
        if (filled + valid > R) { base += filled; filled = 0; }
        const one = (tensor: any) => { const list = context.writes.slice(p.from, p.to).filter((w) => w.tensor === tensor); expect(list.length).toBe(1); return list[0].data; };
        const hidden = asHalf(one(a.hidden)), ple = asHalf(one(a.pleToken)), width = modelSpec.hidden, pleWidth = ple.length / C;
        for (let i = 0; i < C; i++) {
          const token = tokens[Math.min(i, valid - 1)];
          expect(hidden.slice(i * width, (i + 1) * width)).toEqual(rowOf(token));
          expect(ple.slice(i * pleWidth, (i + 1) * pleWidth)).toEqual(pleOf(token));
        }
        const rope = verifyRopeTables(modelSpec, p.position, valid, C), masks = verifyMasks(modelSpec, P, R, C, base, filled, valid, x.ring), sel = verifySelectors(R, C, filled, valid);
        for (const t of types) {
          expect(asHalf(one(a.ropeCos[t]))).toEqual(asHalf(rope[t].cos)); expect(asHalf(one(a.ropeSin[t]))).toEqual(asHalf(rope[t].sin));
          expect(asHalf(one(a.mask[t]))).toEqual(asHalf(masks[t]));
        }
        expect(asHalf(one(set.sel.keep))).toEqual(asHalf(sel.rowsToKeep)); expect(asHalf(one(set.sel.select))).toEqual(asHalf(sel.rowSelector));
      }
      expect(x.base + x.filled).toBe(x.position);
    }
  });
});

describe('Gemma 4 speculative decoding: the per-layer embedding rows of the C tokens', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  afterEach(() => vi.restoreAllMocks());
  const width = pleWeight.shape[1];

  /** a model whose source reports every row read of the per-layer embedding table */
  async function withReads(options: LoadOptions = {}) {
    const reads: number[] = [], x = await load(options, sourceOf(tinyDir, 'g-ple', { onPle: (t) => reads.push(t) }));
    return { ...x, reads };
  }

  it('a pass reads the row of every distinct token once (a repeated draft token shares the read), asked for by beforeVerify before the pass', async () => {
    const { llm, context, reads } = await withReads();
    install(llm, context, { n: 4, at: () => 7 });
    await generate(llm, [5, 6, 5, 7], { maxNewTokens: 1 });
    const x = internals(llm);
    await llm.prepareSpeculative();
    const set = x.verifySets.get(8), host = x.speculativeHost(set, { temperature: 0, topK: 0, topP: 1, presencePenalty: 0 }, new Set(), new Set());
    reads.length = 0;
    host.beforeVerify([20, 21, 20, 5]);
    expect(reads.sort((p, q) => p - q)).toEqual([20, 21]);       // asked for at once, before any pass: 5 is in memory (the prompt), 20 twice is one read
    await host.verifyPass(7, [20, 21, 20, 5]);
    expect(reads.sort((p, q) => p - q)).toEqual([20, 21]);       // the pass read nothing more (7 was a prompt token)
    expect([llm.stats.pleHits, llm.stats.pleReads]).toEqual([2, 2]);   // the distinct tokens {7, 20, 21, 5}: 7 and 5 in memory, 20 and 21 still in flight (a read in flight counts as a read)
    reads.length = 0;
    await host.verifyPass(7, [20, 21, 20, 5]);                    // the same rows again: all of them in memory now
    expect(reads).toEqual([]);
    expect([llm.stats.pleHits, llm.stats.pleReads]).toEqual([6, 2]);
  });

  it('cache hits: rows read before are not read again; counters per distinct token; pleCacheMiB 0 reads every row of every pass and still works', async () => {
    const { llm, context, reads } = await withReads();
    install(llm, context, { n: prompt.length, at });
    await generate(llm, prompt, { maxNewTokens: answer.length, speculative: lookup });
    expect(new Set(reads).size).toBe(reads.length);                                   // every token's row was read once in the whole generation: prompt (50) + answer tokens that are new
    expect(reads.length).toBe(new Set([...prompt, ...answer]).size);                  // the prompt and every sampled token (asked for when drawn), nothing twice
    expect(llm.stats.pleHits).toBeGreaterThan(0);                                     // copied tokens come from memory
    const off = await withReads({ pleCacheMiB: 0 });
    install(off.llm, off.context, { n: prompt.length, at });
    expect(await generate(off.llm, prompt, { maxNewTokens: answer.length, speculative: lookup })).toEqual(answer);
    expect(off.reads.length).toBeGreaterThan(reads.length);                           // no cache: rows are read again for every use
  });

  it('with a small row cache the draft rows that left the cache are fetched before the pass starts (prefetch), and the pass finds every draft row cached or in flight', async () => {
    const { llm, context, reads } = await withReads({ pleCacheMiB: (12 * width * 2) / 2 ** 20 });   // twelve rows: the prompt (50 distinct tokens) does not fit, so copied spans need reads
    install(llm, context, { n: prompt.length, at });
    const x = internals(llm), pass = x.verifyPass.bind(x), seen: { cached: number; loading: number; missing: number }[] = [];
    x.verifyPass = async (set: any, token: number, draft: number[]) => {
      const state = { cached: 0, loading: 0, missing: 0 };
      for (const t of draft) { if (x.pleCache.has(t)) state.cached++; else if (x.pleLoading.has(t)) state.loading++; else state.missing++; }
      seen.push(state);
      return pass(set, token, draft);
    };
    expect(await generate(llm, prompt, { maxNewTokens: answer.length, speculative: lookup })).toEqual(answer);
    expect(seen.length).toBe(HITS.length);
    expect(seen.every((s) => s.missing === 0)).toBe(true);    // every draft token was asked for in beforeVerify
    expect(reads.length).toBeGreaterThan(new Set([...prompt, ...answer]).size);   // rows that had left the cache were read again, by the prefetch (whether one is still in flight at the pass depends on timing, so that is not asserted)
  });

  it('a sampled token that is not a stop token is asked for as soon as it is drawn (the next pass / step needs it); a stop token is not read', async () => {
    const { llm, context, reads } = await withReads();
    install(llm, context, { n: 4, at: (k) => [30, 31, 32, 33, 34][k] ?? 35 });
    const out = await generate(llm, [5, 6, 5, 7], { maxNewTokens: 4, speculative: lookup, stopTokens: [33] });
    expect(out).toEqual([30, 31, 32, 33]);
    expect(reads).toContain(30); expect(reads).toContain(32);
    expect(reads).not.toContain(33);
  });
});

describe('prepareSpeculative on Gemma 4: build exactly the verify graphs that are dispatched, once, and say what it cost', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  afterEach(() => vi.restoreAllMocks());
  /** MLGraphBuilder.build() calls since the call: the mock builder, counted */
  function countBuilds() {
    const Base = (globalThis as any).MLGraphBuilder, counter = { builds: 0, concurrent: 0, peak: 0, graphs: [] as any[], failAt: 0 };
    (globalThis as any).MLGraphBuilder = class extends Base {
      async build(outputs: any) {
        const n = ++counter.builds; counter.concurrent++; counter.peak = Math.max(counter.peak, counter.concurrent);
        await new Promise((r) => setTimeout(r, 2));
        try { if (n === counter.failAt) throw new Error('build failed'); const g = await super.build(outputs); counter.graphs.push(g); return g; } finally { counter.concurrent--; }
      }
    };
    return counter;
  }
  const names = (r: { graphs: { name: string }[] }) => r.graphs.map((g) => g.name);
  const NAMES = ['verify c8 head', 'verify c8 block sliding_attention_own', 'verify c8 block full_attention_own', 'verify c8 block full_attention_shared', 'verify c8 block sliding_attention_shared', 'verify c8 tail', 'verify c8 lm_head', 'verify c8 tensors'];

  it('builds head, one block per kind, tail and lm_head (single blocks, no groups), nothing for other row counts; the report lists every step with its time', async () => {
    const { llm } = await load();
    const counter = countBuilds(), events: any[] = [];
    const result = await llm.prepareSpeculative({ onProgress: (e) => events.push(e) });
    expect(result).toMatchObject({ supported: true, rows: 8, grouped: false, lmHead: 'constant', cached: false });
    expect(names(result)).toEqual(NAMES);
    expect(counter.builds).toBe(7);
    expect(result.graphs.every((g) => g.ms >= 0)).toBe(true);
    expect(result.buildMs).toBeGreaterThanOrEqual(result.graphs.reduce((a, g) => a + g.ms, 0) - 1);
    expect([...internals(llm).verifySets.keys()]).toEqual([8]);
    const progress = events.filter((e) => e.stage === 'speculative');
    expect(progress.length).toBe(events.length);
    expect(progress[0]).toMatchObject({ loaded: 0, total: 8 });
    expect(progress.map((e) => e.loaded)).toEqual([...progress.map((e) => e.loaded)].sort((a, b) => a - b));
    expect(progress[progress.length - 1]).toMatchObject({ message: 'ready', loaded: 8, total: 8 });
    expect(progress.filter((e) => /^built /.test(e.message)).length).toBe(7);
    expect(llm.stats.graphBuilds.filter((g) => /^speculative verify c8/.test(g.label)).length).toBe(7);
    const four = await llm.prepareSpeculative({ rows: 4, grouped: true, lmHead: 'input' });   // options of the Qwen3-like runtime: ignored
    expect(four).toMatchObject({ rows: 4, grouped: false, lmHead: 'constant', cached: false });
    expect([...internals(llm).verifySets.keys()]).toEqual([8, 4]);
  });

  it('is idempotent; generate after prepare builds nothing new and reports specPrepared; every graph that was built is dispatched', async () => {
    const { llm, context } = await load();
    install(llm, context, { n: prompt.length, at });
    const first = await llm.prepareSpeculative();
    const counter = countBuilds();
    const again = await llm.prepareSpeculative({ rows: 8 });
    expect(again).toMatchObject({ supported: true, rows: 8, cached: true, buildMs: 0, graphs: [] });
    const out = await generate(llm, prompt, { maxNewTokens: answer.length, speculative: lookup });
    expect(counter.builds).toBe(0);
    expect(out).toEqual(answer);
    expect(llm.stats).toMatchObject({ specActive: true, specPrepared: true, specBuildMs: 0, specBuild: [] });
    const set = internals(llm).verifySets.get(8), used = new Set(context.dispatches.map((d: any) => d.graph));
    for (const built of [set.head, ...set.blocks.values(), set.tail, set.lmHead]) expect(used.has(built.graph)).toBe(true);
    expect(first.graphs.length).toBe(8);
  });

  it('generate without prepare builds the same set itself (before the prefill) and says so in the stats; the second answer builds nothing', async () => {
    const { llm, context } = await load();
    install(llm, context, { n: prompt.length, at });
    const counter = countBuilds(), events: any[] = [];
    await generate(llm, prompt, { maxNewTokens: 20, speculative: lookup, onProgress: (e) => events.push(e) });
    expect(counter.builds).toBe(7);
    expect(llm.stats).toMatchObject({ specActive: true, specPrepared: false });
    expect(llm.stats.specBuildMs).toBeGreaterThan(0);
    expect((llm.stats.specBuild as any[]).map((g) => g.name)).toEqual(NAMES);
    expect(events.some((e) => e.stage === 'speculative' && e.message === 'ready')).toBe(true);
    expect(events.findIndex((e) => e.stage === 'speculative' && e.message === 'ready')).toBeLessThan(events.findIndex((e) => e.stage === 'prefill'));
    await generate(llm, prompt, { maxNewTokens: 20, speculative: lookup });
    expect(counter.builds).toBe(7);
    expect(llm.stats).toMatchObject({ specPrepared: true, specBuildMs: 0 });
  });

  it('the lm_head of the verify pass bakes the table the way the decode lm_head does (same external names, a block per part), and only when it is first needed', async () => {
    const { llm } = await load();
    const labelsBefore = llm.stats.graphBuilds.map((g) => g.label);
    expect(labelsBefore.some((l) => /verify/.test(l))).toBe(false);                    // loading builds no verify graph and takes no second copy of the table
    const constants: string[] = [];
    const Base = (globalThis as any).MLGraphBuilder;
    (globalThis as any).MLGraphBuilder = class extends Base { constant(d: any, data: any) { constants.push(`${d.dataType}[${d.shape}]`); return super.constant(d, data); } };
    await llm.prepareSpeculative({ rows: 4 });
    (globalThis as any).MLGraphBuilder = Base;
    expect(constants.some((c) => /^int8\[\d+,128\]$/.test(c))).toBe(true);   // the table of the lm_head, baked as constants of this graph (the mock checks the byte length of every constant)
  });

  it('concurrency: the same graphs, built several at a time; the default is one at a time', async () => {
    const one = await load(), many = await load(), defaulted = await load();
    const sequential = await one.llm.prepareSpeculative();
    const counter = countBuilds();
    const parallel = await many.llm.prepareSpeculative({ concurrency: 3 });
    expect(counter.builds).toBe(7);
    expect(counter.peak).toBeGreaterThan(1);
    expect(names(parallel).sort()).toEqual(names(sequential).sort());
    install(many.llm, many.context, { n: prompt.length, at });
    expect(await generate(many.llm, prompt, { maxNewTokens: answer.length, speculative: lookup })).toEqual(answer);
    counter.peak = 0;
    await defaulted.llm.prepareSpeculative();
    expect(counter.peak).toBe(1);
  });

  it('abort and failure leave nothing behind (graphs, tensors); a later prepare works', async () => {
    const { llm, context } = await load();
    const state = internals(llm), tensors = () => state.stateTensors.length, graphs = () => state.builtGraphs.length, before = { tensors: tensors(), graphs: graphs(), created: context.tensors.length };
    const aborted = new AbortController();
    aborted.abort(new Error('stopped by the page'));
    await expect(llm.prepareSpeculative({ signal: aborted.signal })).rejects.toThrow(/stopped by the page/);
    const midway = new AbortController(), counter = countBuilds();
    await expect(llm.prepareSpeculative({ signal: midway.signal, onProgress: (e) => { if (/^built verify c8 block full_attention_own/.test(e.message ?? '')) midway.abort(new Error('midway')); } })).rejects.toThrow(/midway/);
    expect(counter.graphs.length).toBeGreaterThanOrEqual(3);
    expect(counter.graphs.every((g) => g.destroyed)).toBe(true);
    expect(state.verifySets.size).toBe(0);
    expect([tensors(), graphs()]).toEqual([before.tensors, before.graphs]);
    expect(context.tensors.length).toBe(before.created);
    // a graph that does not build (the last one: the lm_head)
    counter.graphs.length = 0; counter.failAt = counter.builds + 7;
    await expect(llm.prepareSpeculative()).rejects.toThrow(/build failed/);
    expect(counter.graphs.length).toBe(6);
    expect(counter.graphs.every((g) => g.destroyed)).toBe(true);
    expect([tensors(), graphs(), state.verifySets.size]).toEqual([before.tensors, before.graphs, 0]);
    // a failure while the activations are allocated: the graphs and the tensors of the unfinished set are released
    const create = context.createTensor.bind(context), mark = context.tensors.length;
    counter.graphs.length = 0; counter.failAt = 0;
    context.createTensor = async (d: any) => { if (d.shape.join() === `1,8,${VP}`) throw new Error('out of memory'); return create(d); };
    await expect(llm.prepareSpeculative()).rejects.toThrow(/out of memory/);
    expect([tensors(), graphs(), state.verifySets.size]).toEqual([before.tensors, before.graphs, 0]);
    expect(context.tensors.slice(mark).length).toBeGreaterThan(20);
    expect(context.tensors.slice(mark).every((t) => t.destroyed)).toBe(true);
    expect(counter.graphs.every((g) => g.destroyed)).toBe(true);
    context.createTensor = create;
    expect((await llm.prepareSpeculative()).cached).toBe(false);
    expect(state.verifySets.size).toBe(1);
  });

  it('reconfigure() releases the verify graphs and tensors; they are built again when needed; the lazily built set also survives a plain answer in between', async () => {
    const { llm, context } = await load();
    await llm.prepareSpeculative();
    const set = internals(llm).verifySets.get(8);
    await llm.reconfigure({ chunkSize: 16, blocksPerGraph: 1, lmHead: 'constant' });
    expect(internals(llm).verifySets.size).toBe(0);
    expect(set.head.graph.destroyed).toBe(true); expect(set.lmHead.graph.destroyed).toBe(true);
    expect(set.act.hidden.destroyed).toBe(true); expect(set.logits.destroyed).toBe(true);
    expect((await llm.prepareSpeculative()).cached).toBe(false);
    install(llm, context, { n: prompt.length, at });
    expect(await generate(llm, prompt, { maxNewTokens: answer.length, speculative: lookup })).toEqual(answer);
    expect(llm.stats.specPrepared).toBe(true);
    await generate(llm, prompt, { maxNewTokens: 5 });   // a plain answer: the set stays
    expect(internals(llm).verifySets.size).toBe(1);
    await llm.reconfigure({ variant: 'staged-r8-float16', chunkSize: 16, blocksPerGraph: 1, lmHead: 'constant' });
    expect(llm.speculativeSupport()).toEqual({ supported: true, rows: [4, 8] });
    expect((await llm.prepareSpeculative()).cached).toBe(false);
  });

  it('where the option does not apply the result says so and nothing is built', async () => {
    const onehot = await load({ variant: 'onehot-float32' });
    const none = await load({}, sourceOf(tinyDir, 'g1', { plan: (plan) => { delete plan.speculative; } }));
    const counter = countBuilds();   // after the loads (every load installs a fresh mock builder)
    expect(await onehot.llm.prepareSpeculative()).toEqual({ supported: false, reason: expect.stringMatching(/staged KV protocol/), cached: false, buildMs: 0, graphs: [] });
    expect((await none.llm.prepareSpeculative()).reason).toMatch(/no verify graphs/);
    expect(counter.builds).toBe(0);
  });

  it('is refused while a generation runs', async () => {
    const { llm, context } = await load();
    install(llm, context, { n: prompt.length, at });
    const iterator = llm.generate(prompt, { maxNewTokens: 5, stopTokens: [], temperature: 0 });
    await iterator.next();
    await expect(llm.prepareSpeculative()).rejects.toThrow(/generation is running/);
    for await (const _ of iterator) void _;
  });
});

// The session option lmHead: 'input' (one set of device tensors for the output table, bound to the decode lm_head and to the verify lm_head; the package's lm_head_input graphs) against 'constant', the opt-out (the table is
// baked into the decode lm_head and, with speculative decoding, a second copy into the verify lm_head). On the validating mock: every createTensor / dispatch is checked against the graphs' interfaces.
describe('Gemma 4 lmHead input (the default): the output table is ONE set of device tensors shared by the decode and the verify lm_head', () => {
  const H = modelSpec.hidden as number, specOn = { method: 'lookup' as const, rows: 8 };
  afterEach(() => vi.restoreAllMocks());
  /** the tiny package without the input graphs: of the decode lm_head, of the verify lm_head or of both (a package built before) */
  const without = (what: 'decode' | 'verify' | 'both') => sourceOf(tinyDir, `tiny-gemma4-without-${what}`, { plan: (plan) => {
    for (const table of Object.values<any>(plan.graphs)) {
      if (what !== 'verify') delete table.lm_head_input;
      if (what !== 'decode') for (const rows of Object.values<any>(table.verify ?? {})) for (const entry of Object.values<any>(rows)) delete entry.lm_head_input;
    }
  } });
  const spyConstants = () => vi.spyOn(MockBuilder.prototype, 'constant');
  const parts = (context: MockContext) => tableTensors(context, VP, H);

  it('creates the table tensors once; the very same tensors are bound to the decode lm_head and, after prepareSpeculative, to the verify lm_head; no constant lm_head is ever built; destroy releases them once', async () => {
    const constants = spyConstants();
    const { llm, context } = await load({ lmHead: 'input' });
    expect(parts(context)).toHaveLength(2);   // the int8 weight [vocab, hidden] and the f16 scale [vocab, 1]: once, at load
    expect(internals(llm).lmMode).toBe('input'); expect(llm.stats.lmHead).toBe('input'); expect(llm.stats.lmHeadNote).toBeUndefined();
    expect(bakedTableConstants(constants.mock.calls, VP, H)).toBe(0);   // the decode lm_head is the graph with the table as inputs: nothing is baked
    install(llm, context, { n: prompt.length, at });
    const prepared = await llm.prepareSpeculative({ rows: 8 });
    expect(prepared.supported && prepared.lmHead).toBe('input');
    expect(prepared.graphs.map((g) => g.name).slice(-3)).toEqual(['verify c8 tail', 'verify c8 lm_head', 'verify c8 tensors']);   // no table upload step: the table is there already
    expect(parts(context)).toHaveLength(2);   // the verify lm_head did not create another set ...
    expect(bakedTableConstants(constants.mock.calls, VP, H)).toBe(0);   // ... and bakes no copy
    expect(await generate(llm, prompt, { maxNewTokens: answer.length, speculative: specOn })).toEqual(answer);
    expect(llm.stats.specActive).toBe(true); expect(llm.stats.specPrepared).toBe(true); expect(llm.stats.lmHead).toBe('input'); expect(llm.stats.lmHeadUploadMs).toBeGreaterThanOrEqual(0);
    const [weight, scale] = [parts(context).find((t) => t.dataType === 'int8'), parts(context).find((t) => t.dataType === 'float16')];
    const decode = lmHeadDispatches(context, 1), verify = lmHeadDispatches(context, 8);
    expect(decode.length).toBeGreaterThan(5); expect(verify.length).toBeGreaterThan(0);   // the prefill's last chunk, the plain steps; the verify passes
    for (const d of [...decode, ...verify]) { expect(d.inputs.lm_head_weight).toBe(weight); expect(d.inputs.lm_head_scale).toBe(scale); }   // the very same objects, in both graphs
    expect(Object.keys(decode[0].inputs).sort()).toEqual(['final_hidden_states', 'lm_head_scale', 'lm_head_weight']);
    expect(parts(context).every((t) => !t.destroyed)).toBe(true);
    const destroyed = parts(context).map((t) => { const original = t.destroy.bind(t), spy = vi.fn(() => original()); t.destroy = spy; return spy; });
    llm.destroy();
    expect(destroyed.map((s) => s.mock.calls.length)).toEqual([1, 1]);   // once each
    expect(parts(context).every((t) => t.destroyed)).toBe(true);
    llm.destroy();
    expect(destroyed.map((s) => s.mock.calls.length)).toEqual([1, 1]);   // and not again
  });

  it("lmHead 'constant' (the opt-out) bakes the table into the decode lm_head and a second copy into the verify lm_head and creates no table tensors: the baseline of the test above", async () => {
    const constants = spyConstants();
    const { llm, context } = await load({ lmHead: 'constant' });
    expect(llm.stats.lmHead).toBe('constant'); expect(llm.stats.lmHeadNote).toBeUndefined(); expect(llm.stats.lmHeadUploadMs).toBeUndefined();
    expect(parts(context)).toHaveLength(0);
    expect(bakedTableConstants(constants.mock.calls, VP, H)).toBe(2);   // weight + scale of the decode lm_head
    install(llm, context, { n: prompt.length, at });
    expect((await llm.prepareSpeculative({ rows: 8 })).lmHead).toBe('constant');
    expect(bakedTableConstants(constants.mock.calls, VP, H)).toBe(4);   // + the copy of the verify lm_head
    await generate(llm, prompt, { maxNewTokens: 20, speculative: specOn });
    for (const d of [...lmHeadDispatches(context, 1), ...lmHeadDispatches(context, 8)]) expect(Object.keys(d.inputs)).toEqual(['final_hidden_states']);
  });

  it('the generated tokens, the cache and the speculative statistics equal the constant mode: plain and speculative, two turns with KV reuse', async () => {
    const turns = async (x: { llm: Gemma4LLM; context: MockContext }, speculative: boolean) => {
      install(x.llm, x.context, { n: prompt.length, at });
      const first = await generate(x.llm, prompt, { maxNewTokens: 30, ...(speculative ? { speculative: lookup } : {}) });
      const next = [...prompt, ...first.slice(0, -1), ...prompt.slice(0, 4), 7, 8];
      install(x.llm, x.context, { n: next.length, at: (k: number) => (k < 12 ? prompt[2 + k] : 200 + (k % 5)) });
      const second = await generate(x.llm, next, { maxNewTokens: 24, ...(speculative ? { speculative: lookup } : {}) });
      const s = x.llm.stats;
      return { first, second, cache: [...internals(x.llm).cache.tokens], reuse: [s.cachedTokens, s.reusedTokens, s.prefillTokens], spec: [s.specRounds, s.specAccepted, s.specDrafted, s.specPlainSteps], steps: s.stepMs.length };
    };
    for (const speculative of [false, true]) {
      const constant = await turns(await load(), speculative), input = await turns(await load({ lmHead: 'input' }), speculative);
      expect(input).toEqual(constant);
      expect(input.reuse[1]).toBeGreaterThan(prompt.length);   // the second turn reused the first answer
    }
    const x = await load({ lmHead: 'input' });
    install(x.llm, x.context, { n: prompt.length, at });
    expect(await generate(x.llm, prompt, { maxNewTokens: answer.length, speculative: specOn })).toEqual(answer);
    expect(x.llm.stats.specRounds).toBe(HITS.length);
  });

  it('speculative decoding off: input mode works for plain decoding alone; no verify graph, no second tensor set, no verify dispatch', async () => {
    const constants = spyConstants();
    const { llm, context } = await load({ lmHead: 'input' });
    install(llm, context, { n: prompt.length, at });
    expect(await generate(llm, prompt, { maxNewTokens: 40 })).toEqual(answer.slice(0, 40));
    expect(llm.stats.specActive).toBeUndefined(); expect(llm.stats.lmHead).toBe('input');
    expect(parts(context)).toHaveLength(2); expect(internals(llm).verifySets.size).toBe(0);
    expect(lmHeadDispatches(context, 8)).toHaveLength(0);
    expect(bakedTableConstants(constants.mock.calls, VP, H)).toBe(0);
    expect(lmHeadDispatches(context, 1).every((d) => d.inputs.lm_head_weight === parts(context)[0])).toBe(true);
  });

  it('a package without the decode input graph falls back to constant: console.info, stats.lmHeadNote, no table tensors, the answer is the same; never an error', async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {}), constants = spyConstants();
    for (const what of ['decode', 'both'] as const) {
      const { llm, context } = await load({ lmHead: 'input' }, without(what));
      expect(llm.stats.lmHead).toBe('constant'); expect(llm.stats.lmHeadNote).toMatch(/has no lm_head_input graph/);
      expect(info).toHaveBeenCalledWith(expect.stringContaining('[lm_head input] ignored'));
      expect(parts(context)).toHaveLength(0);
      install(llm, context, { n: prompt.length, at });
      expect(await generate(llm, prompt, { maxNewTokens: answer.length, speculative: specOn })).toEqual(answer);
      expect(llm.stats.lmHead).toBe('constant'); expect(llm.stats.lmHeadNote).toMatch(/has no lm_head_input graph/);   // the note survives the stats of a generation
      expect(parts(context)).toHaveLength(0);
    }
    expect(bakedTableConstants(constants.mock.calls, VP, H)).toBe(2 * 2 * 2);   // two loads, each: the decode lm_head and the verify lm_head bake weight + scale
  });

  it('input decode graph but no verify input graph: the decode lm_head shares nothing to share with, the verify lm_head bakes its own copy and the stats say so', async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {}), constants = spyConstants();
    const { llm, context } = await load({ lmHead: 'input' }, without('verify'));
    expect(llm.stats.lmHead).toBe('input'); expect(llm.stats.lmHeadNote).toBeUndefined();
    install(llm, context, { n: prompt.length, at });
    const prepared = await llm.prepareSpeculative({ rows: 8 });
    expect(prepared.lmHead).toBe('constant');
    expect(llm.stats.lmHeadNote).toMatch(/no verify lm_head_input graph/); expect(info).toHaveBeenCalledWith(expect.stringContaining('verify lm_head_input'));
    expect(bakedTableConstants(constants.mock.calls, VP, H)).toBe(2);   // only the verify lm_head
    expect(await generate(llm, prompt, { maxNewTokens: answer.length, speculative: specOn })).toEqual(answer);
    expect(llm.stats.lmHead).toBe('input'); expect(llm.stats.lmHeadNote).toMatch(/no verify lm_head_input graph/);
    expect(parts(context)).toHaveLength(2);
    for (const d of lmHeadDispatches(context, 8)) expect(Object.keys(d.inputs)).toEqual(['final_hidden_states']);
    for (const d of lmHeadDispatches(context, 1)) expect(Object.keys(d.inputs)).toContain('lm_head_weight');
  });

  it("the DEFAULT (no lmHead given, or an unknown value) is 'input' when the package has the decode input graph: tensors once, no constant lm_head, the verify lm_head shares them, no note, nothing logged", async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {}), constants = spyConstants();
    for (const given of [undefined, 'bogus' as any]) {
      const { llm, context } = await load({ lmHead: given });
      expect(llm.stats.lmHead).toBe('input'); expect(llm.stats.lmHeadNote).toBeUndefined(); expect(parts(context)).toHaveLength(2);
      install(llm, context, { n: prompt.length, at });
      expect((await llm.prepareSpeculative({ rows: 8 })).lmHead).toBe('input');
      expect(await generate(llm, prompt, { maxNewTokens: answer.length, speculative: specOn })).toEqual(answer);
      expect(llm.stats.lmHead).toBe('input'); expect(llm.stats.lmHeadNote).toBeUndefined(); expect(parts(context)).toHaveLength(2);
      for (const d of [...lmHeadDispatches(context, 1), ...lmHeadDispatches(context, 8)]) expect(Object.keys(d.inputs)).toContain('lm_head_weight');
    }
    expect(bakedTableConstants(constants.mock.calls, VP, H)).toBe(0);
    expect(info).not.toHaveBeenCalled();
  });

  it("the default falls back to 'constant' without a word when the package has no decode input graph (an older package): no note, no console.info, the answer is the same; an explicit 'input' still says why", async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {}), constants = spyConstants();
    for (const what of ['decode', 'both'] as const) {
      const { llm, context } = await load({ lmHead: undefined }, without(what));
      expect(llm.stats.lmHead).toBe('constant'); expect(llm.stats.lmHeadNote).toBeUndefined(); expect(parts(context)).toHaveLength(0);
      install(llm, context, { n: prompt.length, at });
      expect(await generate(llm, prompt, { maxNewTokens: answer.length, speculative: specOn })).toEqual(answer);
      expect(llm.stats.lmHead).toBe('constant'); expect(llm.stats.lmHeadNote).toBeUndefined(); expect(parts(context)).toHaveLength(0);
    }
    expect(bakedTableConstants(constants.mock.calls, VP, H)).toBe(2 * 2 * 2);   // two loads, each: the decode lm_head and the verify lm_head bake weight + scale
    expect(info).not.toHaveBeenCalled();
    expect((await load({ lmHead: 'input' }, without('decode'))).llm.stats.lmHeadNote).toMatch(/has no lm_head_input graph/);   // asked for explicitly: said
    expect(info).toHaveBeenCalledWith(expect.stringContaining('[lm_head input] ignored'));
  });

  it("the default with a decode input graph but no verify input graph keeps the partial fallback: decode input, the verify lm_head bakes its own copy and the note says so", async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {}), constants = spyConstants();
    const { llm, context } = await load({ lmHead: undefined }, without('verify'));
    expect(llm.stats.lmHead).toBe('input'); expect(llm.stats.lmHeadNote).toBeUndefined();
    install(llm, context, { n: prompt.length, at });
    expect((await llm.prepareSpeculative({ rows: 8 })).lmHead).toBe('constant');
    expect(llm.stats.lmHeadNote).toMatch(/no verify lm_head_input graph/); expect(info).toHaveBeenCalledWith(expect.stringContaining('verify lm_head_input'));
    expect(bakedTableConstants(constants.mock.calls, VP, H)).toBe(2);   // only the verify lm_head
  });

  it("an explicit lmHead 'constant' opts out of the default on a package that has the input graphs: baked, no tensors, no note, nothing logged; reconfigure without lmHead goes back to the default", async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {}), constants = spyConstants();
    const { llm, context } = await load({ lmHead: 'constant' });
    expect(llm.stats.lmHead).toBe('constant'); expect(llm.stats.lmHeadNote).toBeUndefined(); expect(parts(context)).toHaveLength(0);
    expect(bakedTableConstants(constants.mock.calls, VP, H)).toBe(2);
    await llm.reconfigure({ chunkSize: 16, blocksPerGraph: 1, lmHead: 'constant' });
    expect(llm.stats.lmHead).toBe('constant'); expect(parts(context)).toHaveLength(0);
    await llm.reconfigure({ chunkSize: 16, blocksPerGraph: 1 });   // not given: the default
    expect(llm.stats.lmHead).toBe('input'); expect(parts(context)).toHaveLength(2); expect(llm.stats.lmHeadNote).toBeUndefined();
    expect(info).not.toHaveBeenCalled();
    llm.destroy();
  });

  it('tensors that cannot be created: the half-made set is destroyed, the session runs constant with a note', async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {});
    installMockBuilder();
    const context = new MockContext(), create = context.createTensor.bind(context);
    context.createTensor = async (d) => { if (d.dataType === 'float16' && d.shape.join() === [VP, 1].join()) throw new Error('out of memory'); return create(d); };
    const llm = await Gemma4LLM.load(tiny, { context, cache: false, chunkSize: 16, blocksPerGraph: 1, lmHead: 'input' });
    expect(llm.stats.lmHead).toBe('constant'); expect(llm.stats.lmHeadNote).toMatch(/could not be created \(out of memory\)/); expect(info).toHaveBeenCalled();
    const made = context.tensors.filter((t) => t.dataType === 'int8' && t.shape.join() === [VP, H].join());
    expect(made).toHaveLength(1); expect(made[0].destroyed).toBe(true);   // the weight that was created before the scale failed
    install(llm, context, { n: prompt.length, at });
    expect(await generate(llm, prompt, { maxNewTokens: 30 })).toEqual(answer.slice(0, 30));
  });

  it('reconfigure: the table tensors stay while the mode stays input (no new upload, the verify lm_head binds the same ones again), are released once when the next session is constant, and uploaded again when it is input again', async () => {
    const constants = spyConstants();
    const { llm, context } = await load({ lmHead: 'input' });
    install(llm, context, { n: prompt.length, at });
    const first = parts(context).slice();
    await generate(llm, prompt, { maxNewTokens: 30, speculative: specOn });
    await llm.reconfigure({ chunkSize: 8, blocksPerGraph: 1, lmHead: 'input' });   // other graphs, the same mode
    expect(parts(context)).toEqual(first); expect(first.every((t) => !t.destroyed)).toBe(true); expect(internals(llm).verifySets.size).toBe(0);
    expect(llm.stats.lmHead).toBe('input');
    const before = context.dispatches.length;
    expect(await generate(llm, prompt, { maxNewTokens: 30, speculative: specOn })).toEqual(answer.slice(0, 30));
    for (const d of context.dispatches.slice(before).filter((x) => 'logits' in x.outputs)) { expect(d.inputs.lm_head_weight).toBe(first[0]); expect(d.inputs.lm_head_scale).toBe(first[1]); }   // decode and verify again, the same tensors
    expect(lmHeadDispatches(context, 8).length).toBeGreaterThan(0);
    expect(bakedTableConstants(constants.mock.calls, VP, H)).toBe(0);
    const destroyed = first.map((t) => { const original = t.destroy.bind(t), spy = vi.fn(() => original()); t.destroy = spy; return spy; });
    await llm.reconfigure({ chunkSize: 16, blocksPerGraph: 1, lmHead: 'constant' });   // the opt-out
    expect(destroyed.map((s) => s.mock.calls.length)).toEqual([1, 1]); expect(first.every((t) => t.destroyed)).toBe(true);
    expect(llm.stats.lmHead).toBe('constant'); expect(parts(context)).toHaveLength(2);   // none created
    expect(bakedTableConstants(constants.mock.calls, VP, H)).toBe(2);   // the decode lm_head bakes the table again
    expect(await generate(llm, prompt, { maxNewTokens: 30 })).toEqual(answer.slice(0, 30));
    await llm.reconfigure({ chunkSize: 16, blocksPerGraph: 1, lmHead: 'input' });
    expect(parts(context)).toHaveLength(4); expect(parts(context).slice(2).every((t) => !t.destroyed)).toBe(true);   // a new set, once
    expect(destroyed.map((s) => s.mock.calls.length)).toEqual([1, 1]);
    expect(await generate(llm, prompt, { maxNewTokens: 30, speculative: specOn })).toEqual(answer.slice(0, 30));
    const last = lmHeadDispatches(context, 1); expect(last[last.length - 1].inputs.lm_head_weight).toBe(parts(context)[2]);
    llm.destroy();
    expect(parts(context).every((t) => t.destroyed)).toBe(true);
  });

  it('the option is a session option: a request for lmHead input on a variant that has no input graph runs constant for that session only', async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {});
    const source = sourceOf(tinyDir, 'tiny-gemma4-one-variant', { plan: (plan) => { delete plan.graphs['onehot-float32'].lm_head_input; } });
    const { llm, context } = await load({ lmHead: 'input' }, source);
    expect(llm.stats.lmHead).toBe('input'); expect(parts(context)).toHaveLength(2);
    const first = parts(context).slice();
    await llm.reconfigure({ variant: 'onehot-float32', chunkSize: 16, blocksPerGraph: 1, lmHead: 'input' });
    expect(llm.stats.lmHead).toBe('constant'); expect(llm.stats.lmHeadNote).toMatch(/variant onehot-float32 has no lm_head_input graph/);
    expect(first.every((t) => t.destroyed)).toBe(true); expect(info).toHaveBeenCalled();
    await llm.reconfigure({ chunkSize: 16, blocksPerGraph: 1, lmHead: 'input' });   // back to the default variant
    expect(llm.stats.lmHead).toBe('input'); expect(llm.stats.lmHeadNote).toBeUndefined();
  });
});

// The REAL E4B package on the mock (all its graphs, 42 layers, decode groups of 3, staging 64 rows, max length 1024): a few hundred steps with the option on and off. Skipped when the package or its verify
// graphs are missing (python -m m2w.cli rebuild-graphs python/_out/gemma4-e4b-pkg --spec-verify 4 8).
const root = path.resolve(__dirname, '../../python/_out');
const realDir = path.join(root, 'gemma4-e4b-pkg');
const hasReal = existsSync(path.join(realDir, 'plan.json')) && !!JSON.parse(readFileSync(path.join(realDir, 'plan.json'), 'utf8')).speculative;
describe.skipIf(!hasReal)('real package gemma4-e4b-pkg on the validating mock', () => {
  it('verify chain of 44 dispatches; speculative on / off give the same tokens over a few hundred steps (greedy and sampled), the staging buffer flushes in between, partially as well', async () => {
    installMockBuilder();
    const context = new MockContext(), write = context.writeTensor.bind(context);
    context.writeTensor = (tensor: any, data: any) => { write(tensor, data); context.writes.length = 0; };   // the mock keeps a copy of every write: a 5 GB model does not need that here
    const llm: any = await Gemma4LLM.load(sourceOf(realDir, 'gemma4-e4b-pkg'), { context, cache: false, lmHead: 'constant' });
    const vocab = llm.pkg.model.vocab, Vp = llm.pkg.model.vocab_padded;
    expect(llm.speculativeSupport().supported).toBe(true);
    expect(llm.groupSize).toBeGreaterThan(1);
    const prepared = await llm.prepareSpeculative();
    expect(prepared.graphs.map((g: { name: string }) => g.name)).toEqual(['verify c8 head', ...[...new Set<string>(llm.kinds.slice(1))].map((k) => `verify c8 block ${k}`), 'verify c8 tail', 'verify c8 lm_head', 'verify c8 tensors']);
    expect(new Set(llm.kinds.slice(1)).size).toBe(4);
    const mapped = llm.pkg.model, N = mapped.num_layers;
    let state = 7;
    const rand = () => { state = (Math.imul(state, 1103515245) + 12345) >>> 0; return state / 2 ** 32; };
    const prompt = Array.from({ length: 300 }, () => 100 + Math.floor(rand() * 5000));
    // an answer that copies stretches of the prompt, with wrong tokens in between
    const ans: number[] = [];
    while (ans.length < 360) { const a = Math.floor(rand() * 250), len = 4 + Math.floor(rand() * 40); ans.push(...prompt.slice(a, a + len), 5200 + ans.length % 50, 5300 + (ans.length % 40)); }
    const script = { n: prompt.length, at: (k: number) => ans[k] ?? 6000 + k % 11, extra: (k: number) => ({ [(ans[k] ?? 6000) + 1]: 3.5 }) };
    context.onRead = (t, destination) => {
      if (t.shape[t.shape.length - 1] !== Vp) return;
      const rows = destination.length / Vp, fed = llm.cache.tokens.length - script.n;
      destination.fill(0);
      for (let r = 0; r < rows; r++) { const k = fed + (rows > 1 ? 1 : 0) + r; destination[r * Vp + script.at(k)] = 5; for (const [token, value] of Object.entries(script.extra(k))) destination[r * Vp + +token] = value; }
    };
    const seeded = (seed: number) => { let s = seed >>> 0; return () => { s = (Math.imul(s ^ (s >>> 15), 2246822507) + 3266489917) >>> 0; return (s >>> 8) / 2 ** 24; }; };
    for (const sampling of [{ temperature: 0 }, { temperature: 0.7, topK: 20, topP: 0.8 }]) {
      const runs: { out: number[]; cache: number[]; stats: any }[] = [];
      for (const speculative of [false, true]) {
        llm.resetCache();
        const random = vi.spyOn(Math, 'random').mockImplementation(seeded(5)), out: number[] = [];
        for await (const token of llm.generate(prompt, { maxNewTokens: 300, stopTokens: [], ...sampling, ...(speculative ? { speculative: { method: 'lookup', rows: 8 } } : {}) })) out.push(token);
        random.mockRestore();
        runs.push({ out, cache: [...llm.cache.tokens], stats: { ...llm.stats } });
      }
      expect(runs[1].out.length).toBe(300);
      expect(runs[1].out).toEqual(runs[0].out);
      expect(runs[1].cache).toEqual(runs[0].cache);
      expect(runs[1].stats.specRounds).toBeGreaterThan(10);
      expect(runs[1].stats.tokensPerRound).toBeGreaterThan(1.2);
      expect(runs[1].stats.flushes).toBeGreaterThan(3);
      expect(runs[1].stats.specRows).toBe(8);
    }
    // one pass on its own: HEAD + N - 1 blocks + TAIL + lm_head = 44 dispatches for the 42 layers
    llm.resetCache();
    for await (const t of llm.generate(prompt, { maxNewTokens: 1, stopTokens: [], temperature: 0 })) void t;
    const set = llm.verifySets.get(8), before = context.dispatches.length;
    await llm.verifyPass(set, 5, [6, 7, 8]);
    expect(context.dispatches.length - before).toBe(N + 2);
    expect(N + 2).toBe(44);
    expect(vocab).toBeGreaterThan(6000);
  }, 900_000);
});

describe.skipIf(!hasReal)('real package gemma4-e4b-pkg on the validating mock: lmHead input', () => {
  it("the real output table (its parts) is created once as device tensors and bound to the decode and the verify lm_head, nothing is baked; the other compute type uploads its own split", async () => {
    installMockBuilder();
    const constants = vi.spyOn(MockBuilder.prototype, 'constant');
    const context = new MockContext(), write = context.writeTensor.bind(context);
    context.writeTensor = (tensor: any, data: any) => { write(tensor, data); context.writes.length = 0; };   // the mock keeps a copy of every write: a multi-GB model does not need that here
    const llm: any = await Gemma4LLM.load(sourceOf(realDir, 'gemma4-e4b-pkg'), { context, cache: false, lmHead: 'input' });
    const Vp = llm.pkg.model.vocab_padded;
    context.onRead = (_t, destination) => { destination.fill(0); for (let r = 0; r < destination.length / Vp; r++) destination[r * Vp + 7] = 5; };
    const docOf = (variant: string) => JSON.parse(readFileSync(path.join(realDir, llm.pkg.plan.graphs[variant].lm_head_input), 'utf8'));
    const inputsOf = (doc: any) => doc.inputs.filter((i: any) => i.role === 'weight') as { name: string; dataType: string; shape: number[] }[];
    const live = (inputs: ReturnType<typeof inputsOf>) => context.tensors.filter((t) => !t.destroyed && t.writable && inputs.some((i) => i.dataType === t.dataType && i.shape.join() === t.shape.join()));
    let inputs = inputsOf(docOf(llm.variant.id));
    expect(inputs.length).toBeGreaterThanOrEqual(2); expect(inputs.length % 2).toBe(0);   // weight + scale per part
    expect(live(inputs)).toHaveLength(inputs.length);   // once, at load
    expect(llm.stats.lmHead).toBe('input'); expect(llm.stats.lmHeadNote).toBeUndefined();
    const isTablePart = (calls: unknown[][]) => calls.filter(([d]: any) => inputs.some((i) => i.dataType === d.dataType && i.shape.join() === d.shape.join())).length;
    expect(isTablePart(constants.mock.calls)).toBe(0);   // no table part is baked into any graph of the session (decode lm_head, prefill, blocks)
    expect((await llm.prepareSpeculative()).lmHead).toBe('input');
    expect(live(inputs)).toHaveLength(inputs.length); expect(isTablePart(constants.mock.calls)).toBe(0);   // the verify lm_head neither uploads nor bakes
    const tokens = [...Array.from({ length: 20 }, (_, i) => 100 + i), ...Array(20).fill(7)], out: number[] = [];   // the answer repeats the 7s of the prompt: the lookup finds drafts, verify rounds run
    for await (const t of llm.generate(tokens, { maxNewTokens: 12, stopTokens: [], temperature: 0, speculative: { method: 'lookup', rows: 8 } })) out.push(t);
    expect(out).toEqual(Array(12).fill(7)); expect(llm.stats.specRounds).toBeGreaterThan(0);
    const tensorsOf = (record: any) => inputs.map((i) => record.inputs[i.name]), decode = lmHeadDispatches(context, 1), verify = lmHeadDispatches(context, 8);
    expect(decode.length).toBeGreaterThan(0); expect(verify.length).toBeGreaterThan(0);
    const want = live(inputs);
    for (const d of [...decode, ...verify]) expect(tensorsOf(d).sort((x: any, y: any) => x.id - y.id)).toEqual(want);   // the very same objects (the same ids) in the decode and in the verify graph
    expect(new Set(tensorsOf(decode[0])).size).toBe(inputs.length);
    // the other compute type: its table is split in other parts (float16 compute: fewer, bigger blocks) or not; the set of the old session goes, the new one is exactly what the new graph reads
    const other = llm.pkg.plan.variants.find((v: any) => v.kv_style === 'staged' && v.compute_type !== llm.variant.compute_type && v.staging_rows === llm.variant.staging_rows);
    if (other) {
      const before = live(inputs).slice(), next = inputsOf(docOf(other.id)), same = JSON.stringify(next) === JSON.stringify(inputs);
      await llm.reconfigure({ variant: other.id, lmHead: 'input' });
      expect(llm.stats.lmHead).toBe('input');
      expect(before.every((t) => t.destroyed)).toBe(!same);   // the same split keeps its tensors, another one releases them (once) and uploads its own
      inputs = next;
      expect(live(inputs)).toHaveLength(inputs.length);
      expect(isTablePart(constants.mock.calls)).toBe(0);
    }
    llm.destroy();
    expect(context.tensors.filter((t) => t.writable && !t.destroyed && t.dataType === 'int8' && t.shape[0] >= 65536)).toHaveLength(0);
  }, 900_000);
});
