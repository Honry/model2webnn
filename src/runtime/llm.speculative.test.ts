import { closeSync, existsSync, openSync, readFileSync, readSync, statSync } from 'node:fs';
import path from 'node:path';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { LLM, type GenerateOptions, type LoadOptions } from './llm.js';
import { Gemma4LLM } from './llm-gemma4.js';
import { Qwen35LLM } from './llm-qwen35.js';
import type { PackageSource } from './package.js';
import { installMockBuilder, MockContext } from './mock-ml.js';

// Speculative decoding by prompt lookup on the validating mock of WebNN (the tiny package has verify graphs of 4 and 8 rows for its staged variants, 8 staging rows: every round that does not fit is a PARTIAL flush).
// The "model" is a script: the logits of the token at generated index k are a function of k alone (it reads how many tokens the KV cache holds), so a plain run and a speculative run see the same distributions and
// must produce the same tokens, the same cache and, with sampling, consume the random stream in the same way.
const sourceOf = (dir: URL | string, id: string): PackageSource => {
  const url = (p: string) => (typeof dir === 'string' ? path.join(dir, p) : new URL(p, dir));
  return {
    id,
    text: async (p) => readFileSync(url(p), 'utf8'),
    bytes: async (p) => {
      const file = url(p), size = statSync(file).size, buffer = new Uint8Array(size), fd = openSync(file, 'r');
      try { for (let done = 0; done < size;) done += readSync(fd, buffer, done, Math.min(size - done, 1 << 28), done); } finally { closeSync(fd); }
      return buffer.buffer;
    },
    slice: async (p, start, end) => { const buffer = new Uint8Array(end - start), fd = openSync(url(p), 'r'); try { readSync(fd, buffer, 0, end - start, start); } finally { closeSync(fd); } return buffer.buffer; },
  };
};
const tiny = sourceOf(new URL('../../tests/golden/tiny-package/', import.meta.url), 'tiny');
const V = 300, VP = 384;   // vocab, padded vocab of the tiny package

const internals = (llm: LLM) => llm as any;
type Script = { n: number; at: (k: number) => number; extra?: (k: number) => Record<number, number> };   // n: the prompt length of the running generation, at(k): the top token at generated index k

/** the logits of the model: row r of the destination = the distribution at generated index (cache length - n) + r (verify rows: + 1, the pending token is not fed yet) */
function install(llm: LLM, context: MockContext, script: Script) {
  context.onRead = (_tensor, destination) => {
    const rows = destination.length / VP, fed = internals(llm).cache.tokens.length - script.n;
    destination.fill(0);
    for (let r = 0; r < rows; r++) {
      const k = fed + (rows > 1 ? 1 : 0) + r;
      destination[r * VP + script.at(k)] = 5;
      for (const [token, value] of Object.entries(script.extra?.(k) ?? {})) destination[r * VP + +token] = value;
    }
  };
}

async function load(options: LoadOptions = {}, source = tiny) {
  installMockBuilder();
  const context = new MockContext();
  const llm = await LLM.load(source, { context, cache: false, chunkSize: 16, ...options });
  return { llm, context };
}

async function generate(llm: LLM, tokens: number[], options: GenerateOptions) {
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
const { prompt, answer, at } = scenario(HITS);

describe('speculative decoding: the answer is the plain answer', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  afterEach(() => vi.restoreAllMocks());

  it('greedy: identical tokens and cache, rejections at every row, tokens per pass above one, a partial flush when the staging buffer has no room', async () => {
    const plain = await load(), spec = await load();
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    const want = await generate(plain.llm, prompt, { maxNewTokens: answer.length });
    const got = await generate(spec.llm, prompt, { maxNewTokens: answer.length, speculative: { method: 'lookup', rows: 8 } });
    expect(want).toEqual(answer);
    expect(got).toEqual(want);
    expect(internals(spec.llm).cache.tokens).toEqual(internals(plain.llm).cache.tokens);
    expect(internals(spec.llm).position).toBe(internals(plain.llm).position);
    const s = spec.llm.stats;
    expect(s.specActive).toBe(true); expect(s.specRows).toBe(8);
    expect(s.specRounds).toBe(HITS.length);                                           // one round per copy block
    expect(s.specAccepted).toBe(HITS.reduce((a, b) => a + b, 0));                      // block k accepts exactly k draft tokens
    expect(s.specDrafted).toBeGreaterThan(s.specAccepted as number);
    const perPass = (s.steps as any[]).map((x) => x.tokens as number);   // one entry per pass (round or plain step) with the tokens it produced
    expect([...new Set(perPass)].sort()).toEqual(HITS.map((k) => k + 1).sort());   // rounds of every length 1 .. 7 tokens, plain steps of 1
    expect(perPass.reduce((a, b) => a + b, 0)).toBe(answer.length - 1);
    expect(perPass.filter((x) => x > 1).length).toBe(HITS.length - 1);
    expect(s.specPlainSteps).toBe(answer.length - 1 - HITS.map((k) => k + 1).reduce((a, b) => a + b, 0));
    expect(s.decodeSteps).toBe(answer.length - 1);                                    // tokens of decode passes: everything but the first
    expect(s.tokensPerRound).toBeCloseTo((answer.length - 1) / ((s.specRounds as number) + (s.specPlainSteps as number)), 9);
    expect(s.stepMs.length).toBe((s.specRounds as number) + (s.specPlainSteps as number));
    expect(s.tpotMs).toBeCloseTo((s.decodeMs as number) / (s.decodeSteps as number), 9);
    // fewer passes than plain decoding: the dispatches of the two runs
    const passes = (llm: LLM) => (llm as any).stats.stepMs.length;
    expect(passes(spec.llm)).toBeLessThan(passes(plain.llm));
    expect(spec.llm.stats.flushes).toBeGreaterThan(0);
  });

  it('grouped: true (opt-in): the verify groups are used', async () => {
    const plain = await load({ blocksPerGraph: 2 }), spec = await load({ blocksPerGraph: 2 });
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    const want = await generate(plain.llm, prompt, { maxNewTokens: 60 });
    const got = await generate(spec.llm, prompt, { maxNewTokens: 60, speculative: { method: 'lookup', rows: 8, grouped: true } });
    expect(got).toEqual(want);
    const set = internals(spec.llm).verifySets.get(8);
    expect(set.groupSize).toBe(2);
    expect(spec.context.dispatches.some((d: any) => d.graph === set.groups.get(2).graph)).toBe(true);
  });

  it('rows 4: a smaller verify graph, drafts of at most 3 tokens', async () => {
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
    for (let max = 1; max <= 40; max++) {
      const plain = await load(), spec = await load();
      install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
      const want = await generate(plain.llm, prompt, { maxNewTokens: max });
      const got = await generate(spec.llm, prompt, { maxNewTokens: max, speculative: { method: 'lookup' } });
      expect(got, `max ${max}`).toEqual(want);
      expect(internals(spec.llm).cache.tokens, `max ${max}`).toEqual(internals(plain.llm).cache.tokens);
    }
  });

  it('a stop token inside an accepted run ends the answer at that token; later accepted tokens are not yielded and not fed', async () => {
    for (const position of [3, 5, 8, 10, 11, 14, 19, 22, 30]) {
      const stop = answer[position];
      if (answer.indexOf(stop) !== position) continue;
      const plain = await load(), spec = await load();
      install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
      const want = await generate(plain.llm, prompt, { maxNewTokens: 60, stopTokens: [stop] });
      const got = await generate(spec.llm, prompt, { maxNewTokens: 60, stopTokens: [stop], speculative: { method: 'lookup' } });
      expect(want[want.length - 1]).toBe(stop);
      expect(got, `stop at ${position}`).toEqual(want);
      expect(internals(spec.llm).cache.tokens, `stop at ${position}`).toEqual(internals(plain.llm).cache.tokens);
    }
  });

  it('the next turn reuses exactly what was fed: cachedTokens / reusedTokens as after a plain answer, and the same tokens again', async () => {
    const plain = await load(), spec = await load();
    const run = async (x: { llm: LLM; context: MockContext }, speculative: boolean) => {
      install(x.llm, x.context, { n: prompt.length, at });
      const first = await generate(x.llm, prompt, { maxNewTokens: 30, ...(speculative ? { speculative: { method: 'lookup' as const } } : {}) });
      const next = [...prompt, ...first.slice(0, -1), ...prompt.slice(0, 4), 7, 8];   // the conversation continues: the answer as fed, then a new user turn that repeats text
      const script = { n: next.length, at: (k: number) => (k < 12 ? prompt[2 + k] : 200 + (k % 5)) };
      install(x.llm, x.context, script);
      const second = await generate(x.llm, next, { maxNewTokens: 24, ...(speculative ? { speculative: { method: 'lookup' as const } } : {}) });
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
    for await (const token of spec.llm.generate(prompt, { maxNewTokens: 60, stopTokens: [], temperature: 0, signal: controller.signal, speculative: { method: 'lookup' } })) {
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
    await expect(generate(spec.llm, prompt, { maxNewTokens: 60, speculative: { method: 'lookup' } })).rejects.toThrow(/device lost/);
    expect(internals(spec.llm).cache.tokens).toEqual([]);
    spec.context.readTensor = real;
    install(spec.llm, spec.context, { n: prompt.length, at });
    expect(await generate(spec.llm, prompt, { maxNewTokens: 20, speculative: { method: 'lookup' } })).toEqual(answer.slice(0, 20));   // the next prompt is prefilled in full and works
  });

  it('float16 compute variant', async () => {
    const plain = await load({ variant: 'staged-r8-float16' }), spec = await load({ variant: 'staged-r8-float16' });
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    expect(await generate(spec.llm, prompt, { maxNewTokens: 50, speculative: { method: 'lookup' } })).toEqual(await generate(plain.llm, prompt, { maxNewTokens: 50 }));
  });
});

describe('speculative decoding with sampling: the sampler is consumed like plain decoding', () => {
  const seeded = (seed: number) => { let s = seed >>> 0; return () => { s = (Math.imul(s ^ (s >>> 15), 2246822507) + 3266489917) >>> 0; return (s >>> 8) / 2 ** 24; }; };
  // top token at 5, two more likely tokens: with temperature 0.7 the draws differ from the top token now and then
  const extra = (k: number) => ({ [(at(k) + 1) % V]: 4, [(at(k) + 2) % V]: 3.2 });

  it.each([{}, { presencePenalty: 1.5 }])('the same draws with and without the draft (%j)', async (penalty) => {
    const options = { temperature: 0.7, topK: 20, topP: 0.8, maxNewTokens: 70, ...penalty };
    let plainResult: number[] = [], plainCalls = 0;
    for (const speculative of [false, true]) {
      const { llm, context } = await load();
      install(llm, context, { n: prompt.length, at, extra });
      const random = vi.spyOn(Math, 'random').mockImplementation(seeded(99)), out = await generate(llm, prompt, { ...options, ...(speculative ? { speculative: { method: 'lookup' } } : {}) });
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

describe('speculative decoding is ignored where it does not apply', () => {
  afterEach(() => vi.restoreAllMocks());
  const ignored = async (llm: any, context: MockContext, note: RegExp, n = prompt.length) => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {});
    context.onRead = (_t, destination) => { destination.fill(0); destination[7] = 5; };
    const plain: number[] = [], spec: number[] = [];
    for await (const t of llm.generate(prompt.slice(0, n), { maxNewTokens: 12, stopTokens: [], temperature: 0 })) plain.push(t);
    for await (const t of llm.generate(prompt.slice(0, n), { maxNewTokens: 12, stopTokens: [], temperature: 0, speculative: { method: 'lookup' } })) spec.push(t);
    expect(spec).toEqual(plain);
    expect(llm.stats.specActive).toBe(false);
    expect(llm.stats.specNote).toMatch(note);
    expect(info.mock.calls.flat().join('\n')).toMatch(/speculative decoding\] ignored/);
    expect(llm.stats.specRounds).toBeUndefined();
  };

  it('onehot / scatter protocols: the package has verify graphs for staged variants only', async () => {
    for (const variant of ['onehot-float32', 'tensorScatter-float32', 'scatterND-float32']) {
      const { llm, context } = await load({ variant });
      expect(llm.speculativeSupport().supported).toBe(false);
      await ignored(llm, context, /staged KV protocol/);
    }
  });

  it('a package without verify graphs, a window package', async () => {
    for (const dir of ['tiny-qwen35-package', 'tiny-window-package']) {
      installMockBuilder();
      const context = new MockContext(), source = sourceOf(new URL(`../../tests/golden/${dir}/`, import.meta.url), dir);
      // Qwen3.5 supports the option since phase 3 (llm-qwen35.speculative.test.ts): without verify graphs in its plan it ignores it like the others
      const bare: PackageSource = { ...source, text: async (p) => { const t = await source.text(p); if (p !== 'plan.json' || !dir.includes('qwen35')) return t; const plan = JSON.parse(t); delete plan.speculative; for (const g of Object.values<any>(plan.graphs)) delete g.verify; return JSON.stringify(plan); } };
      const llm: any = dir.includes('qwen35') ? await Qwen35LLM.load(bare, { context, cache: false, blocksPerGraph: 1 }) : await LLM.load(source, { context, cache: false, chunkSize: 16 });
      expect(llm.speculativeSupport().supported).toBe(false);
      await ignored(llm, context, /no verify graphs/);
    }
  });

  it('Gemma 4 supports the option since phase 2 (llm-gemma4.speculative.test.ts has its tests); a Gemma 4 package without verify graphs ignores it', async () => {
    installMockBuilder();
    const gemma = new URL('../../tests/golden/tiny-gemma4-package/', import.meta.url), base = sourceOf(gemma, 'tiny-gemma4');
    const stripped: PackageSource = { ...base, id: 'tiny-gemma4-plain', text: async (p) => { const t = await base.text(p); if (p !== 'plan.json') return t; const plan = JSON.parse(t); delete plan.speculative; return JSON.stringify(plan); } };
    const context = new MockContext(), llm = await Gemma4LLM.load(stripped, { context, cache: false, blocksPerGraph: 1 });
    expect(llm.speculativeSupport()).toEqual({ supported: false, rows: [], reason: expect.stringMatching(/no verify graphs/) });
    await ignored(llm, context, /no verify graphs/);
    installMockBuilder();
    expect(await Gemma4LLM.load(base, { context: new MockContext(), cache: false, blocksPerGraph: 1 }).then((l) => l.speculativeSupport())).toEqual({ supported: true, rows: [4, 8] });
  });

  it('the support report of the tiny package', async () => {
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

describe('prepareSpeculative: build exactly the verify graphs that are dispatched, once, and say what it cost', () => {
  afterEach(() => vi.restoreAllMocks());
  /** MLGraphBuilder.build() calls since the call: the mock builder, counted */
  function countBuilds() {
    const Base = (globalThis as any).MLGraphBuilder, counter = { builds: 0, concurrent: 0, peak: 0 };
    (globalThis as any).MLGraphBuilder = class extends Base {
      async build(outputs: any) { counter.builds++; counter.concurrent++; counter.peak = Math.max(counter.peak, counter.concurrent); await new Promise((r) => setTimeout(r, 2)); try { return await super.build(outputs); } finally { counter.concurrent--; } }
    };
    return counter;
  }
  const names = (r: { graphs: { name: string }[] }) => r.graphs.map((g) => g.name);

  it('builds head, tail, lm_head and the single block (groups of 1), nothing for other row counts; the report lists every step with its time', async () => {
    const { llm } = await load();
    const counter = countBuilds(), events: any[] = [];
    const result = await llm.prepareSpeculative({ onProgress: (e) => events.push(e) });
    expect(result).toMatchObject({ supported: true, rows: 8, grouped: false, lmHead: 'constant', cached: false });
    expect(names(result)).toEqual(['verify c8 head', 'verify c8 block', 'verify c8 tail', 'verify c8 lm_head', 'verify c8 tensors']);
    expect(counter.builds).toBe(4);
    expect(result.graphs.every((g) => g.ms >= 0)).toBe(true);
    expect(result.buildMs).toBeGreaterThanOrEqual(result.graphs.reduce((a, g) => a + g.ms, 0) - 1);
    expect([...internals(llm).verifySets.keys()]).toEqual([8]);
    const progress = events.filter((e) => e.stage === 'speculative');
    expect(progress.length).toBe(events.length);
    expect(progress[0]).toMatchObject({ loaded: 0, total: 5 });
    expect(progress.map((e) => e.loaded)).toEqual([...progress.map((e) => e.loaded)].sort((a, b) => a - b));
    expect(progress[progress.length - 1]).toMatchObject({ message: 'ready', loaded: 5, total: 5 });
    expect(progress.filter((e) => /^built /.test(e.message)).length).toBe(4);
  });

  it('the default is the single block even when the session runs groups of 2 blocks; grouped: true builds the group graph and not the single block', async () => {
    const { llm } = await load({ blocksPerGraph: 2 });
    const counter = countBuilds();
    const single = await llm.prepareSpeculative({ rows: 8 });
    expect(single).toMatchObject({ rows: 8, grouped: false });
    expect(names(single)).toEqual(['verify c8 head', 'verify c8 block', 'verify c8 tail', 'verify c8 lm_head', 'verify c8 tensors']);
    expect(counter.builds).toBe(4);
    const result = await llm.prepareSpeculative({ rows: 4, grouped: true });
    expect(result).toMatchObject({ rows: 4, grouped: true });
    expect(names(result)).toEqual(['verify c4 head', 'verify c4 block x2', 'verify c4 tail', 'verify c4 lm_head', 'verify c4 tensors']);
    expect(counter.builds).toBe(8);
    expect([...internals(llm).verifySets.keys()]).toEqual([8, 4]);
  });

  it('is idempotent; generate after prepare builds nothing new and reports specPrepared; every graph that was built is dispatched', async () => {
    const { llm, context } = await load({ blocksPerGraph: 2 });
    install(llm, context, { n: prompt.length, at });
    const first = await llm.prepareSpeculative({ grouped: true });
    const counter = countBuilds();
    const again = await llm.prepareSpeculative({ rows: 8 });
    expect(again).toMatchObject({ supported: true, rows: 8, cached: true, buildMs: 0, graphs: [] });
    const out = await generate(llm, prompt, { maxNewTokens: answer.length, speculative: { method: 'lookup' } });
    expect(counter.builds).toBe(0);
    expect(out).toEqual(answer);
    expect(llm.stats).toMatchObject({ specActive: true, specPrepared: true, specBuildMs: 0, specBuild: [] });
    const set = internals(llm).verifySets.get(8), used = new Set(context.dispatches.map((d: any) => d.graph));
    for (const graph of [set.head.graph, set.tail.graph, set.lmHead.graph, ...[...set.groups.values()].map((g: any) => g.graph)]) expect(used.has(graph)).toBe(true);
    expect(set.block).toBeNull();
    expect(first.graphs.length).toBe(5);
  });

  it('generate without prepare builds the same set itself and says so in the stats', async () => {
    const { llm, context } = await load({ blocksPerGraph: 2 });
    install(llm, context, { n: prompt.length, at });
    const counter = countBuilds(), events: any[] = [];
    await generate(llm, prompt, { maxNewTokens: 20, speculative: { method: 'lookup' }, onProgress: (e) => events.push(e) });
    expect(counter.builds).toBe(4);
    expect(llm.stats).toMatchObject({ specActive: true, specPrepared: false });
    expect(llm.stats.specBuildMs).toBeGreaterThan(0);
    expect((llm.stats.specBuild as any[]).map((g) => g.name)).toEqual(['verify c8 head', 'verify c8 block', 'verify c8 tail', 'verify c8 lm_head', 'verify c8 tensors']);
    expect(events.some((e) => e.stage === 'speculative' && e.message === 'ready')).toBe(true);
    expect(events.some((e) => e.stage === 'prefill')).toBe(true);
    await generate(llm, prompt, { maxNewTokens: 20, speculative: { method: 'lookup' } });   // the second answer builds nothing
    expect(counter.builds).toBe(4);
    expect(llm.stats).toMatchObject({ specPrepared: true, specBuildMs: 0 });
  });

  it('single blocks (the default) and groups (grouped: true) give the same answer', async () => {
    const grouped = await load({ blocksPerGraph: 2 }), single = await load({ blocksPerGraph: 2 });
    install(grouped.llm, grouped.context, { n: prompt.length, at }); install(single.llm, single.context, { n: prompt.length, at });
    const result = await grouped.llm.prepareSpeculative({ grouped: true });
    expect(result.grouped).toBe(true);
    expect(names(result)).toContain('verify c8 block x2');
    expect(names(result)).not.toContain('verify c8 block');
    const a = await generate(grouped.llm, prompt, { maxNewTokens: 60, speculative: { method: 'lookup' } }), b = await generate(single.llm, prompt, { maxNewTokens: 60, speculative: { method: 'lookup' } });
    expect(b).toEqual(a);
    expect(single.context.dispatches.some((d: any) => d.graph === internals(single.llm).verifySets.get(8).block.graph)).toBe(true);
    expect(internals(single.llm).verifySets.get(8).groups.size).toBe(0);
  });

  it("lmHead 'input' (experiment): the embedding table goes to device tensors bound to the verify lm_head, same answer", async () => {
    const baked = await load(), input = await load();
    install(baked.llm, baked.context, { n: prompt.length, at }); install(input.llm, input.context, { n: prompt.length, at });
    const result = await input.llm.prepareSpeculative({ lmHead: 'input' });
    expect(result).toMatchObject({ lmHead: 'input' });
    expect(names(result)).toEqual(['verify c8 head', 'verify c8 block', 'verify c8 tail', 'verify c8 lm_head (table as input)', 'verify c8 tensors', 'verify c8 lm_head table upload']);
    const set = internals(input.llm).verifySets.get(8);
    expect(Object.keys(set.lmWeights)).toEqual(['lm_head_weight', 'lm_head_scale']);
    expect(set.lmWeights.lm_head_weight.dataType).toBe('int8');
    expect(input.context.writes.some((w) => w.tensor === set.lmWeights.lm_head_weight)).toBe(true);
    const a = await generate(baked.llm, prompt, { maxNewTokens: 60, speculative: { method: 'lookup' } }), b = await generate(input.llm, prompt, { maxNewTokens: 60, speculative: { method: 'lookup' } });
    expect(b).toEqual(a);
    expect(input.context.dispatches.some((d: any) => d.graph === set.lmHead.graph && d.inputs.lm_head_weight === set.lmWeights.lm_head_weight)).toBe(true);
  });

  it('concurrency: the same graphs, built several at a time; the default is one at a time', async () => {
    const one = await load({ blocksPerGraph: 2 }), many = await load({ blocksPerGraph: 2 }), defaulted = await load({ blocksPerGraph: 2 });
    const sequential = await one.llm.prepareSpeculative();
    const counter = countBuilds();
    const parallel = await many.llm.prepareSpeculative({ concurrency: 3 });
    expect(counter.builds).toBe(4);
    expect(counter.peak).toBeGreaterThan(1);
    expect(names(parallel).sort()).toEqual(names(sequential).sort());
    install(many.llm, many.context, { n: prompt.length, at });
    expect(await generate(many.llm, prompt, { maxNewTokens: answer.length, speculative: { method: 'lookup' } })).toEqual(answer);
    counter.peak = 0;
    await defaulted.llm.prepareSpeculative();
    expect(counter.peak).toBe(1);
  });

  it('abort and failure leave nothing behind; a later prepare works', async () => {
    const { llm, context } = await load();
    const state = internals(llm), tensors = () => state.stateTensors.length, graphs = () => state.builtGraphs.length, before = { tensors: tensors(), graphs: graphs(), created: context.tensors.length };
    const aborted = new AbortController();
    aborted.abort(new Error('stopped by the page'));
    await expect(llm.prepareSpeculative({ signal: aborted.signal })).rejects.toThrow(/stopped by the page/);
    const midway = new AbortController();
    await expect(llm.prepareSpeculative({ signal: midway.signal, onProgress: (e) => { if (/^built verify c8 head/.test(e.message ?? '')) midway.abort(new Error('midway')); } })).rejects.toThrow(/midway/);
    expect(state.verifySets.size).toBe(0);
    expect([tensors(), graphs()]).toEqual([before.tensors, before.graphs]);
    expect(context.tensors.slice(before.created).every((t) => t.destroyed)).toBe(true);
    // a failure while the table is uploaded: the graphs and the tensors of the unfinished set are released
    const write = context.writeTensor.bind(context);
    context.writeTensor = (t: any, d: any) => { if (t.dataType === 'int8') throw new Error('upload failed'); write(t, d); };
    const mark = context.tensors.length;
    await expect(llm.prepareSpeculative({ lmHead: 'input' })).rejects.toThrow(/upload failed/);
    expect([tensors(), graphs(), state.verifySets.size]).toEqual([before.tensors, before.graphs, 0]);
    expect(context.tensors.slice(mark).every((t) => t.destroyed)).toBe(true);
    context.writeTensor = write;
    expect((await llm.prepareSpeculative()).cached).toBe(false);
    expect(state.verifySets.size).toBe(1);
  });

  it('reconfigure() releases the verify graphs; they are built again when needed', async () => {
    const { llm } = await load();
    await llm.prepareSpeculative();
    const set = internals(llm).verifySets.get(8);
    await llm.reconfigure({ chunkSize: 16 });
    expect(internals(llm).verifySets.size).toBe(0);
    expect(set.head.graph.destroyed).toBe(true);
    expect((await llm.prepareSpeculative()).cached).toBe(false);
  });

  it('where the option does not apply the result says so and nothing is built', async () => {
    const onehot = await load({ variant: 'onehot-float32' });
    const window = await LLM.load(sourceOf(new URL('../../tests/golden/tiny-window-package/', import.meta.url), 'w'), { context: new MockContext(), cache: false, chunkSize: 16 });
    const qwen = await Qwen35LLM.load(sourceOf(new URL('../../tests/golden/tiny-qwen35-package/', import.meta.url), 'q'), { context: new MockContext(), cache: false, blocksPerGraph: 1 });
    const gemma = await Gemma4LLM.load(sourceOf(new URL('../../tests/golden/tiny-gemma4-package/', import.meta.url), 'g'), { context: new MockContext(), cache: false, blocksPerGraph: 1 });
    const counter = countBuilds();   // after the loads (every load installs a fresh mock builder)
    expect(await onehot.llm.prepareSpeculative()).toEqual({ supported: false, reason: expect.stringMatching(/staged KV protocol/), cached: false, buildMs: 0, graphs: [] });
    expect((await window.prepareSpeculative()).reason).toMatch(/no verify graphs/);
    expect(counter.builds).toBe(0);
    expect((await qwen.prepareSpeculative()).supported).toBe(true);   // the tiny Qwen3.5 package has verify graphs since phase 3 (its own tests: llm-qwen35.speculative.test.ts)
    expect((await gemma.prepareSpeculative()).supported).toBe(true);   // the tiny Gemma 4 package has verify graphs since phase 2 (its own tests: llm-gemma4.speculative.test.ts)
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

// REAL packages on the mock (all their graphs, 36 / 28 layers, the groups of 5 blocks, staging 32 rows): a few hundred steps with the option on and off. Skipped when a package or its verify graphs are missing.
const root = path.resolve(__dirname, '../../python/_out');
for (const name of ['qwen3-4b-pkg-i8', 'aion-2.3b-i8']) {
  const dir = path.join(root, name);
  const has = existsSync(path.join(dir, 'plan.json')) && !!JSON.parse(readFileSync(path.join(dir, 'plan.json'), 'utf8')).speculative;
  describe.skipIf(!has)(`real package ${name} on the validating mock`, () => {
    it('speculative on / off give the same tokens over a few hundred steps (greedy and sampled), the staging buffer flushes in between', async () => {
      installMockBuilder();
      const context = new MockContext(), write = context.writeTensor.bind(context);
      context.writeTensor = (tensor: any, data: any) => { write(tensor, data); context.writes.length = 0; };   // the mock keeps a copy of every write: a 2 GB model does not need that here
      const llm: any = await LLM.load(sourceOf(dir, name), { context, cache: false });
      const vocab = llm.pkg.model.vocab, Vp = llm.pkg.model.vocab_padded;
      expect(llm.speculativeSupport().supported).toBe(true);
      expect(llm.groupSize).toBeGreaterThan(1);
      const prepared = await llm.prepareSpeculative();   // the default: head, the single block, tail, lm_head of 8 rows (no group graph is built)
      expect(prepared.graphs.map((g: { name: string }) => g.name)).toEqual(['verify c8 head', 'verify c8 block', 'verify c8 tail', 'verify c8 lm_head', 'verify c8 tensors']);
      let greedyReference: number[] = [];
      let state = 7;
      const rand = () => { state = (Math.imul(state, 1103515245) + 12345) >>> 0; return state / 2 ** 32; };
      const prompt = Array.from({ length: 300 }, () => 100 + Math.floor(rand() * 5000));
      // an answer that copies stretches of the prompt, with wrong tokens in between
      const ans: number[] = [];
      while (ans.length < 360) { const a = Math.floor(rand() * 250), len = 4 + Math.floor(rand() * 40); ans.push(...prompt.slice(a, a + len), 5200 + ans.length % 50, 5300 + (ans.length % 40)); }
      const script = { n: prompt.length, at: (k: number) => ans[k] ?? 6000 + k % 11, extra: (k: number) => ({ [(ans[k] ?? 6000) + 1]: 3.5 }) };
      context.onRead = (_t, destination) => {
        const rows = destination.length / Vp, fed = llm.cache.tokens.length - script.n;
        destination.fill(0);
        for (let r = 0; r < rows; r++) { const k = fed + (rows > 1 ? 1 : 0) + r; destination[r * Vp + script.at(k)] = 5; for (const [t, v] of Object.entries(script.extra(k))) destination[r * Vp + +t] = v; }
      };
      const seeded = (seed: number) => { let s = seed >>> 0; return () => { s = (Math.imul(s ^ (s >>> 15), 2246822507) + 3266489917) >>> 0; return (s >>> 8) / 2 ** 24; }; };
      for (const sampling of [{ temperature: 0 }, { temperature: 0.7, topK: 20, topP: 0.8 }]) {
        const runs: { out: number[]; cache: number[]; stats: any }[] = [];
        for (const speculative of [false, true]) {
          llm.resetCache();
          const random = vi.spyOn(Math, 'random').mockImplementation(seeded(5)), out: number[] = [];
          for await (const t of llm.generate(prompt, { maxNewTokens: 300, stopTokens: [], ...sampling, ...(speculative ? { speculative: { method: 'lookup', rows: 8 } } : {}) })) out.push(t);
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
        if (!sampling.temperature) greedyReference = runs[0].out;
      }
      // the opt-in groups of blocks (5, Aion also the remaining 2): exactly head, the groups, tail, lm_head, and the same tokens
      await llm.reconfigure({});
      const grouped = await llm.prepareSpeculative({ grouped: true });
      expect(grouped.graphs.map((g: { name: string }) => g.name)).toEqual(['verify c8 head', 'verify c8 block x5', ...(name.startsWith('aion') ? ['verify c8 block x2'] : []), 'verify c8 tail', 'verify c8 lm_head', 'verify c8 tensors']);
      llm.resetCache();
      const viaGroups: number[] = [];
      for await (const t of llm.generate(prompt, { maxNewTokens: 300, stopTokens: [], temperature: 0, speculative: { method: 'lookup', rows: 8, grouped: true } })) viaGroups.push(t);
      expect(viaGroups).toEqual(greedyReference);
      expect(vocab).toBeGreaterThan(6000);
    }, 600_000);
  });
}
