import { closeSync, existsSync, openSync, readFileSync, readSync, statSync } from 'node:fs';
import path from 'node:path';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { Qwen35LLM } from './llm-qwen35.js';
import type { GenerateOptions, LoadOptions } from './llm.js';
import type { PackageSource } from './package.js';
import { flushSelectors, layerTypesOf, ropeTables, verifyControls, verifyMasks, verifyRopeTables, verifySelectors } from './protocol.js';
import { bakedTableConstants, installMockBuilder, lmHeadDispatches, MockBuilder, MockContext, tableTensors } from './mock-ml.js';
import { withoutPixels, type PreparedImage } from './vision.js';

// Speculative decoding by prompt lookup in the Qwen3.5 runtime, on the validating mock of WebNN (the tiny package: 6 layers = linear, linear, full, linear, linear, full; verify graphs of 4 and 8 rows for its staged
// variants, 8 staging rows: every round that does not fit is a PARTIAL flush of the two full attention layers). Like llm-gemma4.speculative.test.ts the "model" is a script: the logits of the token at generated
// index k are a function of k alone (the KV cache length says how many tokens were fed), so a plain run and a speculative run see the same distributions and must produce the same tokens, the same cache and, with
// sampling, consume the random stream in the same way. What the mock cannot check (the numbers a verify pass computes, the states it leaves) is covered by the Python reference
// (python/tests/test_speculative_qwen35.py) and by the device; here the BOOKKEEPING is checked: which tensors a pass reads and writes, when the states are swapped, when the pass runs again.
const tinyDir = new URL('../../tests/golden/tiny-qwen35-package/', import.meta.url);
const manifest = JSON.parse(readFileSync(new URL('weights/manifest.json', tinyDir), 'utf8'));
const modelSpec = JSON.parse(readFileSync(new URL('model.json', tinyDir), 'utf8'));
const V = modelSpec.vocab as number, VP = modelSpec.vocab_padded as number;   // 300, 384
const N = 6, LINEAR = [0, 1, 3, 4], FULL = [2, 5];
const START = 288, END = 289, PAD = 290, VIDEO = 291;   // the image / video placeholders of the tiny package (model.json vision)

interface SourceOptions { plan?: (plan: any) => void }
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
  };
};
const tiny = sourceOf(tinyDir, 'tiny-qwen35');

const internals = (llm: Qwen35LLM) => llm as any;
type Script = { n: number; at: (k: number) => number; extra?: (k: number) => Record<number, number> };   // n: the prompt length of the running generation (expanded), at(k): the top token at generated index k

/** the logits of the model: row r of the destination = the distribution at generated index (cache length - n) + r (verify rows: + 1, the pending token is not fed yet); other reads (a residual between chunks, the image tower) are left alone */
function install(llm: Qwen35LLM, context: MockContext, script: Script, vocabPadded = VP) {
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
  const llm = await Qwen35LLM.load(source, { context, cache: false, chunkSize: 16, blocksPerGraph: 1, lmHead: 'constant', ...options });
  return { llm, context };
}

async function generate(llm: Qwen35LLM, tokens: number[], options: GenerateOptions) {
  const out: number[] = [];
  for await (const token of llm.generate(tokens, { stopTokens: [], temperature: 0, ...options })) out.push(token);
  return out;
}

// a prompt of distinct tokens (so that every 3-gram is unique) and an answer made of copy blocks: block k copies 3 + k tokens of the prompt (the first three give the lookup its match, the draft is the next rows - 1),
// then one wrong token (the draft is rejected at its row k) and two tokens of noise (no match until the next block). With rows 8 the draft has 7 tokens: block 7 takes them ALL (no re-run), the others reject.
function scenario(hits: number[], promptLength = 50, seed = 12345) {
  let state = seed;
  const rand = () => { state = (Math.imul(state, 1103515245) + 12345) >>> 0; return state / 2 ** 32; };
  const pool = Array.from({ length: 240 }, (_, i) => 10 + i);
  for (let i = pool.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [pool[i], pool[j]] = [pool[j], pool[i]]; }
  const prompt = pool.slice(0, promptLength), answer: number[] = [];
  let offset = 0, noise = 260;
  hits.forEach((k, block) => {
    answer.push(...prompt.slice(offset, offset + 3 + k), 250 + block, noise++, noise++);
    offset += 4 + k;
  });
  return { prompt, answer, at: (k: number) => answer[k] ?? 200 + (k % 7) };   // past the script: a token that matches nothing
}
const lookup = { method: 'lookup' as const, rerun: 'full' as const };   // most tests here are about the 'full' re-run (HEAD + every block): they ask for it; the default is 'linear' (see the section about it)
const SHORT = scenario([0, 1, 2, 3], 36);           // 36 + 30 = 66 rows
const LONG = scenario([4, 5, 6, 7], 48);            // 48 + 46 = 94 rows
const asZeros = (data: ArrayBufferView) => new Uint8Array(data.buffer, data.byteOffset, data.byteLength).every((b) => b === 0);

/** counts and checks around the verify passes of a model: per round { valid, n, swaps in the pass, swaps in the commit, the dispatches of the pass and of its re-run } */
function watch(llm: Qwen35LLM, context: MockContext) {
  const x = internals(llm), rounds: { valid: number; n: number; passSwaps: number; commitSwaps: number; pass: any[]; rerun: any[]; before: Map<number, any>; after: Map<number, any>; afterStg: Map<number, any> }[] = [], flushes: number[] = [];
  let swaps = 0;
  const swap = x.swapLinear.bind(x); x.swapLinear = (layer: number) => { swaps++; return swap(layer); };
  const flush = x.flush.bind(x); x.flush = (count?: number) => { flushes.push(count ?? x.R); return flush(count); };
  const pass = x.verifyPass.bind(x), commit = x.commitVerify.bind(x);
  let open: any = null;
  x.verifyPass = async (set: any, token: number, draft: number[], rerun?: string) => {
    const swapsBefore = swaps, dispatchesBefore = context.dispatches.length, states = new Map<number, any>([...x.state.entries()].map(([l, st]: any) => [l, st]));
    const out = await pass(set, token, draft, rerun);
    const all = context.dispatches.slice(dispatchesBefore);
    open = { valid: 1 + draft.length, n: 0, passSwaps: swaps - swapsBefore, commitSwaps: 0, pass: all.slice(-(N + 2)), rerun: [], before: states, after: new Map(), afterStg: new Map(), at: context.dispatches.length };
    return out;
  };
  x.commitVerify = (fed: number[]) => {
    const swapsBefore = swaps;
    commit(fed);
    open.n = fed.length; open.commitSwaps = swaps - swapsBefore; open.rerun = context.dispatches.slice(open.at);
    open.after = new Map([...x.state.entries()]); open.afterStg = new Map([...x.stg.entries()]);
    rounds.push(open); open = null;
  };
  return { rounds, flushes, x, swaps: () => swaps };
}

describe('Qwen3.5 speculative decoding: the answer is the plain answer', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  afterEach(() => vi.restoreAllMocks());

  it.each<[typeof SHORT, number[]]>([[SHORT, [0, 1, 2, 3]], [LONG, [4, 5, 6, 7]]])('greedy: identical tokens and cache, accepted counts 1 .. 8 rows, tokens per pass above one, partial and full flushes (%#)', async (sc, hits) => {
    const { prompt, answer, at } = sc;
    const plain = await load(), spec = await load();
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    const want = await generate(plain.llm, prompt, { maxNewTokens: answer.length });
    const w = watch(spec.llm, spec.context);
    const got = await generate(spec.llm, prompt, { maxNewTokens: answer.length, speculative: { ...lookup, rows: 8 } });
    expect(want).toEqual(answer);
    expect(got).toEqual(want);
    const x = internals(spec.llm), y = internals(plain.llm);
    expect(x.cache.tokens).toEqual(y.cache.tokens);
    expect(x.position).toBe(y.position);
    expect(x.base + x.filled).toBe(x.position);                              // every flush advanced the base by what it moved
    const s = spec.llm.stats;
    expect(s.specActive).toBe(true); expect(s.specRows).toBe(8);
    expect(s.specRounds).toBe(hits.length);                                  // one round per copy block
    expect(s.specAccepted).toBe(hits.reduce((a, b) => a + b, 0));            // block k accepts exactly k draft tokens
    expect(s.specDrafted).toBeGreaterThan(s.specAccepted as number);         // rows 8: drafts of up to 7 tokens
    const perPass = (s.steps as any[]).map((t) => t.tokens as number);       // one entry per pass (round or plain step) with the tokens it produced
    expect(perPass.reduce((a, b) => a + b, 0)).toBe(answer.length - 1);
    expect(s.decodeSteps).toBe(answer.length - 1);
    expect(s.specPlainSteps).toBe(answer.length - 1 - hits.map((k) => k + 1).reduce((a, b) => a + b, 0));
    expect(s.tokensPerRound).toBeCloseTo((answer.length - 1) / ((s.specRounds as number) + (s.specPlainSteps as number)), 9);
    expect(s.stepMs.length).toBe((s.specRounds as number) + (s.specPlainSteps as number));
    expect(spec.llm.stats.stepMs.length).toBeLessThan(plain.llm.stats.stepMs.length);   // fewer passes than plain decoding
    expect([...new Set(w.rounds.map((r) => r.n))].sort((a, b) => a - b)).toEqual(hits.map((k) => k + 1));   // every accepted count of the scenario happened (n rows kept)
    expect(w.rounds.every((r) => r.valid <= 8 && r.valid > r.n - 1)).toBe(true);
    // flushes: partial ones (the staging buffer had no room for the pass) and full ones (a plain step with a full buffer)
    expect(w.flushes.length).toBe(s.flushes);
    expect(w.flushes.some((c) => c < 8)).toBe(true);
    expect(w.flushes.every((c) => c >= 1 && c <= 8)).toBe(true);
    if (sc === LONG) expect(w.flushes.some((c) => c === 8)).toBe(true);
  });

  it('the re-run happens exactly when fewer rows were accepted than fed: HEAD + the blocks again from the same states, the states swapped exactly once per round', async () => {
    const { prompt, answer, at } = LONG;   // blocks of 5, 6, 7 and 8 rows accepted: the last one takes every row it fed
    const { llm, context } = await load();
    install(llm, context, { n: prompt.length, at });
    const w = watch(llm, context), set0 = (await llm.prepareSpeculative({ rows: 8 })), set = internals(llm).verifySets.get(8);
    expect(set0.supported).toBe(true);
    const out = await generate(llm, prompt, { maxNewTokens: answer.length, speculative: lookup });
    expect(out).toEqual(answer);
    const rounds = w.rounds, reruns = rounds.filter((r) => r.n < r.valid);
    expect(rounds.map((r) => [r.valid, r.n])).toEqual([[8, 5], [8, 6], [8, 7], [8, 8]]);
    expect(rounds.length).toBe(llm.stats.specRounds);
    expect(reruns.length).toBe(3);
    expect(reruns.length).toBe(llm.stats.specReruns);
    for (const r of rounds) {
      expect(r.passSwaps, 'a pass swaps no state').toBe(0);
      expect(r.commitSwaps, 'one swap per linear layer per round').toBe(LINEAR.length);
      expect(r.pass.length).toBe(N + 2);
      expect(r.rerun.length).toBe(r.n < r.valid ? N : 0);   // HEAD + 5 BLOCKs, no TAIL / lm_head
      expect(r.pass[N].graph).toBe(set.tail.graph); expect(r.pass[N + 1].graph).toBe(set.lmHead.graph);
      for (const layer of LINEAR) {   // the pass reads the states that were current and writes the spares
        const d = r.pass[layer], st = r.before.get(layer);
        expect(d.inputs.conv_state).toBe(st.conv); expect(d.inputs.recurrent_state).toBe(st.rec);
        expect(d.outputs.new_conv_state).not.toBe(st.conv); expect(d.outputs.new_recurrent_state).not.toBe(st.rec);
      }
      const last = r.n < r.valid ? r.rerun : r.pass;
      if (r.n < r.valid) {
        for (let i = 0; i < N; i++) {
          expect(r.rerun[i].graph, `re-run dispatch ${i}`).toBe(r.pass[i].graph);
          expect(r.rerun[i].graph).not.toBe(set.tail.graph);
        }
        for (const layer of LINEAR) {   // the SAME inputs (the states before the pass), the same spares as outputs
          expect(r.rerun[layer].inputs.conv_state).toBe(r.pass[layer].inputs.conv_state); expect(r.rerun[layer].inputs.recurrent_state).toBe(r.pass[layer].inputs.recurrent_state);
          expect(r.rerun[layer].outputs.new_conv_state).toBe(r.pass[layer].outputs.new_conv_state); expect(r.rerun[layer].outputs.new_recurrent_state).toBe(r.pass[layer].outputs.new_recurrent_state);
        }
        for (const layer of FULL) {   // the full attention layers read the staging buffer the pass wrote and write the other one
          expect(r.rerun[layer].inputs.staging_key).toBe(r.pass[layer].outputs.updated_key); expect(r.rerun[layer].outputs.updated_key).toBe(r.pass[layer].inputs.staging_key);
        }
        // the controls of the re-run: the first n rows valid
        const want = verifyControls(8, r.n);
        expect([...context.writes.filter((w2) => w2.tensor === set.validMask).map((w2) => Array.from(w2.data as any))].some((a) => JSON.stringify(a) === JSON.stringify(Array.from(want.validMask)))).toBe(true);
      }
      for (const layer of LINEAR) {   // after the commit the tensors the last dispatch wrote are the current states
        expect(r.after.get(layer).conv).toBe(last[layer].outputs.new_conv_state); expect(r.after.get(layer).rec).toBe(last[layer].outputs.new_recurrent_state);
      }
      for (const layer of FULL) expect(r.afterStg.get(layer).key).toBe(last[layer].outputs.updated_key);
    }
    // the controls of the last round (a pass that took all its rows): every row valid
    const lastWrite = (tensor: any) => Array.from(context.writes.filter((w2) => w2.tensor === tensor).pop()!.data as any);
    expect(lastWrite(set.validMask)).toEqual(Array(8).fill(1));
  });

  it('a round that takes all its rows is one pass without a re-run (rows 4: draft of 3 tokens, block 3 accepts them all)', async () => {
    const { prompt, answer, at } = SHORT;
    const plain = await load(), spec = await load();
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    const want = await generate(plain.llm, prompt, { maxNewTokens: answer.length });
    const w = watch(spec.llm, spec.context);
    expect(await generate(spec.llm, prompt, { maxNewTokens: answer.length, speculative: { ...lookup, rows: 4 } })).toEqual(want);
    expect(spec.llm.stats.specRows).toBe(4);
    expect((spec.llm.stats.steps as any[]).every((t) => t.tokens <= 4)).toBe(true);
    expect(w.rounds.map((r) => [r.valid, r.n])).toEqual([[4, 1], [4, 2], [4, 3], [4, 4]]);   // blocks 0 .. 3: the draft is 3 tokens; only the last round takes every row
    expect(spec.llm.stats.specReruns).toBe(3);
    expect(w.rounds.map((r) => r.rerun.length)).toEqual([N, N, N, 0]);
    expect(w.rounds.map((r) => r.commitSwaps)).toEqual([4, 4, 4, 4]);
    const ask = async (rows: number) => { const x = await load(); install(x.llm, x.context, { n: prompt.length, at }); await generate(x.llm, prompt, { maxNewTokens: 5, speculative: { method: 'lookup', rows } }); return x.llm.stats.specRows; };
    expect([await ask(16), await ask(6), await ask(2)]).toEqual([8, 4, 4]);   // the largest the package has that is not above the request, else the smallest
  });

  it('the dispatch counts add up: HEAD once per pass and re-run, TAIL / lm_head once per pass, a partial flush is two dispatches (the two full attention layers)', async () => {
    const { prompt, answer, at } = LONG;
    const { llm, context } = await load();
    install(llm, context, { n: prompt.length, at });
    await llm.prepareSpeculative({ rows: 8 });
    const set = internals(llm).verifySets.get(8), flushGraph = internals(llm).decodeSet.flush.graph, before = context.dispatches.length;
    await generate(llm, prompt, { maxNewTokens: answer.length, speculative: lookup });
    const dispatches = context.dispatches.slice(before), count = (g: any) => dispatches.filter((d) => d.graph === g).length, s = llm.stats;
    expect(count(set.head.graph)).toBe((s.specRounds as number) + (s.specReruns as number));
    expect(count(set.tail.graph)).toBe(s.specRounds);
    expect(count(set.lmHead.graph)).toBe(s.specRounds);
    expect(count(set.blocks.get('linear_attention').graph)).toBe(((s.specRounds as number) + (s.specReruns as number)) * 3);   // layers 1, 3, 4
    expect(count(set.blocks.get('full_attention').graph)).toBe(((s.specRounds as number) + (s.specReruns as number)) * 2);     // layers 2, 5
    expect(count(flushGraph)).toBe((s.flushes as number) * FULL.length);
  });

  it('decode block groups for the plain steps do not change the answer (verify is single blocks, the staging buffers and states are shared)', async () => {
    const { prompt, answer, at } = SHORT;
    const plain = await load({ blocksPerGraph: 3 }), spec = await load({ blocksPerGraph: 3 });
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    const want = await generate(plain.llm, prompt, { maxNewTokens: answer.length });
    expect(await generate(spec.llm, prompt, { maxNewTokens: answer.length, speculative: lookup })).toEqual(want);
    expect(internals(spec.llm).cache.tokens).toEqual(internals(plain.llm).cache.tokens);
    expect(spec.llm.stats.specRounds).toBe(4);
  });

  it('maxNewTokens cuts exactly, also inside an accepted run; the cache holds what a plain loop would have fed', async () => {
    const { prompt, at } = LONG;
    const plain = await load(), spec = await load();
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    for (let max = 1; max <= 40; max++) {
      const want = await generate(plain.llm, prompt, { maxNewTokens: max, reuse: false });
      const got = await generate(spec.llm, prompt, { maxNewTokens: max, reuse: false, speculative: lookup });
      expect(got, `max ${max}`).toEqual(want);
      expect(internals(spec.llm).cache.tokens, `max ${max}`).toEqual(internals(plain.llm).cache.tokens);
      expect(internals(spec.llm).position, `max ${max}`).toBe(internals(plain.llm).position);
    }
  });

  it('a stop token inside an accepted run ends the answer at that token; later accepted tokens are not yielded and not fed', async () => {
    const { prompt, answer, at } = LONG;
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

  it('abort: the generation ends at a round boundary, nothing breaks, the cache is consistent for the next prompt', async () => {
    const { prompt, answer, at } = LONG;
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
    expect(internals(spec.llm).pending).toBeNull();                          // no pass was left half committed
    const next = [...prompt, ...answer.slice(0, 5), 9, 9, 9];
    install(spec.llm, spec.context, { n: next.length, at: (k) => 100 + (k % 9) });
    install(fresh.llm, fresh.context, { n: next.length, at: (k) => 100 + (k % 9) });
    const after = await generate(spec.llm, next, { maxNewTokens: 10 }), want = await generate(fresh.llm, next, { maxNewTokens: 10 });
    expect(after).toEqual(want);
  });

  it('an error in a verify pass invalidates the cache AND the snapshots like an error in a decode step', async () => {
    const { prompt, answer, at } = LONG;
    const spec = await load();
    install(spec.llm, spec.context, { n: prompt.length, at });
    await generate(spec.llm, prompt, { maxNewTokens: 3 });
    await generate(spec.llm, [...prompt, ...answer.slice(0, 2), 5, 6, 7], { maxNewTokens: 3 });   // a second prompt: reuse makes snapshots
    expect(internals(spec.llm).snapshots.size).toBeGreaterThan(0);
    const real = spec.context.readTensor.bind(spec.context), x = internals(spec.llm);
    let reads = 0;
    install(spec.llm, spec.context, { n: prompt.length, at });
    spec.context.readTensor = async (tensor: any, destination: any) => { if (++reads === 12) throw new Error('device lost'); return real(tensor, destination); };
    await expect(generate(spec.llm, prompt, { maxNewTokens: 60, speculative: lookup })).rejects.toThrow(/device lost/);
    expect(x.cache.tokens).toEqual([]);
    expect(x.snapshots.size).toBe(0); expect(x.held.size).toBe(0);
    expect(x.pending).toBeNull();
    spec.context.readTensor = real;
    install(spec.llm, spec.context, { n: prompt.length, at });
    expect(await generate(spec.llm, prompt, { maxNewTokens: 20, speculative: lookup })).toEqual(answer.slice(0, 20));   // the next prompt is prefilled in full (the states zeroed) and works
  });

  it('an error while the verify graphs are built (inside generate) invalidates the cache and leaves no graph behind', async () => {
    const { prompt, answer, at } = LONG;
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
    const { prompt, at } = LONG;
    const plain = await load({ variant: 'staged-r8-float16' }), spec = await load({ variant: 'staged-r8-float16' });
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    expect(await generate(spec.llm, prompt, { maxNewTokens: 50, speculative: lookup })).toEqual(await generate(plain.llm, prompt, { maxNewTokens: 50 }));
    expect(spec.llm.stats.specReruns).toBeGreaterThan(0);
  });
});

// Option (a'): the second pass of a round that kept fewer rows than it fed dispatches HEAD and the blocks of the linear layers only (the tiny package: layers L L F L L F: HEAD + the blocks of layers 1, 3, 4 = 4 dispatches
// instead of 6), each reading the residual / attention_output the first pass wrote for it (per-layer tensors that are still on the device).
describe("Qwen3.5 speculative decoding: the second pass over the linear layers only (rerun 'linear')", () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  afterEach(() => vi.restoreAllMocks());
  const LINEAR_BLOCKS = [1, 3, 4];   // the blocks whose attention half is a linear layer (layers 1 .. 5: L F L L F)
  const HEAD_AND_LINEAR = 1 + LINEAR_BLOCKS.length;

  /** a model with the verify set of `rows` rows built and a generation of the whole scenario with the given re-run mode (absent = the default) */
  async function run(sc: typeof SHORT, rows: number, rerun?: 'full' | 'linear') {
    const x = await load();
    install(x.llm, x.context, { n: sc.prompt.length, at: sc.at });
    const w = watch(x.llm, x.context);
    await x.llm.prepareSpeculative({ rows });
    const set = internals(x.llm).verifySets.get(rows), writesBefore = x.context.writes.length, dispatchesBefore = x.context.dispatches.length;
    const out = await generate(x.llm, sc.prompt, { maxNewTokens: sc.answer.length, speculative: { method: 'lookup', rows, ...(rerun ? { rerun } : {}) } });
    return { ...x, w, set, out, writesBefore, dispatchesBefore };
  }

  it('the re-run dispatches exactly HEAD + the linear blocks in layer order, each with the inputs the first pass produced for it, the old states, the controls of the kept rows; no full attention block, TAIL or lm_head', async () => {
    const { llm, w, set, out } = await run(LONG, 8, 'linear');
    expect(out).toEqual(LONG.answer);
    const act = set.act, linear = set.blocks.get('linear_attention'), full = set.blocks.get('full_attention');
    expect(w.rounds.map((r) => [r.valid, r.n])).toEqual([[8, 5], [8, 6], [8, 7], [8, 8]]);   // three rounds are re-run, the last one took every row
    expect(llm.stats.specRerun).toBe('linear');
    expect(llm.stats.specReruns).toBe(3);
    expect(llm.stats.specRerunDispatches).toBe(3 * HEAD_AND_LINEAR);
    for (const r of w.rounds) {
      expect(r.pass.length).toBe(N + 2);   // the first pass is always the whole chain
      expect(r.commitSwaps, 'one swap per linear layer per round, none by the re-run').toBe(LINEAR.length);
      if (r.n === r.valid) { expect(r.rerun.length).toBe(0); continue; }
      expect(r.rerun.length).toBe(HEAD_AND_LINEAR);
      expect(r.rerun.map((d: any) => d.graph)).toEqual([set.head.graph, linear.graph, linear.graph, linear.graph]);
      for (const d of r.rerun) for (const g of [full.graph, set.tail.graph, set.lmHead.graph]) expect(d.graph).not.toBe(g);
      expect(r.rerun[0].inputs.hidden_states).toBe(r.pass[0].inputs.hidden_states); expect(r.rerun[0].inputs.hidden_states).toBe(act.hidden);
      LINEAR_BLOCKS.forEach((layer, j) => {   // in the first pass the block of layer L is pass[L], fed with the outputs of pass[L - 1]
        const d = r.rerun[1 + j], first = r.pass[layer], previous = r.pass[layer - 1];
        expect(first.graph).toBe(linear.graph);
        expect(d.inputs.residual, `residual of block ${layer}`).toBe(first.inputs.residual); expect(d.inputs.attention_output).toBe(first.inputs.attention_output);
        expect(d.inputs.residual).toBe(layer === 1 ? previous.outputs.residual : previous.outputs.next_residual);   // what the dispatch before it wrote in the first pass
        expect(d.inputs.attention_output).toBe(layer === 1 ? previous.outputs.attention_output : previous.outputs.next_attention_output);
        expect(d.inputs.residual).toBe(act.residuals[layer - 1]); expect(d.inputs.attention_output).toBe(act.attentionOutputs[layer - 1]);
      });
      LINEAR.forEach((layer, i) => {   // the same inputs (the states before the pass), the same spares as outputs, the controls of the kept rows
        const d = r.rerun[i], first = r.pass[layer];
        expect(d.inputs.conv_state).toBe(first.inputs.conv_state); expect(d.inputs.recurrent_state).toBe(first.inputs.recurrent_state);
        expect(d.outputs.new_conv_state).toBe(first.outputs.new_conv_state); expect(d.outputs.new_recurrent_state).toBe(first.outputs.new_recurrent_state);
        expect(d.inputs.valid_mask).toBe(set.validMask); expect(d.inputs.conv_select).toBe(set.convSelect);
        expect(r.after.get(layer).conv).toBe(d.outputs.new_conv_state); expect(r.after.get(layer).rec).toBe(d.outputs.new_recurrent_state);   // the tensors the re-run wrote are the current states
      });
      // nothing a later re-run dispatch (or the next pass's reading) needs is overwritten: the outputs nobody reads go to the scratch pair
      const written = new Set(r.rerun.flatMap((d: any) => Object.values(d.outputs)));
      for (const t of [...act.residuals, ...act.attentionOutputs, act.hidden]) expect(written.has(t)).toBe(false);
      for (const d of r.rerun) { expect(Object.values(d.inputs)).not.toContain(set.scratch.residual); expect(Object.values(d.inputs)).not.toContain(set.scratch.attention); }
      expect(r.rerun[0].outputs.residual).toBe(set.scratch.residual); expect(r.rerun[0].outputs.attention_output).toBe(set.scratch.attention);
      for (const d of r.rerun.slice(1)) { expect(d.outputs.next_residual).toBe(set.scratch.residual); expect(d.outputs.next_attention_output).toBe(set.scratch.attention); }
      // the full attention layers: no second swap, the staging buffers are those the first pass wrote
      for (const layer of FULL) expect(r.afterStg.get(layer).key).toBe(r.pass[layer].outputs.updated_key);
    }
    expect(set.scratch.residual).not.toBe(set.scratch.attention);
    expect(set.scratch.residual.shape).toEqual([1, 8, 128]);
  });

  it.each<[string, typeof SHORT, number]>([['SHORT, 4 rows', SHORT, 4], ['SHORT, 8 rows', SHORT, 8], ['LONG, 8 rows', LONG, 8]])('the modes give identical results: tokens, cache, stats, every host write, the state tensors; only the re-run dispatches differ (%s)', async (_name, sc, rows) => {
    const full = await run(sc, rows, 'full'), linear = await run(sc, rows, 'linear'), none = await run(sc, rows);
    expect(sc.answer.length).toBeGreaterThan(20);
    for (const other of [full, linear, none]) expect(other.out).toEqual(sc.answer);
    const fs = full.llm.stats, ls = linear.llm.stats;
    expect(fs.specRerun).toBe('full'); expect(ls.specRerun).toBe('linear'); expect(none.llm.stats.specRerun).toBe('linear');   // the default is 'linear'
    expect(fs.specReruns).toBeGreaterThan(0);
    for (const key of ['specRounds', 'specReruns', 'specDrafted', 'specAccepted', 'specPlainSteps', 'tokensPerRound', 'flushes', 'decodeSteps'] as const) expect(ls[key], key).toEqual(fs[key]);
    expect(fs.specRerunDispatches).toBe((fs.specReruns as number) * N);                   // HEAD + 5 blocks
    expect(ls.specRerunDispatches).toBe((ls.specReruns as number) * HEAD_AND_LINEAR);     // HEAD + 3 linear blocks
    expect(none.llm.stats.specRerunDispatches).toBe(ls.specRerunDispatches);
    const a = internals(full.llm), b = internals(linear.llm);
    expect(b.cache.tokens).toEqual(a.cache.tokens);
    expect([b.position, b.base, b.filled]).toEqual([a.position, a.base, a.filled]);
    const ids = (m: Map<number, any>, f: (v: any) => any) => JSON.stringify([...m.entries()].map(([l, v]) => [l, f(v)]));
    expect(ids(b.state, (st) => [st.conv.id, st.rec.id])).toBe(ids(a.state, (st) => [st.conv.id, st.rec.id]));              // the same swaps: the same tensors are current
    expect(ids(b.stateSpare, (st) => [st.conv.id, st.rec.id])).toBe(ids(a.stateSpare, (st) => [st.conv.id, st.rec.id]));
    // (which of the two staging tensors of a full attention layer is current may differ: the full mode swaps them in its re-run too, the linear mode does not run those layers again; both hold the kept rows)
    const pair = (x: any, layer: number) => JSON.stringify([x.stg.get(layer).key.id, x.stgSpare.get(layer).key.id].sort());
    for (const layer of FULL) expect(pair(b, layer)).toBe(pair(a, layer));
    const writes = (x: typeof full) => JSON.stringify(x.context.writes.slice(x.writesBefore).map((w2) => [w2.tensor.id, Array.from(w2.data as any)]));
    expect(writes(linear)).toBe(writes(full));   // the host wrote exactly the same tensors with the same values in the same order
    const count = (x: typeof full) => x.context.dispatches.length - x.dispatchesBefore;
    expect(count(full) - count(linear)).toBe((fs.specReruns as number) * (N - HEAD_AND_LINEAR));   // two dispatches fewer per re-run (the two full attention blocks)
  });

  it('the dispatch counts add up: the linear blocks run in every pass and every re-run, the full attention blocks in the passes only, TAIL / lm_head once per pass', async () => {
    const { llm, set, context, dispatchesBefore } = await run(LONG, 8, 'linear');
    const dispatches = context.dispatches.slice(dispatchesBefore), count = (g: any) => dispatches.filter((d: any) => d.graph === g).length, s = llm.stats, rounds = s.specRounds as number, reruns = s.specReruns as number;
    expect(reruns).toBe(3);
    expect(count(set.head.graph)).toBe(rounds + reruns);
    expect(count(set.blocks.get('linear_attention').graph)).toBe((rounds + reruns) * LINEAR_BLOCKS.length);
    expect(count(set.blocks.get('full_attention').graph)).toBe(rounds * FULL.length);   // not in the re-runs
    expect(count(set.tail.graph)).toBe(rounds); expect(count(set.lmHead.graph)).toBe(rounds);
  });

  it('an error during the re-run invalidates the cache AND the snapshots; the next prompt is prefilled in full and works', async () => {
    const { prompt, answer, at } = LONG;
    const spec = await load(), x = internals(spec.llm);
    install(spec.llm, spec.context, { n: prompt.length, at });
    await generate(spec.llm, prompt, { maxNewTokens: 3 });
    await generate(spec.llm, [...prompt, ...answer.slice(0, 2), 5, 6, 7], { maxNewTokens: 3 });   // a second prompt: reuse makes snapshots
    expect(x.snapshots.size).toBeGreaterThan(0);
    await spec.llm.prepareSpeculative({ rows: 8 });
    const set = x.verifySets.get(8), real = spec.context.dispatch.bind(spec.context);
    let heads = 0;
    spec.context.dispatch = (graph: any, inputs: any, outputs: any) => { if (graph === set.head.graph && ++heads === 2) throw new Error('device lost in the re-run'); return real(graph, inputs, outputs); };   // the 1st HEAD is the first pass of round 1, the 2nd its re-run
    install(spec.llm, spec.context, { n: prompt.length, at });
    await expect(generate(spec.llm, prompt, { maxNewTokens: 60, speculative: { method: 'lookup', rows: 8, rerun: 'linear' } })).rejects.toThrow(/device lost in the re-run/);
    expect(heads).toBe(2);
    expect(x.cache.tokens).toEqual([]);
    expect(x.snapshots.size).toBe(0); expect(x.held.size).toBe(0);
    expect(x.pending).toBeNull();
    spec.context.dispatch = real;
    install(spec.llm, spec.context, { n: prompt.length, at });
    expect(await generate(spec.llm, prompt, { maxNewTokens: 20, speculative: { method: 'lookup', rows: 8, rerun: 'linear' } })).toEqual(answer.slice(0, 20));
  });

  it('abort: the generation ends at a round boundary, the cache holds only fed tokens, no pass is left half committed, the next prompt works', async () => {
    const { prompt, answer, at } = LONG;
    const spec = await load(), fresh = await load();
    install(spec.llm, spec.context, { n: prompt.length, at });
    const controller = new AbortController(), seen: number[] = [];
    for await (const token of spec.llm.generate(prompt, { maxNewTokens: 60, stopTokens: [], temperature: 0, signal: controller.signal, speculative: { method: 'lookup', rerun: 'linear' } })) {
      seen.push(token);
      if (seen.length === 9) controller.abort();
    }
    expect(seen.length).toBeGreaterThanOrEqual(9); expect(seen.length).toBeLessThan(30);
    expect(seen).toEqual(answer.slice(0, seen.length));
    expect(spec.llm.stats.specReruns).toBeGreaterThan(0);
    expect(spec.llm.stats.specRerunDispatches).toBe((spec.llm.stats.specReruns as number) * HEAD_AND_LINEAR);
    const cache = internals(spec.llm).cache.tokens as number[];
    expect(cache).toEqual([...prompt, ...answer].slice(0, cache.length));
    expect(internals(spec.llm).pending).toBeNull();
    const next = [...prompt, ...answer.slice(0, 5), 9, 9, 9];
    install(spec.llm, spec.context, { n: next.length, at: (k) => 100 + (k % 9) });
    install(fresh.llm, fresh.context, { n: next.length, at: (k) => 100 + (k % 9) });
    expect(await generate(spec.llm, next, { maxNewTokens: 10 })).toEqual(await generate(fresh.llm, next, { maxNewTokens: 10 }));
  });

  it('maxNewTokens cuts inside an accepted run and a stop token ends the answer, with the cache a plain loop would have fed (re-runs in the linear mode)', async () => {
    const { prompt, answer, at } = LONG;
    const plain = await load(), spec = await load();
    install(plain.llm, plain.context, { n: prompt.length, at }); install(spec.llm, spec.context, { n: prompt.length, at });
    const linear = { method: 'lookup' as const, rerun: 'linear' as const };
    for (let max = 1; max <= 40; max++) {
      const want = await generate(plain.llm, prompt, { maxNewTokens: max, reuse: false }), got = await generate(spec.llm, prompt, { maxNewTokens: max, reuse: false, speculative: linear });
      expect(got, `max ${max}`).toEqual(want);
      expect(internals(spec.llm).cache.tokens, `max ${max}`).toEqual(internals(plain.llm).cache.tokens);
    }
    for (const position of [5, 10, 14, 22]) {
      const stop = answer[position];
      if (answer.indexOf(stop) !== position) continue;
      const want = await generate(plain.llm, prompt, { maxNewTokens: 60, stopTokens: [stop], reuse: false }), got = await generate(spec.llm, prompt, { maxNewTokens: 60, stopTokens: [stop], reuse: false, speculative: linear });
      expect(got, `stop at ${position}`).toEqual(want);
      expect(internals(spec.llm).cache.tokens).toEqual(internals(plain.llm).cache.tokens);
    }
  });

  it('a following turn after re-runs of the linear mode reuses what was fed; no dispatch ever writes a tensor a snapshot holds', async () => {
    const { prompt, answer, at } = LONG, user = [33, 34, 35];
    const plain = await load(), spec = await load();
    const x = internals(spec.llm), y = internals(plain.llm);
    const turn2 = [...prompt, ...answer.slice(0, 11), ...user];
    for (const m of [plain, spec]) install(m.llm, m.context, { n: prompt.length, at });
    const linear = { method: 'lookup' as const, rerun: 'linear' as const };
    const first = await generate(spec.llm, prompt, { maxNewTokens: 12, speculative: linear }), want = await generate(plain.llm, prompt, { maxNewTokens: 12 });
    expect(first).toEqual(want); expect(spec.llm.stats.specReruns).toBeGreaterThan(0);
    for (const m of [plain, spec]) install(m.llm, m.context, { n: turn2.length, at: (k) => answer[k + 11] ?? 200 + (k % 7) });
    const second = await generate(spec.llm, turn2, { maxNewTokens: 14, speculative: linear }), wantSecond = await generate(plain.llm, turn2, { maxNewTokens: 14 });
    expect(second).toEqual(wantSecond);
    expect(x.reuseInfo).toEqual(y.reuseInfo);
    expect([...x.snapshots.keys()].sort()).toEqual([...y.snapshots.keys()].sort());
    const frozen = new Set<any>([...x.snapshots.values()].flatMap((snap: any) => [...snap.values()].flatMap((st: any) => [st.conv, st.rec])));
    const before = spec.context.dispatches.length;
    const regen = await generate(spec.llm, turn2, { maxNewTokens: 6, speculative: linear }), wantRegen = await generate(plain.llm, turn2, { maxNewTokens: 6 });
    expect(regen).toEqual(wantRegen); expect(x.reuseInfo).toEqual(y.reuseInfo);
    for (const d of spec.context.dispatches.slice(before)) for (const t of Object.values(d.outputs)) expect(frozen.has(t)).toBe(false);
  });

  it('an unknown mode falls back to linear, the default (with a note); without the option there are no re-run stats at all', async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {});
    const { prompt, answer, at } = SHORT;
    const m = await load();
    install(m.llm, m.context, { n: prompt.length, at });
    expect(await generate(m.llm, prompt, { maxNewTokens: answer.length, speculative: { method: 'lookup', rows: 4, rerun: 'partial' as any } })).toEqual(answer);
    expect(m.llm.stats.specRerun).toBe('linear');
    expect(m.llm.stats.specRerunDispatches).toBe((m.llm.stats.specReruns as number) * HEAD_AND_LINEAR);
    expect(info).toHaveBeenCalledWith(expect.stringContaining("unknown rerun mode 'partial'"));
    install(m.llm, m.context, { n: prompt.length, at });
    await generate(m.llm, prompt, { maxNewTokens: 10 });
    expect(m.llm.stats.specRerun).toBeUndefined(); expect(m.llm.stats.specRerunDispatches).toBeUndefined();
  });
});

describe('Qwen3.5 speculative decoding with sampling: the sampler is consumed like plain decoding', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  afterEach(() => vi.restoreAllMocks());
  const seeded = (seed: number) => { let s = seed >>> 0; return () => { s = (Math.imul(s ^ (s >>> 15), 2246822507) + 3266489917) >>> 0; return (s >>> 8) / 2 ** 24; }; };
  const { prompt, answer, at } = LONG;
  // top token at 5, two more likely tokens: with temperature 0.7 the draws differ from the top token now and then
  const extra = (k: number) => ({ [(at(k) + 1) % V]: 4, [(at(k) + 2) % V]: 3.2 });

  it.each([{}, { presencePenalty: 1.5 }])('the same draws with and without the draft, the presence penalty goes through the shared sample hook (%j)', async (penalty) => {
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

describe('Qwen3.5 speculative decoding is ignored where it does not apply', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  afterEach(() => vi.restoreAllMocks());
  const { prompt } = LONG;
  const ignored = async (llm: Qwen35LLM, context: MockContext, note: RegExp) => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {});
    info.mockClear();   // the same spy serves every call of one test
    context.onRead = (t, destination) => { if (t.shape[t.shape.length - 1] === VP) { destination.fill(0); destination[7] = 5; } };
    const plain = await generate(llm, prompt.slice(0, 40), { maxNewTokens: 12 }), speculative = await generate(llm, prompt.slice(0, 40), { maxNewTokens: 12, speculative: lookup });
    expect(speculative).toEqual(plain);
    expect(llm.stats.specActive).toBe(false);
    expect(llm.stats.specNote).toMatch(note);
    expect(info.mock.calls.flat().filter((l) => /speculative decoding\] ignored/.test(String(l))).length).toBe(1);   // one console line per generation that asked
    expect(llm.stats.specRounds).toBeUndefined(); expect(llm.stats.specReruns).toBeUndefined();
    expect(internals(llm).verifySets.size).toBe(0);
  };

  it('onehot / scatter protocols: the package has verify graphs for staged variants only', async () => {
    for (const variant of ['onehot-float32', 'tensorScatter-float32', 'scatterND-float32']) {
      const { llm, context } = await load({ variant });
      expect(llm.speculativeSupport()).toEqual({ supported: false, rows: [], reason: expect.stringMatching(/staged KV protocol/) });
      await ignored(llm, context, /staged KV protocol/);
    }
  });

  it('a package without verify graphs, a variant whose staging buffer is smaller than every verify row count, a plan without the Qwen3.5 block kinds', async () => {
    const none = await load({}, sourceOf(tinyDir, 'q1', { plan: (plan) => { delete plan.speculative; for (const g of Object.values<any>(plan.graphs)) delete g.verify; } }));
    expect(none.llm.speculativeSupport()).toEqual({ supported: false, rows: [], reason: expect.stringMatching(/no verify graphs/) });
    await ignored(none.llm, none.context, /no verify graphs/);
    const small = await load({}, sourceOf(tinyDir, 'q2', { plan: (plan) => { for (const g of Object.values<any>(plan.graphs)) if (g.verify) for (const L of Object.keys(g.verify)) g.verify[L] = { 16: g.verify[L]['8'] }; } }));   // verify rows 16 > 8 staging rows
    expect(small.llm.speculativeSupport().supported).toBe(false);
    await ignored(small.llm, small.context, /no verify graphs at max length 128/);
    const kinds = await load({}, sourceOf(tinyDir, 'q3', { plan: (plan) => { for (const g of Object.values<any>(plan.graphs)) if (g.verify) for (const f of Object.values<any>(g.verify['128'])) delete f.blocks.linear_attention; } }));
    expect(kinds.llm.speculativeSupport().supported).toBe(false);
    await ignored(kinds.llm, kinds.context, /no verify graphs at max length 128/);
  });

  it('sliding window (ring) caches are refused with their reason', async () => {
    const { llm } = await load({}, sourceOf(tinyDir, 'q4', { plan: (plan) => { plan.profile.sliding_cache = 'window'; plan.profile.sliding_ring = 32; } }));
    expect(llm.speculativeSupport()).toEqual({ supported: false, rows: [], reason: expect.stringMatching(/sliding window caches/) });
    expect(await llm.prepareSpeculative()).toEqual({ supported: false, reason: expect.stringMatching(/sliding window/), cached: false, buildMs: 0, graphs: [] });
  });

  it('the support report of the tiny package; the option is not part of the recommended options; the plan carries the linear core and the controls', async () => {
    const { llm } = await load();
    expect(llm.speculativeSupport()).toEqual({ supported: true, rows: [4, 8] });
    expect(llm.pkg.plan.speculative).toMatchObject({ method: 'lookup', verify_rows: [4, 8], linear_core: { 4: 'unrolled', 8: 'chunk' } });
    expect(llm.pkg.plan.speculative!.controls!.valid_mask).toMatchObject({ shape: [1, 1, 'rows', 1], dtype: 'float16' });
    expect(llm.pkg.plan.speculative!.controls!.conv_select).toMatchObject({ shape: [1, 3, 'rows + 3', 1], dtype: 'float16' });
    expect(llm.pkg.plan.recommended).not.toHaveProperty('speculative');
    const float16 = await load({ variant: 'staged-r8-float16' });
    expect(float16.llm.speculativeSupport()).toEqual({ supported: true, rows: [4, 8] });
  });

  it('option off (undefined or false) is exactly the plain path: same dispatches, no verify graph built, no speculative stats', async () => {
    const { prompt: p, answer, at } = LONG;
    const results = [];
    for (const speculative of [undefined, false] as const) {
      const { llm, context } = await load();
      install(llm, context, { n: p.length, at });
      const out = await generate(llm, p, { maxNewTokens: 30, ...(speculative === undefined ? {} : { speculative }) });
      expect(internals(llm).verifySets.size).toBe(0);
      expect(llm.stats.specActive).toBeUndefined(); expect(llm.stats.specRounds).toBeUndefined(); expect(llm.stats.specReruns).toBeUndefined(); expect(llm.stats.tokensPerRound).toBeUndefined();
      expect((llm.stats.steps as any[]).some((s) => s.tokens !== undefined)).toBe(false);
      results.push({ out, dispatches: context.dispatches.length, built: llm.stats.graphBuilds.map((g) => g.label) });
      expect(out).toEqual(answer.slice(0, 30));
    }
    expect(results[1]).toEqual(results[0]);
    expect(results[0].built.some((l: string) => /speculative/.test(l))).toBe(false);
  });
});

describe('Qwen3.5 verify chain', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  const { prompt, at } = LONG;

  /** a loaded model with the prompt prefilled (one token generated: no decode step ran) and the verify set of `rows` built */
  async function ready(options: LoadOptions = {}, rows = 8) {
    const x = await load(options);
    install(x.llm, x.context, { n: prompt.length, at });
    await generate(x.llm, prompt, { maxNewTokens: 1 });
    await x.llm.prepareSpeculative({ rows });
    const state = internals(x.llm), set = state.verifySets.get(rows);
    // pass(): the dispatches of the pass: the verify chain, preceded by the flush graphs of a partial flush when the staging buffer had no room (two more: the full attention layers)
    return { ...x, state, set, pass: async (token: number, draft: number[]) => { const before = x.context.dispatches.length; await state.verifyPass(set, token, draft); return x.context.dispatches.slice(before); } };
  }
  const chainOf = (dispatches: any[]) => dispatches.slice(-(N + 2));

  it('dispatches HEAD, one block per layer with the graph of its kind in layer order, TAIL, lm_head (N + 2 in all; 34 for the 32 layers of the 4B)', async () => {
    const { state, set, pass } = await ready();
    const chain = await pass(5, [6, 7, 8]);
    expect(chain.length).toBe(N + 2);
    expect(chain[0].graph).toBe(set.head.graph);
    for (let layer = 0; layer < N - 1; layer++) expect(chain[1 + layer].graph, `block ${layer}`).toBe(set.blocks.get(state.kinds[layer + 1]).graph);
    expect(chain[N].graph).toBe(set.tail.graph);
    expect(chain[N + 1].graph).toBe(set.lmHead.graph);
    expect([...set.blocks.keys()].sort()).toEqual(['full_attention', 'linear_attention']);
    expect(chain.slice(1, N).map((d: any) => d.graph === set.blocks.get('linear_attention').graph ? 'L' : 'F').join('')).toBe('LFLLF');   // the attention halves of layers 1 .. 5: linear, full, linear, linear, full
    expect(set.head.name).toMatch(/verify_head/); expect(set.tail.name).toMatch(/verify_tail/); expect(set.lmHead.name).toMatch(/verify_lm_head/);
    expect(set.blocks.get('linear_attention').name).toMatch(/verify_block_linear_attention/);
    // none of the graphs is a decode / prefill graph
    expect(new Set([set.head.graph, ...[...set.blocks.values()].map((b: any) => b.graph), set.tail.graph, set.lmHead.graph]).size).toBe(5);
  });

  it('binds C-row activations, the [R, C] selectors, the controls and the verify logits; HEAD takes the controls too; the full attention layers take no controls', async () => {
    const { state, set, pass } = await ready();
    const chain = await pass(5, [6, 7]);
    const a = set.act, P = state.P, R = state.R;
    expect(chain[0].inputs.hidden_states.shape).toEqual([1, 8, 128]);
    expect(chain[0].inputs.valid_mask).toBe(set.validMask); expect(chain[0].inputs.conv_select).toBe(set.convSelect);   // layer 0 is linear: HEAD takes the controls
    expect(set.validMask.shape).toEqual([1, 1, 8, 1]); expect(set.convSelect.shape).toEqual([1, 3, 11, 1]);
    expect(set.validMask.dataType).toBe('float16'); expect(set.convSelect.dataType).toBe('float16');
    for (const layer of LINEAR) { const d = chain[layer]; expect(d.inputs.valid_mask).toBe(set.validMask); expect(d.inputs.conv_select).toBe(set.convSelect); expect('conv_perm' in d.inputs).toBe(false); }
    for (const layer of FULL) {
      const d = chain[layer];
      expect('valid_mask' in d.inputs).toBe(false); expect('conv_select' in d.inputs).toBe(false);
      expect(d.inputs.staging_row_selector).toBe(set.sel.select); expect(d.inputs.staging_rows_to_keep).toBe(set.sel.keep);
      expect(d.inputs.attention_mask).toBe(a.mask); expect(d.inputs.rope_cos).toBe(a.ropeCos); expect(d.inputs.rope_sin).toBe(a.ropeSin);
      expect(d.inputs.past_key).toBe(state.kv.get(layer).key);
    }
    expect(set.sel.select.shape).toEqual([1, 1, R, 8]); expect(set.sel.keep.shape).toEqual([1, 1, R, 1]);
    expect(a.mask.shape).toEqual([1, 1, 8, P + R]);
    expect(a.ropeCos.shape).toEqual([1, 1, 8, 32]);
    expect(set.logits.shape).toEqual([1, 8, VP]); expect(set.logits.readable).toBe(true);
    expect(chain[N + 1].outputs.logits).toBe(set.logits);
    expect(chain[N].outputs.final_hidden_states.shape).toEqual([1, 8, 128]);   // the tail keeps ALL rows
    // none of the verify tensors is the decode activation set
    expect(a.hidden).not.toBe(state.dec.hidden); expect(a.residuals[0]).not.toBe(state.dec.residuals[0]); expect(set.validMask).not.toBe(state.prefillSets.get(16).validMask);
  });

  it('the states are READ from the current tensors and WRITTEN to the spare ones, nothing is swapped by the pass; the staging buffers alternate as in a decode step', async () => {
    const { state, set, pass } = await ready();
    const before = new Map<number, any>([...state.state.entries()].map(([l, st]: any) => [l, { conv: st.conv, rec: st.rec }])), spare = new Map<number, any>([...state.stateSpare.entries()].map(([l, st]: any) => [l, { conv: st.conv, rec: st.rec }]));
    const stgBefore = state.stg.get(2).key;
    const chain = chainOf(await pass(5, [6, 7, 8]));
    for (const layer of LINEAR) {
      expect(chain[layer].inputs.conv_state).toBe(before.get(layer).conv); expect(chain[layer].inputs.recurrent_state).toBe(before.get(layer).rec);
      expect(chain[layer].outputs.new_conv_state).toBe(spare.get(layer).conv); expect(chain[layer].outputs.new_recurrent_state).toBe(spare.get(layer).rec);
      expect(state.state.get(layer).conv).toBe(before.get(layer).conv);   // not swapped: commitVerify does that
    }
    for (const layer of FULL) expect(chain[layer].inputs.staging_key).not.toBe(chain[layer].outputs.updated_key);   // never in place
    expect(state.stg.get(2).key).toBe(chain[2].outputs.updated_key); expect(state.stg.get(2).key).not.toBe(stgBefore);
    expect(set.rows).toBe(8);
  });

  it.each([['staged-r8-float32', 4], ['staged-r8-float32', 8], ['staged-r8-float16', 4], ['staged-r8-float16', 8]] as const)('%s, %i rows: every input of every verify graph is bound with the shape and type the graph declares (the mock validates each dispatch); every built graph is dispatched', async (variant, rows) => {
    const { set, context, state, pass } = await ready({ variant }, rows);
    for (const draft of [[], [6], Array.from({ length: rows - 1 }, (_, i) => 6 + i)]) {
      const all = await pass(5, draft), chain = chainOf(all);
      expect(chain.length).toBe(N + 2);
      expect((all.length - (N + 2)) % 2).toBe(0);   // nothing but whole partial flushes in front of the chain
      state.commitVerify([5]);   // one row kept (a re-run unless the pass had one row): the next pass finds the staging buffer partly filled
    }
    const used = new Set(context.dispatches.map((d: any) => d.graph));
    for (const built of [set.head, ...set.blocks.values(), set.tail, set.lmHead]) expect(used.has(built.graph), built.name).toBe(true);
    expect(set.rows).toBe(rows);
    expect(state.stats.specReruns).toBe(2);   // the passes with a draft needed one; the one of a single row did not
  });

  it('a pass that does not fit is refused: more rows than the graph has, more than the cache can take; commit without a pass or with too many rows is refused', async () => {
    const { state, set } = await ready({}, 4);
    await expect(state.verifyPass(set, 5, [1, 2, 3, 4])).rejects.toThrow(/does not fit the verify graphs of 4 rows/);
    expect(() => state.commitVerify([5])).toThrow(/without a verify pass/);
    await state.verifyPass(set, 5, [1, 2]);
    expect(() => state.commitVerify([5, 1, 2, 3])).toThrow(/cannot commit 4 rows of a pass of 3 rows/);
    expect(() => state.commitVerify([])).toThrow(/cannot commit 0 rows/);
    state.commitVerify([5, 1, 2]);
    state.position = state.P - 2;
    await expect(state.verifyPass(set, 5, [1, 2, 3])).rejects.toThrow(/no room/);
  });

  it('an uncommitted pass is dropped by the next prefill or step', async () => {
    const { state, set, llm, context } = await ready({}, 4);
    await state.verifyPass(set, 5, [1, 2]);
    expect(state.pending).not.toBeNull();
    install(llm, context, { n: prompt.length, at });
    await generate(llm, prompt, { maxNewTokens: 2 });   // a new generation: the prefill drops it
    expect(state.pending).toBeNull();
  });
});

describe('Qwen3.5 verify inputs recomputed from the protocol functions and the weight files', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  const F16: any = (globalThis as any).Float16Array;
  const part = (role: string, name: string) => {
    const file = manifest.files.find((f: any) => f.role === role && f.tensors.some((t: any) => t.name === name)), entry = file.tensors.find((t: any) => t.name === name);
    const b = readFileSync(new URL(`weights/${file.file}`, tinyDir));
    return { bytes: new Uint8Array(b.buffer.slice(b.byteOffset + entry.offset, b.byteOffset + entry.offset + entry.bytes)), shape: entry.shape as number[] };
  };
  const half = (b: Uint8Array) => new F16(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  const embed = part('embedding', 'lm_head_weight'), embedScale = half(part('embedding', 'lm_head_scale').bytes);
  const asHalf = (d: ArrayBufferView) => Array.from(new F16(d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength)), Number);
  const rowOf = (token: number) => {
    const hidden = embed.shape[1], scale = embedScale[token] * modelSpec.embed_scale, out = new F16(hidden);
    for (let i = 0; i < hidden; i++) out[i] = new Int8Array(embed.bytes.buffer, embed.bytes.byteOffset, embed.bytes.byteLength)[token * hidden + i] * scale;
    return Array.from(out as ArrayLike<number>, Number);
  };

  it('hidden rows (embedding * scale), rope, masks, selectors and controls of every pass and of every re-run; padding rows repeat the last real row; partial flushes move exactly the filled rows', async () => {
    const { prompt, answer, at } = LONG;
    for (const rows of [8, 4]) {
      const { llm, context } = await load();
      install(llm, context, { n: prompt.length, at });
      await llm.prepareSpeculative({ rows });
      const x = internals(llm), set = x.verifySets.get(rows), a = set.act, P = x.P, R = x.R, C = rows, type = layerTypesOf(modelSpec)[0];
      const passes: { token: number; draft: number[]; position: number; base: number; filled: number; delta: number; from: number; to: number; commitTo: number; n: number }[] = [], problems: string[] = [];
      const pass = x.verifyPass.bind(x), flush = x.flush.bind(x), commit = x.commitVerify.bind(x);
      x.verifyPass = async (s: any, token: number, draft: number[], rerun?: string) => {
        const entry = { token, draft, position: x.position, base: x.base, filled: x.filled, delta: x.ropeDelta, from: context.writes.length, to: 0, commitTo: 0, n: 0 };
        if (x.base + x.filled !== x.position) problems.push(`base + filled != position before a pass (${x.base} + ${x.filled} vs ${x.position})`);
        const out = await pass(s, token, draft, rerun);
        entry.to = context.writes.length; passes.push(entry);
        return out;
      };
      x.commitVerify = (fed: number[]) => { commit(fed); const e = passes[passes.length - 1]; e.commitTo = context.writes.length; e.n = fed.length; };
      x.flush = (count?: number) => {   // the selectors of the flush: the first `count` staging rows only
        const base = x.base, from = context.writes.length, c = count ?? R;
        flush(count);
        const sel = x.flushSel, want = flushSelectors(P, R, base, false, c);
        const written = (t: any) => context.writes.slice(from).filter((w) => w.tensor === t).map((w) => asHalf(w.data));
        if (JSON.stringify(written(sel.keep)) !== JSON.stringify([asHalf(want.rowsToKeep)]) || JSON.stringify(written(sel.select)) !== JSON.stringify([asHalf(want.rowSelector)])) problems.push(`flush(${c}) at base ${base} wrote other selectors`);
        if (x.base !== base + c) problems.push(`flush(${c}) moved the base from ${base} to ${x.base}`);
        return undefined;
      };
      expect(await generate(llm, prompt, { maxNewTokens: answer.length, speculative: { ...lookup, rows } })).toEqual(answer);
      expect(problems).toEqual([]);
      expect(passes.length).toBeGreaterThanOrEqual(4);
      if (rows === 8) expect(passes.some((p) => p.filled + 1 + p.draft.length > R)).toBe(true);   // a partial flush happened in front of a pass
      for (const p of passes) {
        const valid = 1 + p.draft.length, tokens = [p.token, ...p.draft];
        let { base, filled } = p;
        if (filled + valid > R) { base += filled; filled = 0; }
        const one = (tensor: any, from = p.from, to = p.to) => { const list = context.writes.slice(from, to).filter((w) => w.tensor === tensor); expect(list.length).toBe(1); return list[0].data; };
        const hidden = asHalf(one(a.hidden)), width = modelSpec.hidden;
        for (let i = 0; i < C; i++) expect(hidden.slice(i * width, (i + 1) * width)).toEqual(rowOf(tokens[Math.min(i, valid - 1)]));
        const rope = verifyRopeTables(modelSpec, p.position + p.delta, valid, C), masks = verifyMasks(modelSpec, P, R, C, base, filled, valid), sel = verifySelectors(R, C, filled, valid), controls = verifyControls(C, valid);
        expect(asHalf(one(a.ropeCos))).toEqual(asHalf(rope[type].cos)); expect(asHalf(one(a.ropeSin))).toEqual(asHalf(rope[type].sin));
        expect(asHalf(one(a.mask))).toEqual(asHalf(masks[type]));
        expect(asHalf(one(set.sel.keep))).toEqual(asHalf(sel.rowsToKeep)); expect(asHalf(one(set.sel.select))).toEqual(asHalf(sel.rowSelector));
        expect(asHalf(one(set.validMask))).toEqual(asHalf(controls.validMask)); expect(asHalf(one(set.convSelect))).toEqual(asHalf(controls.convSelect));
        // the re-run writes only the controls of the first n rows (everything else is still on the device from the pass)
        const rerun = context.writes.slice(p.to, p.commitTo);
        if (p.n < valid) {
          const again = verifyControls(C, p.n);
          expect(rerun.map((w) => w.tensor)).toEqual([set.validMask, set.convSelect]);
          expect(asHalf(rerun[0].data)).toEqual(asHalf(again.validMask)); expect(asHalf(rerun[1].data)).toEqual(asHalf(again.convSelect));
          expect(asHalf(rerun[0].data).filter((v) => v === 1).length).toBe(p.n);
        } else expect(rerun.length).toBe(0);
      }
      expect(x.base + x.filled).toBe(x.position);
    }
  });
});

describe('Qwen3.5 speculative decoding: rows use the rope position of a decode step, also after a picture (rope delta)', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  afterEach(() => vi.restoreAllMocks());
  const fakeImage = (grid: [number, number]): PreparedImage => {
    const patches = new (globalThis as any).Float16Array(grid[0] * grid[1] * 384);
    for (let i = 0; i < patches.length; i++) patches[i] = Math.sin(i) * 0.5;
    return { patches, grid, tokens: (grid[0] * grid[1]) / 4, width: grid[1] * 8, height: grid[0] * 8 };
  };
  const loadVision = (options: LoadOptions = {}) => load({ vision: { grids: [[4, 4]] }, ...options });
  const imageOptions = { images: [fakeImage([4, 4])] };
  // a picture (4 image tokens), then text; the answer copies text that follows the picture, so there are rounds with a non-zero rope delta
  const { prompt: text, answer, at } = scenario([1, 2, 3, 2], 36, 777);
  const withImage = [...text.slice(0, 4), START, PAD, END, ...text.slice(4)];   // PAD expands to 4 tokens
  const expanded = [...text.slice(0, 4), START, PAD, PAD, PAD, PAD, END, ...text.slice(4)];

  it('the rope tables of the rows are those of the decode steps of the same positions (non-zero rope delta); the answer is the plain answer', async () => {
    const plain = await loadVision(), spec = await loadVision();
    install(plain.llm, plain.context, { n: expanded.length, at }); install(spec.llm, spec.context, { n: expanded.length, at });
    const want = await generate(plain.llm, withImage, { maxNewTokens: answer.length, ...imageOptions });
    const x = internals(spec.llm), y = internals(plain.llm);
    expect(y.ropeDelta).not.toBe(0);
    // the cos tables the plain run wrote for its decode steps, by position
    const cosByPosition = new Map<number, number[]>();
    plain.context.writes.filter((w) => w.tensor === y.dec.ropeCos).forEach((w, i) => cosByPosition.set(expanded.length + i, Array.from(new (globalThis as any).Float16Array(w.data.buffer, w.data.byteOffset, w.data.byteLength / 2), Number)));
    expect(cosByPosition.size).toBe(answer.length - 1);
    const delta = y.ropeDelta, passes: { position: number; valid: number; write: number[]; C: number }[] = [];
    await spec.llm.prepareSpeculative({ rows: 8 });
    const set = x.verifySets.get(8), pass = x.verifyPass.bind(x);
    x.verifyPass = async (s: any, token: number, draft: number[]) => {
      const position = x.position, from = spec.context.writes.length, out = await pass(s, token, draft);
      const w = spec.context.writes.slice(from).find((q) => q.tensor === set.act.ropeCos) as any;
      passes.push({ position, valid: 1 + draft.length, C: 8, write: Array.from(new (globalThis as any).Float16Array(w.data.buffer, w.data.byteOffset, w.data.byteLength / 2), Number) });
      return out;
    };
    const got = await generate(spec.llm, withImage, { maxNewTokens: answer.length, speculative: lookup, ...imageOptions });
    expect(x.ropeDelta).toBe(delta);
    expect(got).toEqual(want);
    expect(spec.llm.stats.specRounds).toBeGreaterThan(2);
    expect(spec.llm.stats.specReruns).toBeGreaterThan(0);
    for (const p of passes) {
      const width = 32;
      for (let i = 0; i < p.valid; i++) {
        const expected = cosByPosition.get(p.position + i);
        if (expected) expect(p.write.slice(i * width, (i + 1) * width), `row ${i} of the pass at ${p.position}`).toEqual(expected);   // the decode step of that position wrote this table
      }
      const direct = Array.from(verifyRopeTables(modelSpec, p.position + delta, p.valid, p.C).full_attention.cos as ArrayLike<number>);
      expect(p.write).toEqual(direct);
      // and it is the table of position + delta + i, not of position + i
      const unshifted = Array.from(ropeTables(modelSpec, [p.position], 1, 0).full_attention.cos as ArrayLike<number>);
      expect(p.write.slice(0, 32)).not.toEqual(unshifted);
    }
    expect(passes.length).toBe(spec.llm.stats.specRounds);
  });

  it('a prompt with a picture: the placeholders are never drafted, a text copy after it still is; no draft contains a placeholder id', async () => {
    const { llm, context } = await loadVision();
    install(llm, context, { n: expanded.length, at });
    const x = internals(llm), drafts: number[][] = [], pass = x.verifyPass.bind(x);
    x.verifyPass = async (s: any, token: number, draft: number[]) => { drafts.push(draft); return pass(s, token, draft); };
    expect(await generate(llm, withImage, { maxNewTokens: answer.length, speculative: lookup, ...imageOptions })).toEqual(answer);
    expect(llm.stats.specRounds).toBeGreaterThan(2);
    expect(drafts.flat().some((t) => [START, END, PAD].includes(t))).toBe(false);
    expect([...x.placeholders()].sort((p, q) => p - q)).toEqual([START, END, PAD, VIDEO]);   // image, video, vision start / end of the model
  });

  it('without the guard a repeated placeholder run and the markers are proposed (and always rejected); with it no pass is wasted on them', async () => {
    // the answer starts with the first three prompt tokens: the lookup finds them in front of "START PAD PAD PAD PAD END ..." and, unguarded, drafts the picture
    const t = text.slice(0, 3), pr = [...t, START, PAD, END, 12, 13, 14, 15, 16];
    const ex = [...t, START, PAD, PAD, PAD, PAD, END, 12, 13, 14, 15, 16], script = (k: number) => [...t, 270, 271, 272, 273, 274, 275, 276, 277][k] ?? 278 + (k % 5);
    const run = async (guard: boolean) => {
      const { llm, context } = await loadVision();
      install(llm, context, { n: ex.length, at: script });
      const x = internals(llm), drafts: number[][] = [], pass = x.verifyPass.bind(x);
      if (!guard) x.placeholders = () => new Set();
      x.verifyPass = async (s: any, token: number, draft: number[]) => { drafts.push(draft); return pass(s, token, draft); };
      const out = await generate(llm, pr, { maxNewTokens: 8, speculative: lookup, ...imageOptions });
      return { out, drafts, rounds: llm.stats.specRounds, plain: llm.stats.specPlainSteps };
    };
    const guarded = await run(true), unguarded = await run(false);
    expect(guarded.out).toEqual(unguarded.out);   // the answer is the same either way
    expect(unguarded.drafts.length).toBeGreaterThan(0);
    expect(unguarded.drafts[0]).toContain(START);   // the first draft of the unguarded index is the marker and the picture
    expect(guarded.drafts).toEqual([]);              // nothing worth a pass: plain steps
    expect(guarded.rounds).toBe(0);
    expect(guarded.plain).toBe(7);
  });
});

describe('Qwen3.5 speculative decoding and KV reuse: the states a turn leaves are the ones the next turn continues from, snapshots stay frozen', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  afterEach(() => vi.restoreAllMocks());
  const { prompt, at } = LONG;

  /** the dispatches must never write a tensor that a snapshot holds */
  function guardFrozen(llm: Qwen35LLM, context: MockContext) {
    const x = internals(llm), dispatch = context.dispatch.bind(context);
    context.dispatch = (graph: any, inputs: any, outputs: any) => {
      const frozen = new Set<any>();
      for (const st of x.held) { frozen.add(st.conv); frozen.add(st.rec); }
      for (const [name, tensor] of Object.entries(outputs)) if (frozen.has(tensor)) throw new Error(`a dispatch of ${graph?.name ?? ''} writes '${name}' into a tensor of a snapshot`);
      return dispatch(graph, inputs, outputs);
    };
  }

  it('the next turn reuses exactly what was fed (as after a plain answer) and continues from the committed states; the snapshot of the continuation is the end state of the speculative turn', async () => {
    const plain = await load(), spec = await load();
    const turns = async (m: { llm: Qwen35LLM; context: MockContext }, speculative: boolean) => {
      guardFrozen(m.llm, m.context);
      const opt = speculative ? { speculative: lookup } : {};
      install(m.llm, m.context, { n: prompt.length, at });
      const first = await generate(m.llm, prompt, { maxNewTokens: 30, ...opt });
      const x = internals(m.llm), ended = new Map<number, any>([...x.state.entries()]);
      const next = [...prompt, ...first.slice(0, -1), ...prompt.slice(0, 4), 7, 8];   // the conversation continues: the answer as fed, then a new user turn that repeats text
      const script = { n: next.length, at: (k: number) => (k < 12 ? prompt[2 + k] : 200 + (k % 5)) };
      install(m.llm, m.context, script);
      const zeroBefore = m.context.writes.length;
      const second = await generate(m.llm, next, { maxNewTokens: 24, ...opt });
      const stats = { cached: m.llm.stats.cachedTokens, reused: m.llm.stats.reusedTokens, prefilled: m.llm.stats.prefillTokens };
      const resets = m.context.writes.slice(zeroBefore).filter((w) => [...x.state.values(), ...x.stateSpare.values()].some((s: any) => s.conv === w.tensor || s.rec === w.tensor) && asZeros(w.data)).length;
      const cut = prompt.length + first.length - 1, snap = x.snapshots.get(cut);
      return { first, second, stats, cache: x.cache.tokens, resets, ended, snap, keys: [...x.snapshots.keys()].sort((p, q) => p - q), cut, next };
    };
    const a = await turns(plain, false), b = await turns(spec, true);
    expect(b.first).toEqual(a.first);
    expect(b.second).toEqual(a.second);
    expect(b.stats).toEqual(a.stats);
    expect(a.stats.reused).toBe(prompt.length + a.first.length - 1);   // the whole answer except its last token was reused
    expect(b.cache).toEqual(a.cache);
    expect(b.resets).toBe(0); expect(a.resets).toBe(0);               // a continuation does not zero the states
    expect(b.keys).toEqual(a.keys);                                   // the same snapshot positions as without the option
    for (const m of [a, b]) {                                         // the snapshot at the start of the suffix holds the tensors that were current when the first turn ended
      expect(m.snap).toBeDefined();
      for (const [layer, st] of m.ended) { expect(m.snap.get(layer)).toBe(st); }
    }
  });

  it('regenerate and edit after a speculative turn restore the snapshots exactly as after a plain turn (same reuse numbers, same tokens, no snapshot tensor is ever written)', async () => {
    const plain = await load(), spec = await load();
    const session = async (m: { llm: Qwen35LLM; context: MockContext }, speculative: boolean) => {
      guardFrozen(m.llm, m.context);
      const opt = speculative ? { speculative: lookup } : {}, x = internals(m.llm);
      install(m.llm, m.context, { n: prompt.length, at });
      const first = await generate(m.llm, prompt, { maxNewTokens: 30, ...opt });
      const user2 = [...prompt.slice(2, 6), 7, 8], conversation = [...prompt, ...first.slice(0, -1), ...user2];
      const script = (n: number) => ({ n, at: (k: number) => (k < 8 ? prompt[4 + k] : 200 + (k % 5)) });
      const results: { out: number[]; stats: any; cache: number[]; keys: number[] }[] = [];
      const turn = async (tokens: number[], label: string) => {
        install(m.llm, m.context, script(tokens.length));
        const out = await generate(m.llm, tokens, { maxNewTokens: 20, ...opt });
        results.push({ out, stats: { label, cached: m.llm.stats.cachedTokens, reused: m.llm.stats.reusedTokens, prefilled: m.llm.stats.prefillTokens }, cache: [...x.cache.tokens], keys: [...x.snapshots.keys()].sort((p, q) => p - q) });
      };
      await turn(conversation, 'second');                                     // a continuation
      await turn(conversation, 'regenerate');                                 // the same prompt again: the snapshot before the last chunk
      await turn([...conversation.slice(0, -3), 9, 9, 9], 'edit last');       // the last message edited
      await turn([...prompt.slice(0, 20), 5, 5, 5, 5], 'edit early');         // an edit inside the first answer's prompt: a snapshot of the first turn or nothing
      await turn(conversation, 'back');                                       // and back again
      return { first, results };
    };
    const a = await session(plain, false), b = await session(spec, true);
    expect(b.first).toEqual(a.first);
    expect(b.results.map((r) => r.stats)).toEqual(a.results.map((r) => r.stats));
    expect(b.results.map((r) => r.out)).toEqual(a.results.map((r) => r.out));
    expect(b.results.map((r) => r.cache)).toEqual(a.results.map((r) => r.cache));
    expect(b.results.map((r) => r.keys)).toEqual(a.results.map((r) => r.keys));
    expect(a.results[1].stats.reused).toBeGreaterThan(0);                    // the regenerate really reused something (the snapshot)
    expect(a.results[1].stats.reused).toBeLessThan(a.results[1].cache.length);
    expect(spec.llm.stats.specRounds).toBeGreaterThan(0);
  });

  it('a picture turn followed by a text turn with the option on: reuse of the earlier turn (the picture needs no pixels again), the rows keep the rope delta', async () => {
    const fake = (grid: [number, number]): PreparedImage => {
      const patches = new (globalThis as any).Float16Array(grid[0] * grid[1] * 384);
      for (let i = 0; i < patches.length; i++) patches[i] = Math.cos(i) * 0.5;
      return { patches, grid, tokens: (grid[0] * grid[1]) / 4, width: grid[1] * 8, height: grid[0] * 8 };
    };
    const sc = scenario([2, 3], 30, 4242);
    const withPicture = [...sc.prompt.slice(0, 3), START, PAD, END, ...sc.prompt.slice(3)];
    const n1 = withPicture.length + 3;
    const run = async (speculative: boolean) => {
      const m = await load({ vision: { grids: [[4, 4]] } }), picture = fake([4, 4]);
      guardFrozen(m.llm, m.context);
      const opt = speculative ? { speculative: lookup } : {}, x = internals(m.llm);
      install(m.llm, m.context, { n: n1, at: sc.at });
      const first = await generate(m.llm, withPicture, { maxNewTokens: 14, images: [picture], ...opt });
      const delta1 = x.ropeDelta;
      const expandedFirst = [...x.cache.tokens] as number[];
      // the next turn: the same conversation with the answer, then text (the picture's pixels are not needed: its tokens are in the cache)
      const turn2 = [...withPicture, ...first.slice(0, -1), ...sc.prompt.slice(4, 8)];
      const expandedTurn2 = [...expandedFirst, ...turn2.slice(withPicture.length)];
      install(m.llm, m.context, { n: expandedTurn2.length, at: (k: number) => (k < 8 ? sc.prompt[6 + k] : 120 + (k % 5)) });
      const second = await generate(m.llm, turn2, { maxNewTokens: 12, images: [withoutPixels(picture)], ...opt });
      return { first, second, delta1, delta2: x.ropeDelta, stats: { cached: m.llm.stats.cachedTokens, reused: m.llm.stats.reusedTokens, prefilled: m.llm.stats.prefillTokens }, rounds: m.llm.stats.specRounds, cache: [...x.cache.tokens] };
    };
    const a = await run(false), b = await run(true);
    expect(b.first).toEqual(a.first); expect(b.second).toEqual(a.second);
    expect(b.stats).toEqual(a.stats); expect(b.cache).toEqual(a.cache);
    expect(a.stats.reused).toBeGreaterThan(30);
    expect(b.delta1).not.toBe(0); expect(b.delta2).toBe(b.delta1);
    expect(b.rounds).toBeDefined();
  });
});

describe('prepareSpeculative on Qwen3.5: build exactly the verify graphs that are dispatched, once, and say what it cost', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });
  afterEach(() => vi.restoreAllMocks());
  const { prompt, answer, at } = LONG;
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
  const NAMES = ['verify c8 head', 'verify c8 block linear_attention', 'verify c8 block full_attention', 'verify c8 tail', 'verify c8 lm_head', 'verify c8 tensors'];

  it('builds head, one block per kind, tail and lm_head (single blocks, no groups), nothing for other row counts; the report lists every step with its time', async () => {
    const { llm } = await load();
    const counter = countBuilds(), events: any[] = [];
    const result = await llm.prepareSpeculative({ onProgress: (e) => events.push(e) });
    expect(result).toMatchObject({ supported: true, rows: 8, grouped: false, lmHead: 'constant', cached: false });
    expect(names(result)).toEqual(NAMES);
    expect(counter.builds).toBe(5);
    expect(result.graphs.every((g) => g.ms >= 0)).toBe(true);
    expect(result.buildMs).toBeGreaterThanOrEqual(result.graphs.reduce((a, g) => a + g.ms, 0) - 1);
    expect([...internals(llm).verifySets.keys()]).toEqual([8]);
    const progress = events.filter((e) => e.stage === 'speculative');
    expect(progress.length).toBe(events.length);
    expect(progress[0]).toMatchObject({ loaded: 0, total: 6 });
    expect(progress.map((e) => e.loaded)).toEqual([...progress.map((e) => e.loaded)].sort((a, b) => a - b));
    expect(progress[progress.length - 1]).toMatchObject({ message: 'ready', loaded: 6, total: 6 });
    expect(progress.filter((e) => /^built /.test(e.message)).length).toBe(5);
    expect(llm.stats.graphBuilds.filter((g) => /^speculative verify c8/.test(g.label)).length).toBe(5);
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
    expect(first.graphs.length).toBe(6);
  });

  it('generate without prepare builds the same set itself (before the prefill) and says so in the stats; the second answer builds nothing', async () => {
    const { llm, context } = await load();
    install(llm, context, { n: prompt.length, at });
    const counter = countBuilds(), events: any[] = [];
    await generate(llm, prompt, { maxNewTokens: 20, speculative: lookup, onProgress: (e) => events.push(e) });
    expect(counter.builds).toBe(5);
    expect(llm.stats).toMatchObject({ specActive: true, specPrepared: false });
    expect(llm.stats.specBuildMs).toBeGreaterThan(0);
    expect((llm.stats.specBuild as any[]).map((g) => g.name)).toEqual(NAMES);
    expect(events.some((e) => e.stage === 'speculative' && e.message === 'ready')).toBe(true);
    expect(events.findIndex((e) => e.stage === 'speculative' && e.message === 'ready')).toBeLessThan(events.findIndex((e) => e.stage === 'prefill'));
    await generate(llm, prompt, { maxNewTokens: 20, speculative: lookup });
    expect(counter.builds).toBe(5);
    expect(llm.stats).toMatchObject({ specPrepared: true, specBuildMs: 0 });
  });

  it('the lm_head of the verify pass bakes the table the way the decode lm_head does (same external names), and only when it is first needed', async () => {
    const { llm } = await load();
    expect(llm.stats.graphBuilds.map((g) => g.label).some((l) => /verify/.test(l))).toBe(false);   // loading builds no verify graph and takes no second copy of the table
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
    expect(counter.builds).toBe(5);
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
    await expect(llm.prepareSpeculative({ signal: midway.signal, onProgress: (e) => { if (/^built verify c8 block full_attention/.test(e.message ?? '')) midway.abort(new Error('midway')); } })).rejects.toThrow(/midway/);
    expect(counter.graphs.length).toBeGreaterThanOrEqual(3);
    expect(counter.graphs.every((g) => g.destroyed)).toBe(true);
    expect(state.verifySets.size).toBe(0);
    expect([tensors(), graphs()]).toEqual([before.tensors, before.graphs]);
    expect(context.tensors.length).toBe(before.created);
    // a graph that does not build (the last one: the lm_head)
    counter.graphs.length = 0; counter.failAt = counter.builds + 5;
    await expect(llm.prepareSpeculative()).rejects.toThrow(/build failed/);
    expect(counter.graphs.length).toBe(4);
    expect(counter.graphs.every((g) => g.destroyed)).toBe(true);
    expect([tensors(), graphs(), state.verifySets.size]).toEqual([before.tensors, before.graphs, 0]);
    // a failure while the activations are allocated: the graphs and the tensors of the unfinished set are released
    const create = context.createTensor.bind(context), mark = context.tensors.length;
    counter.graphs.length = 0; counter.failAt = 0;
    context.createTensor = async (d: any) => { if (d.shape.join() === `1,8,${VP}`) throw new Error('out of memory'); return create(d); };
    await expect(llm.prepareSpeculative()).rejects.toThrow(/out of memory/);
    expect([tensors(), graphs(), state.verifySets.size]).toEqual([before.tensors, before.graphs, 0]);
    expect(context.tensors.slice(mark).length).toBeGreaterThan(10);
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
    expect(set.act.hidden.destroyed).toBe(true); expect(set.logits.destroyed).toBe(true); expect(set.validMask.destroyed).toBe(true); expect(set.convSelect.destroyed).toBe(true);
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
    const none = await load({}, sourceOf(tinyDir, 'q-none', { plan: (plan) => { delete plan.speculative; } }));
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
describe('Qwen3.5 lmHead input (the default): the output table is ONE set of device tensors shared by the decode and the verify lm_head', () => {
  const { prompt, answer, at } = SHORT, H = modelSpec.hidden as number, specOn = { method: 'lookup' as const, rows: 8 };
  afterEach(() => vi.restoreAllMocks());
  /** the tiny package without the input graphs: of the decode lm_head, of the verify lm_head or of both (a package built before) */
  const without = (what: 'decode' | 'verify' | 'both') => sourceOf(tinyDir, `tiny-qwen35-without-${what}`, { plan: (plan) => {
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
    expect(prepared.graphs.map((g) => g.name)).toEqual(['verify c8 head', ...(prepared.graphs.filter((g) => / block /.test(g.name)).map((g) => g.name)), 'verify c8 tail', 'verify c8 lm_head', 'verify c8 tensors']);   // no table upload step: the table is there already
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
    const turns = async (x: { llm: Qwen35LLM; context: MockContext }, speculative: boolean) => {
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
      expect(input.reuse[1]).toBeGreaterThan(0);   // the second turn reused what the first one left
    }
    const x = await load({ lmHead: 'input' });
    install(x.llm, x.context, { n: prompt.length, at });
    expect(await generate(x.llm, prompt, { maxNewTokens: answer.length, speculative: specOn })).toEqual(answer);
    expect(x.llm.stats.specRounds).toBeGreaterThan(0);
  });

  it('speculative decoding off: input mode works for plain decoding alone; no verify graph, no second tensor set, no verify dispatch', async () => {
    const constants = spyConstants();
    const { llm, context } = await load({ lmHead: 'input' });
    install(llm, context, { n: prompt.length, at });
    expect(await generate(llm, prompt, { maxNewTokens: 20 })).toEqual(answer.slice(0, 20));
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
    const llm = await Qwen35LLM.load(tiny, { context, cache: false, chunkSize: 16, blocksPerGraph: 1, lmHead: 'input' });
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
    await llm.reconfigure({ chunkSize: 32, blocksPerGraph: 1, lmHead: 'input' });   // other graphs, the same mode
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
    const source = sourceOf(tinyDir, 'tiny-qwen35-one-variant', { plan: (plan) => { delete plan.graphs['onehot-float32'].lm_head_input; } });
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

// The REAL Qwen3.5 4B package on the mock (all its graphs, 32 layers, staging rows of its variant, the verify graphs of 4 and 8 rows): a few hundred steps with the option on and off. Skipped when the package or its
// verify graphs are missing (python -m m2w.cli rebuild-graphs python/_out/qwen35-4b-vl-pkg --spec-verify 4 8).
const root = path.resolve(__dirname, '../../python/_out');
const realDir = path.join(root, 'qwen35-4b-vl-pkg');
const hasReal = existsSync(path.join(realDir, 'plan.json')) && !!JSON.parse(readFileSync(path.join(realDir, 'plan.json'), 'utf8')).speculative;
describe.skipIf(!hasReal)('real package qwen35-4b-vl-pkg on the validating mock', () => {
  it('verify chain of 34 dispatches; speculative on / off give the same tokens over a few hundred steps (greedy and sampled), the staging buffer flushes in between, rounds are re-run', async () => {
    installMockBuilder();
    const context = new MockContext(), write = context.writeTensor.bind(context);
    context.writeTensor = (tensor: any, data: any) => { write(tensor, data); context.writes.length = 0; };   // the mock keeps a copy of every write: a 4B model does not need that here
    const llm: any = await Qwen35LLM.load(sourceOf(realDir, 'qwen35-4b-vl-pkg'), { context, cache: false, lmHead: 'constant' });
    const vocab = llm.pkg.model.vocab, Vp = llm.pkg.model.vocab_padded, N32 = llm.pkg.model.num_layers;
    expect(llm.speculativeSupport().supported).toBe(true);
    const prepared = await llm.prepareSpeculative();
    expect(prepared.graphs.map((g: { name: string }) => g.name)).toEqual(['verify c8 head', 'verify c8 block linear_attention', 'verify c8 block full_attention', 'verify c8 tail', 'verify c8 lm_head', 'verify c8 tensors']);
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
      for (const speculative of [false, true, 'linear'] as const) {   // off, on with the full re-run (asked for), on with the re-run over the linear layers only
        llm.resetCache();
        const random = vi.spyOn(Math, 'random').mockImplementation(seeded(5)), out: number[] = [];
        for await (const token of llm.generate(prompt, { maxNewTokens: 300, stopTokens: [], ...sampling, ...(speculative ? { speculative: { method: 'lookup', rows: 8, rerun: speculative === 'linear' ? 'linear' as const : 'full' as const } } : {}) })) out.push(token);
        random.mockRestore();
        runs.push({ out, cache: [...llm.cache.tokens], stats: { ...llm.stats } });
      }
      expect(runs[1].out.length).toBe(300);
      expect(runs[1].out).toEqual(runs[0].out);
      expect(runs[1].cache).toEqual(runs[0].cache);
      expect(runs[1].stats.specRounds).toBeGreaterThan(10);
      expect(runs[1].stats.specReruns).toBeGreaterThan(0);
      expect(runs[1].stats.specReruns).toBeLessThanOrEqual(runs[1].stats.specRounds);
      expect(runs[1].stats.tokensPerRound).toBeGreaterThan(1.2);
      expect(runs[1].stats.flushes).toBeGreaterThan(1);
      expect(runs[1].stats.specRows).toBe(8);
      // the linear re-run: the same tokens, cache and rounds; HEAD + the 23 linear blocks = 24 dispatches per second pass instead of HEAD + 31 blocks = 32
      expect(runs[2].out).toEqual(runs[0].out); expect(runs[2].cache).toEqual(runs[0].cache);
      expect([runs[2].stats.specRounds, runs[2].stats.specReruns, runs[2].stats.specAccepted]).toEqual([runs[1].stats.specRounds, runs[1].stats.specReruns, runs[1].stats.specAccepted]);
      expect(runs[1].stats.specRerun).toBe('full'); expect(runs[2].stats.specRerun).toBe('linear');
      expect(runs[1].stats.specRerunDispatches).toBe(runs[1].stats.specReruns * N32);
      expect(runs[2].stats.specRerunDispatches).toBe(runs[2].stats.specReruns * 24);
    }
    // one pass on its own: HEAD + N - 1 blocks + TAIL + lm_head = 34 dispatches for the 32 layers
    llm.resetCache();
    for await (const t of llm.generate(prompt, { maxNewTokens: 1, stopTokens: [], temperature: 0 })) void t;
    const set = llm.verifySets.get(8), before = context.dispatches.length;
    await llm.verifyPass(set, 5, [6, 7, 8]);
    expect(context.dispatches.length - before).toBe(N32 + 2);
    expect(N32 + 2).toBe(34);
    expect(vocab).toBeGreaterThan(6000);
  }, 900_000);
});

describe.skipIf(!hasReal)('real package qwen35-4b-vl-pkg on the validating mock: lmHead input', () => {
  it("the real output table (its parts) is created once as device tensors and bound to the decode and the verify lm_head, nothing is baked; the other compute type uploads its own split", async () => {
    installMockBuilder();
    const constants = vi.spyOn(MockBuilder.prototype, 'constant');
    const context = new MockContext(), write = context.writeTensor.bind(context);
    context.writeTensor = (tensor: any, data: any) => { write(tensor, data); context.writes.length = 0; };   // the mock keeps a copy of every write: a multi-GB model does not need that here
    const llm: any = await Qwen35LLM.load(sourceOf(realDir, 'qwen35-4b-vl-pkg'), { context, cache: false, lmHead: 'input' });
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
