import { describe, expect, it, vi } from 'vitest';
import { emptyStats, type Stats } from './llm-common.js';
import { lookupDraft } from './protocol.js';
import { pickToken, type Sampling } from './sampling.js';
import { NgramIndex, pickVerifyRows, speculativeLoop, type SpeculativeHost } from './speculative.js';

describe('NgramIndex', () => {
  it('proposes exactly what the scan of lookupDraft() proposes, at every point of a growing history', () => {
    let state = 3;
    const rand = (n: number) => { state = (Math.imul(state, 1103515245) + 12345) >>> 0; return Math.floor((state / 2 ** 32) * n); };
    for (const ngram of [1, 2, 3, 4]) {
      for (const alphabet of [2, 3, 6, 40]) {   // small alphabets repeat a lot (overlapping occurrences, runs), big ones hardly at all
        const index = new NgramIndex(ngram), history: number[] = [];
        for (let i = 0; i < 300; i++) {
          const t = rand(alphabet);
          index.push(t); history.push(t);
          for (const maxDraft of [0, 1, 4, 7]) expect(index.propose(maxDraft), `n ${ngram} alphabet ${alphabet} length ${history.length} draft ${maxDraft}`).toEqual(lookupDraft(history, ngram, maxDraft));
        }
      }
    }
  });
  it('excluded ids (placeholders) are never indexed and never proposed: a draft is cut at the first one, an n-gram that holds one gives no draft; everything else is the reference', () => {
    const E = new Set([90, 91]);
    // the reference of the Python runner (qwen35_runner.generate_speculative lookup): no draft when the end of the history holds an excluded id, else lookupDraft cut before the first excluded id
    const reference = (history: number[], ngram: number, maxDraft: number) => {
      if (history.slice(history.length - ngram).some((t) => E.has(t))) return [];
      const draft = lookupDraft(history, ngram, maxDraft), cut = draft.findIndex((t) => E.has(t));
      return cut < 0 ? draft : draft.slice(0, cut);
    };
    let state = 11;
    const rand = (n: number) => { state = (Math.imul(state, 1103515245) + 12345) >>> 0; return Math.floor((state / 2 ** 32) * n); };
    for (const ngram of [1, 2, 3]) {
      for (const alphabet of [4, 6, 12]) {
        const index = new NgramIndex(ngram, E), history: number[] = [];
        for (let i = 0; i < 300; i++) {
          const t = 88 + rand(alphabet);   // ids 88 .. 99: 90 and 91 are in the alphabet
          index.push(t); history.push(t);
          for (const maxDraft of [1, 4, 7]) expect(index.propose(maxDraft), `n ${ngram} alphabet ${alphabet} length ${history.length} draft ${maxDraft}`).toEqual(reference(history, ngram, maxDraft));
        }
        expect(index.tokens).toEqual(history);   // the excluded ids stay in the history
      }
    }
  });
  it('a run of one placeholder id does not propose itself; text around it is still copied; the empty and the absent set change nothing', () => {
    const PAD = 7, text = [1, 2, 3, 4, 5, 6];
    const withPad = new NgramIndex(3, new Set([PAD])), plain = new NgramIndex(3);
    for (const t of [...text, PAD, PAD, PAD, PAD, PAD, PAD]) { withPad.push(t); plain.push(t); }
    expect(plain.propose(8)).toEqual([PAD]);   // without the guard the run copies itself (the most recent earlier occurrence overlaps the suffix)
    expect(withPad.propose(8)).toEqual([]);
    for (const t of [9, 1, 2, 3]) withPad.push(t);   // the text repeats: its continuation up to the placeholder
    expect(withPad.propose(8)).toEqual([4, 5, 6]);   // cut before the first placeholder
    const noText = new NgramIndex(3, new Set([PAD])), cutAtStart = new NgramIndex(3, new Set([4]));
    for (const t of [1, 2, 3, 4, 5, 1, 2, 3]) { noText.push(t); cutAtStart.push(t); }
    expect(noText.propose(8)).toEqual([4, 5, 1, 2, 3]);   // an excluded id that never occurs changes nothing (the draft runs to the end of the history)
    expect(cutAtStart.propose(8)).toEqual([]);   // the draft would start with an excluded id: empty
    const empty = new NgramIndex(2, new Set()), absent = new NgramIndex(2);
    for (const t of [1, 2, 3, 1, 2]) { empty.push(t); absent.push(t); }
    expect(empty.propose(4)).toEqual(absent.propose(4));
    expect(empty.propose(4)).toEqual([3, 1, 2]);
  });
  it('truncate() keeps the guard', () => {
    const index = new NgramIndex(2, new Set([5]));
    [1, 2, 5, 5, 1, 2].forEach((t) => index.push(t));
    expect(index.propose(4)).toEqual([]);   // 1 2 was followed by 5: cut at once
    index.truncate(5);
    [5, 5, 5].forEach((t) => index.push(t));
    expect(index.propose(4)).toEqual([]);
    expect(index.tokens).toEqual([1, 2, 5, 5, 1, 5, 5, 5]);
  });
  it('truncate() gives the index of the shorter history', () => {
    const index = new NgramIndex(2), long = [1, 2, 3, 1, 2, 3, 1, 2];
    long.forEach((t) => index.push(t));
    index.truncate(5);
    expect(index.tokens).toEqual([1, 2, 3, 1, 2]);
    expect(index.propose(4)).toEqual(lookupDraft([1, 2, 3, 1, 2], 2, 4));
    expect(() => new NgramIndex(0)).toThrow();
  });
  it('pickVerifyRows: the largest row count not above the request, else the smallest', () => {
    expect(pickVerifyRows([4, 8])).toBe(8);
    expect(pickVerifyRows([4, 8], 16)).toBe(8);
    expect(pickVerifyRows([4, 8], 6)).toBe(4);
    expect(pickVerifyRows([4, 8], 2)).toBe(4);
    expect(pickVerifyRows([])).toBeUndefined();
  });
});

// The shared loop against a tiny fake host. The "model" is a script (`at(k)` = the k-th token of the answer) and the cache a counter: after `fedCount` answer tokens were fed, a plain step returns the logits of
// at(fedCount) and row r of a verify pass those of at(fedCount + 1 + r) (the pending token is not fed yet). Every strategy must therefore produce the script and differ only in the passes it needs.
const FV = 200, FS = 224;   // vocab, row stride of the fake host
const PROMPT = [90, 91, 92, 93, 94, 95, 96, 97, 98, 99];
// the answer copies the prompt (after three tokens the lookup finds a match and drafts 4 tokens: rows 5), then goes on with tokens the prompt does not have
const COPY = [90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159];
const fresh = (n: number) => Array.from({ length: n }, (_, k) => 150 + k);   // distinct tokens that are not in the prompt: no draft is ever found

interface FakeOptions { answer: number[]; prompt?: number[]; P?: number; sample?: (logits: Float32Array, seen: Set<number>) => number; failVerify?: boolean; withoutBefore?: boolean }
function fakeHost(o: FakeOptions) {
  const prompt = o.prompt ?? PROMPT, P = o.P ?? 1000;
  const at = (k: number) => k < o.answer.length ? o.answer[k] : 100 + k;   // beyond the script: distinct, in the vocabulary (the tests run fewer than 100 tokens)
  const state = { fedCount: 0, log: [] as string[], verifies: [] as { token: number; draft: number[] }[], commits: [] as number[][], draws: [] as number[], seenSizes: [] as number[], drawLengths: [] as number[], befores: [] as number[][] };
  const stats: Stats = { ...emptyStats(), specActive: true, specRounds: 0, specDrafted: 0, specAccepted: 0, specPlainSteps: 0, tokensPerRound: 0 };
  const seen = new Set<number>();
  const row = (target: Float32Array, r: number, k: number) => { target[r * FS + at(k)] = 5; };
  const lastStep = { hostMs: 1, enqueueMs: 2, waitMs: 3 };
  const host: SpeculativeHost = {
    stats, vocab: FV, stride: FS,
    get cacheFull() { return prompt.length + state.fedCount >= P; },
    get room() { return P - (prompt.length + state.fedCount); },
    get lastStep() { return lastStep; },
    async step() {
      if (prompt.length + state.fedCount >= P) throw new Error('the KV cache is full');
      state.log.push('step');
      state.fedCount++;
      const logits = new Float32Array(FS); row(logits, 0, state.fedCount); return logits;
    },
    async verifyPass(token, draft) {
      state.log.push('verify');
      if (o.failVerify) throw new Error('verify failed');
      if (prompt.length + state.fedCount + 1 + draft.length > P) throw new Error('the KV cache has no room for the verify pass');
      state.verifies.push({ token, draft: [...draft] });
      const logits = new Float32Array(FS * (draft.length + 1));
      for (let r = 0; r <= draft.length; r++) row(logits, r, state.fedCount + 1 + r);
      return logits;
    },
    commitVerify(fed) { state.log.push('commit'); state.commits.push([...fed]); state.fedCount += fed.length; },
    beforeVerify(draft) { state.log.push('before'); state.befores.push([...draft]); },
    sample(logits) {
      state.drawLengths.push(logits.length); state.seenSizes.push(seen.size);
      const t = o.sample ? o.sample(logits, seen) : logits.indexOf(Math.max(...logits));
      seen.add(t); state.draws.push(t); return t;
    },
  };
  if (o.withoutBefore) delete host.beforeVerify;
  const first = new Float32Array(FS); row(first, 0, 0);
  const run = async (options: { rows?: number; ngram?: number; stop?: number[]; max?: number; signal?: AbortSignal; onToken?: (t: number, n: number) => void } = {}) => {
    const out: number[] = [];
    for await (const t of speculativeLoop(host, { rows: options.rows ?? 5, ngram: options.ngram ?? 3, tokens: prompt, first, stop: new Set(options.stop ?? []), max: options.max ?? 64, signal: options.signal, start: performance.now() })) {
      out.push(t); options.onToken?.(t, out.length);
    }
    return out;
  };
  return { host, state, stats, run, seen, at, scripted: (n: number) => Array.from({ length: n }, (_, k) => at(k)) };
}

describe('speculativeLoop (the shared decode loop, on a fake host)', () => {
  it('accept all: a whole draft is accepted, the round emits draft + 1 tokens and commits the pending token and the draft', async () => {
    const f = fakeHost({ answer: COPY });
    const out = await f.run({ max: 8 });
    expect(out).toEqual(COPY.slice(0, 8));
    // 90 91 92: the first token and two plain steps (no earlier 3-gram yet); then the draft 93..96 after the pending 92, five rows give 93 94 95 96 97
    expect(f.state.log).toEqual(['step', 'step', 'before', 'verify', 'commit']);
    expect(f.state.verifies).toEqual([{ token: 92, draft: [93, 94, 95, 96] }]);
    expect(f.state.befores).toEqual([[93, 94, 95, 96]]);
    expect(f.state.commits).toEqual([[92, 93, 94, 95, 96]]);   // the last token (97) is pending: not fed
    expect(f.state.fedCount).toBe(7);
    expect(f.state.draws).toEqual(COPY.slice(0, 8));
    const s = f.stats;
    expect([s.specRounds, s.specDrafted, s.specAccepted, s.specPlainSteps]).toEqual([1, 4, 4, 2]);
    expect(s.decodeSteps).toBe(7);   // every token but the first
    expect(s.tokensPerRound).toBeCloseTo(7 / 3);
    expect(s.stepMs).toHaveLength(3);
    expect(s.steps.map((x) => x.tokens)).toEqual([1, 1, 5]);
    for (const step of s.steps) expect(step).toMatchObject({ hostMs: 1, enqueueMs: 2, waitMs: 3 });
    expect(s.steps[2].totalMs).toBeCloseTo(s.stepMs[2] + s.steps[2].samplingMs);
    expect(s.tpotMs).toBeCloseTo(s.decodeMs / 7);
  });

  it.each([0, 1, 2, 3])('reject at row %i: the draws stop at the first mismatch, the replacement token ends the round, only the accepted rows are committed', async (k) => {
    const answer = [...COPY]; answer[3 + k] = 180;   // the draft after 92 is 93 94 95 96: row k disagrees
    const f = fakeHost({ answer });
    const out = await f.run({ max: 20 });
    expect(out).toEqual(f.scripted(20));
    expect(f.state.verifies[0]).toEqual({ token: 92, draft: [93, 94, 95, 96] });
    expect(f.state.commits[0]).toEqual([92, ...answer.slice(3, 3 + k)]);   // the pending token + the k accepted draft tokens; the replacement token (180) is the next pending one
    // draws: first token + 2 plain steps + exactly k + 1 rows of the round (rows after the mismatch are never drawn)
    expect(f.state.draws.slice(0, 3 + k + 1)).toEqual(answer.slice(0, 3 + k + 1));
    expect(f.state.draws).toEqual(out);   // one draw per generated token, in order, over the whole run
    expect(f.state.befores[0]).toEqual([93, 94, 95, 96]);
    expect(f.stats.specAccepted! >= k).toBe(true);
    expect(f.stats.specRounds! + f.stats.specPlainSteps!).toBe(f.stats.steps.length);
    expect(f.stats.steps.reduce((n, x) => n + (x.tokens ?? 1), 0)).toBe(out.length - 1);
  });

  it('a draft that is wrong at row 0 counts as drafted but not accepted', async () => {
    const answer = [...COPY]; answer[3] = 180;
    const f = fakeHost({ answer });
    const out = await f.run({ max: 5 });   // the draft is cut to max - generated - 1 = 1 token (93): row 0 gives 180
    expect(out).toEqual(f.scripted(5));
    expect(f.state.verifies).toEqual([{ token: 92, draft: [93] }]);
    expect([f.stats.specRounds, f.stats.specDrafted, f.stats.specAccepted]).toEqual([1, 1, 0]);
    expect(f.state.commits).toEqual([[92]]);
  });

  it('no draft: an ordinary decode step per token, no verify pass, no beforeVerify', async () => {
    const f = fakeHost({ answer: fresh(10) });
    const out = await f.run({ max: 6 });
    expect(out).toEqual(fresh(6));
    expect(f.state.log).toEqual(['step', 'step', 'step', 'step', 'step']);
    expect(f.state.befores).toEqual([]);
    const s = f.stats;
    expect([s.specRounds, s.specDrafted, s.specAccepted, s.specPlainSteps]).toEqual([0, 0, 0, 5]);
    expect(s.decodeSteps).toBe(5);
    expect(s.tokensPerRound).toBe(1);
    expect(s.steps.map((x) => x.tokens)).toEqual([1, 1, 1, 1, 1]);
    expect(f.state.draws).toEqual(out);
  });

  it('a host without beforeVerify works (the hook is optional)', async () => {
    const f = fakeHost({ answer: COPY, withoutBefore: true });
    expect(await f.run({ max: 8 })).toEqual(COPY.slice(0, 8));
    expect(f.state.log).toEqual(['step', 'step', 'verify', 'commit']);
  });

  it('maxNewTokens inside a run: the draft is cut so that the answer ends exactly at max, the last token is never fed', async () => {
    const f = fakeHost({ answer: COPY });
    const out = await f.run({ max: 6 });
    expect(out).toEqual(COPY.slice(0, 6));
    expect(f.state.verifies).toEqual([{ token: 92, draft: [93, 94] }]);   // 6 - 3 generated - 1
    expect(f.state.commits).toEqual([[92, 93, 94]]);
    expect(f.state.fedCount).toBe(5);   // 90..94 fed, 95 pending
    expect(f.state.draws).toEqual(out);
    expect([f.stats.specRounds, f.stats.specDrafted, f.stats.specAccepted]).toEqual([1, 2, 2]);
  });

  it('maxNewTokens 1 yields the first token only; 0 yields nothing and draws nothing', async () => {
    const one = fakeHost({ answer: COPY });
    expect(await one.run({ max: 1 })).toEqual([90]);
    expect(one.state.log).toEqual([]);
    const none = fakeHost({ answer: COPY });
    expect(await none.run({ max: 0 })).toEqual([]);
    expect(none.state.draws).toEqual([]);
  });

  it('a stop token inside a run ends the answer at that token (it is yielded, never fed)', async () => {
    const f = fakeHost({ answer: COPY });
    const out = await f.run({ stop: [95] });
    expect(out).toEqual(COPY.slice(0, 6));   // the round drew 93 94 95 and stopped: rows 96 / 97 were not drawn
    expect(f.state.verifies).toEqual([{ token: 92, draft: [93, 94, 95, 96] }]);
    expect(f.state.commits).toEqual([[92, 93, 94]]);
    expect(f.state.draws).toEqual(out);
    expect(f.state.log).toEqual(['step', 'step', 'before', 'verify', 'commit']);   // nothing after the stop token
    expect(f.stats.steps.map((x) => x.tokens)).toEqual([1, 1, 3]);
  });

  it('a stop token as the first token, or after a plain step, ends the answer there', async () => {
    const first = fakeHost({ answer: COPY });
    expect(await first.run({ stop: [90] })).toEqual([90]);
    expect(first.state.log).toEqual([]);
    const plain = fakeHost({ answer: COPY });
    expect(await plain.run({ stop: [91] })).toEqual([90, 91]);
    expect(plain.state.log).toEqual(['step']);
  });

  it('abort: a signal that is already aborted ends after the first token', async () => {
    const controller = new AbortController(); controller.abort();
    const f = fakeHost({ answer: COPY });
    expect(await f.run({ signal: controller.signal })).toEqual([90]);
    expect(f.state.log).toEqual([]);
  });

  it('abort between rounds: the running round is yielded to its end, then the loop ends before the next pass', async () => {
    const controller = new AbortController();
    const f = fakeHost({ answer: COPY });
    const out = await f.run({ signal: controller.signal, onToken: (t) => { if (t === 94) controller.abort(); } });   // in the middle of the first round (93 94 95 96 97)
    expect(out).toEqual(COPY.slice(0, 8));
    expect(f.state.verifies).toHaveLength(1);
    expect(f.state.log).toEqual(['step', 'step', 'before', 'verify', 'commit']);
  });

  it('abort during plain steps ends after the token being yielded', async () => {
    const controller = new AbortController();
    const f = fakeHost({ answer: fresh(20) });
    const out = await f.run({ signal: controller.signal, onToken: (_t, n) => { if (n === 3) controller.abort(); } });
    expect(out).toEqual(fresh(3));
    expect(f.state.log).toEqual(['step', 'step']);
  });

  it('sampling consumption: one draw per generated token, in order, the presence set grows token by token (also inside a round)', async () => {
    const f = fakeHost({ answer: COPY });
    const out = await f.run({ max: 12 });
    expect(out).toHaveLength(12);
    expect(f.state.draws).toEqual(out);
    expect(f.state.drawLengths.filter((n) => n === FV)).toHaveLength(8);   // the 8 draws of verify rows see `vocab` logits (the row without its padding); the first token and plain steps pass the whole logits (the sampler reads vocab of them)
    expect(f.state.drawLengths.filter((n) => n === FS)).toHaveLength(4);
    expect(f.state.seenSizes).toEqual(out.map((_, i) => i));   // all answer tokens are distinct: the n-th draw sees the n tokens before it
    expect(f.seen).toEqual(new Set(out));
  });

  it('sampling consumption with the real sampler: the random stream is consumed once per token, as in plain decoding', async () => {
    const sampling: Sampling = { temperature: 0.1, topK: 40, topP: 1, presencePenalty: 1 };
    const spy = vi.spyOn(Math, 'random').mockReturnValue(0.25);
    try {
      const spec = fakeHost({ answer: COPY, sample: (logits, seen) => pickToken(logits, FV, sampling, seen) });
      const out = await spec.run({ max: 12 });
      expect(out).toEqual(COPY.slice(0, 12));
      expect(spy).toHaveBeenCalledTimes(12);
      spy.mockClear();
      // the plain loop on the same script: the same tokens and the same number of draws
      const plain = fakeHost({ answer: COPY, sample: (logits, seen) => pickToken(logits, FV, sampling, seen) });
      const plainOut: number[] = [plain.host.sample(Float32Array.from({ length: FS }, (_, i) => i === COPY[0] ? 5 : 0))];
      while (plainOut.length < 12) plainOut.push(plain.host.sample(await plain.host.step(plainOut[plainOut.length - 1])));
      expect(plainOut).toEqual(out);
      expect(spy).toHaveBeenCalledTimes(12);
    } finally { spy.mockRestore(); }
  });

  it('cache full: the draft is cut to what the cache can take, and the loop ends when no step fits any more', async () => {
    // P 16, prompt 10: after the two plain steps 4 positions are left: a draft of 3 (rows 4), whose last row fills the cache
    const f = fakeHost({ answer: COPY, P: 16 });
    const out = await f.run();
    expect(out).toEqual(COPY.slice(0, 7));
    expect(f.state.verifies).toEqual([{ token: 92, draft: [93, 94, 95] }]);
    expect(f.state.commits).toEqual([[92, 93, 94, 95]]);
    expect(f.state.log).toEqual(['step', 'step', 'before', 'verify', 'commit']);
    expect(f.host.cacheFull).toBe(true);
    // plain decoding to the end of the cache: the loop never asks for a step that does not fit
    const plain = fakeHost({ answer: fresh(10), P: 13 });
    expect(await plain.run()).toEqual(fresh(4));
    expect(plain.state.log).toEqual(['step', 'step', 'step']);
  });

  it('an error of a pass propagates out of the generator, after the tokens that were yielded', async () => {
    const f = fakeHost({ answer: COPY, failVerify: true });
    const out: number[] = [];
    await expect((async () => { for await (const t of speculativeLoop(f.host, { rows: 5, ngram: 3, tokens: PROMPT, first: Float32Array.from({ length: FS }, (_, i) => i === 90 ? 5 : 0), stop: new Set(), max: 64, start: performance.now() })) out.push(t); })()).rejects.toThrow('verify failed');
    expect(out).toEqual([90, 91, 92]);
    expect(f.state.commits).toEqual([]);
    expect(f.stats.specRounds).toBe(0);
  });

  it('the draft length follows rows and the lookup length (ngram) of the run', async () => {
    const small = fakeHost({ answer: COPY });
    await small.run({ rows: 3, max: 12 });
    expect(small.state.verifies[0]).toEqual({ token: 92, draft: [93, 94] });
    const long = fakeHost({ answer: COPY });
    await long.run({ ngram: 4, max: 12 });   // the 4-gram 90 91 92 is matched one token later (after 93: plain steps until then)
    expect(long.state.verifies[0].token).toBe(93);
  });
});
