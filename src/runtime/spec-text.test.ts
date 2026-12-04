// bench/raw/spec-text.js: the speculative decoding option of the chat page (URL, generate option, reasons, numbers).
import { describe, expect, it } from 'vitest';
import { SPEC_TIP, specBuildOptionsText, specPrepareOptions, parseSpecParams, runSpecPrep, specLine, specReruns, specPrepStep, specPreparedLog, specReadyText, specSetupTip, specOptionOf, specRerunCell, specPreloadReason, specRates, specReasonText, specStateText, specTip, specTurnText, lmHeadSessionText, parseLmHead, LMHEAD_IGNORED } from '../../bench/raw/spec-text.js';

const get = (params: Record<string, string>) => (name: string) => params[name] ?? null;
const spec = { active: true, rounds: 20, plainSteps: 12, drafted: 100, accepted: 71, tokensPerRound: 2.4 };

describe('URL parameters', () => {
  it('spec=lookup turns it on, everything else is off; rows 4 or 8; an ngram from 1 to 8', () => {
    expect(parseSpecParams(get({}))).toEqual({ mode: 'off', rows: 8, ngram: undefined, grouped: undefined, lmHead: 'constant', concurrency: 1 });
    expect(parseSpecParams(get({ spec: 'lookup', specRows: '4', specNgram: '2' }))).toEqual({ mode: 'lookup', rows: 4, ngram: 2, grouped: undefined, lmHead: 'constant', concurrency: 1 });
    expect(parseSpecParams(get({ spec: 'LOOKUP' })).mode).toBe('lookup');
    expect(parseSpecParams(get({ spec: 'off' })).mode).toBe('off');
    expect(parseSpecParams(get({ spec: 'lookup', specRows: '16', specNgram: '0' }))).toEqual({ mode: 'lookup', rows: 8, ngram: undefined, grouped: undefined, lmHead: 'constant', concurrency: 1 });
  });
  it('specRerun=linear|full chooses what a Qwen3.5 round that kept only part of its guesses runs again; not given or anything else: the runtime decides', () => {
    expect(parseSpecParams(get({ spec: 'lookup' })).rerun).toBeUndefined();
    expect(parseSpecParams(get({ spec: 'lookup', specRerun: 'linear' })).rerun).toBe('linear');
    expect(parseSpecParams(get({ spec: 'lookup', specRerun: 'FULL' })).rerun).toBe('full');
    expect(parseSpecParams(get({ spec: 'lookup', specRerun: 'partial' })).rerun).toBeUndefined();
    expect(parseSpecParams(get({ spec: 'lookup', specRerun: '' })).rerun).toBeUndefined();
  });
});

describe('the generate option', () => {
  it('only with Prompt lookup chosen AND a supported session', () => {
    expect(specOptionOf({ mode: 'lookup', supported: true, rows: 8 })).toEqual({ method: 'lookup', rows: 8 });
    expect(specOptionOf({ mode: 'lookup', supported: true, rows: 4, ngram: 2 })).toEqual({ method: 'lookup', rows: 4, ngram: 2 });
    expect(specOptionOf({ mode: 'lookup', supported: true, rows: 8, rerun: 'linear' })).toEqual({ method: 'lookup', rows: 8, rerun: 'linear' });   // passed on to the runtime (Qwen3.5 uses it, the others ignore it)
    expect(specOptionOf({ mode: 'lookup', supported: true, rows: 8, rerun: 'full' })).toEqual({ method: 'lookup', rows: 8, rerun: 'full' });
    expect('rerun' in (specOptionOf({ mode: 'lookup', supported: true, rows: 8, rerun: undefined }) as object)).toBe(false);   // not asked for: not passed
    expect(specOptionOf({ mode: 'lookup', supported: false, rerun: 'linear' })).toBe(false);
    expect(specOptionOf({ mode: 'lookup', supported: false })).toBe(false);
    expect(specOptionOf({ mode: 'off', supported: true })).toBe(false);
    expect(specOptionOf()).toBe(false);
  });
});

describe('why it cannot run', () => {
  it('the runtime reasons in plain words', () => {
    expect(specReasonText('this package has no verify graphs (m2w rebuild-graphs --spec-verify 4 8)')).toBe('This package was built without it.');
    expect(specReasonText('variant staged-r8 has no verify graphs at max length 1024')).toBe('This package was built without it.');
    expect(specReasonText('speculative decoding needs the staged KV protocol (this session runs onehot)')).toBe('Needs the staged KV update.');
    expect(specReasonText('speculative decoding is not available with sliding window caches')).toBe('Not available with window caches.');
    expect(specReasonText('Gemma 4 does not do it')).toBe('This model does not support it yet.');
    expect(specReasonText('Needs the staged KV update.')).toBe('Needs the staged KV update.');   // plain already: unchanged
  });
  it('the same decision before the model is loaded', () => {
    expect(specPreloadReason({ architecture: 'Qwen3ForCausalLM', hasVerifyGraphs: true, kvStyle: 'staged' })).toBe('');
    expect(specPreloadReason({ architecture: 'Gemma4ForConditionalGeneration', hasVerifyGraphs: true })).toBe('');   // Gemma 4 has it since phase 2
    expect(specPreloadReason({ architecture: 'Gemma4ForConditionalGeneration', hasVerifyGraphs: false })).toBe('This package was built without it.');
    expect(specPreloadReason({ architecture: 'Gemma4ForConditionalGeneration', hasVerifyGraphs: true, windowed: true })).toBe('Not available with window caches.');
    expect(specPreloadReason({ architecture: 'Qwen3_5ForConditionalGeneration', hasVerifyGraphs: true })).toBe('');   // Qwen3.5 has it since phase 3
    expect(specPreloadReason({ architecture: 'Qwen3_5ForConditionalGeneration', hasVerifyGraphs: false })).toBe('This package was built without it.');
    expect(specPreloadReason({ architecture: 'Qwen3_5ForConditionalGeneration', hasVerifyGraphs: true, kvStyle: 'onehot' })).toBe('Needs the staged KV update.');
    expect(specPreloadReason({ architecture: 'Qwen3ForCausalLM', hasVerifyGraphs: false })).toBe('This package was built without it.');
    expect(specPreloadReason({ architecture: 'Qwen3ForCausalLM', hasVerifyGraphs: true, kvStyle: 'onehot' })).toBe('Needs the staged KV update.');
    expect(specPreloadReason({ architecture: 'Qwen3ForCausalLM', hasVerifyGraphs: true, windowed: true })).toBe('Not available with window caches.');
  });
});

describe('the numbers', () => {
  it('tokens per round, draft hit rate, share of plain steps', () => {
    expect(specRates(spec)).toEqual({ tokensPerRound: 2.4, hit: 0.71, plain: 12 / 32 });
    expect(specLine(spec)).toBe('tokens per round 2.4 · draft hit rate 71 % · 38 % plain steps');
    expect(specTurnText(spec)).toBe('spec: 2.4 tokens/round, 71 % hit');
  });
  it('Qwen3.5: the rounds that needed a second pass, in plain words; nothing for the families that do not count it', () => {
    const q = { ...spec, reruns: 9 };
    expect(specReruns(q)).toEqual({ count: 9, rounds: 20 });
    expect(specReruns(spec)).toBeNull();
    expect(specReruns({ ...q, active: false })).toBeNull();
    expect(specRates(q)).toEqual(specRates(spec));
    expect(specLine(q)).toBe('tokens per round 2.4 · draft hit rate 71 % · 38 % plain steps · 9 rounds needed a second pass');
    expect(specLine({ ...spec, reruns: 1 })).toBe('tokens per round 2.4 · draft hit rate 71 % · 38 % plain steps · 1 round needed a second pass');
    expect(specLine({ ...spec, reruns: 0 })).toBe('tokens per round 2.4 · draft hit rate 71 % · 38 % plain steps · 0 rounds needed a second pass');
    expect(specTurnText(q)).toBe('spec: 2.4 tokens/round, 71 % hit, 9 second passes');
    expect(specTurnText({ ...spec, reruns: 1 })).toBe('spec: 2.4 tokens/round, 71 % hit, 1 second pass');
    const [plain, technical] = specTip(q).split(String.fromCharCode(10));
    expect(plain).toBe('Speculative decoding: on average 2.4 tokens came out of every pass of the model (a plain step gives 1); 71 % of the guessed words were right; 38 % of the passes had no guess; 9 of 20 rounds needed a second pass because only some guesses were right.');
    expect(technical).toMatch(/second passes = verify rounds that kept fewer rows than they fed/);
    expect(specLine(spec)).not.toMatch(/second pass/); expect(specTip(spec)).not.toMatch(/second pass/);
    expect(SPEC_TIP).toMatch(/Qwen3\.5: .*second time/);
  });
  it("Qwen3.5 with the second pass over the linear layers only: said in the line, the log line, the Details cell and the tooltip; the full mode reads as before", () => {
    const q = { ...spec, reruns: 9, rerun: 'linear' as const, rerunDispatches: 36 };
    expect(specReruns(q)).toEqual({ count: 9, rounds: 20, linear: true, dispatches: 36 });
    expect(specReruns({ ...q, rerun: 'full' })).toEqual({ count: 9, rounds: 20, dispatches: 36 });
    expect(specReruns({ ...spec, reruns: 9, rerun: 'full' })).toEqual({ count: 9, rounds: 20 });
    expect(specLine(q)).toBe('tokens per round 2.4 · draft hit rate 71 % · 38 % plain steps · 9 rounds needed a second pass (linear layers only)');
    expect(specLine({ ...q, reruns: 1 })).toBe('tokens per round 2.4 · draft hit rate 71 % · 38 % plain steps · 1 round needed a second pass (linear layers only)');
    expect(specTurnText(q)).toBe('spec: 2.4 tokens/round, 71 % hit, 9 second passes (linear layers only)');
    expect(specTurnText({ ...q, reruns: 1 })).toBe('spec: 2.4 tokens/round, 71 % hit, 1 second pass (linear layers only)');
    expect(specTurnText({ ...q, reruns: 0 })).toBe('spec: 2.4 tokens/round, 71 % hit, 0 second passes (linear layers only)');
    expect(specRerunCell(specReruns(q) as any)).toBe('9 of 20 rounds (linear layers only)');
    expect(specRerunCell(specReruns({ ...q, rerun: 'full' }) as any)).toBe('9 of 20 rounds');
    const [plain, technical] = specTip(q).split(String.fromCharCode(10));
    expect(plain).toBe(specTip({ ...q, rerun: 'full', rerunDispatches: undefined }).split(String.fromCharCode(10))[0]);   // the plain sentence does not change
    expect(technical).toMatch(/only through the linear-attention layers/); expect(technical).toMatch(/36 graph dispatches in all/);
    expect(specTip({ ...q, rerun: 'full' }).split(String.fromCharCode(10))[1]).not.toMatch(/only through the linear/);
    expect(specLine({ ...spec, reruns: 9, rerun: 'full' })).toBe(specLine({ ...spec, reruns: 9 }));   // the full mode (and the stats of older runtimes) read as before
    expect(specTurnText({ ...spec, reruns: 9, rerun: 'full' })).toBe(specTurnText({ ...spec, reruns: 9 }));
    expect(specLine({ ...spec, rerun: 'linear' })).not.toMatch(/second pass/);   // the families that do not count second passes never say it
  });
  it('nothing when it was not active; no rate without drafts', () => {
    expect(specLine({ active: false, note: 'x' })).toBe('');
    expect(specLine(undefined)).toBe('');
    expect(specTurnText(undefined)).toBe('');
    expect(specLine({ active: true, rounds: 0, plainSteps: 10, drafted: 0, accepted: 0, tokensPerRound: 1 })).toBe('tokens per round 1.0 · 100 % plain steps');
  });
  it('the tooltip: plain first, the technical term second', () => {
    const [plain, technical] = specTip(spec).split(String.fromCharCode(10));
    expect(plain).toBe('Speculative decoding: on average 2.4 tokens came out of every pass of the model (a plain step gives 1); 71 % of the guessed words were right; 38 % of the passes had no guess.');
    expect(technical).toMatch(/^Technical: tokens per round/);
    expect(SPEC_TIP.split(String.fromCharCode(10))[0]).toMatch(/^Guesses the next few words by copying/);
  });
  it('the state row of Details', () => {
    expect(specStateText(spec, 'lookup')).toBe('on');
    expect(specStateText(undefined, 'off')).toBe('off');
    expect(specStateText({ active: false, note: 'speculative decoding needs the staged KV protocol' }, 'lookup')).toBe('not used (Needs the staged KV update.)');
  });
});

describe('the set-up of the verify graphs', () => {
  it('maps a progress event to a row: "k of n" and the plain caption', () => {
    expect(specPrepStep({ stage: 'speculative', loaded: 0, total: 6 })).toEqual({ loaded: 0, total: 6, numbers: { main: '1', of: '6' }, caption: 'Preparing speculative decoding · building graph 1 of 6' });
    expect(specPrepStep({ loaded: 5, total: 6 }).numbers).toEqual({ main: '6', of: '6' });
    expect(specPrepStep({ loaded: 9, total: 6 }).numbers).toEqual({ main: '6', of: '6' });
    expect(specPrepStep({}).caption).toBe('Preparing speculative decoding…');
  });
  it('the ready line, the tooltip with the per-graph list, the log line', () => {
    const result = { buildMs: 7400, graphs: [{ name: 'head', ms: 400 }, { name: 'block', ms: 6100 }, { name: 'lm_head', ms: 900 }] };
    expect(specReadyText(7400)).toBe('Speculative decoding ready · 7.4 s');
    const [plain, technical] = specSetupTip(result).split(String.fromCharCode(10));
    expect(plain).toMatch(/^The graphs that check the guesses were built once for this session/);
    expect(technical).toBe('Technical: head 0.4 s, block 6.1 s, lm_head 0.9 s; total 7.4 s');
    expect(specPreparedLog(result)).toBe('Speculative decoding prepared in 7.4 s (head 400 ms, block 6100 ms, lm_head 900 ms)');
    expect(SPEC_TIP).toContain('switching it on again is instant');
  });
  it('runs the set-up with progress; ready, cancelled and unavailable are told apart', async () => {
    const steps: number[] = [];
    const ready = await runSpecPrep({ prepare: async ({ onProgress }) => { onProgress({ loaded: 0, total: 2 }); onProgress({ loaded: 1, total: 2 }); return { buildMs: 10, graphs: [] }; }, onStep: (s) => steps.push(s.loaded) });
    expect(ready).toEqual({ status: 'ready', result: { buildMs: 10, graphs: [] } });
    expect(steps).toEqual([0, 1]);
    const controller = new AbortController();
    const cancelled = await runSpecPrep({ prepare: async ({ signal }) => { controller.abort(); if (signal?.aborted) throw Object.assign(new Error('stopped'), { name: 'AbortError' }); return {}; }, signal: controller.signal });
    expect(cancelled).toEqual({ status: 'cancelled' });
    expect(await runSpecPrep({})).toEqual({ status: 'unavailable' });
    expect(await runSpecPrep({ prepare: async () => null })).toEqual({ status: 'unavailable' });
    expect(await runSpecPrep({ prepare: async () => ({ supported: false, reason: 'no verify graphs' }) })).toEqual({ status: 'unavailable', reason: 'no verify graphs' });
    expect((await runSpecPrep({ prepare: async () => ({ supported: true, cached: true, buildMs: 0, graphs: [] }) })).status).toBe('ready');
    await expect(runSpecPrep({ prepare: async () => { throw new Error('boom'); } })).rejects.toThrow('boom');
  });
});

describe('build options of the verify graphs (URL experiments)', () => {
  it('specGrouped=0|1 (absent: left to the runtime), specLmHead=input|constant, specConcurrency=<n>, with the defaults constant / 1', () => {
    expect(parseSpecParams(get({})).grouped).toBeUndefined();
    expect(parseSpecParams(get({ specGrouped: '0' })).grouped).toBe(false);
    expect(parseSpecParams(get({ specGrouped: '1' })).grouped).toBe(true);
    expect(parseSpecParams(get({ specLmHead: 'input' })).lmHead).toBe('input');
    expect(parseSpecParams(get({ specLmHead: 'whatever' })).lmHead).toBe('constant');
    expect(parseSpecParams(get({ specConcurrency: '2' })).concurrency).toBe(2);
    expect(parseSpecParams(get({ specConcurrency: '0' })).concurrency).toBe(1);
    expect(parseSpecParams(get({ specConcurrency: 'x' })).concurrency).toBe(1);
  });
  it('the SAME options go to prepare and to generate (so generate reuses the prepared set)', () => {
    const options = { rows: 8, grouped: false, lmHead: 'input' as const, concurrency: 2 };
    expect(specPrepareOptions(options)).toEqual({ rows: 8, grouped: false, lmHead: 'input', concurrency: 2 });
    expect(specOptionOf({ mode: 'lookup', supported: true, ...options })).toEqual({ method: 'lookup', rows: 8, grouped: false, lmHead: 'input', buildConcurrency: 2 });
  });
  it('grouped is not passed when the URL did not set it (the runtime default applies; the tooltip and the log show what it chose)', () => {
    const parsed = parseSpecParams(get({ spec: 'lookup' }));
    expect(specOptionOf({ mode: 'lookup', supported: true, rows: parsed.rows, grouped: parsed.grouped, lmHead: parsed.lmHead, concurrency: parsed.concurrency })).toEqual({ method: 'lookup', rows: 8, lmHead: 'constant', buildConcurrency: 1 });
    expect(specPrepareOptions({ rows: 8, grouped: parsed.grouped })).toEqual({ rows: 8 });
    const result = { buildMs: 1000, graphs: [], grouped: false, lmHead: 'constant' as const };
    expect(specSetupTip(result, { concurrency: 1 }).split(String.fromCharCode(10))[1]).toBe('Technical: no per-graph timings; total 1.0 s; grouped=0, lmHead=constant, concurrency=1');
    expect(specPreparedLog(result, { concurrency: 1 })).toBe('Speculative decoding prepared in 1.0 s (grouped=0, lmHead=constant, concurrency=1)');
  });
  it('the options are in the tooltip and in the log line', () => {
    const result = { buildMs: 7400, graphs: [{ name: 'verify c8 block x5', ms: 6100 }] };
    expect(specBuildOptionsText({ grouped: true, lmHead: 'constant', concurrency: 1 })).toBe('grouped=1, lmHead=constant, concurrency=1');
    expect(specSetupTip(result, { grouped: false, lmHead: 'input', concurrency: 2 }).split(String.fromCharCode(10))[1]).toBe('Technical: verify c8 block x5 6.1 s; total 7.4 s; grouped=0, lmHead=input, concurrency=2');
    expect(specPreparedLog(result, { grouped: true, lmHead: 'constant', concurrency: 1 })).toBe('Speculative decoding prepared in 7.4 s (verify c8 block x5 6100 ms; grouped=1, lmHead=constant, concurrency=1)');
  });
});

describe("the page option lmHead (URL only: not given = the runtime default input, constant opts out)", () => {
  it('nothing is passed to the runtime unless the URL says so; constant opts out; input is the default said explicitly and is used only for a package that has the input graphs, else ignored with a note', () => {
    expect(parseLmHead(get({}), true)).toEqual({ asked: false, optOut: false, usable: false, option: undefined, mode: 'input', note: '' });   // the runtime default: input
    expect(parseLmHead(get({}), false)).toEqual({ asked: false, optOut: false, usable: false, option: undefined, mode: 'constant', note: '' });   // an older package: constant, no message
    expect(parseLmHead(get({ lmHead: 'constant' }), true)).toEqual({ asked: false, optOut: true, usable: false, option: 'constant', mode: 'constant', note: '' });
    expect(parseLmHead(get({ lmHead: 'CONSTANT' }), false).option).toBe('constant');
    expect(parseLmHead(get({ lmHead: 'whatever' }), true)).toEqual({ asked: false, optOut: false, usable: false, option: undefined, mode: 'input', note: '' });   // unknown value: the default
    expect(parseLmHead(get({ lmHead: 'input' }), true)).toEqual({ asked: true, optOut: false, usable: true, option: 'input', mode: 'input', note: '' });
    expect(parseLmHead(get({ lmHead: 'INPUT' }), true).option).toBe('input');
    const unsupported = parseLmHead(get({ lmHead: 'input' }), false);
    expect(unsupported).toEqual({ asked: true, optOut: false, usable: false, option: undefined, mode: 'constant', note: LMHEAD_IGNORED });
    expect(LMHEAD_IGNORED).toMatch(/ignored/);
    expect(parseLmHead(get({ lmHead: 'input' })).usable).toBe(false);   // supported not given: not usable
  });
  it('is not the verify build option specLmHead of the Qwen3-like experiment', () => {
    expect(parseSpecParams(get({ lmHead: 'input' })).lmHead).toBe('constant');
    expect(parseLmHead(get({ specLmHead: 'input' }), true).asked).toBe(false);
  });
  it('the session line says how the runtime got the table: shared tensors with their upload time, or baked (with the reason when the input form could not be used)', () => {
    const seconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`;
    expect(lmHeadSessionText({ lmHead: 'input', lmHeadUploadMs: 1500 }, seconds)).toBe('; output table as device tensors shared by the lm_head graphs (uploaded once, 1.5 s)');
    expect(lmHeadSessionText({ lmHead: 'constant' }, seconds)).toBe('; output table baked into the lm_head graphs');
    expect(lmHeadSessionText({ lmHead: 'constant', lmHeadNote: 'variant v has no lm_head_input graph' }, seconds)).toBe('; output table baked into the lm_head graphs (input form not used: variant v has no lm_head_input graph)');
  });
});
