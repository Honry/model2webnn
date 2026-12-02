// bench/raw/spec-text.js: the speculative decoding option of the chat page (URL, generate option, reasons, numbers).
import { describe, expect, it } from 'vitest';
import { SPEC_TIP, parseSpecParams, specLine, specOptionOf, specPreloadReason, specRates, specReasonText, specStateText, specTip, specTurnText } from '../../bench/raw/spec-text.js';

const get = (params: Record<string, string>) => (name: string) => params[name] ?? null;
const spec = { active: true, rounds: 20, plainSteps: 12, drafted: 100, accepted: 71, tokensPerRound: 2.4 };

describe('URL parameters', () => {
  it('spec=lookup turns it on, everything else is off; rows 4 or 8; an ngram from 1 to 8', () => {
    expect(parseSpecParams(get({}))).toEqual({ mode: 'off', rows: 8, ngram: undefined });
    expect(parseSpecParams(get({ spec: 'lookup', specRows: '4', specNgram: '2' }))).toEqual({ mode: 'lookup', rows: 4, ngram: 2 });
    expect(parseSpecParams(get({ spec: 'LOOKUP' })).mode).toBe('lookup');
    expect(parseSpecParams(get({ spec: 'off' })).mode).toBe('off');
    expect(parseSpecParams(get({ spec: 'lookup', specRows: '16', specNgram: '0' }))).toEqual({ mode: 'lookup', rows: 8, ngram: undefined });
  });
});

describe('the generate option', () => {
  it('only with Prompt lookup chosen AND a supported session', () => {
    expect(specOptionOf({ mode: 'lookup', supported: true, rows: 8 })).toEqual({ method: 'lookup', rows: 8 });
    expect(specOptionOf({ mode: 'lookup', supported: true, rows: 4, ngram: 2 })).toEqual({ method: 'lookup', rows: 4, ngram: 2 });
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
    expect(specPreloadReason({ architecture: 'Gemma4ForConditionalGeneration', hasVerifyGraphs: true })).toBe('This model does not support it yet.');
    expect(specPreloadReason({ architecture: 'Qwen3_5ForConditionalGeneration', hasVerifyGraphs: true })).toBe('This model does not support it yet.');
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
