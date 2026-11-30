// bench/raw/turn-script.js: the scripted follow-up messages of a multi-turn test URL, and the wording of cache reuse.
import { describe, expect, it } from 'vitest';
import { DEFAULT_FOLLOWUPS, firstPromptText, followupAction, parseFollowups, reuseAvailability, reuseDetail, reuseReason, reuseSplit, reuseSummary, reuseTipText, reuseText, reuseTip, turnLine } from '../../bench/raw/turn-script.js';

describe('parseFollowups', () => {
  it('splits on |, trims and drops empty pieces', () => {
    expect(parseFollowups('Make it shorter. | Now in French.|', 3)).toEqual(['Make it shorter.', 'Now in French.']);
  });
  it('the turns count includes the first answer: turns=3 wants two follow-ups', () => {
    expect(parseFollowups('a|b|c', 3)).toEqual(['a', 'b']);
    expect(parseFollowups('a', 3)).toEqual(['a', DEFAULT_FOLLOWUPS[1]]);
  });
  it('turns alone gives the default texts; followups alone gives one turn more than their count', () => {
    expect(parseFollowups(null, 3)).toEqual([DEFAULT_FOLLOWUPS[0], DEFAULT_FOLLOWUPS[1]]);
    expect(parseFollowups('x|y', undefined)).toEqual(['x', 'y']);
    expect(parseFollowups('', 1)).toEqual([]);
    expect(parseFollowups(undefined, undefined)).toEqual([]);
  });
  it('more turns than defaults repeats the defaults', () => {
    expect(parseFollowups('', 8)).toHaveLength(7);
  });
});

describe('reuse wording', () => {
  it('says how much of the prompt was reused, only when something was', () => {
    expect(reuseText({ reusedTokens: 1180, promptTokens: 1203 })).toBe('reused 1,180 of 1,203 tokens');
    expect(reuseText({ reusedTokens: 0, promptTokens: 1203 })).toBe('');
    expect(reuseText({})).toBe('');
  });
  it('the tooltip is plain words first, the technical term second', () => {
    expect(reuseTip().split('\n')[0]).toBe("Earlier turns are already in the model's memory, so only the new part is processed.");
  });
  it('one line per scripted turn', () => {
    expect(turnLine(2, 3, { prefillMs: 430, tps: 22.44, promptTokens: 1203, generated: 64, reusedTokens: 1180, prefillTokens: 23 })).toBe('turn 2/3: TTFT 0.43 s · 22.4 tokens/s · prompt 1203 (reused 1180, new 23) + output 64');
    expect(turnLine(1, 3, { prefillMs: 1200, tps: 20, promptTokens: 900, generated: 64, reuse: false })).toBe('turn 1/3: TTFT 1.20 s · 20.0 tokens/s · prompt 900 (reuse off) + output 64');
  });
});

describe('scripted actions', () => {
  it('@regen and @edit:<text> are actions, everything else is a message', () => {
    expect(followupAction('@regen')).toEqual({ kind: 'regen', text: '' });
    expect(followupAction(' @Regenerate ')).toEqual({ kind: 'regen', text: '' });
    expect(followupAction('@edit:Now say it in French.')).toEqual({ kind: 'edit', text: 'Now say it in French.' });
    expect(followupAction('@edit:')).toEqual({ kind: 'send', text: '@edit:' });
    expect(followupAction('Make it shorter.')).toEqual({ kind: 'send', text: 'Make it shorter.' });
  });
  it('the actions survive the | split of the URL text', () => {
    const list = parseFollowups('Make it shorter.|@regen|@edit:Now say it in French.', 4);
    expect(list).toEqual(['Make it shorter.', '@regen', '@edit:Now say it in French.']);
    expect(list.map((m) => followupAction(m).kind)).toEqual(['send', 'regen', 'edit']);
  });
  it('a regenerated or edited turn is named in its line', () => {
    const result = { prefillMs: 100, tps: 20, promptTokens: 500, generated: 64, reusedTokens: 499, prefillTokens: 1 };
    expect(turnLine(3, 4, result, 'regen')).toBe('turn 3/4 (regenerate): TTFT 0.10 s · 20.0 tokens/s · prompt 500 (reused 499, new 1) + output 64');
    expect(turnLine(4, 4, result, 'edit')).toMatch(/^turn 4\/4 \(edit last message\): TTFT/);
  });
});

describe('reuseAvailability', () => {
  it('tensorScatter and window caches never reuse the KV cache', () => {
    expect(reuseAvailability({ kvStyle: 'tensorScatter' })).toEqual({ available: false, note: 'Not available with this KV update' });
    expect(reuseAvailability({ kvStyle: 'staged', slidingCache: 'window' }).available).toBe(false);
  });
  it('the other KV updates can', () => {
    for (const kvStyle of ['staged', 'onehot', 'scatterND', '']) expect(reuseAvailability({ kvStyle })).toEqual({ available: true, note: '' });
    expect(reuseAvailability()).toEqual({ available: true, note: '' });
  });
});

describe('reuse split: what is new this turn', () => {
  it('your message + the chat format markers make the new tokens; nothing else', () => {
    const split = reuseSplit({ promptTokens: 116, reusedTokens: 98, userTokens: 3 });
    expect(split).toEqual({ reused: 98, fresh: 18, yours: 3, images: 0, videos: 0, format: 15 });
    expect(reuseSummary(split)).toBe('98 reused · 18 new');
    expect(reuseDetail(split)).toBe('3 yours + 15 format');
  });
  it('the tooltip says it in plain words, then the technical term', () => {
    const [plain, technical] = reuseTipText(reuseSplit({ promptTokens: 116, reusedTokens: 98, userTokens: 3 })).split(String.fromCharCode(10));
    expect(plain).toBe("Everything from earlier turns (98 tokens) was already in the model's memory; only the 18 new tokens were processed: your message (3) + chat format markers (15).");
    expect(technical).toBe('Technical: KV cache reuse: prefilled 18 tokens from position 98; the markers are the end-of-turn token, role headers and the generation prompt of the chat template.');
  });
  it('pictures and videos of the new message count as their own part', () => {
    const split = reuseSplit({ promptTokens: 1000, reusedTokens: 700, userTokens: 12, imageTokens: 256, videoTokens: 0 });
    expect(split).toMatchObject({ fresh: 300, yours: 12, images: 256, format: 32 });
    expect(reuseTipText(split)).toContain('your message (12) + picture tokens (256) + chat format markers (32)');
    expect(reuseDetail(split)).toBe('12 yours + 256 picture + 32 format');
    expect(reuseDetail(reuseSplit({ promptTokens: 900, reusedTokens: 100, userTokens: 5, videoTokens: 600 }))).toBe('5 yours + 600 video + 195 format');
  });
  it('never negative when the tokenizer counts a little more than the prompt grew', () => {
    const split = reuseSplit({ promptTokens: 60, reusedTokens: 55, userTokens: 20 });
    expect(split.yours).toBe(5);
    expect(split.format).toBe(0);
  });
  it('nothing is said when nothing was reused; the first prompt shows its parts', () => {
    expect(reuseSummary(reuseSplit({ promptTokens: 116, reusedTokens: 0, userTokens: 87 }))).toBe('');
    expect(firstPromptText(reuseSplit({ promptTokens: 116, reusedTokens: 0, userTokens: 87 }), 116)).toBe('116 (chat format 29 + your message 87)');
  });
  it('a reason is added to the line only when given', () => {
    expect(reuseSummary(reuseSplit({ promptTokens: 700, reusedTokens: 100, userTokens: 5 }), 'history was trimmed')).toBe('100 reused · 600 new (history was trimmed)');
  });
});

describe('reuseReason', () => {
  const base = { turn: 3, reuseOn: true, supported: true, fresh: 400, yourTokens: 20 };
  it('names what the page knows, in a fixed order', () => {
    expect(reuseReason({ ...base, trimmed: true, edited: true })).toBe('history was trimmed');
    expect(reuseReason({ ...base, edited: true, reset: true })).toBe('the message was edited');
    expect(reuseReason({ ...base, reset: true, stopped: true })).toBe('memory was reset (settings changed)');
    expect(reuseReason({ ...base, stopped: true })).toBe('answer was stopped early');
  });
  it('says nothing when the reuse is as expected or the page cannot know', () => {
    expect(reuseReason({ ...base, fresh: 55, trimmed: true })).toBe('');   // new tokens <= yours + 40: just the template glue
    expect(reuseReason({ ...base })).toBe('');
    expect(reuseReason({ ...base, turn: 1, trimmed: true })).toBe('');
    expect(reuseReason({ ...base, reuseOn: false, trimmed: true })).toBe('');
    expect(reuseReason({ ...base, supported: false, trimmed: true })).toBe('');
  });
});
