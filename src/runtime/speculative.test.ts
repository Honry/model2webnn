import { describe, expect, it } from 'vitest';
import { lookupDraft } from './protocol.js';
import { NgramIndex, pickVerifyRows } from './speculative.js';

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
