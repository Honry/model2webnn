// bench/raw/pill-fit.js: which pills of the stat row stay on one line, which go into the "+N" pill.
import { describe, expect, it } from 'vitest';
import { fitPills, priorityFrom } from '../../bench/raw/pill-fit.js';

const pills = [
  { id: 'ttft', width: 90, priority: 1 }, { id: 'tps', width: 110, priority: 2 }, { id: 'tokens', width: 100, priority: 3 },
  { id: 'images', width: 80, priority: 5 }, { id: 'context', width: 150, priority: 4 }, { id: 'warn', width: 160, priority: 0 },
];
const options = { gap: 6, overflowWidth: 40 };

describe('everything fits', () => {
  it('shows all pills, no overflow, in the original order', () => {
    const r = fitPills(pills, 1000, options);
    expect(r.visible).toEqual(['ttft', 'tps', 'tokens', 'images', 'context', 'warn']);
    expect(r.overflow).toEqual([]);
  });
  it('an exact fit is a fit (the gaps count)', () => {
    const width = pills.reduce((n, p) => n + p.width, 0) + 5 * 6;
    expect(fitPills(pills, width, options).overflow).toEqual([]);
    expect(fitPills(pills, width - 1, options).overflow.length).toBeGreaterThan(0);
  });
});

describe('not everything fits', () => {
  it('hides the pills of the highest priority numbers first and reserves the +N pill', () => {
    // the warning (160) always stays; then ttft 90, tps 110, tokens 100 in that order, the +N pill needs 40
    const r = fitPills(pills, 160 + 6 + 40 + 6 + 90 + 6 + 110 + 6 + 100, options);
    expect(r.visible).toEqual(['ttft', 'tps', 'tokens', 'warn']);
    expect(r.overflow).toEqual(['images', 'context']);
  });
  it('is strict: a narrow pill of a worse priority does not appear while a better one is hidden', () => {
    const r = fitPills(pills, 160 + 6 + 40 + 6 + 90 + 6 + 110 + 10, options);   // ttft and tps fit; tokens (100) does not; images (80, narrower than tokens) must not sneak in
    expect(r.visible).toEqual(['ttft', 'tps', 'warn']);
    expect(r.overflow).toEqual(['tokens', 'images', 'context']);
  });
  it('the warnings (priority 0) stay even when the line is narrower than they are', () => {
    const r = fitPills(pills, 50, options);
    expect(r.visible).toEqual(['warn']);
    expect(r.overflow).toEqual(['ttft', 'tps', 'tokens', 'images', 'context']);
  });
  it('without a warning a very narrow line shows nothing but the +N pill', () => {
    const r = fitPills(pills.filter((p) => p.priority !== 0), 60, options);
    expect(r.visible).toEqual([]);
    expect(r.overflow).toHaveLength(5);
  });
  it('keeps the priority order of the ids, not of the widths', () => {
    const r = fitPills([{ id: 'a', width: 50, priority: 2 }, { id: 'b', width: 50, priority: 1 }, { id: 'c', width: 50, priority: 3 }], 50 + 6 + 40 + 6 + 50, options);
    expect(r.visible).toEqual(['a', 'b']);   // b (1) and a (2) in the original order; c (3) is in the +N pill
    expect(r.overflow).toEqual(['c']);
  });
});

describe('priorityFrom (data-priority text)', () => {
  it('0 is a priority of its own, not the default', () => {
    expect(priorityFrom('0')).toBe(0);
    expect(priorityFrom('3')).toBe(3);
    expect(priorityFrom(undefined)).toBe(9);
    expect(priorityFrom('')).toBe(9);
    expect(priorityFrom('x')).toBe(9);
  });
});
