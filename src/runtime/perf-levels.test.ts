// bench/raw/perf-levels.js: the green / amber / red levels of the speed numbers (UX thresholds for interactive reading).
import { describe, expect, it } from 'vitest';
import { PERF_LEVELS, perfGauge, perfLegend, perfLevel, perfTrend } from '../../bench/raw/perf-levels.js';

describe('thresholds', () => {
  it('are named constants in one place', () => {
    expect(PERF_LEVELS.tps).toMatchObject({ good: 15, ok: 6 });
    expect(PERF_LEVELS.ttft).toMatchObject({ good: 1000, ok: 3000 });
    expect(PERF_LEVELS.latency).toMatchObject({ good: 2000, ok: 5000 });
  });
});

describe('tokens per second: higher is better', () => {
  it('15 and above is good, 6 to 15 ok, below 6 slow', () => {
    expect(perfLevel('tps', 40)).toBe('good');
    expect(perfLevel('tps', 15)).toBe('good');
    expect(perfLevel('tps', 14.9)).toBe('ok');
    expect(perfLevel('tps', 6)).toBe('ok');
    expect(perfLevel('tps', 5.9)).toBe('slow');
    expect(perfLevel('tps', 0)).toBe('slow');
  });
});

describe('time to first token and live frame latency: lower is better', () => {
  it('TTFT below 1 s is good, 1 to 3 s ok, above 3 s slow (in ms)', () => {
    expect(perfLevel('ttft', 999)).toBe('good');
    expect(perfLevel('ttft', 1000)).toBe('ok');
    expect(perfLevel('ttft', 3000)).toBe('ok');
    expect(perfLevel('ttft', 3001)).toBe('slow');
  });
  it('a live frame below 2 s is good, 2 to 5 s ok, above 5 s slow', () => {
    expect(perfLevel('latency', 1999)).toBe('good');
    expect(perfLevel('latency', 2000)).toBe('ok');
    expect(perfLevel('latency', 5000)).toBe('ok');
    expect(perfLevel('latency', 5001)).toBe('slow');
  });
  it('no number, no level', () => {
    expect(perfLevel('tps', NaN)).toBeNull();
    expect(perfLevel('ttft', Infinity)).toBeNull();
    expect(() => perfLevel('nope' as never, 1)).toThrow();
  });
});

describe('gauge', () => {
  it('fills a third per level, fuller is better, bounded 0..1', () => {
    for (const metric of ['tps', 'ttft', 'latency'] as const) {
      const s = PERF_LEVELS[metric], worst = s.higherIsBetter ? 0 : s.ok * 3, best = s.higherIsBetter ? s.good * 3 : 0;
      expect(perfGauge(metric, worst)).toBeCloseTo(0, 5);
      expect(perfGauge(metric, s.ok)).toBeCloseTo(1 / 3, 5);
      expect(perfGauge(metric, best)).toBeCloseTo(1, 5);
    }
    expect(perfGauge('tps', 15)).toBeCloseTo(2 / 3, 5);
    expect(perfGauge('ttft', 1000)).toBeCloseTo(2 / 3, 5);
  });
  it('rises with a better value inside every level', () => {
    expect(perfGauge('tps', 3)).toBeLessThan(perfGauge('tps', 5));
    expect(perfGauge('tps', 8)).toBeLessThan(perfGauge('tps', 12));
    expect(perfGauge('tps', 20)).toBeLessThan(perfGauge('tps', 30));
    expect(perfGauge('ttft', 2500)).toBeLessThan(perfGauge('ttft', 1500));
    expect(perfGauge('ttft', 800)).toBeLessThan(perfGauge('ttft', 200));
    expect(perfGauge('latency', NaN)).toBe(0);
  });
});

describe('legend and trend', () => {
  it('the legend names the thresholds', () => {
    expect(perfLegend('tps')).toBe('Good: at least 15 tokens/s · ok: 6 to 15 · slow: below 6');
    expect(perfLegend('ttft')).toBe('Good: below 1 s · ok: 1 s to 3 s · slow: above 3 s');
    expect(perfLegend('latency')).toBe('Good: below 2 s · ok: 2 s to 5 s · slow: above 5 s');
  });
  it('a trend points in the good direction of its metric, with a 5% tolerance', () => {
    expect(perfTrend('tps', 10, 12)).toBe('better');
    expect(perfTrend('tps', 10, 8)).toBe('worse');
    expect(perfTrend('ttft', 1200, 900)).toBe('better');
    expect(perfTrend('ttft', 1200, 1500)).toBe('worse');
    expect(perfTrend('tps', 10, 10.4)).toBe('same');
    expect(perfTrend('tps', NaN, 10)).toBeNull();
    expect(perfTrend('tps', 0, 10)).toBeNull();
  });
});
