// bench/raw/video-plan.js: which times of a clip become frames, how many fit the context, the words of the chip.
import { describe, expect, it } from 'vitest';
import { framesFor, formatDuration, MAX_DECODE_FRAMES, noRoomText, planSampling, SAMPLE_FPS, videoSummary } from '../../bench/raw/video-plan.js';

describe('formatDuration', () => {
  it('seconds, minutes and seconds', () => {
    expect(formatDuration(12)).toBe('12 s');
    expect(formatDuration(11.6)).toBe('12 s');
    expect(formatDuration(65)).toBe('1 min 5 s');
    expect(formatDuration(120)).toBe('2 min');
    expect(formatDuration(0)).toBe('0 s');
  });
});

describe('framesFor', () => {
  it('whole temporal groups of the budget', () => {
    expect(framesFor(700, 76)).toBe(18);   // 9 groups of 76 = 684 <= 700
    expect(framesFor(75, 76)).toBe(0);
    expect(framesFor(1000, 0)).toBe(0);
  });
});

describe('planSampling', () => {
  it('the default: one frame per second from t = 0, the source rate is the sampling rate', () => {
    const plan = planSampling({ duration: 12, fps: 1, maxFrames: 100 });
    expect(plan.count).toBe(12);
    expect(plan.total).toBe(12);
    expect(plan.sampled).toBe(false);
    expect(plan.times).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    expect(plan.runtime).toEqual({ fps: 1, frameIndices: undefined });
  });
  it('0.5 and 2 frames per second', () => {
    expect(planSampling({ duration: 10, fps: 0.5, maxFrames: 100 }).times).toEqual([0, 2, 4, 6, 8]);
    const two = planSampling({ duration: 3, fps: 2, maxFrames: 100 });
    expect(two.times).toEqual([0, 0.5, 1, 1.5, 2, 2.5]);
    expect(two.runtime.fps).toBe(2);
  });
  it('too long for the budget: fewer frames spread over the whole clip, the times go as indices with fps 1', () => {
    const plan = planSampling({ duration: 30, fps: 1, maxFrames: 8 });
    expect(plan.sampled).toBe(true);
    expect(plan.count).toBe(8);
    expect(plan.total).toBe(30);
    expect(plan.times).toEqual([1.875, 5.625, 9.375, 13.125, 16.875, 20.625, 24.375, 28.125]);
    expect(plan.runtime).toEqual({ fps: 1, frameIndices: plan.times });
    expect(plan.times[plan.times.length - 1]).toBeLessThan(30);
  });
  it('nothing fits: no frames and fits = false', () => {
    const plan = planSampling({ duration: 30, fps: 1, maxFrames: 0 });
    expect(plan.fits).toBe(false);
    expect(plan.count).toBe(0);
  });
  it('a very short clip still gives one pair of frames, a very long one is capped', () => {
    expect(planSampling({ duration: 0.4, fps: 1, maxFrames: 50 }).count).toBe(2);
    const long = planSampling({ duration: 3600, fps: 2, maxFrames: 100000 });
    expect(long.count).toBe(MAX_DECODE_FRAMES);
    expect(long.sampled).toBe(true);
  });
  it('never asks for a time at the very end of the clip', () => {
    const plan = planSampling({ duration: 3, fps: 1, maxFrames: 10 });
    expect(Math.max(...plan.times)).toBeLessThanOrEqual(2.95);
    expect(SAMPLE_FPS).toEqual([0.5, 1, 2]);
  });
});

describe('texts', () => {
  it('the chip summary', () => {
    expect(videoSummary({ count: 12, total: 12, sampled: false }, 700, 12)).toBe('12 s · 12 frames · ≈ 700 tokens');
    expect(videoSummary({ count: 8, total: 30, sampled: true }, 1234, 30)).toBe('30 s · sampled 8 of 30 frames · ≈ 1,234 tokens');
    expect(videoSummary({ count: 1, total: 1, sampled: false }, 0, 0.4)).toBe('0 s · 1 frame');
  });
  it('the notice for a context without room', () => {
    expect(noRoomText({ maxLength: 1024, needed: 180 })).toMatch(/no room for this video in the context \(1024 tokens\): even a short clip needs about 180 tokens/);
  });
});

// The preset a video gets is chosen from the SOURCE size and Detail (chooseGrid) and handed to prepareVideo as `grid`, so the chip, the budget and the runtime agree.
import { chooseGrid, imageTokenCount } from './protocol.js';
describe('the grid of a video per Detail (the 15 presets of the Qwen3.5 vision package)', () => {
  const presets: [number, number][] = [[16, 16], [24, 24], [32, 32], [16, 24], [24, 16], [24, 32], [32, 24], [16, 32], [32, 16], [24, 36], [36, 24], [18, 32], [32, 18], [24, 42], [42, 24]];
  const tokens = (w: number, h: number, detail: 'low' | 'auto' | 'high') => imageTokenCount(chooseGrid(presets, w, h, 16, detail), 2);
  it('a small clip (320x240 = 300 patches) is never upscaled far: low, auto and high land on the same 16x24 preset (96 tokens per group)', () => {
    for (const detail of ['low', 'auto', 'high'] as const) expect(chooseGrid(presets, 320, 240, 16, detail)).toEqual([16, 24]);
    expect(tokens(320, 240, 'low')).toBe(96);
  });
  it('a large 16:9 clip follows Detail: 96 / 144 / 252 tokens per group', () => {
    expect([tokens(1280, 720, 'low'), tokens(1280, 720, 'auto'), tokens(1280, 720, 'high')]).toEqual([96, 144, 252]);
  });
});
