// bench/raw/live-loop.js: the control loop of the live camera mode, with fakes for the camera, the model and the clock.
import { describe, expect, it } from 'vitest';
import { createLiveLoop, MAX_RUN_MS, SKIP_POLL_MS } from '../../bench/raw/live-loop.js';
import { sceneChanged } from '../../bench/raw/camera-logic.js';

/** a manual clock: sleep advances it, ask takes `askMs` of it */
function harness(options: { frames?: Uint8Array[]; askMs?: number; interval?: number; skip?: boolean; maxRunMs?: number; stopAfter?: number; fps?: number } = {}) {
  const log: string[] = [], events: any[] = [], sleeps: number[] = [], asked: any[] = [];
  let t = 0, captured = 0, concurrent = 0, maxConcurrent = 0, loop: any;
  const frames = options.frames ?? [new Uint8Array([10, 10, 10, 10])];
  const counter = () => (options.fps ? Math.floor((t * options.fps) / 1000) : 0);   // the camera's frame number at this moment of the fake clock
  const loopOptions = {
    capture: async () => { const gray = frames[Math.min(captured, frames.length - 1)]; captured++; return { image: { n: captured }, gray, index: counter() }; },
    ask: async (frame: any, _signal: AbortSignal, onText: (text: string) => void) => {
      concurrent++; maxConcurrent = Math.max(maxConcurrent, concurrent); asked.push(frame);
      try { onText('partial'); t += options.askMs ?? 100; return { text: `caption ${asked.length}` }; } finally { concurrent--; }
    },
    now: () => t,
    sleep: async (ms: number) => { sleeps.push(ms); t += ms; await Promise.resolve(); },
    onEvent: (e: any) => { events.push(e); if (options.stopAfter && e.type === 'caption' && loop.stats.processed >= options.stopAfter) loop.pause('test'); },
    frameCounter: options.fps ? counter : null, intervalMs: options.interval ?? 0, skipUnchanged: options.skip ?? true, changed: sceneChanged, maxRunMs: options.maxRunMs ?? MAX_RUN_MS,
  };
  loop = createLiveLoop(loopOptions as any);
  return { loop, events, sleeps, asked, log, get maxConcurrent() { return maxConcurrent; }, get t() { return t; } };
}

const still = new Uint8Array(64).fill(100), moved = new Uint8Array(64).fill(160);

describe('one inference at a time, the frame is taken when the loop is ready', () => {
  it('never runs two generations at once and runs the first frame even when skipping is on', async () => {
    const h = harness({ stopAfter: 3, skip: false });
    await h.loop.start(); await h.loop.idle();
    expect(h.asked.length).toBe(3);
    expect(h.maxConcurrent).toBe(1);
    expect(h.loop.state).toBe('paused');
    expect(h.events.filter((e) => e.type === 'caption').map((e) => e.text)).toEqual(['caption 1', 'caption 2', 'caption 3']);
  });
  it('the first frame always runs, an unchanged one is skipped and counted, a changed one runs', async () => {
    const h = harness({ frames: [still, still, still, moved], stopAfter: 2 });
    await h.loop.start(); await h.loop.idle();
    expect(h.asked.length).toBe(2);
    expect(h.loop.stats.skipped).toBe(2);
    expect(h.events.filter((e) => e.type === 'skipped').length).toBe(2);
    expect(h.sleeps.filter((ms) => ms === SKIP_POLL_MS).length).toBe(2);   // as fast as possible: it looks again after a short poll, not in a busy loop
  });
  it('with skipping off identical frames are all processed', async () => {
    const h = harness({ frames: [still], stopAfter: 3, skip: false });
    await h.loop.start(); await h.loop.idle();
    expect(h.loop.stats.skipped).toBe(0);
    expect(h.asked.length).toBe(3);
  });
});

describe('the interval and the dropped frames', () => {
  it('waits for max(interval - elapsed, 0) after a caption', async () => {
    const fast = harness({ interval: 1000, askMs: 300, stopAfter: 2, skip: false });
    await fast.loop.start(); await fast.loop.idle();
    expect(fast.sleeps[0]).toBe(700);   // 1000 - 300 spent on the frame
    const slow = harness({ interval: 1000, askMs: 1500, stopAfter: 2, skip: false });
    await slow.loop.start(); await slow.loop.idle();
    expect(slow.sleeps.filter((ms) => ms > 0)).toEqual([]);   // the frame took longer than the interval: no wait
  });
  it('counts the camera frames that arrived while the model was busy as dropped (only the newest is used)', async () => {
    const h = harness({ stopAfter: 3, skip: false, fps: 60, askMs: 100 });   // 60 fps, 100 ms per caption: 6 frames arrive during each caption, the newest of them is used next, 5 are dropped
    await h.loop.start(); await h.loop.idle();
    expect(h.loop.stats.dropped).toBe(15);   // three captions, 5 dropped each
    expect(h.events.some((e) => e.type === 'dropped')).toBe(true);
  });
  it('frames skipped because the scene did not change are counted as skipped, not as dropped', async () => {
    const h = harness({ frames: [still, still, moved], stopAfter: 2, fps: 60, askMs: 100 });
    await h.loop.start(); await h.loop.idle();
    expect(h.loop.stats.skipped).toBe(1);
    expect(h.loop.stats.dropped).toBe(10);   // only the two captions dropped frames
  });
  it('the interval can change while running', async () => {
    const h = harness({ interval: 0, askMs: 100, stopAfter: 2, skip: false });
    h.loop.setInterval(500);
    await h.loop.start(); await h.loop.idle();
    expect(h.sleeps[0]).toBe(400);
  });
});

describe('invalidate: a change of the settings makes the next frame run', () => {
  it('an unchanged scene is processed again after invalidate()', async () => {
    let invalidated = false;
    const events: any[] = [];
    // after the first caption the user changes the instruction; the camera still shows the same scene
    const result = createLiveLoop({
      capture: async () => ({ image: {}, gray: still, index: 0 }),
      ask: async () => ({ text: 'caption' }),
      now: (() => { let t = 0; return () => t; })(), sleep: (() => { let n = 0; return async () => { if (++n > 6) result.pause('test'); }; })(),
      changed: sceneChanged,
      onEvent: (e: any) => { events.push(e); if (e.type === 'caption' && !invalidated) { invalidated = true; result.invalidate(); } },
    } as any);
    await result.start(); await result.idle();
    const captions = events.filter((e) => e.type === 'caption').length, skipped = events.filter((e) => e.type === 'skipped').length;
    expect(captions).toBe(2);   // the first frame, and the next one right after the invalidation
    expect(skipped).toBeGreaterThan(0);   // afterwards the unchanged scene is skipped again
  });
  it('an invalidation made while a caption is running applies to the next frame (it is not lost)', async () => {
    const events: any[] = [];
    let loop: any, calls = 0, sleeps = 0;
    loop = createLiveLoop({
      capture: async () => ({ image: {}, gray: still, index: 0 }),
      ask: async () => { calls++; if (calls === 1) loop.invalidate(); return { text: 'c' + calls }; },   // the instruction changes while the first caption is generated
      now: () => 0, sleep: async () => { if (++sleeps > 4) loop.pause('test'); }, changed: sceneChanged, onEvent: (e: any) => events.push(e),
    } as any);
    await loop.start(); await loop.idle();
    expect(calls).toBe(2);
  });
});

describe('abort, pause, resume, stop, limits', () => {
  /** an ask that waits until it is aborted */
  function blocking() {
    let t = 0;
    const events: any[] = [];
    let started: () => void = () => {};
    const gotFirst = new Promise<void>((r) => (started = r));
    const loop = createLiveLoop({
      capture: async () => ({ image: {}, gray: still, index: 1 }),
      ask: (_frame: any, signal: AbortSignal, onText: (text: string) => void) => new Promise((_resolve, reject) => { onText('so far'); started(); signal.addEventListener('abort', () => reject(new Error('aborted'))); }),
      now: () => t, sleep: async (ms: number) => { t += ms; }, onEvent: (e: any) => events.push(e),
    } as any);
    return { loop, events, gotFirst };
  }
  it('pause aborts the running generation, keeps the partial text and the loop can resume', async () => {
    const { loop, events, gotFirst } = blocking();
    loop.start(); await gotFirst;
    await loop.pause('typing');
    expect(loop.state).toBe('paused');
    expect(events.find((e) => e.type === 'aborted')?.text).toBe('so far');
    expect(events.some((e) => e.type === 'caption')).toBe(false);
    expect(events.find((e) => e.type === 'state' && e.state === 'paused')?.reason).toBe('typing');
    loop.resume();
    expect(loop.state).toBe('running');
    await loop.stop();
    expect(loop.state).toBe('stopped');
  });
  it('an error in ask pauses the loop and is reported', async () => {
    let t = 0; const events: any[] = [];
    const loop = createLiveLoop({ capture: async () => ({ image: {}, gray: still }), ask: async () => { throw new Error('boom'); }, now: () => t, sleep: async (ms: number) => { t += ms; }, onEvent: (e: any) => events.push(e) } as any);
    await loop.start(); await loop.idle();
    expect(loop.state).toBe('paused');
    expect(events.find((e) => e.type === 'error')?.error.message).toBe('boom');
  });
  it('pauses by itself after the maximum run time', async () => {
    const h = harness({ askMs: 1000, maxRunMs: 3500, skip: false });
    await h.loop.start(); await h.loop.idle();
    expect(h.loop.state).toBe('paused');
    expect(h.events.some((e) => e.type === 'autopause')).toBe(true);
    expect(h.asked.length).toBe(4);   // 0, 1000, 2000, 3000 ms: the 5th would start at 4000 > 3500
  });
  it('a restart resets the counters', async () => {
    const h = harness({ frames: [still, moved], stopAfter: 1, skip: false });
    await h.loop.start(); await h.loop.idle();
    expect(h.loop.stats.processed).toBe(1);
    await h.loop.start(); await h.loop.idle();
    expect(h.loop.stats.processed).toBe(1);
  });
});
