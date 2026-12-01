// bench/raw/camera-logic.js: plain camera errors, the scene check, the live settings and the camera frames kept in the history.
import { describe, expect, it } from 'vitest';
import {
  cameraErrorText, cameraOmissions, DEFAULT_LIVE_QUESTION, framesPerMinute, LEFT_OUT_NOTE, LIVE_LENGTHS, LIVE_SPEEDS, meanAbsDiff, parseLiveParams, SCENE_CHANGE_THRESHOLD, sceneChanged, toGray,
} from '../../bench/raw/camera-logic.js';

describe('plain camera errors', () => {
  const named = (name: string) => Object.assign(new Error('x'), { name });
  it('says what to do', () => {
    expect(cameraErrorText(named('NotAllowedError'))).toBe("Camera access was blocked. Allow it in the browser's address bar and try again.");
    expect(cameraErrorText(named('NotFoundError'))).toBe('No camera was found. Connect one and try again.');
    expect(cameraErrorText(named('NotReadableError'))).toBe('The camera is busy in another app. Close that app and try again.');
    expect(cameraErrorText(named('Other'))).toBe('The camera could not be started. Try again.');
  });
  it('a page that is not secure gets its own message', () => {
    expect(cameraErrorText(named('NotAllowedError'), { secure: false })).toBe('The camera needs a secure page (https or localhost).');
  });
});

describe('scene check', () => {
  it('gray is the luma of each pixel', () => {
    expect([...toGray(new Uint8ClampedArray([255, 255, 255, 255, 0, 0, 0, 255]))]).toEqual([255, 0]);
  });
  it('the mean absolute difference, infinite when the sizes differ or there is nothing to compare', () => {
    expect(meanAbsDiff(new Uint8Array([0, 10]), new Uint8Array([4, 6]))).toBe(4);
    expect(meanAbsDiff(new Uint8Array([1]), new Uint8Array([1, 2]))).toBe(Infinity);
    expect(meanAbsDiff(null, new Uint8Array([1]))).toBe(Infinity);
  });
  it('a change below the threshold is unchanged, from the threshold on it changed', () => {
    expect(SCENE_CHANGE_THRESHOLD).toBe(4);
    expect(sceneChanged(new Uint8Array([100, 100]), new Uint8Array([103, 103]))).toBe(false);
    expect(sceneChanged(new Uint8Array([100, 100]), new Uint8Array([104, 104]))).toBe(true);
  });
});

describe('live settings from the URL', () => {
  const parse = (query: string) => parseLiveParams(new URLSearchParams(query));
  it('has defaults', () => {
    expect(parse('')).toEqual({ camera: 'off', question: DEFAULT_LIVE_QUESTION, speed: 'balanced', length: 'normal', interval: 0, skip: true });
  });
  it('reads camera, speed, length, interval, skip and the question', () => {
    expect(parse('camera=live&liveSpeed=fast&liveInterval=2000&liveSkip=0&liveQuestion=Is%20there%20a%20cat%3F')).toEqual({ camera: 'live', question: 'Is there a cat?', speed: 'fast', length: 'short', interval: 2000, skip: false });
    expect(parse('camera=1').camera).toBe('on');
  });
  it('the length follows the speed level unless given, wrong values fall back', () => {
    expect(parse('liveSpeed=detailed').length).toBe('long');
    expect(parse('liveSpeed=detailed&liveLength=short').length).toBe('short');
    expect(parse('liveSpeed=turbo&liveInterval=777').speed).toBe('balanced');
    expect(parse('liveInterval=777').interval).toBe(0);
  });
  it('the speed levels map to a detail and a length of captions', () => {
    expect(LIVE_SPEEDS.fast).toEqual({ detail: 'low', length: 'short' });
    expect(LIVE_SPEEDS.detailed).toEqual({ detail: 'high', length: 'long' });
    expect(LIVE_LENGTHS).toEqual({ short: 24, normal: 48, long: 96 });
  });
});

describe('camera frames in the history', () => {
  const cam = (n: number) => ({ images: Array.from({ length: n }, () => ({ camera: true })) });
  const picture = { images: [{ camera: false }] };
  it('only the newest frame stays by default: older turns lose theirs', () => {
    const [a, b, c] = [cam(1), cam(1), cam(1)];
    const omitted = cameraOmissions([a, b, c], { images: [] }, 1);
    expect([omitted.has(a), omitted.has(b), omitted.has(c)]).toEqual([true, true, false]);
  });
  it('the frame of the new message counts first', () => {
    const [a, b] = [cam(1), cam(1)];
    const omitted = cameraOmissions([a, b], cam(1), 1);
    expect([omitted.has(a), omitted.has(b)]).toEqual([true, true]);
    const two = cameraOmissions([a, b], cam(1), 2);
    expect([two.has(a), two.has(b)]).toEqual([true, false]);
  });
  it('the setting 2 / 3 keeps that many frames; pictures the user attached are never touched', () => {
    const [a, b, c] = [cam(1), cam(1), cam(1)];
    expect([...cameraOmissions([a, b, c], { images: [] }, 3)].length).toBe(0);
    expect(cameraOmissions([a, picture, b], { images: [] }, 1).has(picture)).toBe(false);
  });
  it('a turn is judged as a whole', () => {
    const [a, b] = [cam(2), cam(1)];
    const omitted = cameraOmissions([a, b], { images: [] }, 2);
    expect([omitted.has(a), omitted.has(b)]).toEqual([true, false]);
  });
  it('the replacement line', () => { expect(LEFT_OUT_NOTE).toBe('(earlier camera view left out)'); });
});

describe('frames per minute', () => {
  it('counts the frames of the last minute over the time they took', () => {
    expect(framesPerMinute([0, 2000, 4000, 6000], 6000)).toBe(40);
    expect(framesPerMinute([], 1000)).toBe(0);
    expect(framesPerMinute([0, 100000], 100000)).toBe(1);
  });
});

describe('a picture the user took is never left out', () => {
  const auto = { camera: true }, snapshot = { snapshot: true };   // camera-ui.js: camAuto frames are { camera: true }, the shutter's pictures are { snapshot: true }
  it('only automatically attached frames are subject to omission', () => {
    const history = [{ images: [snapshot] }, { images: [auto] }, { images: [snapshot, auto] }];
    const omitted = cameraOmissions(history as any, { images: [auto] } as any, 1);
    expect([...omitted].map((turn) => history.indexOf(turn as any)).sort()).toEqual([1, 2]);   // the snapshot-only turn keeps its picture; the two turns with an automatic frame lose it
    expect(cameraOmissions([{ images: [snapshot] }, { images: [snapshot] }] as any, { images: [snapshot] } as any, 1).size).toBe(0);
  });
});
