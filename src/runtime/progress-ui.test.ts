// bench/raw/progress-ui.js: the download row of the load stepper (numbers, state and the plain caption) from the runtime's "download" events.
import { describe, expect, it } from 'vitest';
import { describeDownload, mb } from '../../bench/raw/progress-ui.js';

const MB = 2 ** 20;

describe('mb', () => {
  it('shows one decimal below 100 MB and none above', () => {
    expect(mb(12.34 * MB)).toBe('12.3');
    expect(mb(2595 * MB)).toBe('2595');
  });
});

describe('describeDownload', () => {
  it('waits while the size is not known', () => {
    expect(describeDownload({})).toMatchObject({ state: 'waiting', frac: 0, numbers: { text: '–' } });
  });
  it('all files found on this device: the cached state with its own words', () => {
    const d = describeDownload({ loaded: 2595 * MB, total: 2595 * MB, fromCache: 2595 * MB });
    expect(d.state).toBe('cached');
    expect(d.frac).toBe(1);
    expect(d.numbers).toEqual({ text: 'on this device' });
    expect(d.caption).toBe('Already on this device — nothing to download');
    expect(d.detail).toBe('2595 MB');
  });
  it('a download in progress: numbers "loaded / total MB", the percentage and the speed in the caption', () => {
    const d = describeDownload({ loaded: 1280 * MB, total: 2595 * MB, fromCache: 0 }, 24.4);
    expect(d.state).toBe('running');
    expect(d.numbers).toEqual({ main: '1280', of: '2595', unit: 'MB' });
    expect(d.caption).toBe('Downloading the model · 49% · 24 MB/s');
  });
  it('a slow or unknown speed is left out; a part from the cache is said', () => {
    expect(describeDownload({ loaded: 1000 * MB, total: 2595 * MB, fromCache: 900 * MB }, 0.2).caption).toBe('Downloading the model · 39% · part already on this device');
    expect(describeDownload({ loaded: 100 * MB, total: 1000 * MB }, 3.456).caption).toBe('Downloading the model · 10% · 3.5 MB/s');
  });
  it('finished and not from the cache: done with the size', () => {
    const d = describeDownload({ loaded: 2595 * MB, total: 2595 * MB, fromCache: 0 });
    expect(d.state).toBe('done');
    expect(d.numbers).toEqual({ main: '2595', unit: 'MB' });
    expect(d.caption).toBe('Model downloaded · 2595 MB');
  });
  it('98 % in the cache is not "nothing to download": the rest is still downloading', () => {
    expect(describeDownload({ loaded: 2550 * MB, total: 2595 * MB, fromCache: 2550 * MB }).state).toBe('running');
  });
  it('a part of the files in the cache is not "nothing to download"', () => {
    expect(describeDownload({ loaded: 900 * MB, total: 2595 * MB, fromCache: 900 * MB }).state).toBe('running');
  });
});
