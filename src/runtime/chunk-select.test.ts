// bench/raw/chunk-select.js: the logic of the "Prefill chunks" multi-select.
import { describe, expect, it } from 'vitest';
import { chunksSummary, currentSelection, ignoredSizes, parseSizes, sameSet, sizesText, toggleSize } from '../../bench/raw/chunk-select.js';

const AVAILABLE = [64, 128, 256, 512];

describe('parse and format', () => {
  it('reads a comma list (spaces allowed, duplicates and junk dropped), sorted', () => {
    expect(parseSizes('256, 64,64 , x, -3, 0')).toEqual([64, 256]);
    expect(parseSizes('')).toEqual([]);
    expect(parseSizes(null)).toEqual([]);
  });
  it('writes the selection sorted', () => { expect(sizesText([256, 64, 128])).toBe('64,128,256'); });
});

describe('current selection', () => {
  it('keeps the sizes the package has and drops the others', () => {
    expect(currentSelection('64,128,1024', AVAILABLE, 256)).toEqual([64, 128]);
  });
  it('falls back to the single chunk size, else the smallest available', () => {
    expect(currentSelection('', AVAILABLE, 256)).toEqual([256]);
    expect(currentSelection('1024', AVAILABLE, 256)).toEqual([256]);
    expect(currentSelection('', AVAILABLE, 16)).toEqual([64]);
    expect(currentSelection('', [], 256)).toEqual([]);
  });
});

describe('toggle', () => {
  it('adds and removes a size, the selection stays sorted', () => {
    expect(toggleSize([64], 256, AVAILABLE)).toEqual([64, 256]);
    expect(toggleSize([64, 256], 64, AVAILABLE)).toEqual([256]);
    expect(toggleSize([256], 64, AVAILABLE)).toEqual([64, 256]);
  });
  it('at least one chip stays selected', () => { expect(toggleSize([256], 256, AVAILABLE)).toEqual([256]); });
  it('a size the package does not have cannot be selected', () => { expect(toggleSize([64], 1024, AVAILABLE)).toEqual([64]); });
});

describe('summary and URL values', () => {
  it('the collapsed Advanced header shows a selection only when it is not the default', () => {
    expect(chunksSummary([64, 128], [128, 64])).toBe('');
    expect(chunksSummary([64, 256], [64, 128])).toBe('chunks 64+256');
    expect(chunksSummary([256], [256])).toBe('');
  });
  it('same set ignores the order', () => { expect(sameSet([1, 2], [2, 1])).toBe(true); expect(sameSet([1], [1, 2])).toBe(false); });
  it('lists the sizes a URL asked for that the package lacks', () => {
    expect(ignoredSizes([64, 512, 1024, 1024], [64, 128, 256])).toEqual([512, 1024]);
    expect(ignoredSizes([], [64])).toEqual([]);
  });
});
