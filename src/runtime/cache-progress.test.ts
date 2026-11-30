import { readFileSync } from 'node:fs';
import { afterEach, describe, expect, it } from 'vitest';
import { Gemma4LLM } from './llm-gemma4.js';
import { LLM } from './llm.js';
import { Qwen35LLM } from './llm-qwen35.js';
import { CachedSource, openPackage, type PackageSource } from './package.js';
import { installMockBuilder, MockContext } from './mock-ml.js';

// What the page shows while a model loads: the weight files are read lazily (a few ahead of the upload, the graphs are built in between), so the runtime asks the local cache first which files it holds
// (sizes only) and reports it, counts those as loaded from the start, and reports a refused cache write once. A minimal in-memory OPFS with counters stands in for the browser.
class FakeFile { constructor(public data: ArrayBuffer, private counter: { reads: number }) {} get size() { return this.data.byteLength; } arrayBuffer() { this.counter.reads++; return Promise.resolve(this.data); } }
class FakeDirectory {
  directories = new Map<string, FakeDirectory>(); files = new Map<string, FakeFile>();
  constructor(private counter: { reads: number }, private failWrites: { on: boolean }) {}
  async getDirectoryHandle(name: string, o?: { create?: boolean }) { if (!this.directories.has(name)) { if (!o?.create) throw new Error('NotFound'); this.directories.set(name, new FakeDirectory(this.counter, this.failWrites)); } return this.directories.get(name) as FakeDirectory; }
  async getFileHandle(name: string, o?: { create?: boolean }) {
    if (!this.files.has(name)) { if (!o?.create) throw new Error('NotFound'); this.files.set(name, new FakeFile(new ArrayBuffer(0), this.counter)); }
    const files = this.files, counter = this.counter, failWrites = this.failWrites;
    return { getFile: async () => files.get(name) as FakeFile, createWritable: async () => { if (failWrites.on) throw new Error('QuotaExceededError'); return { write: async (d: ArrayBuffer) => { files.set(name, new FakeFile(d, counter)); }, close: async () => {} }; } };
  }
  async removeEntry(name: string) { this.files.delete(name); this.directories.delete(name); }
  async *entries() { for (const k of [...this.files.keys(), ...this.directories.keys()]) yield [k, null]; }
}

function setup() {
  const counter = { reads: 0 }, failWrites = { on: false }, root = new FakeDirectory(counter, failWrites);
  Object.defineProperty(globalThis, 'navigator', { value: { storage: { getDirectory: async () => root } }, configurable: true });
  return { root, counter, failWrites };
}
const sourceOf = (name: string): PackageSource => {
  const dir = new URL(`../../tests/golden/${name}/`, import.meta.url);
  return {
    id: name,
    text: async (path) => readFileSync(new URL(path, dir), 'utf8'),
    bytes: async (path) => { const b = readFileSync(new URL(path, dir)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); },
    slice: async (path, start, end) => { const b = readFileSync(new URL(path, dir)); return b.buffer.slice(b.byteOffset + start, b.byteOffset + end); },
  };
};
type Event = { stage: string; message?: string; loaded?: number; total?: number; fromCache?: number };
const last = <T>(list: T[]): T => list[list.length - 1];
const downloads = (events: Event[]) => events.filter((e) => e.stage === 'download');
const cacheDirectory = async (root: FakeDirectory, name: string) => (await root.getDirectoryHandle('m2w-packages')).getDirectoryHandle(encodeURIComponent(name));

describe('CachedSource.coverage', () => {
  afterEach(() => { delete (globalThis as any).navigator; });

  it('tells which files the cache holds by name and size, without reading a file', async () => {
    const { counter } = setup();
    const inner: PackageSource = { id: 'pkg', text: async () => '', bytes: async () => new Uint8Array([1, 2, 3, 4]).buffer };
    const source = new CachedSource(inner);
    source.setFiles([{ path: 'weights/a.bin', bytes: 4, sha256: 'aa'.repeat(32) }, { path: 'weights/b.bin', bytes: 4, sha256: 'bb'.repeat(32) }, { path: 'weights/c.bin', bytes: 9, sha256: 'cc'.repeat(32) }]);
    expect([...(await source.coverage(['weights/a.bin', 'weights/b.bin'])).values()]).toEqual([false, false]);   // an empty cache (the directory does not exist yet)
    await source.bytes('weights/a.bin');
    counter.reads = 0;
    const covered = await source.coverage(['weights/a.bin', 'weights/b.bin', 'weights/c.bin', 'weights/unlisted.bin']);
    expect([...covered]).toEqual([['weights/a.bin', true], ['weights/b.bin', false], ['weights/c.bin', false], ['weights/unlisted.bin', false]]);
    expect(counter.reads).toBe(0);   // names and sizes only
  });

  it('a cached entry of the wrong size does not count; a recompiled file (another sha256) does not count', async () => {
    const { root } = setup();
    const inner: PackageSource = { id: 'pkg', text: async () => '', bytes: async () => new Uint8Array([1, 2, 3, 4]).buffer };
    const source = new CachedSource(inner);
    source.setFiles([{ path: 'weights/a.bin', bytes: 4, sha256: 'aa'.repeat(32) }]);
    await source.bytes('weights/a.bin');
    source.setFiles([{ path: 'weights/a.bin', bytes: 5, sha256: 'aa'.repeat(32) }]);
    expect((await source.coverage(['weights/a.bin'])).get('weights/a.bin')).toBe(false);
    source.setFiles([{ path: 'weights/a.bin', bytes: 4, sha256: 'dd'.repeat(32) }]);
    expect((await source.coverage(['weights/a.bin'])).get('weights/a.bin')).toBe(false);
    expect((await (await cacheDirectory(root, 'pkg')).files.size)).toBe(1);
  });

  it('reports a refused cache write through onCacheError and still returns the data', async () => {
    const { failWrites } = setup();
    failWrites.on = true;
    const inner: PackageSource = { id: 'pkg', text: async () => '', bytes: async () => new Uint8Array([1, 2, 3, 4]).buffer };
    const source = new CachedSource(inner), failed: string[] = [];
    source.setFiles([{ path: 'weights/a.bin', bytes: 4, sha256: 'aa'.repeat(32) }]);
    source.onCacheError = (path) => failed.push(path);
    expect(new Uint8Array(await source.bytes('weights/a.bin'))).toEqual(new Uint8Array([1, 2, 3, 4]));
    expect(failed).toEqual(['weights/a.bin']);
  });
});

describe('the download progress of a load', () => {
  afterEach(() => { delete (globalThis as any).navigator; });
  const load = async (name: string, kind: 'llm' | 'gemma' | 'qwen', events: Event[]) => {
    installMockBuilder();
    const options = { context: new MockContext(), cache: true, onProgress: (e: Event) => events.push(e) };
    const llm: any = await (kind === 'llm' ? LLM : kind === 'gemma' ? Gemma4LLM : Qwen35LLM).load(sourceOf(name), options as any);
    llm.destroy();
    return llm;
  };
  const cases = [['tiny-package', 'llm'], ['tiny-gemma4-package', 'gemma'], ['tiny-qwen35-package', 'qwen']] as const;

  it.each(cases)('%s: an empty cache is reported first (nothing found), the download then counts up to the total', async (name, kind) => {
    setup();
    const events: Event[] = [];
    await load(name, kind, events);
    const d = downloads(events);
    expect(d[0]).toMatchObject({ stage: 'download', loaded: 0, fromCache: 0, message: 'checked the local cache' });
    const total = d[0].total as number;
    expect(total).toBeGreaterThan(0);
    expect(last(d)).toMatchObject({ loaded: total, total });
    for (let i = 1; i < d.length; i++) expect(d[i].loaded as number).toBeGreaterThanOrEqual(d[i - 1].loaded as number);   // monotonic
    expect(events.filter((e) => e.stage === 'cache')).toEqual([]);
  });

  it.each(cases)('%s: a fully cached model says so before the first read and keeps loaded == total in every event', async (name, kind) => {
    const { counter } = setup();
    await load(name, kind, []);   // fills the cache
    const events: Event[] = [];
    counter.reads = 0;
    await load(name, kind, events);
    const d = downloads(events);
    expect(d[0]).toMatchObject({ loaded: d[0].total, fromCache: d[0].total, message: 'checked the local cache' });
    expect(d.every((e) => e.loaded === e.total && e.fromCache === e.total)).toBe(true);
    // the first event comes before any weight file is read from the cache
    expect(events.indexOf(d[0])).toBeLessThan(events.findIndex((e) => e.stage === 'embedding'));
  });

  it('a partly cached model: the first event is the bytes of the cached files, the rest is downloaded', async () => {
    const { root } = setup();
    await load('tiny-package', 'llm', []);
    const directory = await cacheDirectory(root, 'tiny-package');
    const gone = [...directory.files.keys()].filter((n) => n.includes('layer_001') || n.includes('layer_002'));
    expect(gone.length).toBe(2);
    const sizes = gone.map((n) => (directory.files.get(n) as FakeFile).size);
    for (const n of gone) directory.files.delete(n);
    const events: Event[] = [];
    await load('tiny-package', 'llm', events);
    const d = downloads(events), total = d[0].total as number;
    expect(d[0]).toMatchObject({ loaded: total - sizes[0] - sizes[1], fromCache: total - sizes[0] - sizes[1] });
    expect(last(d)).toMatchObject({ loaded: total });
    for (let i = 1; i < d.length; i++) expect(d[i].loaded as number).toBeGreaterThanOrEqual(d[i - 1].loaded as number);
    expect(last(d)?.fromCache).toBe(total - sizes[0] - sizes[1]);   // the two re-downloaded files do not count as from the cache
  });

  it('a file the check counted as cached but that is downloaded after all does not stay in fromCache', async () => {
    const { root } = setup();
    await load('tiny-package', 'llm', []);
    const directory = await cacheDirectory(root, 'tiny-package');
    const events: Event[] = [];
    installMockBuilder();
    const options = { context: new MockContext(), cache: true, onProgress: (e: Event) => { events.push(e); if (e.message === 'checked the local cache') directory.files.clear(); } };   // the entries vanish after the check (evicted)
    const llm: any = await LLM.load(sourceOf('tiny-package'), options as any);
    llm.destroy();
    const d = downloads(events), total = d[0].total as number;
    expect(d[0]).toMatchObject({ loaded: total, fromCache: total });   // what the check saw
    expect(last(d)).toMatchObject({ loaded: total, fromCache: 0 });    // what really came from the cache
    for (let i = 1; i < d.length; i++) expect(d[i].loaded as number).toBeGreaterThanOrEqual(d[i - 1].loaded as number);
  });

  it('a source without a cache (a plain URL / directory source) emits no cache check', async () => {
    const events: Event[] = [];
    installMockBuilder();
    const llm = await LLM.load(sourceOf('tiny-package'), { context: new MockContext(), cache: false, onProgress: (e) => events.push(e) });
    llm.destroy();
    expect(downloads(events).some((e) => e.message === 'checked the local cache')).toBe(false);
    expect(last(downloads(events))?.loaded).toBe(last(downloads(events))?.total);
  });

  it('a cache write that the browser refuses is reported ONCE as a cache event, and the load goes on', async () => {
    const { failWrites } = setup();
    failWrites.on = true;
    const events: Event[] = [];
    await load('tiny-package', 'llm', events);
    const warnings = events.filter((e) => e.stage === 'cache');
    expect(warnings.length).toBe(1);
    expect(warnings[0].message).toMatch(/^could not store .+ in the local cache \(storage full\?\)$/);
    expect(last(events)?.stage).toBe('ready');
  });

  it('openPackage hands the cache to the runtime: the source of a package opened with cache has coverage()', async () => {
    setup();
    const pkg = await openPackage(sourceOf('tiny-package'), true);
    expect(typeof pkg.source.coverage).toBe('function');
    expect(typeof (await openPackage(sourceOf('tiny-package'), false)).source.coverage).toBe('undefined');
  });
});
