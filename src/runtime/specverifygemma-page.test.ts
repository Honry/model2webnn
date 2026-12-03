// bench/raw/specverifygemma.js (the Gemma 4 speculative-decoding cost spike) against the validating mock context: every tensor the page creates / writes / dispatches has the shapes, dtypes and names of the generated
// graphs, nothing throws, every part of the estimate is produced. Needs the generated graphs (python tools/spec_verify_bench_graphs_gemma4.py, git-ignored output) and the built lib/: skipped without them.
// The mock computes nothing, so the on-device CHECK lines (a comparison of numbers) say MISMATCH here; what is tested is the plumbing.
/* eslint-disable @typescript-eslint/no-explicit-any */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { expect, it } from 'vitest';
import { MockBuilder, MockContext } from './mock-ml';

const root = join(__dirname, '..', '..');
const dir = join(root, 'bench', 'packages', 'specverify-bench-gemma4');

it.skipIf(!existsSync(join(dir, 'specverify-gemma4.json')) || !existsSync(join(root, 'lib', 'runtime', 'index.js')))('the specverifygemma page runs against the validating mock', async () => {
  const search = '?L=1024&verify=4,8&chain=2&rounds=2&sets=2&hostRounds=2&lmChain=2';
  const out = { textContent: '' }, status = { textContent: 'running' }, logs: string[] = [];
  const g = globalThis as any;
  g.location = { search, href: `http://localhost/bench/raw/specverifygemma.html${search}` };
  g.document = { getElementById: (id: string) => (id === 'out' ? out : status) };
  g.fetch = async (url: unknown, init?: { method?: string; body?: string }) => {
    if (init?.method === 'POST') { logs.push(JSON.parse(init.body as string).message); return {}; }
    const text = readFileSync(join(dir, String(url).split('/specverify-bench-gemma4/')[1]), 'utf8');
    return { json: async () => JSON.parse(text) };
  };
  const ctx = new MockContext(), write = ctx.writeTensor.bind(ctx);
  ctx.writeTensor = (tensor, data) => { write(tensor, data); ctx.writes.length = 0; };   // validated, not kept (the sets are hundreds of MB)
  ctx.onRead = (_tensor, destination: any) => { for (let i = 0; i < destination.length; i++) destination[i] = Math.sin(i * 0.37 + destination.length) * 0.1; };
  Object.defineProperty(globalThis, 'navigator', { value: { ml: { createContext: async () => ctx } }, configurable: true });
  g.MLGraphBuilder = class extends MockBuilder { constructor(c: any) { super(c); } };
  // @ts-ignore: a plain page script without a declaration file
  await import('../../bench/raw/specverifygemma.js');
  for (let i = 0; i < 6000 && status.textContent === 'running'; i++) await new Promise((r) => setTimeout(r, 100));
  expect(logs.filter((l) => /BUILD FAILED|RUN FAILED|ERROR|FAILED/.test(l))).toEqual([]);
  expect(status.textContent).toBe('done');
  for (const C of [4, 8]) {
    expect(logs.some((l) => l.startsWith(`R L= 1024 C=${C}:`))).toBe(true);
    expect(logs.some((l) => l.startsWith(`VERDICT L= 1024 C=${C}:`) && /GO/.test(l))).toBe(true);
  }
  expect(logs.filter((l) => l.startsWith('RESULT')).length).toBe(3 + 3 + 3 * 4 + 3);   // lm_head x3, tail x3, 4 kinds x3 (L = 1024), head x3
}, 600000);
