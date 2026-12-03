// bench/raw/specverifyqwen35.js (the Qwen3.5 speculative-decoding cost spike) against the validating mock context: every tensor the page creates / writes / dispatches has the shapes, dtypes and names of the generated
// graphs, nothing throws, every part of the estimate is produced. Needs the generated graphs (python tools/spec_verify_bench_graphs_qwen35.py, git-ignored output) and the built lib/: skipped without them.
// The mock computes nothing, so the on-device CHECK lines (a comparison of numbers) say MISMATCH here; what is tested is the plumbing.
/* eslint-disable @typescript-eslint/no-explicit-any */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { expect, it } from 'vitest';
import { MockBuilder, MockContext } from './mock-ml';

const root = join(__dirname, '..', '..');
const dir = join(root, 'bench', 'packages', 'specverify-bench-qwen35');

it.skipIf(!existsSync(join(dir, 'specverify-qwen35.json')) || !existsSync(join(root, 'lib', 'runtime', 'index.js')))('the specverifyqwen35 page runs against the validating mock', async () => {
  const search = '?L=1024&verify=4,8&chain=2&rounds=2&sets=2&hostRounds=2&lmChain=2';
  const out = { textContent: '' }, status = { textContent: 'running' }, logs: string[] = [];
  const g = globalThis as any;
  g.location = { search, href: `http://localhost/bench/raw/specverifyqwen35.html${search}` };
  g.document = { getElementById: (id: string) => (id === 'out' ? out : status) };
  g.fetch = async (url: unknown, init?: { method?: string; body?: string }) => {
    if (init?.method === 'POST') { logs.push(JSON.parse(init.body as string).message); return {}; }
    const text = readFileSync(join(dir, String(url).split('/specverify-bench-qwen35/')[1]), 'utf8');
    return { json: async () => JSON.parse(text) };
  };
  const ctx = new MockContext(), write = ctx.writeTensor.bind(ctx);
  ctx.writeTensor = (tensor, data) => { write(tensor, data); ctx.writes.length = 0; };   // validated, not kept (the sets are hundreds of MB)
  ctx.onRead = (_tensor, destination: any) => { for (let i = 0; i < destination.length; i++) destination[i] = Math.sin(i * 0.37 + destination.length) * 0.1; };
  Object.defineProperty(globalThis, 'navigator', { value: { ml: { createContext: async () => ctx } }, configurable: true });
  g.MLGraphBuilder = class extends MockBuilder { constructor(c: any) { super(c); } };
  // @ts-ignore: a plain page script without a declaration file
  await import('../../bench/raw/specverifyqwen35.js');
  for (let i = 0; i < 6000 && status.textContent === 'running'; i++) await new Promise((r) => setTimeout(r, 100));
  expect(logs.filter((l) => /BUILD FAILED|RUN FAILED|ERROR|FAILED/.test(l))).toEqual([]);
  expect(status.textContent).toBe('done');
  for (const C of [4, 8]) for (const core of ['unrolled', 'chunk']) {
    expect(logs.some((l) => l.startsWith(`PASS L= 1024 verify C=${C} ${core}`)), `PASS C=${C} ${core}`).toBe(true);
    for (const head of ['R', 'VERDICT', 'RERUN']) expect(logs.some((l) => l.startsWith(`${head} L= 1024 C=${C} ${core}`)), `${head} C=${C} ${core}`).toBe(true);
    expect(logs.some((l) => l.startsWith(`ROUND L= 1024 C=${C} ${core}: acceptance 0.85`))).toBe(true);
    expect(logs.some((l) => l.startsWith(`CHECK block linear C=${C} ${core} RE-RUN`)), `re-run check C=${C} ${core}`).toBe(true);   // the re-run with fewer valid rows is checked for every linear verify graph
  }
  expect(logs.some((l) => l.startsWith('BEST L= 1024 C=4'))).toBe(true);
  // lm_head x3 (C = 1, 4, 8), tail x3, linear blocks (decode + 2 cores x 2 C), head x5 + state-advance x4, full attention (L = 1024) x3, 2 kinds of groups x (decode + 2 cores x 2 C)
  expect(logs.filter((l) => l.startsWith('RESULT')).length).toBe(3 + 3 + 5 + (5 + 4) + 3 + 2 * 5);
  expect(logs.some((l) => l.startsWith('CHECK head linear') && /new_recurrent_state/.test(l))).toBe(true);   // the state of the HEAD is compared too
}, 900000);
