// bench/raw/lmheadmode.js (the lm_head table-as-input spike) against the validating mock context: every tensor the page creates / writes / dispatches has the shapes, dtypes and names of the generated graphs
// (constant and input form, 1 and 8 rows, one part and three parts), the table is written once into device tensors and bound to both input graphs, nothing throws, every line of the report is produced.
// Needs the generated graphs (python tools/lm_head_mode_bench_graphs.py, git-ignored output; for the three-part case also `--no-tiny --tensor-limit 131072 --out bench/packages/lmhead-mode-bench-parts
// tests/golden/tiny-gemma4-package tests/golden/tiny-qwen35-package`) and the built lib/: skipped without them. The mock computes nothing; the logits are a pattern that depends on the scale of table part 0, so
// the equality and the rewrite checks can say OK, and the page ends with GO.
/* eslint-disable @typescript-eslint/no-explicit-any */
import { appendFileSync, existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { beforeEach, expect, it, vi } from 'vitest';
import { MockBuilder, MockContext } from './mock-ml';

const root = join(__dirname, '..', '..');
const lib = existsSync(join(root, 'lib', 'runtime', 'index.js'));
const has = (name: string) => existsSync(join(root, 'bench', 'packages', name, 'lmheadmode.json'));

beforeEach(() => { vi.resetModules(); });

async function runPage(search: string) {
  const out = { textContent: '' }, status = { textContent: 'running' }, logs: string[] = [];
  const g = globalThis as any;
  g.location = { search, href: `http://localhost/bench/raw/lmheadmode.html${search}` };
  g.document = { getElementById: (id: string) => (id === 'out' ? out : status) };
  g.fetch = async (url: unknown, init?: { method?: string; body?: string }) => {
    if (init?.method === 'POST') { logs.push(JSON.parse(init.body as string).message); return {}; }
    const text = readFileSync(join(root, 'bench', 'packages', String(url).split('/bench/packages/')[1]), 'utf8');
    return { json: async () => JSON.parse(text) };
  };
  const ctx = new MockContext(), write = ctx.writeTensor.bind(ctx);
  let version = 0;
  ctx.writeTensor = (tensor, data) => {
    write(tensor, data); ctx.writes.length = 0;   // validated, not kept
    if (tensor.dataType === 'float16' && tensor.shape.length === 2 && tensor.shape[1] === 1 && tensor.id === firstScale()) {   // the scale of table part 0: the logits of its rows depend on it
      const bytes = data as any;
      version = new (globalThis as any).Float16Array(bytes.buffer, bytes.byteOffset, 1)[0] * 1000;
    }
  };
  const firstScale = () => (ctx.tensors.find((t) => !t.destroyed && t.dataType === 'float16' && t.shape.length === 2 && t.shape[1] === 1) ?? { id: -1 }).id;
  ctx.onRead = (tensor, destination: any) => {
    const V = tensor.shape[2], block = ctx.tensors.find((t) => !t.destroyed && t.dataType === 'float16' && t.shape.length === 2 && t.shape[1] === 1)?.shape[0] ?? V;
    for (let i = 0; i < destination.length; i++) { const j = i % V; destination[i] = Math.sin(j * 0.37) * 0.1 * (1 + (j < block ? version : 0)); }   // the same for every row and both forms
  };
  Object.defineProperty(globalThis, 'navigator', { value: { ml: { createContext: async () => ctx } }, configurable: true });
  g.MLGraphBuilder = class extends MockBuilder { constructor(c: any) { super(c); } };
  // @ts-ignore: a plain page script without a declaration file
  await import('../../bench/raw/lmheadmode.js');
  for (let i = 0; i < 3000 && status.textContent === 'running'; i++) await new Promise((r) => setTimeout(r, 20));
  if (process.env.PAGE_LOG_FILE) appendFileSync(process.env.PAGE_LOG_FILE, `${logs.join(String.fromCharCode(10))}${String.fromCharCode(10)}`);   // PAGE_LOG_FILE=<path> npx vitest run src/runtime/lmheadmode-page.test.ts: the report the page wrote
  return { logs, status: status.textContent, ctx };
}

const common = 'chain=2&rounds=2&slow=1000';

it.skipIf(!has('lmhead-mode-bench') || !lib)('the lmheadmode page runs against the validating mock (the tiny packages, one table part)', async () => {
  const models = ['tiny-package', 'tiny-gemma4-package', 'tiny-qwen35-package'];
  const { logs, status } = await runPage(`?dir=../packages/lmhead-mode-bench/&models=${models.join(',')}&${common}`);
  expect(logs.filter((l) => /BUILD FAILED|RUN FAILED|ERROR|TABLE TENSORS FAILED/.test(l))).toEqual([]);
  expect(status).toBe('done');
  for (const name of models) {
    expect(logs.some((l) => l.startsWith(`VERDICT ${name}: GO`))).toBe(true);
    expect(logs.some((l) => l.startsWith(`CHECK ${name} C=1 input vs constant`) && /: OK/.test(l))).toBe(true);
    expect(logs.some((l) => l.startsWith(`CHECK ${name} C=8 input vs constant`) && /: OK/.test(l))).toBe(true);
    expect(logs.some((l) => l.startsWith(`CHECK ${name} shared tensors, C=8 input graph vs C=1 input graph`) && /: OK/.test(l))).toBe(true);
    expect(logs.some((l) => l.startsWith(`CHECK ${name} shared tensors, ONE set of`) && /: OK/.test(l) && /restored: OK/.test(l))).toBe(true);
    expect(logs.filter((l) => l.startsWith(`RESULT ${name}`)).length).toBe(2 * 2 + 1);   // 2 rows x 2 forms + the shared chain
    expect(logs.filter((l) => l.startsWith(`R ${name} C=`)).length).toBe(2);
    expect(logs.some((l) => l.startsWith(`SAVING ${name}:`))).toBe(true);
    expect(logs.some((l) => l.startsWith(`MEMORY ${name}:`))).toBe(true);
  }
  expect(logs.some((l) => l.startsWith('VERDICT ALL: GO'))).toBe(true);
  // one model at a time: the MEMORY line of a model comes before the MODEL line of the next one
  const order = logs.map((l, i) => [l, i] as const).filter(([l]) => /^(MODEL|MEMORY) /.test(l)).map(([l]) => l.split(':')[0]);
  expect(order).toEqual(models.flatMap((n) => [`MODEL ${n}`, `MEMORY ${n}`]));
}, 120000);

it.skipIf(!has('lmhead-mode-bench-parts') || !lib)('the lmheadmode page with the table in three parts: one device tensor per part, bound to both graphs', async () => {
  const { logs, status, ctx } = await runPage(`?dir=../packages/lmhead-mode-bench-parts/&models=tiny-gemma4-package&${common}`);
  expect(logs.filter((l) => /BUILD FAILED|RUN FAILED|ERROR|TABLE TENSORS FAILED/.test(l))).toEqual([]);
  expect(status).toBe('done');
  expect(logs.some((l) => /3 table part\(s\)/.test(l) && l.startsWith('MODEL tiny-gemma4-package'))).toBe(true);
  expect(logs.some((l) => l.startsWith('VERDICT tiny-gemma4-package: GO'))).toBe(true);
  const tables = ctx.tensors.filter((t) => t.writable && t.shape.length === 2 && (t.dataType === 'int8' || (t.dataType === 'float16' && t.shape[1] === 1)));
  expect(tables.length).toBe(6);   // 3 weights + 3 scales: ONE set, written once, never created again for the second graph
  const withTable = ctx.dispatches.filter((d) => 'lm_head_weight_0' in d.inputs);
  expect(withTable.length).toBeGreaterThan(4);
  const ids = new Set(withTable.map((d) => ['lm_head_weight_0', 'lm_head_weight_1', 'lm_head_weight_2', 'lm_head_scale_0', 'lm_head_scale_1', 'lm_head_scale_2'].map((n) => d.inputs[n].id).join()));
  expect(ids.size).toBe(1);   // the 1-row and the 8-row graph get the very same six tensors
  expect(new Set(withTable.map((d) => d.graph)).size).toBe(2);
  expect(tables.every((t) => t.destroyed)).toBe(true);   // freed at the end of the model
}, 120000);

it.skipIf(!has('lmhead-mode-bench') || !lib)('the lmheadmode page with a Qwen3-like parts variant (2 uneven parts): baseline, parts constant and parts input, one tensor set bound to both input graphs', async () => {
  const { logs, status, ctx } = await runPage(`?dir=../packages/lmhead-mode-bench/&models=tiny-package@parts2&${common}`);
  expect(logs.filter((l) => /BUILD FAILED|RUN FAILED|ERROR|TABLE TENSORS FAILED|did not build/.test(l))).toEqual([]);
  expect(status).toBe('done');
  expect(logs.some((l) => l.startsWith('MODEL tiny-package@parts2') && /PARTS variant of tiny-package/.test(l) && /2 table part\(s\)/.test(l) && /rows per part 256\/128/.test(l))).toBe(true);
  expect(logs.some((l) => l.startsWith('VERDICT tiny-package@parts2: GO') && /parts input \/ single-part constant/.test(l))).toBe(true);
  for (const rows of [1, 8]) {
    expect(logs.some((l) => l.startsWith(`CHECK tiny-package@parts2 C=${rows} input vs constant`) && /: OK/.test(l))).toBe(true);
    expect(logs.some((l) => l.startsWith(`CHECK tiny-package@parts2 C=${rows} parts input vs single-part constant`) && /: OK/.test(l))).toBe(true);
    expect(logs.some((l) => l.startsWith(`R tiny-package@parts2 C=${rows}:`) && /parts input \/ single-part constant/.test(l) && /parts input \/ parts constant/.test(l))).toBe(true);
  }
  expect(logs.some((l) => l.startsWith('CHECK tiny-package@parts2 C=1 parts constant vs single-part constant (info'))).toBe(true);
  expect(logs.some((l) => l.startsWith('CHECK tiny-package@parts2 shared tensors, ONE set of 4 device tensors') && /restored: OK/.test(l))).toBe(true);
  expect(logs.filter((l) => l.startsWith('RESULT tiny-package@parts2')).length).toBe(2 * 3 + 1);   // 2 rows x 3 forms + the shared chain
  const tables = ctx.tensors.filter((t) => t.writable && t.shape.length === 2 && (t.dataType === 'int8' || (t.dataType === 'float16' && t.shape[1] === 1)));
  expect(tables.map((t) => `${t.dataType} ${t.shape.join('x')}`)).toEqual(['int8 256x256', 'float16 256x1', 'int8 128x256', 'float16 128x1']);
  const withTable = ctx.dispatches.filter((d) => 'lm_head_weight_0' in d.inputs);
  expect(new Set(withTable.map((d) => d.graph)).size).toBe(2);
  expect(new Set(withTable.map((d) => ['lm_head_weight_0', 'lm_head_weight_1', 'lm_head_scale_0', 'lm_head_scale_1'].map((n) => d.inputs[n].id).join())).size).toBe(1);
  expect(ctx.dispatches.some((d) => 'lm_head_weight' in d.inputs)).toBe(false);   // the single-part baseline bakes its table
}, 120000);

it.skipIf(!has('lmhead-mode-bench-parts') || !lib)('the lmheadmode page with a Qwen3-like parts variant of 3 parts', async () => {
  const { logs, status } = await runPage(`?dir=../packages/lmhead-mode-bench-parts/&models=tiny-package@parts3&${common}&pconst=0`);
  expect(logs.filter((l) => /BUILD FAILED|RUN FAILED|ERROR|TABLE TENSORS FAILED|did not build/.test(l))).toEqual([]);
  expect(status).toBe('done');
  expect(logs.some((l) => l.startsWith('MODEL tiny-package@parts3') && /3 table part\(s\)/.test(l))).toBe(true);
  expect(logs.some((l) => l.startsWith('VERDICT tiny-package@parts3: GO'))).toBe(true);
  expect(logs.filter((l) => l.startsWith('RESULT tiny-package@parts3')).length).toBe(2 * 2 + 1);   // pconst=0: base + input only
}, 120000);
