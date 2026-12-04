import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { GraphDoc } from './ir-loader.js';
import { LmTable, lmHeadInputSupport, lmHeadPart, lmHeadTableInputs } from './llm-common.js';
import { MockContext } from './mock-ml.js';
import type { Plan } from './package.js';

// The pieces of the lmHead 'input' session option that do not need a runtime: how a table part is cut out of the table, what the plan says about the input graphs, and the device tensors of the table (one set,
// written once, destroyed once). The runtimes' use of them is tested in llm-gemma4.speculative.test.ts / llm-qwen35.speculative.test.ts on the tiny golden packages.
const HIDDEN = 8, VOCAB = 12;
/** a table of 12 rows x 8 columns: row r of the weight is filled with r + 1, the scale of row r is r + 0.5 (as float16 bytes: two bytes per row, the low byte is r) */
const table = () => ({ weight: Uint8Array.from({ length: VOCAB * HIDDEN }, (_, i) => Math.floor(i / HIDDEN) + 1), scale: Uint8Array.from({ length: VOCAB * 2 }, (_, i) => (i % 2 === 0 ? Math.floor(i / 2) : 0x3c)) });
/** an lm_head_input graph of `parts` row blocks (the interface only) */
const doc = (parts: number): GraphDoc => ({
  format: 'm2w-graph', version: 0, name: 'lm_head_input', constants: [], nodes: [], outputs: [],
  inputs: [{ name: 'final_hidden_states', dataType: 'float16', shape: [1, 1, HIDDEN], role: 'activation' },
    ...Array.from({ length: parts }, (_, i) => [
      { name: parts > 1 ? `lm_head_weight_${i}` : 'lm_head_weight', dataType: 'int8' as const, shape: [VOCAB / parts, HIDDEN], role: 'weight' },
      { name: parts > 1 ? `lm_head_scale_${i}` : 'lm_head_scale', dataType: 'float16' as const, shape: [VOCAB / parts, 1], role: 'weight' }]).flat()],
});

describe('lmHeadPart: the bytes of a table part', () => {
  it('a graph without parts takes the whole table; a part of a split table is its contiguous block of rows', () => {
    const t = table();
    expect(lmHeadPart('lm_head_weight', [VOCAB, HIDDEN], t, HIDDEN)).toBe(t.weight);
    expect([...lmHeadPart('lm_head_scale', [VOCAB, 1], t, HIDDEN)]).toEqual([...t.scale]);
    const second = lmHeadPart('lm_head_weight_1', [VOCAB / 3, HIDDEN], t, HIDDEN);   // rows 4 .. 7
    expect(second.byteLength).toBe(4 * HIDDEN); expect(second[0]).toBe(5); expect(second[second.length - 1]).toBe(8);
    expect(second.buffer).toBe(t.weight.buffer);   // a view, no copy of the weight
    const scale = lmHeadPart('lm_head_scale_2', [VOCAB / 3, 1], t, HIDDEN);   // rows 8 .. 11
    expect([...scale].filter((_, i) => i % 2 === 0)).toEqual([8, 9, 10, 11]);
  });
  it('refuses a name that is not a table part', () => {
    expect(() => lmHeadPart('final_norm_gamma', [1], table(), HIDDEN)).toThrow(/does not have/);
    expect(() => lmHeadPart('lm_head_zero_point', [1], table(), HIDDEN)).toThrow(/does not have/);
  });
});

describe('lmHeadInputSupport: what the plan says', () => {
  const read = (name: string) => JSON.parse(readFileSync(new URL(`../../tests/golden/${name}/plan.json`, import.meta.url), 'utf8')) as Plan;
  it('Gemma 4 and Qwen3.5 packages with the input graphs share the table (decode and verify)', () => {
    for (const name of ['tiny-gemma4-package', 'tiny-qwen35-package']) {
      const plan = read(name);
      expect(lmHeadInputSupport(plan)).toEqual({ decode: true, shared: true });
      expect(lmHeadInputSupport(plan, 'onehot-float32')).toEqual({ decode: true, shared: true });   // a variant without verify graphs
      expect(lmHeadInputSupport(plan, 'no-such-variant')).toEqual({ decode: false, shared: false });
    }
  });
  it('is false for a package built before (no input graphs), for a half-built one and for the Qwen3-like family', () => {
    const plan = read('tiny-gemma4-package'), variant = plan.default_variant, verify = (p: any) => Object.values<any>(p.graphs[variant].verify['128'])[0];
    const old = structuredClone(plan) as any; delete old.graphs[variant].lm_head_input; for (const rows of Object.values<any>(old.graphs[variant].verify)) for (const e of Object.values<any>(rows)) delete e.lm_head_input;
    expect(lmHeadInputSupport(old as Plan)).toEqual({ decode: false, shared: false });
    const half = structuredClone(plan) as any; delete verify(half).lm_head_input;
    expect(lmHeadInputSupport(half as Plan)).toEqual({ decode: true, shared: false });   // decode shares nothing to share with: the verify lm_head would bake its copy
    const qwen3 = read('tiny-package');
    expect(qwen3.architecture_kind).not.toBe('gemma4');
    expect(lmHeadInputSupport(qwen3)).toEqual({ decode: false, shared: false });   // its verify graphs have an lm_head_input (an old experiment), the decode graph has none, and the runtime ignores the option
  });
});

describe('LmTable: one set of device tensors', () => {
  it('writes every table input of the graph once, with the bytes of its block; the tensors are the inputs of the graph by name', async () => {
    const context = new MockContext(), t = table();
    const lm = await LmTable.upload(context, doc(3), t, HIDDEN);
    expect(Object.keys(lm.tensors)).toEqual(['lm_head_weight_0', 'lm_head_scale_0', 'lm_head_weight_1', 'lm_head_scale_1', 'lm_head_weight_2', 'lm_head_scale_2']);
    expect(context.tensors).toHaveLength(6); expect(context.writes).toHaveLength(6);
    expect(Object.values(lm.tensors).map((x: any) => `${x.dataType}[${x.shape}]`)).toEqual(['int8[4,8]', 'float16[4,1]', 'int8[4,8]', 'float16[4,1]', 'int8[4,8]', 'float16[4,1]']);
    expect(lm.bytes).toBe(VOCAB * HIDDEN + VOCAB * 2); expect(lm.uploadMs).toBeGreaterThanOrEqual(0);
    expect([...new Uint8Array(context.writes[2].data.buffer, context.writes[2].data.byteOffset, context.writes[2].data.byteLength)].slice(0, 2)).toEqual([5, 5]);   // block 1 starts at row 4 (value 5)
    expect(lmHeadTableInputs(doc(3)).map((i) => i.name)).toEqual(Object.keys(lm.tensors));
  });
  it('a single-part graph: the whole table in two tensors; matches() compares the interface, not the data', async () => {
    const context = new MockContext(), lm = await LmTable.upload(context, doc(1), table(), HIDDEN);
    expect(Object.keys(lm.tensors)).toEqual(['lm_head_weight', 'lm_head_scale']);
    expect(lm.matches(doc(1))).toBe(true); expect(lm.matches(doc(3))).toBe(false);   // another split (another compute type) needs another set
    expect(lm.signature).toBe('lm_head_weight:int8[12,8];lm_head_scale:float16[12,1]');
  });
  it('destroy releases every tensor exactly once, however often it is called; a destroyed set matches nothing', async () => {
    const context = new MockContext(), lm = await LmTable.upload(context, doc(2), table(), HIDDEN);
    let calls = 0;
    for (const x of Object.values<any>(lm.tensors)) { const original = x.destroy.bind(x); x.destroy = () => { calls++; original(); }; }
    lm.destroy(); lm.destroy();
    expect(calls).toBe(4); expect(context.tensors.every((x) => x.destroyed)).toBe(true);
    expect(lm.matches(doc(2))).toBe(false);
  });
  it('a failure while it is made destroys what exists and throws: nothing is left on the device', async () => {
    const context = new MockContext(), create = context.createTensor.bind(context);
    let n = 0;
    context.createTensor = async (d) => { if (++n === 4) throw new Error('out of memory'); return create(d); };
    await expect(LmTable.upload(context, doc(3), table(), HIDDEN)).rejects.toThrow(/out of memory/);
    expect(context.tensors).toHaveLength(3); expect(context.tensors.every((x) => x.destroyed)).toBe(true);
  });
  it('a part above the WebNN tensor size limit is refused with the readable message, before anything is created', async () => {
    const context = new MockContext(), big = doc(1);
    big.inputs[1].shape = [2 ** 20, 2 ** 12];   // 4 GiB of int8
    await expect(LmTable.upload(context, big, table(), HIDDEN)).rejects.toThrow(/WebNN tensors are limited/);
    expect(context.tensors).toHaveLength(0);
  });
});
