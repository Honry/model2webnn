import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { deviceWeightBytes, expectedMemory, FIXED_OVERHEAD_BYTES, formatBytes, kvBytes, kvRowsFor, looksLikeMemoryError, nextSmallerLength, speculativeExtraBytes } from './memory.js';
import type { ModelSpecJson, Plan, WeightsManifest } from './package.js';

const MB = 2 ** 20, GB = 2 ** 30;
const model = (extra: Partial<ModelSpecJson> = {}): ModelSpecJson => ({ architecture: 'X', hidden: 64, num_layers: 4, num_heads: 4, num_kv_heads: 2, head_dim: 128, ffn: 128, vocab: 10, vocab_padded: 10, eps: 1e-6, qk_norm: true, tie_embeddings: true,
  max_position_embeddings: 1000, layer_types: ['full_attention', 'full_attention', 'full_attention', 'full_attention'], sliding_window: null, rope: {}, eos_token_ids: [1], bos_token_id: null, group_size: 128, ...extra });
const plan = (): Plan => ({ max_lengths: [1024, 2048, 4096, 8192, 16384] } as unknown as Plan);
const manifest = (...files: [string, number][]): WeightsManifest => ({ quant: { group_size: 128, merge_projections: true }, files: files.map(([role, bytes]) => ({ file: role + bytes, role, bytes, tensors: [] }) as never) });

describe('KV bytes', () => {
  it('K + V, f16, double buffered, for the layers that own a cache (rows = max length - 1)', () => {
    expect(kvRowsFor('full_attention', 1024, plan())).toBe(1023);
    expect(kvBytes(model(), plan(), 1024)).toBe(4 * (2 * 2 * 2 * 1023 * 128 * 2));
  });
  it('skips layers that share the cache of an earlier layer and Gated DeltaNet layers, and uses the dims of a layer type', () => {
    const hybrid = model({ layer_types: ['linear_attention', 'sliding_attention', 'full_attention', 'sliding_attention'], kv_producer: [-1, -1, -1, 1], layer_dims: { full_attention: { head_dim: 256, num_heads: 4, num_kv_heads: 1 } } });
    const perLayer = (heads: number, dim: number) => 2 * 2 * heads * 1023 * dim * 2;
    expect(kvBytes(hybrid, plan(), 1024)).toBe(perLayer(2, 128) /* layer 1 */ + perLayer(1, 256) /* layer 2 */);
  });
});

describe('device weight bytes', () => {
  it('leaves out the host-side per-layer table, and the image tower unless it is loaded', () => {
    const files = manifest(['layer', 100], ['embedding', 50], ['ple_table', 1000], ['vision_block', 30], ['vision_head', 5]);
    expect(deviceWeightBytes(files)).toBe(150);
    expect(deviceWeightBytes(files, { vision: true })).toBe(185);
  });
});

describe('expectedMemory', () => {
  const big = model({ num_layers: 36, layer_types: Array(36).fill('full_attention'), num_kv_heads: 8 });   // 1024 -> 288 MB, 16384 -> 4.5 GB
  const weights = manifest(['layer', 2 * GB]);
  it('weights + the KV cache of the length + a fixed overhead', () => {
    const e = expectedMemory({ model: big, plan: plan(), manifest: weights, maxLength: 1024 });
    expect(Math.round(e.kvBytes / MB)).toBe(288);
    expect(e.weightBytes).toBe(2 * GB);
    expect(e.overheadBytes).toBe(FIXED_OVERHEAD_BYTES);
    expect(e.totalBytes).toBe(2 * GB + e.kvBytes + FIXED_OVERHEAD_BYTES);
  });
  it('grows with the max length and counts the image tower only when it is loaded', () => {
    const totals = [1024, 4096, 16384].map((maxLength) => expectedMemory({ model: big, plan: plan(), manifest: weights, maxLength }).totalBytes);
    expect(totals[0]).toBeLessThan(totals[1]); expect(totals[1]).toBeLessThan(totals[2]);
    const withTower = manifest(['layer', 2 * GB], ['vision_block', GB]);
    expect(expectedMemory({ model: big, plan: plan(), manifest: withTower, maxLength: 1024, vision: true }).totalBytes).toBeGreaterThan(expectedMemory({ model: big, plan: plan(), manifest: withTower, maxLength: 1024 }).totalBytes);
  });
  it('formats GB with one decimal below 10, rounded above, MB below 1 GB', () => {
    expect(formatBytes(5.14 * GB)).toBe('5.1 GB'); expect(formatBytes(12.4 * GB)).toBe('12 GB'); expect(formatBytes(640 * MB)).toBe('640 MB');
  });
});

describe('speculative decoding memory', () => {
  const spec = (): Plan => ({ ...plan(), speculative: { method: 'lookup', verify_rows: [4, 8] } }) as Plan;
  const files = manifest(['layer', 2 * GB], ['final_norm', 100], ['embedding', 600 * MB], ['embedding', 1 * MB], ['ple_table', 3 * GB]);
  it('adds the extra copy of the output table (the embedding files of the manifest) as its own line, only when asked', () => {
    const off = expectedMemory({ model: model(), plan: spec(), manifest: files, maxLength: 1024 });
    const on = expectedMemory({ model: model(), plan: spec(), manifest: files, maxLength: 1024, speculative: true });
    expect(off.speculativeBytes).toBe(0);
    expect(on.speculativeBytes).toBe(601 * MB);
    expect(speculativeExtraBytes(spec(), files)).toBe(601 * MB);
    expect(on.totalBytes - off.totalBytes).toBe(601 * MB);
    expect(on.weightBytes).toBe(off.weightBytes);   // the table of the decode lm_head is counted once in the weights, the copy is separate
  });
  it('is ignored when it cannot be derived: no verify graphs in the plan, or no embedding files', () => {
    const base = expectedMemory({ model: model(), plan: plan(), manifest: files, maxLength: 1024 });
    expect(expectedMemory({ model: model(), plan: plan(), manifest: files, maxLength: 1024, speculative: true })).toEqual(base);
    const noTable = manifest(['layer', 2 * GB]);
    const without = expectedMemory({ model: model(), plan: spec(), manifest: noTable, maxLength: 1024 });
    expect(expectedMemory({ model: model(), plan: spec(), manifest: noTable, maxLength: 1024, speculative: true })).toEqual(without);
    expect(without.speculativeBytes).toBe(0);
  });
  it('the committed tiny packages with verify graphs (if any) get a positive extra that is the size of their embedding files', () => {
    const root = new URL('../../tests/golden/tiny-package/', import.meta.url);
    const m = JSON.parse(readFileSync(new URL('model.json', root), 'utf8')), p = JSON.parse(readFileSync(new URL('plan.json', root), 'utf8')), w = JSON.parse(readFileSync(new URL('weights/manifest.json', root), 'utf8'));
    const forced = { ...p, speculative: { method: 'lookup', verify_rows: [4] } } as Plan;
    const table = (w as WeightsManifest).files.filter((f) => f.role === 'embedding').reduce((n, f) => n + f.bytes, 0);
    expect(table).toBeGreaterThan(0);
    expect(expectedMemory({ model: m, plan: forced, manifest: w, maxLength: 64, speculative: true }).speculativeBytes).toBe(table);
  });
});

describe('load failures', () => {
  it('recognises memory / size errors and suggests the next smaller length', () => {
    expect(looksLikeMemoryError(new Error('Failed to execute createTensor: out of memory'))).toBe(true);
    expect(looksLikeMemoryError('tensor size 4294967296 exceeds the limit')).toBe(true);
    expect(looksLikeMemoryError(new Error('failed to fetch weights/layer_017.safetensors: 404'))).toBe(false);
    expect(nextSmallerLength([1024, 2048, 4096], 4096)).toBe(2048);
    expect(nextSmallerLength([1024, 2048, 4096], 1024)).toBeNull();
  });
});

describe('the committed tiny packages', () => {
  it('give numbers that are finite and grow with the max length', () => {
    const root = new URL('../../tests/golden/tiny-package/', import.meta.url);
    const m = JSON.parse(readFileSync(new URL('model.json', root), 'utf8')), p = JSON.parse(readFileSync(new URL('plan.json', root), 'utf8')), w = JSON.parse(readFileSync(new URL('weights/manifest.json', root), 'utf8'));
    expect(deviceWeightBytes(w)).toBeGreaterThan(0);
    expect(kvBytes(m, p, 128)).toBeGreaterThan(kvBytes(m, p, 64));
  });
});

describe("speculative decoding memory with lmHead 'input', the default (the table is shared by the decode and the verify lm_head)", () => {
  const files = manifest(['layer', 2 * GB], ['embedding', 600 * MB], ['embedding', 1 * MB], ['ple_table', 3 * GB]);
  /** a Gemma 4 style plan: one staged variant with the decode input graph and (when `verify` says so) a verify entry with / without the input graph */
  const gemma = (verify: 'with' | 'without' | 'none', decode = true): Plan => ({
    architecture_kind: 'gemma4', default_variant: 'v', max_lengths: [1024],
    ...(verify === 'none' ? {} : { speculative: { method: 'lookup', verify_rows: [8] } }),
    graphs: { v: { lm_head: 'a', ...(decode ? { lm_head_input: 'b' } : {}), decode: {}, prefill: {}, ...(verify === 'none' ? {} : { verify: { '1024': { '8': { head: 'h', tail: 't', lm_head: 'l', ...(verify === 'with' ? { lm_head_input: 'i' } : {}), blocks: {} } } } }) } },
  } as unknown as Plan);
  it('adds nothing for the table copy when the package shares it, and says so; the weights are unchanged and counted once', () => {
    const constant = expectedMemory({ model: model(), plan: gemma('with'), manifest: files, maxLength: 1024, speculative: true, lmHead: 'constant' });
    const input = expectedMemory({ model: model(), plan: gemma('with'), manifest: files, maxLength: 1024, speculative: true, lmHead: 'input' });
    expect(constant.speculativeBytes).toBe(601 * MB); expect(constant.tableShared).toBe(false);
    expect(input.speculativeBytes).toBe(0); expect(input.tableShared).toBe(true);
    expect(input.weightBytes).toBe(constant.weightBytes);
    expect(constant.totalBytes - input.totalBytes).toBe(601 * MB);
    expect(speculativeExtraBytes(gemma('with'), files, 'input')).toBe(0); expect(speculativeExtraBytes(gemma('with'), files, 'constant')).toBe(601 * MB); expect(speculativeExtraBytes(gemma('with'), files)).toBe(0);   // not given: the default is 'input'
  });
  it("treats no lmHead as 'input' (the runtime default) and 'constant' as the opt-out", () => {
    const need = (lmHead?: 'constant' | 'input', plan_: Plan = gemma('with')) => expectedMemory({ model: model(), plan: plan_, manifest: files, maxLength: 1024, speculative: true, lmHead });
    expect(need()).toEqual(need('input')); expect(need().tableShared).toBe(true); expect(need().speculativeBytes).toBe(0);
    expect(need('constant').speculativeBytes).toBe(601 * MB); expect(need('constant').tableShared).toBe(false);
    // a package without the graphs (or the Qwen3-like runtime) keeps its second copy by default, and does not say 'shared'
    for (const unshared of [gemma('without'), gemma('with', false), { ...gemma('with'), architecture_kind: 'qwen3' } as unknown as Plan]) { expect(need(undefined, unshared).speculativeBytes).toBe(601 * MB); expect(need(undefined, unshared).tableShared).toBe(false); }
  });
  it('is unchanged with speculative decoding off, or when the package cannot share the table', () => {
    const base = (plan_: Plan, o: { speculative?: boolean; lmHead?: 'constant' | 'input' } = {}) => expectedMemory({ model: model(), plan: plan_, manifest: files, maxLength: 1024, ...o });
    expect(base(gemma('with'), { speculative: false, lmHead: 'input' })).toEqual(base(gemma('with'), { speculative: false }));   // off: no copy either way, nothing to say
    expect(base(gemma('with'), { speculative: false, lmHead: 'input' }).tableShared).toBe(false);
    expect(base(gemma('with'), { speculative: true, lmHead: 'input' })).toEqual(base(gemma('with'), { speculative: true }));
    for (const unshared of [gemma('without'), gemma('with', false), { ...gemma('with'), architecture_kind: 'qwen3' } as unknown as Plan]) {   // no verify input graph, no decode input graph, the Qwen3-like runtime ignores the option
      const on = base(unshared, { speculative: true, lmHead: 'input' });
      expect(on).toEqual(base(unshared, { speculative: true }));
      expect(on.speculativeBytes).toBe(601 * MB); expect(on.tableShared).toBe(false);
    }
    expect(base(gemma('none'), { speculative: true, lmHead: 'input' }).speculativeBytes).toBe(0);   // no verify graphs: no copy to save
    expect(base(gemma('none'), { speculative: true, lmHead: 'input' }).tableShared).toBe(false);
  });
});
