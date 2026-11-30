// The KV protocols (variant.kv_style) as host-side functions shared by the runtimes of the HYBRID families (llm-gemma4.ts, llm-qwen35.ts); python counterpart: protocol.py prompt_padding / chunk_rows /
// prefill_host_inputs / decode_host_inputs (reference/gemma4_runner.py and qwen35_runner.py use them). llm.ts (Qwen3-like) has the same cases inline. docs/models/kv-styles.md
//   staged         prefill: chunks, the last one left-padded, one-hot selectors write the chunk; decode: the new row goes into a staging buffer, a flush graph moves it into the main cache
//   onehot         prefill as staged; decode: the graph writes the new row into the main cache with one-hot selectors, attention reads concat(cache, new row)
//   scatterND      prefill and decode: scatterND(cache, kv_indices, new rows), attention reads the updated cache; the pad rows of the left-padded last chunk are parked behind the real rows
//   tensorScatter  prefill and decode: tensorScatter(cache, new rows, kv_write_index), attention reads the updated cache; every chunk is full, the prompt is padded in FRONT (cache rows 0 .. pad - 1)
// A layer that shares K / V with an earlier layer (Gemma 4) reads the cache of its producer: staged decode = main cache + staging buffer after the update, every other case = the UPDATED cache.
import {
  decodeMasks, decodeMasksOnehot, decodeSelectorsOnehot, incachePrefillMasks, prefillMasks, prefillSelectors, scatterDecodeMasks, scatterNDDecodeIndices, scatterNDDecodeMasks, scatterNDPrefillIndices,
  scatterNDPrefillMasks, scatterPrefillMasks, type Half, type LayoutSpec,
} from './protocol.js';

export type KvStyle = 'staged' | 'onehot' | 'tensorScatter' | 'scatterND';
export const isScatter = (style: KvStyle) => style === 'tensorScatter' || style === 'scatterND';

/** pad rows in FRONT of the whole prompt: only tensorScatter (every chunk is full); the other styles pad the last chunk */
export const promptPadding = (style: KvStyle, plan: number[], n: number) => (style === 'tensorScatter' ? plan.reduce((a, b) => a + b, 0) - n : 0);

/** (real rows, pad rows in front of the chunk, index of the first real token) of a prefill chunk of C rows; `start` = the tokens processed (staged / onehot / scatterND) or the first cache row of the chunk (tensorScatter) */
export function chunkRows(style: KvStyle, C: number, start: number, n: number, padTotal: number): { valid: number; pad: number; first: number } {
  if (style === 'tensorScatter') { const pad = Math.min(C, Math.max(0, padTotal - start)); return { valid: C - pad, pad, first: Math.max(0, start - padTotal) }; }
  const valid = Math.min(C, n - start);
  return { valid, pad: C - valid, first: start };
}

/** Columns of the attention mask of a layer: `shared` = it reads the cache of another layer (the same as `own` when it has K / V of its own). `rows` = the rows of the cache it reads. `size` = the chunk rows / staging rows. */
export function maskColumns(style: KvStyle, shared: boolean, decode: boolean, rows: number, size: number): number {
  if (isScatter(style)) return rows;
  if (style === 'staged') return decode ? rows + size : shared ? rows : rows + size;
  return decode ? (shared ? rows : rows + 1) : shared ? rows : rows + size;   // onehot
}

export interface PrefillHost {
  valid: number; pad: number; first: number;
  masks: Record<string, Half>; sharedMasks: Record<string, Half>;
  /** scatterND: int32 [kvHeads * C * 3]; tensorScatter: the first cache row of the chunk; staged / onehot: the one-hot selectors of the whole cache (no ring: the window caches are staged only, handled by the caller) */
  indices?: Int32Array; writeIndex?: number; selectors?: { rowsToKeep: Half; rowSelector: Half };
}

/** the host inputs of a prefill chunk in a non-staged style (staged: the caller, it knows the ring of a window package) */
export function prefillHost(spec: LayoutSpec, style: KvStyle, P: number, C: number, start: number, n: number, padTotal: number, kvHeads: number): PrefillHost {
  const { valid, pad, first } = chunkRows(style, C, start, n, padTotal);
  if (style === 'tensorScatter') { const masks = scatterPrefillMasks(spec, P, C, start, padTotal); return { valid, pad, first, masks, sharedMasks: masks, writeIndex: start }; }
  if (style === 'scatterND') { const masks = scatterNDPrefillMasks(spec, P, C, start, valid); return { valid, pad, first, masks, sharedMasks: masks, indices: scatterNDPrefillIndices(kvHeads, P, C, start, valid) }; }
  return { valid, pad, first, masks: prefillMasks(spec, P, C, start, valid), sharedMasks: incachePrefillMasks(spec, P, C, start, valid), selectors: prefillSelectors(P, C, start, valid) };
}

export interface DecodeHost {
  masks: Record<string, Half>; sharedMasks: Record<string, Half>;
  indices?: Int32Array; writeIndex?: number; selectors?: { rowsToKeep: Half; rowSelector: Half };
}

/** the host inputs of the decode step at `pos` in a non-staged style: onehot own layers attend concat(cache, new row), a layer that shares K / V reads the updated cache (cache columns only) */
export function decodeHost(spec: LayoutSpec, style: KvStyle, P: number, pos: number, pad: number, kvHeads: number): DecodeHost {
  if (style === 'tensorScatter') { const masks = scatterDecodeMasks(spec, P, pos, pad); return { masks, sharedMasks: masks, writeIndex: pad + pos }; }
  if (style === 'scatterND') { const masks = scatterNDDecodeMasks(spec, P, pos); return { masks, sharedMasks: masks, indices: scatterNDDecodeIndices(kvHeads, pos) }; }
  if (style === 'onehot') return { masks: decodeMasksOnehot(spec, P, pos), sharedMasks: scatterNDDecodeMasks(spec, P, pos), selectors: decodeSelectorsOnehot(P, pos) };
  throw new Error('decodeHost: the staged protocol has its own masks (staging rows)');
}

/** the staged decode masks (own and shared layers read the same columns) */
export const stagedDecodeHost = (spec: LayoutSpec, P: number, R: number, pos: number, base: number, filled: number, ring: number): Record<string, Half> => decodeMasks(spec, P, R, pos, base, filled, ring);
