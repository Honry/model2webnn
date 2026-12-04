// A rough memory figure per max length: what the weights and the KV cache of a package are expected to need on the device. Browsers hide the real RAM (navigator.deviceMemory stops at 8 GB), so the page
// shows this number as a hint on every max length and leaves the choice to the user. It is an ESTIMATE, not a measurement.
import { lmHeadInputSupport, type LmHeadMode } from './llm-common.js';
import type { ModelSpecJson, Plan, WeightsManifest } from './package.js';
import { cacheRows, ringOf } from './protocol.js';

/** A fixed overhead added to weights + KV cache: the browser, the graph compiler and the activations. Calibrated on NPU measurements of a 4B text model at two max lengths (the growth with the length matched the double-buffered KV size, the rest is this constant); refit when other models are measured. */
export const FIXED_OVERHEAD_BYTES = 2 * 2 ** 30;

/** The files that are read on the host and never become device tensors (Gemma 4's per-layer embedding table is read one row per token). */
const HOST_ROLES = new Set(['ple_table']);

/** Bytes of the weights that live on the device: every manifest file except the host-side tables; the image tower only when it is loaded. */
export function deviceWeightBytes(manifest: WeightsManifest, { vision = false }: { vision?: boolean } = {}): number {
  let bytes = 0;
  for (const file of manifest.files) {
    if (HOST_ROLES.has(file.role)) continue;
    if (file.role.startsWith('vision_') && !vision) continue;
    bytes += file.bytes;
  }
  return bytes;
}

/**
 * Rows of the KV cache of a layer of this type at this max length. ONE place for it: a cache that is smaller than the whole context for some layers (a sliding window) changes only this function.
 * Every layer holds all but one row of the max length (the row of the token being decoded sits in the staging buffer / is computed in the graph), except the sliding-attention layers of a package
 * built with --sliding-cache window: they hold a ring of plan.profile.sliding_ring rows (never more than the others; protocol.ts cacheRows is the function the runtime allocates with).
 */
export function kvRowsFor(layerType: string, maxLength: number, plan?: Plan): number {
  return cacheRows(layerType, maxLength - 1, plan ? ringOf(plan) : 0);
}

/** Bytes of the KV cache at this max length: K + V, f16, double buffered, of the layers that own a cache (not the layers that share the cache of an earlier one, not Gated DeltaNet layers, which carry a small state). */
export function kvBytes(model: ModelSpecJson, plan: Plan | undefined, maxLength: number): number {
  let bytes = 0;
  for (let i = 0; i < model.num_layers; i++) {
    if (model.kv_producer && model.kv_producer[i] >= 0) continue;
    const type = model.layer_types[i];
    if (type === 'linear_attention') continue;
    const dims = model.layer_dims?.[type];
    bytes += 2 /* K + V */ * 2 /* double buffer */ * (dims?.num_kv_heads ?? model.num_kv_heads) * kvRowsFor(type, maxLength, plan) * (dims?.head_dim ?? model.head_dim) * 2 /* f16 */;
  }
  return bytes;
}

/**
 * Bytes of the extra copy of the output table (the lm_head) that speculative decoding keeps: the verify pass bakes its OWN copy of the table as constants (WebNN constants cannot be shared between graphs).
 * Derived from the package: the 'embedding' files of the weights manifest are the lm_head table (and its scales; the tied embedding for tied models). 0 when the package has no verify graphs
 * (plan.speculative) or no such files: the flag is then ignored and the old number stays. 0 as well with the session option lmHead 'input', which is also the DEFAULT (`lmHead` not given) when the package can
 * share the table (lmHeadInputSupport: the decode and the verify lm_head read ONE set of device tensors, nothing is baked: the table is counted once, in the weights). `lmHead: 'constant'` = the old baked copy.
 */
export function speculativeExtraBytes(plan: Plan, manifest: WeightsManifest, lmHead?: LmHeadMode): number {
  if (!plan.speculative) return 0;
  if (lmHead !== 'constant' && lmHeadInputSupport(plan).shared) return 0;
  let bytes = 0;
  for (const file of manifest.files) if (file.role === 'embedding') bytes += file.bytes;
  return bytes;
}

export interface MemoryNeed {
  maxLength: number; weightBytes: number; kvBytes: number; overheadBytes: number;
  /** speculative decoding: the extra copy of the output table (0 when the option is off or the size cannot be derived) */
  speculativeBytes: number;
  /** lmHead 'input' (the default when the option is not given) with a package that shares the output table between the decode and the verify lm_head: speculative decoding adds no copy of it (speculativeBytes is 0 for that reason, not because it is off) */
  tableShared: boolean;
  /** weights + KV cache + FIXED_OVERHEAD_BYTES + speculativeBytes */ totalBytes: number;
}
/** What a max length is expected to need: the device weights + the KV cache of that length + a fixed overhead. `vision`: the image tower is loaded. `speculative`: speculative decoding is on (adds the extra output table copy of its verify pass, unless `lmHead` is 'input' or not given (the default) and the package shares the table; 'constant' = the baked copy). */
export function expectedMemory(input: { model: ModelSpecJson; plan: Plan; manifest: WeightsManifest; maxLength: number; vision?: boolean; speculative?: boolean; lmHead?: LmHeadMode }): MemoryNeed {
  const weightBytes = deviceWeightBytes(input.manifest, { vision: input.vision }), kv = kvBytes(input.model, input.plan, input.maxLength);
  const speculativeBytes = input.speculative ? speculativeExtraBytes(input.plan, input.manifest, input.lmHead) : 0;
  const tableShared = !!input.speculative && input.lmHead !== 'constant' && speculativeExtraBytes(input.plan, input.manifest, 'constant') > 0 && speculativeExtraBytes(input.plan, input.manifest, input.lmHead) === 0;
  return { maxLength: input.maxLength, weightBytes, kvBytes: kv, overheadBytes: FIXED_OVERHEAD_BYTES, speculativeBytes, tableShared, totalBytes: weightBytes + kv + FIXED_OVERHEAD_BYTES + speculativeBytes };
}

/** "5.1 GB" below 10 GB, "12 GB" above; "640 MB" below 1 GB. */
export function formatBytes(bytes: number): string {
  const gb = bytes / 2 ** 30;
  if (gb >= 10) return `${Math.round(gb)} GB`;
  if (gb >= 1) return `${gb.toFixed(1)} GB`;
  return `${Math.round(bytes / 2 ** 20)} MB`;
}

/** Does this error look like a memory / size problem of a load (an allocation, a tensor that is too big, out of memory, a graph that cannot be compiled)? */
export const looksLikeMemoryError = (error: unknown): boolean =>
  /out of memory|not enough memory|memory|alloc|exceeds?|too (big|large)|tensor size|maximum|buffer size|device (was )?lost|compile|compilation|failed to build|build failed|RangeError/i.test(String((error as { message?: string })?.message ?? error));

/** The next smaller max length of the list than `current`, or null. */
export const nextSmallerLength = (lengths: number[], current: number): number | null => {
  const smaller = lengths.filter((l) => l < current).sort((a, b) => b - a);
  return smaller.length ? smaller[0] : null;
};
