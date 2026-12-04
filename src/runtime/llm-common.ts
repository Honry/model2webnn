// Pieces shared by the LLM runtimes (llm.ts: Qwen3-like decoders, llm-gemma4.ts: Gemma 4).
import type { GraphDoc } from './ir-loader.js';
import type { ModelPackage, PackageSource, Progress } from './package.js';

/* eslint-disable @typescript-eslint/no-explicit-any */
type ML = any;

/** WebNN (Chromium) rejects a tensor of more than 2^31 - 1 bytes (an MLTensor as well as an operand inside a graph). */
export const WEBNN_MAX_TENSOR_BYTES = 2 ** 31 - 1;
const BYTES_PER_ELEMENT: Record<string, number> = { float32: 4, float16: 2, int32: 4, uint32: 4, int64: 8, uint64: 8, int8: 1, uint8: 1, int4: 0.5, uint4: 0.5 };

/** Throws a readable error before the browser's own when a tensor would be bigger than WebNN allows (a KV cache of a long max length, a huge activation of a big chunk). */
export function checkTensorSize(dataType: string, shape: number[], what = 'tensor'): void {
  const bytes = Math.ceil(shape.reduce((a, b) => a * b, 1) * (BYTES_PER_ELEMENT[dataType] ?? 4));
  if (bytes > WEBNN_MAX_TENSOR_BYTES) {
    throw new Error(`the ${what} ${dataType}[${shape}] would be ${(bytes / 2 ** 30).toFixed(2)} GiB; WebNN tensors are limited to ${WEBNN_MAX_TENSOR_BYTES} bytes (2 GiB): use a smaller max length or chunk size`);
  }
}

export interface Built { name: string; graph: ML; inputs: string[]; outputs: string[] }

/**
 * The progress of the weight download of a load. The files are read lazily (a few ahead of the upload, graphs are built in between): check() first asks the local cache which of them it holds, counts
 * those as loaded from the start and emits the first event; file() then reports every read. `loaded` never goes down and (with a cache that holds the files) never below the cached bytes; `fromCache` does not count a file that was downloaded after all.
 */
export function downloadTracker(files: { file: string; bytes: number }[], progress: Progress) {
  const loaded = new Map<string, number>(), cachedBytes = new Map<string, number>(), total = files.reduce((s, f) => s + f.bytes, 0);
  const sum = (m: Map<string, number>) => [...m.values()].reduce((a, b) => a + b, 0);
  const emit = (message: string) => progress({ stage: 'download', loaded: sum(loaded), total, fromCache: sum(cachedBytes), message });
  return {
    total,
    /** ask the source's cache (when it has one) which weight files it holds; also reports (once) when a download cannot be stored */
    async check(source: PackageSource): Promise<void> {
      let warned = false;
      source.onCacheError = (path) => { if (!warned) { warned = true; progress({ stage: 'cache', message: `could not store ${path.replace(/^weights\//, '')} in the local cache (storage full?)` }); } };
      if (!source.coverage) return;
      const covered = await source.coverage(files.map((f) => `weights/${f.file}`));
      for (const f of files) if (covered.get(`weights/${f.file}`)) { loaded.set(f.file, f.bytes); cachedBytes.set(f.file, f.bytes); }
      emit('checked the local cache');
    },
    /** the source reported `l` bytes of `file` (cached: it came from the local cache) */
    file(file: string, l: number, cached?: boolean): void {
      loaded.set(file, Math.max(loaded.get(file) ?? 0, l));
      if (cached) cachedBytes.set(file, Math.max(cachedBytes.get(file) ?? 0, l));
      else if (cached === false) cachedBytes.delete(file);   // counted as cached by check(), but it was downloaded after all (the entry was gone or invalid): not from the cache
      emit(file);
    },
  };
}

/** Per decode step: host = writing the step inputs, enqueue = queueing the dispatches (incl. a flush when due), wait = reading the logits (the device finishing the chain), sampling = picking the token. */
export interface StepTiming { hostMs: number; enqueueMs: number; waitMs: number; samplingMs: number; totalMs: number; hostParts?: Record<string, number>; tokens?: number }   // tokens (speculative decoding only): the tokens this pass (verify round or plain step) produced; absent without speculative decoding (= 1)   // hostParts (Gemma 4): where hostMs went (embed, rope, masks, ple = waiting for the per-layer embedding row)
export interface Stats {
  loadMs: number; buildMs: number; weightsMs: number; prefillMs: number; prefillChunks: number; promptTokens: number; decodeSteps: number; decodeMs: number; tpotMs: number;
  stepMs: number[]; steps: StepTiming[]; flushes: number; prefillPlan: number[];
  graphBuilds: { label: string; ms: number }[];   // builder.build() time of every graph of the current session ("decode head", "prefill c256 block", "lm_head", ...)
  /** KV reuse across turns: tokens in the cache before this prompt, the leading tokens of the prompt that it held (not prefilled again) and the tokens prefilled (promptTokens = reused + prefilled) */
  cachedTokens?: number; reusedTokens?: number; prefillTokens?: number;
  /** Gemma 4 / Qwen3.5 session option lmHead: how the lm_head graphs got the output table ('input' = one set of device tensors shared by the decode and the verify lm_head, 'constant' = baked into the graphs), the reason when 'input' was asked for and the session runs 'constant' instead, and the time of the one table upload */
  lmHead?: LmHeadMode; lmHeadNote?: string; lmHeadUploadMs?: number;
  pleHits?: number; pleReads?: number;   // Gemma 4: decode steps whose per-layer embedding row was in memory / had to be read from the table file (so far in this generation)
  videoTokens?: number; videoGroups?: number;   // Qwen3.5 with a video: its tokens (all temporal groups) in the prompt, and the groups the tower ran on (their time is part of visionMs too)
  /** Speculative decoding (generate option `speculative`; absent when it was not asked for): active false = ignored, specNote says why. Per generation: verify rounds, draft tokens proposed / accepted, plain decode steps
   *  (no draft found). decodeSteps / stepMs / steps then count PASSES' tokens as usual: decodeSteps = tokens produced by decode passes (every token but the first), tpotMs = decodeMs / decodeSteps, steps has one entry per
   *  pass (round or plain step) with its token count; tokensPerRound = decodeSteps / (specRounds + specPlainSteps). */
  specActive?: boolean; specNote?: string; specRows?: number;
  /** what generate() itself had to build for the option: specBuildMs (0 when the verify graphs were prepared before, specPrepared true) and specBuild = every step { name, ms } (graph builds, tensors, table upload) */
  specPrepared?: boolean; specBuildMs?: number; specBuild?: { name: string; ms: number }[]; specRounds?: number; specDrafted?: number; specAccepted?: number; specPlainSteps?: number; tokensPerRound?: number;
  /** Qwen3.5: the verify rounds that accepted fewer rows than they fed and therefore ran their pass a second time (the Gated DeltaNet states cannot be rolled back); 0 when every round took all its rows */
  specReruns?: number;
  /** Qwen3.5: the graph dispatches spent on those second passes (HEAD + every block in the 'full' mode, HEAD + the blocks of the linear layers in the 'linear' mode) and the mode of this generation (generate option speculative.rerun) */
  specRerunDispatches?: number; specRerun?: 'full' | 'linear';
  imageTokens?: number; visionMs?: number; visionBuildMs?: number;   // Qwen3.5 with images: image tokens in the prompt, time of the image tower (inside prefillMs), time spent building the graphs of a grid preset on its first use (inside prefillMs, not in visionMs)
}
export const emptyStats = (): Stats => ({ loadMs: 0, buildMs: 0, weightsMs: 0, prefillMs: 0, prefillChunks: 0, promptTokens: 0, decodeSteps: 0, decodeMs: 0, tpotMs: 0, stepMs: [], steps: [], flushes: 0, prefillPlan: [], graphBuilds: [] });


/** Starts the downloads in order, at most `window` ahead of the consumer (so the whole model is never held in memory at once). */
export class Prefetcher {
  private tasks = new Map<number, Promise<ArrayBuffer>>();
  private started = new Set<number>();
  constructor(private files: string[], private fetchOne: (file: string, index: number) => Promise<ArrayBuffer>, private window: number) {}
  get(index: number): Promise<ArrayBuffer> {
    for (let i = 0; i < Math.min(this.files.length, index + this.window); i++) {
      if (this.started.has(i)) continue;
      this.started.add(i);
      const task = this.fetchOne(this.files[i], i);
      task.catch(() => {});   // reported when consumed
      this.tasks.set(i, task);
    }
    return this.tasks.get(index) as Promise<ArrayBuffer>;
  }
  release(index: number) { this.tasks.delete(index); }
}

// ---------------------------------------------------------------------------------------------------------------------------- the output table as graph inputs (session option lmHead)
/** How the lm_head graphs get the output table: 'input' = the table is uploaded ONCE as device tensors and bound to the decode lm_head and to the verify lm_head (graphs with the table as inputs, plan
 *  graphs.<variant>.lm_head_input and verify.<L>.<C>.lm_head_input); 'constant' = baked into every lm_head graph (decode, and the verify graph of speculative decoding keeps a second copy). Gemma 4 and Qwen3.5
 *  packages only; the Qwen3-like runtime ignores it (its table is one big part: measured NO-GO) and always bakes. DEFAULT (option not given, or an unknown value): 'input' when the package has the variant's decode
 *  lm_head_input graph, else 'constant' (an older package: no note, nothing was asked for); 'constant' given explicitly opts out. An explicit 'input' that cannot be honoured runs 'constant' (Stats.lmHead says which,
 *  Stats.lmHeadNote why). */
export type LmHeadMode = 'constant' | 'input';

/** The lmHead mode a Gemma 4 / Qwen3.5 session asks for: the caller's 'input' / 'constant' as given, otherwise the default ('input' when the variant's graph table has the decode lm_head_input graph, else 'constant'). */
export function resolveLmHead(requested: unknown, table: { lm_head_input?: string } | undefined): LmHeadMode {
  if (requested === 'input' || requested === 'constant') return requested;
  return table?.lm_head_input ? 'input' : 'constant';
}
declare module './llm.js' {
  interface SessionOptions { lmHead?: LmHeadMode }   // Gemma4LLM / Qwen35LLM only (see LmHeadMode)
}

/** The bytes of a table part of an lm_head graph: the constants `lm_head_weight[_i]` / `lm_head_scale[_i]` of the constant form and the inputs of the same names of the input form are contiguous row blocks of the
 *  table (`shape[0]` rows each; without a suffix: the whole table). `hidden` = the width of a weight row. */
export function lmHeadPart(name: string, shape: number[], table: { weight: Uint8Array; scale: Uint8Array }, hidden: number): Uint8Array {
  const part = /^lm_head_(weight|scale)(?:_(\d+))?$/.exec(name);
  if (!part) throw new Error(`the lm_head graph wants the external tensor '${name}' which this package does not have`);
  const [, kind, index] = part, rows = shape[0], first = index === undefined ? 0 : +index * rows, count = index === undefined ? undefined : rows;
  const bytes = kind === 'weight' ? table.weight : table.scale, width = kind === 'weight' ? hidden : 2;
  return count === undefined ? (kind === 'weight' ? bytes : new Uint8Array(bytes)) : new Uint8Array(bytes.buffer, bytes.byteOffset + first * width, count * width);
}

/** the table inputs of an input-mode lm_head graph (role 'weight': lm_head_weight_<i> / lm_head_scale_<i>) */
export const lmHeadTableInputs = (doc: GraphDoc) => doc.inputs.filter((i) => i.role === 'weight');

/** Is the lmHead 'input' mode possible with this package and variant: a Gemma 4 / Qwen3.5 package with the variant's decode lm_head_input graph (and, when the variant has verify graphs, one for every verify graph, so that
 *  speculative decoding shares the table too: `shared`)? Pure function of the plan: pages use it to decide what to show before a model is loaded. */
export function lmHeadInputSupport(plan: ModelPackage['plan'], variantId?: string): { decode: boolean; shared: boolean } {
  const table = plan.graphs?.[variantId ?? plan.default_variant];
  const decode = (plan.architecture_kind === 'gemma4' || plan.architecture_kind === 'qwen35') && !!table?.lm_head_input;
  const verify = Object.values(table?.verify ?? {}).flatMap((rows) => Object.values(rows));
  return { decode, shared: decode && verify.every((f) => !!f.lm_head_input) };
}

/** The output table as device tensors (one set, named like the table inputs of the input-mode lm_head graphs): written once, bound to the decode lm_head and to every verify lm_head, destroyed once. */
export class LmTable {
  private destroyed = false;
  private constructor(readonly tensors: Record<string, ML>, readonly signature: string, readonly bytes: number, readonly uploadMs: number) {}
  /** create and fill the tensors of the table inputs of `doc` (an lm_head_input graph); what was created is destroyed again when one step fails */
  static async upload(ctx: ML, doc: GraphDoc, table: { weight: Uint8Array; scale: Uint8Array }, hidden: number): Promise<LmTable> {
    const started = performance.now(), tensors: Record<string, ML> = {};
    let bytes = 0;
    try {
      for (const input of lmHeadTableInputs(doc)) {
        checkTensorSize(input.dataType, input.shape, `lm_head table part ${input.name}`);
        const data = lmHeadPart(input.name, input.shape, table, hidden), tensor = await ctx.createTensor({ dataType: input.dataType, shape: input.shape, writable: true, readable: false });
        tensors[input.name] = tensor;
        ctx.writeTensor(tensor, data);
        bytes += data.byteLength;
      }
    } catch (error) {
      for (const t of Object.values(tensors)) t.destroy?.();
      throw error;
    }
    return new LmTable(tensors, LmTable.signatureOf(doc), bytes, performance.now() - started);
  }
  /** the names, data types and shapes of the table inputs of a graph: two graphs with the same signature read the same tensors */
  static signatureOf(doc: GraphDoc): string { return lmHeadTableInputs(doc).map((i) => `${i.name}:${i.dataType}[${i.shape}]`).join(';'); }
  matches(doc: GraphDoc): boolean { return !this.destroyed && this.signature === LmTable.signatureOf(doc); }
  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const t of Object.values(this.tensors)) t.destroy?.();
  }
}
