// LLM runtime for the packages written by `m2w compile`: loads the weights into MLTensors, builds the graphs of one variant of the plan, and runs chunked prefill and decode
// with one of the KV protocols on a WebNN context (the NPUW-style split: HEAD / BLOCK x (N-1) / TAIL / lm_head). A port of a hand-written scheduler, driven by the
// package (model.json, plan.json), with per-layer-type masks and RoPE tables so that hybrid (sliding / full attention) models run on the same BLOCK graph.
// The protocol itself (what is written into the inputs) is in protocol.ts and checked against the Python reference.
// Sliding window caches (a package built with --sliding-cache window, plan.profile.sliding_cache): the layers of type sliding_attention hold a ring of plan.profile.sliding_ring rows instead of all
// max length - 1 (staged protocol only), so the BLOCK / flush graphs exist per layer TYPE (decode.blocks / decode.flush / prefill.blocks: type -> graph, decode.block_groups[K] = a schedule), and the
// masks / selectors of a layer are built for the rows of its type.
//
// Session options (variant = KV protocol x compute type x staging rows, chunk sizes, blocks per graph, max length) can be changed with reconfigure(): the weights stay
// on the device, the graphs are rebuilt and the state (KV cache, activations) is reallocated.
import type { PreparedImage, PreparedVideo } from './vision.js';
import { loadGraph, type GraphDoc } from './ir-loader.js';
import { checkTensorSize, downloadTracker, emptyStats, Prefetcher, type Built, type Stats } from './llm-common.js';
import { pickToken, samplingOf, type Sampling } from './sampling.js';
import { PromptCache } from './kv-reuse.js';
import { DEFAULT_SPECULATIVE_NGRAM, DEFAULT_SPECULATIVE_ROWS, NgramIndex, pickVerifyRows, type SpeculativeOptions, type SpeculativePrepared, type SpeculativePrepareOptions, type SpeculativeSupport } from './speculative.js';
import { openPackage, type GemmaBlockGroup, type GemmaDecodeTable, type GraphTable, type ModelPackage, type PackageSource, type Progress, type Variant, type VariantGraphs } from './package.js';
import {
  cacheRows, decodeMasks, decodeMasksOnehot, decodeSelectors, decodeSelectorsOnehot, flushSelectors, layerTypesOf, newHalf, planPrefill, prefillMasks, prefillSelectors, ringOf, ropeTables,
  scatterDecodeMasks, scatterNDDecodeIndices, scatterNDDecodeMasks, scatterNDPrefillIndices, scatterNDPrefillMasks, scatterPrefillMasks, scatterPrefillRope, verifyMasks, verifyRopeTables, verifySelectors, type Half,
} from './protocol.js';

/* eslint-disable @typescript-eslint/no-explicit-any */
type ML = any;

/** What can change between sessions of one loaded model (each one is applied by reconfigure()). */
export interface SessionOptions {
  maxLength?: number;              // KV cache capacity (one of the package's max_lengths); default: the smallest
  variant?: string;                // id of a graph variant of the package; or pick one with kvStyle / computeType / stagingRows (default: the package's default variant)
  kvStyle?: 'staged' | 'onehot' | 'tensorScatter' | 'scatterND';
  kvInPlace?: boolean;             // scatterND / tensorScatter: the updated cache is written into the SAME MLTensor that is the input (no spare cache; the WebNN implementation has to allow it); ignored for the other protocols
  computeType?: 'float32' | 'float16';
  stagingRows?: number;            // staged only
  chunkSizes?: number[];           // prefill chunk sizes (the package's prefill chunks); several: the chunk sequence of a prompt is planned (planPrefill); default: plan.recommended.prefill_chunks (the sizes the package has), else the smallest
  chunkSize?: number;              // shorthand for chunkSizes: [chunkSize]
  prefillFixedTokens?: number;     // planning cost of one prefill dispatch in tokens (default 200: the int4 weights are dequantized again by every dispatch)
  blocksPerGraph?: number;         // decode: K consecutive blocks per dispatch (needs a package built with --blocks-per-graph K)
  prefillBlocksPerGraph?: number;  // the same for the prefill graphs (default 1)
}
export interface LoadOptions extends SessionOptions {
  device?: 'npu' | 'gpu' | 'cpu';
  context?: ML;                    // an existing MLContext instead of navigator.ml.createContext({ deviceType: device })
  cache?: boolean;                 // OPFS cache of the downloaded files (default true)
  parallelDownloads?: number;      // files downloaded at the same time (a window ahead of the consumer), default 4
  downloadSegments?: number;       // big files are fetched as this many parallel byte ranges (default 4; 1 = one request per file)
  pleCacheMiB?: number;            // Gemma 4: memory for the cache of per-layer embedding rows (float16, one row per token, read from the table file otherwise), default 64; 0 = no cache
  onProgress?: Progress;
  /** Qwen3.5 packages with an image tower: load it (weights + graphs of the grid presets; true = every preset of the package, or { grids: [[24, 24], ...] } the ones you want). Default: not loaded (text only). */
  vision?: boolean | { grids?: [number, number][]; preload?: [number, number][] };   // grids: the presets a picture may get (default all of the package); their graphs are built on first use, preload builds some at load
}
export interface GenerateOptions {
  maxNewTokens?: number;
  /** Qwen3.5 with an image tower: the images of the prompt, in the order of its <|image_pad|> tokens (one per image; the runtime expands each to one token per image patch group): Qwen35LLM.prepareImage() makes them */
  images?: PreparedImage[];
  /** Qwen3.5 with an image tower: the videos of the prompt, in order (Qwen35LLM.prepareVideo(): frames sampled and decoded by the caller). The prompt holds, per video, the text of videoPrompt(video) (per temporal group
   *  "<t seconds>", start, the group's pad tokens, end), tokenized by the caller; the tower runs once per group. onProgress gets { stage: 'video' } events per group. */
  videos?: PreparedVideo[];
  stopTokens?: number[];           // default: the model's eos tokens
  /** KV cache reuse across turns (default true): the leading tokens of `tokens` that the cache still holds from the last generation (its prompt + the tokens it fed) are not prefilled again, only the rest;
   *  false: always prefill the whole prompt. Not reusable (a full prefill, no error): kvStyle tensorScatter, window caches, any mismatch. llm.resetCache() forgets the cache. stats.reusedTokens says what was reused. */
  reuse?: boolean;
  temperature?: number;            // 0 = greedy; undefined: the package's recommended sampling (plan.recommended.sampling: the model card's values) or greedy
  topK?: number;
  topP?: number;                   // nucleus: the smallest set of the top-k candidates whose probability adds up to topP
  presencePenalty?: number;        // subtracted from the logit of every token already generated
  signal?: AbortSignal;
  /** Speculative decoding by prompt lookup (default off; docs/models/speculative-decoding.md): { method: 'lookup', rows?: 8, ngram?: 3 } drafts up to rows - 1 tokens from the earlier text and verifies them in one pass.
   *  The answer is the same as without it (greedy), or has the same distribution (sampling). Needs a package with verify graphs (plan.speculative), the staged KV protocol and the Qwen3-like runtime (LLM);
   *  otherwise it is ignored (stats.specActive = false, stats.specNote says why; speculativeSupport() tells beforehand). */
  speculative?: SpeculativeOptions;
  /** prefill progress: { stage: 'prefill', loaded: chunks done, total: chunks } after every chunk (with a signal the device has finished the chunk) */
  onProgress?: Progress;
}
export type { StepTiming, Stats } from './llm-common.js';
export type { PreparedImage, PreparedVideo } from './vision.js';

interface Activations {
  hidden: ML; ropeCos: Record<string, ML>; ropeSin: Record<string, ML>; mask: Record<string, ML>;
  residuals: ML[]; attentionOutputs: ML[]; finalHidden: ML;
}
interface Selectors { keep: ML; select: ML }
/** blocks (window packages): the BLOCK graph per layer type, instead of `block`; sel: the one-hot selectors of the chunk by the rows of the cache they write (a ring and the full cache differ) */
interface PrefillSet { head: Built; block: Built; blocks: Map<string, Built> | null; tail: Built; groups: Map<number, Built>; act: Activations; sel: Map<number, Selectors> | null; guards: ML[]; indices: ML | null }
/** window packages: blocks / flushes per layer type (instead of block / flush) and the decode groups as a schedule */
interface DecodeSet {
  head: Built; block: Built; blocks: Map<string, Built> | null; tail: Built; flush: Built | null; flushes: Map<string, Built> | null; groups: Map<number, Built>; schedule: { first: number; blocks: number; built: Built }[] | null;
}

/** The verify graphs of one row count C (speculative decoding) and what a verify pass needs on the device: activations of C rows, the staging selectors [R, C], the logits of C rows */
interface VerifySet {
  rows: number; groupSize: number; head: Built; block: Built | null; blocks: null; tail: Built; groups: Map<number, Built>; lmHead: Built; lmWeights: Record<string, ML> | null; lmMode: 'constant' | 'input'; buildMs: number; graphs: { name: string; ms: number }[];
  act: Activations; sel: Selectors; logits: ML; host: Half;
}

/** The variant of the package that matches the options (the default variant when none is asked for; the same for every model family). Not chosen by the caller: the KV style the family recommends
 *  (plan.recommended.kv_style, when the package has a variant of it), the compute type and staging rows of the default variant. */
export function resolveVariant(plan: ModelPackage['plan'], o: SessionOptions): Variant {
  if (o.variant) {
    const found = plan.variants.find((v) => v.id === o.variant);
    if (!found) throw new Error(`the package has no variant '${o.variant}' (it has ${plan.variants.map((v) => v.id).join(', ')})`);
    return found;
  }
  const base = plan.variants.find((v) => v.id === plan.default_variant) as Variant;
  const recommended = plan.variants.some((v) => v.kv_style === plan.recommended?.kv_style) ? plan.recommended?.kv_style : undefined;
  const kv = o.kvStyle ?? recommended ?? base.kv_style, compute = o.computeType ?? base.compute_type;
  const rows = o.stagingRows ?? (kv === base.kv_style ? base.staging_rows : plan.variants.find((v) => v.kv_style === kv)?.staging_rows);
  const found = plan.variants.find((v) => v.kv_style === kv && v.compute_type === compute && (kv !== 'staged' || v.staging_rows === rows));
  if (!found) throw new Error(`the package has no graphs for kv style ${kv}${kv === 'staged' ? `, ${rows} staging rows` : ''}, compute type ${compute} (variants: ${plan.variants.map((v) => v.id).join(', ')})`);
  return found;
}

export class LLM {
  readonly pkg: ModelPackage;
  maxLength = 0;
  variant!: Variant;
  chunkSizes: number[] = [];
  stats: Stats = emptyStats();

  private ctx!: ML;
  private P = 0; private R = 0; private N: number; private ring = 0;   // ring: rows of the cache of the sliding layers of a window package (0: all P)
  private style: Variant['kv_style'] = 'staged';
  private types: string[];
  private groupSize = 1; private prefillGroupSize = 1; private fixedTokens = 200; private inPlace = false;
  private embed!: { weight: Uint8Array | Int8Array; zeroPoint: Uint8Array | null; scale: Half };   // int8-sym tables have no zero point
  private embedBytes!: { weight: Uint8Array; scale: Uint8Array; zeroPoint: Uint8Array | null };
  private weights: Record<string, ML>[] = [];
  private finalGamma!: ML;
  private lmHead!: Built;
  private decodeSet!: DecodeSet;
  private prefillSets = new Map<number, PrefillSet>();
  private verifySets = new Map<number, VerifySet>();   // speculative decoding: built on first use (ensureVerify), released with the session
  private kv: { key: ML; value: ML }[] = []; private kvSpare: { key: ML; value: ML }[] = [];
  private stg: { key: ML; value: ML }[] = []; private stgSpare: { key: ML; value: ML }[] = [];
  private dec!: Activations;
  private decodeSel: Selectors | null = null; private flushSel: Map<number, Selectors> | null = null; private decodeIndices: ML = null;   // flushSel: by the rows of the cache; scatterND: kv_indices of the decode step
  private writeIndexTensor: ML = null;   // tensorScatter: the first cache row of the dispatch (prefill chunk / decode step)
  private logitsTensor!: ML; private logits!: Half;
  private weightTensors: ML[] = []; private stateTensors: ML[] = []; private builtGraphs: ML[] = [];
  private base = 0; private filled = 0; private position = 0; private pad = 0;
  private cache = new PromptCache();   // the tokens whose K / V are in the KV caches (KV reuse across turns)
  private reuseInfo = { cached: 0, reused: 0, prefilled: 0 };
  private busy = false;
  private lastStep = { hostMs: 0, enqueueMs: 0, waitMs: 0 };

  /** the first (smallest) chunk size, for callers that think in one chunk size */
  get chunkSize(): number { return this.chunkSizes[0]; }

  /** rows of the K / V cache of a layer type (the ring for the sliding layers of a window package) */
  private rowsOfType(type: string) { return cacheRows(type, this.P, this.ring); }
  /** the distinct row counts of the caches of this session (the full cache, and the ring when the package has one) */
  private cacheRowCounts() { return [...new Set(layerTypesOf(this.pkg.model).map((t) => this.rowsOfType(t)))]; }

  private constructor(pkg: ModelPackage) {
    this.pkg = pkg;
    this.N = pkg.model.num_layers; this.types = layerTypesOf(pkg.model);
  }

  // ------------------------------------------------------------------------------------------------------------------------------- loading
  static async load(src: string | PackageSource, options: LoadOptions = {}): Promise<LLM> {
    const progress = options.onProgress ?? (() => {});
    progress({ stage: 'package', message: 'reading the package index' });
    return LLM.loadFrom(await openPackage(src, options.cache ?? true, { segments: options.downloadSegments }), options);
  }

  static async loadFrom(pkg: ModelPackage, options: LoadOptions = {}): Promise<LLM> {
    const t0 = performance.now();
    const progress = options.onProgress ?? (() => {});
    if (pkg.plan.architecture_kind) throw new Error(`this package needs the ${pkg.plan.architecture_kind} runtime: use loadModel() instead of LLM.load()`);
    const llm = new LLM(pkg);
    llm.adopt(llm.resolve(options));   // fails early (before anything is downloaded) when the package lacks what is asked for
    await llm.init(options, progress);
    llm.stats.loadMs = performance.now() - t0;
    return llm;
  }

  /** Check the session options against the plan (no side effects); returns what to adopt. */
  private resolve(o: SessionOptions) {
    const plan = this.pkg.plan, key = String(o.maxLength ?? Math.min(...plan.max_lengths));
    const variant = resolveVariant(plan, o), table = plan.graphs[variant.id];
    if (!table.decode[key]) throw new Error(`the package has no graphs for max length ${key} (it has ${plan.max_lengths.join(', ')})`);
    const available = Object.keys(table.prefill[key]).map(Number).sort((a, b) => a - b);
    const recommendedChunks = (plan.recommended?.prefill_chunks ?? []).filter((c) => available.includes(c));   // not chosen by the caller: the recommended chunk sizes of the package (a short suffix of a later turn runs a small chunk), else the smallest
    const sizes = [...new Set(o.chunkSizes?.length ? o.chunkSizes : o.chunkSize !== undefined ? [o.chunkSize] : recommendedChunks.length ? recommendedChunks : [available[0]])].sort((a, b) => a - b);
    for (const size of sizes) if (!available.includes(size)) throw new Error(`the package has no prefill graphs for chunk ${size} at max length ${key} (it has ${available.join(', ')})`);
    // not chosen by the caller: the recommended group sizes of the package (when this variant / max length / chunk has them)
    const rec = plan.recommended ?? {}, groupsOfTable = (t: GraphTable) => Object.keys(t.block_groups ?? {}).map(Number);
    let group = o.blocksPerGraph ?? rec.blocks_per_graph ?? 1, prefillGroup = o.prefillBlocksPerGraph || (o.blocksPerGraph !== undefined ? group : rec.prefill_blocks_per_graph ?? group);
    if (o.blocksPerGraph === undefined && group > 1 && !groupsOfTable(table.decode[key]).includes(group)) group = 1;
    if (!o.prefillBlocksPerGraph && prefillGroup > 1 && sizes.some((size) => !groupsOfTable(table.prefill[key][String(size)]).includes(prefillGroup)) && o.blocksPerGraph === undefined) prefillGroup = 1;
    if ((group > 1 || prefillGroup > 1) && this.types.length > 1 && plan.block_group_controls !== 'per_block') {
      throw new Error('blocksPerGraph > 1 needs a model with one layer type, or a package whose block groups take a mask and RoPE table per block (m2w compile of a newer version)');
    }
    const groupsOf = (t: GraphTable) => Object.keys(t.block_groups ?? {}).map(Number);
    if (group > 1 && !groupsOf(table.decode[key]).includes(group)) throw new Error(`the package has no decode graph with ${group} blocks (it has ${groupsOf(table.decode[key]).join(', ') || 'none'})`);
    for (const size of sizes) {
      if (prefillGroup > 1 && !groupsOf(table.prefill[key][String(size)]).includes(prefillGroup)) {
        throw new Error(`the package has no prefill graph with ${prefillGroup} blocks at chunk ${size} (it has ${groupsOf(table.prefill[key][String(size)]).join(', ') || 'none'})`);
      }
    }
    const inPlace = !!o.kvInPlace && (variant.kv_style === 'tensorScatter' || variant.kv_style === 'scatterND');
    if (ringOf(plan) > 0 && variant.kv_style !== 'staged') throw new Error(`a package with sliding window caches has the staged KV protocol only (variant ${variant.id})`);
    return { maxLength: +key, variant, sizes, group, prefillGroup, fixedTokens: o.prefillFixedTokens ?? 200, inPlace };
  }

  private adopt(c: ReturnType<LLM['resolve']>) {
    this.maxLength = c.maxLength; this.variant = c.variant; this.style = c.variant.kv_style; this.chunkSizes = c.sizes;
    this.P = this.maxLength - 1; this.R = c.variant.staging_rows ?? 0; this.ring = ringOf(this.pkg.plan);
    this.groupSize = c.group; this.prefillGroupSize = c.prefillGroup; this.fixedTokens = c.fixedTokens; this.inPlace = c.inPlace;
  }

  private async createTensor(dataType: string, shape: number[], flags: { writable?: boolean; readable?: boolean } = {}, into = this.stateTensors) {
    checkTensorSize(dataType, shape);
    const tensor = await this.ctx.createTensor({ dataType, shape, writable: flags.writable ?? false, readable: flags.readable ?? false });
    into.push(tensor);
    return tensor;
  }
  private writable = (dataType: string, shape: number[]) => this.createTensor(dataType, shape, { writable: true });

  private async init(options: LoadOptions, progress: Progress) {
    const { pkg } = this, plan = pkg.plan, source = pkg.source;
    this.ctx = options.context ?? await (navigator as any).ml.createContext({ deviceType: options.device ?? 'npu' });

    // weight files: prefetched in the order they are needed, a few at a time (embedding, final norm, layer 0, 1, ...)
    const byRole = (role: string) => pkg.manifest.files.filter((f) => f.role === role);
    const ordered = [...byRole('embedding'), ...byRole('final_norm'), ...byRole('layer').sort((a, b) => (a.layer as number) - (b.layer as number))];
    const tracker = downloadTracker(ordered, progress);
    await tracker.check(source);   // which weight files the local cache holds: they count as loaded from the start (the files are read lazily, a few ahead of the upload)
    const prefetch = new Prefetcher(ordered.map((f) => f.file), (file, i) => source.bytes(`weights/${file}`, (l, _total, cached) => tracker.file(file, l, cached), ordered[i].bytes).then((data) => { tracker.file(file, ordered[i].bytes); return data; }), options.parallelDownloads ?? 4);   // a finished read counts as fully loaded, whatever the source reported

    const weightsStart = performance.now();
    progress({ stage: 'embedding', message: 'loading the embedding table' });
    const part = async (name: string) => {
      const file = byRole('embedding').find((f) => f.tensors[0].name === name);
      if (!file) throw new Error(`the package has no embedding tensor '${name}' (plan.weights.embedding: ${plan.weights.embedding.join(', ')})`);
      const tensor = file.tensors.find((t) => t.name === name) as (typeof file.tensors)[number];
      return new Uint8Array(await prefetch.get(ordered.indexOf(file)), tensor.offset, tensor.bytes);   // a view of the tensor inside its .safetensors shard (no copy)
    };
    // the tied embedding / lm_head table: int8 per-row symmetric (scale only) or uint8 per-row asymmetric (scale + zero point); the plan lists which tensors exist
    const hasZeroPoint = plan.weights.embedding.includes('lm_head_zero_point');
    const weightBytes = await part('lm_head_weight'), scaleBytes = (await part('lm_head_scale')).slice();   // the scales are copied: Float16Array needs an aligned ArrayBuffer of its own
    const zeroPoint = hasZeroPoint ? await part('lm_head_zero_point') : null;
    const signed = byRole('embedding').find((f) => f.tensors[0].name === 'lm_head_weight')?.tensors[0].dtype === 'int8';
    this.embed = { weight: signed ? new Int8Array(weightBytes.buffer, weightBytes.byteOffset, weightBytes.byteLength) : weightBytes, zeroPoint, scale: new (globalThis as any).Float16Array(scaleBytes.buffer) };
    this.embedBytes = { weight: weightBytes, scale: scaleBytes, zeroPoint };

    // graphs (compiled while the layers download)
    await this.buildGraphs(progress);

    // weights -> MLTensors, layer by layer as the files arrive
    const finalFile = byRole('final_norm')[0];
    const uploadShard = async (shard: (typeof ordered)[number], buffer: ArrayBuffer) => {
      const tensors: Record<string, ML> = {};
      for (const entry of shard.tensors) {
        const tensor = await this.createTensor(entry.dtype, entry.shape, { writable: true }, this.weightTensors);
        this.ctx.writeTensor(tensor, new Uint8Array(buffer, entry.offset, entry.bytes));
        tensors[entry.name] = tensor;
      }
      return tensors;
    };
    this.finalGamma = Object.values(await uploadShard(finalFile, await prefetch.get(ordered.indexOf(finalFile))))[0];
    const layers = byRole('layer').sort((a, b) => (a.layer as number) - (b.layer as number));
    for (const shard of layers) {
      progress({ stage: 'weights', message: `layer ${(shard.layer as number) + 1}/${layers.length}`, loaded: shard.layer as number, total: layers.length });
      this.weights.push(await uploadShard(shard, await prefetch.get(ordered.indexOf(shard))));
      prefetch.release(ordered.indexOf(shard));
    }

    this.stats.weightsMs = performance.now() - weightsStart - this.stats.buildMs;   // download + upload, graph compilation excluded
    progress({ stage: 'state', message: 'allocating the KV cache and activations' });
    await this.allocateState();
    progress({ stage: 'ready' });
  }

  /** Build the graphs of the resolved session (variant, max length, chunk sizes, groups). */
  private async buildGraphs(progress: Progress) {
    const builds: { label: string; ms: number }[] = [], t = performance.now(), plan = this.pkg.plan, source = this.pkg.source, key = String(this.maxLength);
    const table = plan.graphs[this.variant.id], decode = table.decode[key];
    const bytes = this.embedBytes;
    const external = (c: { external?: string }) => {
      if (c.external === 'lm_head_weight') return bytes.weight;
      if (c.external === 'lm_head_scale') return new Uint8Array(bytes.scale);
      if (c.external === 'lm_head_zero_point' && bytes.zeroPoint) return bytes.zeroPoint;
      throw new Error(`the lm_head graph wants the external tensor '${c.external}' which this package does not have`);
    };
    // how many graphs this session builds (for the progress: n of m)
    const windowed = this.ring > 0, wdecode = decode as unknown as GemmaDecodeTable;   // window packages: per layer type / a schedule of groups
    const groupCount = (files: GraphTable, size: number) => (size > 1 ? Object.keys(files.block_groups ?? {}).length : 0);
    const blockTypes = [...new Set(this.pkg.model.layer_types.slice(1))], distinct = (paths: string[]) => new Set(paths).size;   // types with the same cache rows share a graph file
    const scheduleGraphs = windowed && this.groupSize > 1 ? distinct(wdecode.block_groups?.[String(this.groupSize)].map((e) => e.graph) ?? []) : 0;
    const prefillExpected = (size: number) => (windowed ? 2 + distinct(blockTypes.map((t) => ((table.prefill[key][String(size)] as unknown as { blocks: Record<string, string> }).blocks[t]))) : 3 + groupCount(table.prefill[key][String(size)], this.prefillGroupSize));
    const expected = windowed
      ? 1 + 2 + (this.groupSize > 1 ? scheduleGraphs : distinct(blockTypes.map((t) => wdecode.blocks[t]))) + distinct(Object.values(wdecode.flush as Record<string, string>)) + this.chunkSizes.reduce((n, size) => n + prefillExpected(size), 0)
      : 1 + 3 + (this.style === 'staged' ? 1 : 0) + groupCount(decode, this.groupSize) + this.chunkSizes.reduce((n, size) => n + prefillExpected(size), 0);
    const built = new Map<string, Built>();   // window packages: one Built per graph file
    const build = async (path: string, label: string, provider?: (c: any) => ArrayBufferView): Promise<Built> => {
      progress({ stage: 'build', message: label, loaded: builds.length, total: expected });
      const doc: GraphDoc = JSON.parse(await source.text(path));
      const builder = new (globalThis as any).MLGraphBuilder(this.ctx);
      const { inputs, outputs } = loadGraph(builder, doc, provider);
      const started = performance.now();
      const graph = await builder.build(outputs);
      builds.push({ label, ms: performance.now() - started });
      this.builtGraphs.push(graph);
      return { name: doc.name, graph, inputs: Object.keys(inputs), outputs: Object.keys(outputs) };
    };
    const groupsOf = async (files: GraphTable, size: number, label: string) => {
      const groups = new Map<number, Built>();
      if (size > 1) for (const [count, path] of Object.entries(files.block_groups ?? {})) groups.set(+count, await build(path, `${label} block x${count}`));
      return groups;
    };
    const once = async (path: string, label: string) => { if (!built.has(path)) built.set(path, await build(path, label)); return built.get(path) as Built; };
    const byType = async (paths: Record<string, string>, types: string[], label: string) => {
      const map = new Map<string, Built>();
      for (const type of types) map.set(type, await once(paths[type], `${label} ${type}`));
      return map;
    };
    this.lmHead = await build(table.lm_head, 'lm_head', external);
    if (windowed) {
      const schedule: DecodeSet['schedule'] = [];
      if (this.groupSize > 1) for (const e of wdecode.block_groups?.[String(this.groupSize)] as GemmaBlockGroup[]) schedule.push({ first: e.first_block, blocks: e.blocks, built: await once(e.graph, `decode group ${e.key}`) });
      this.decodeSet = {
        head: await build(decode.head, 'decode head'), block: null as any, blocks: this.groupSize > 1 ? new Map() : await byType(wdecode.blocks, blockTypes, 'decode block'), tail: await build(decode.tail, 'decode tail'),
        flush: null, flushes: await byType(wdecode.flush as Record<string, string>, [...new Set(this.pkg.model.layer_types)], 'kv flush'), groups: new Map(), schedule: this.groupSize > 1 ? schedule : null,
      };
    } else {
      this.decodeSet = {
        head: await build(decode.head, 'decode head'), block: await build(decode.block, 'decode block'), blocks: null, tail: await build(decode.tail, 'decode tail'),
        flush: this.style === 'staged' ? await build(decode.flush as string, 'kv flush') : null, flushes: null, groups: await groupsOf(decode, this.groupSize, 'decode'), schedule: null,
      };
    }
    this.prefillSets = new Map();
    for (const size of this.chunkSizes) {
      const files = table.prefill[key][String(size)], label = `prefill c${size}`;
      this.prefillSets.set(size, windowed ? {
        head: await build(files.head, `${label} head`), block: null as any, blocks: await byType(files.blocks as Record<string, string>, blockTypes, `${label} block`), tail: await build(files.tail, `${label} tail`),
        groups: new Map(), act: null as any, sel: null, guards: [], indices: null,
      } : {
        head: await build(files.head, `${label} head`), block: await build(files.block, `${label} block`), blocks: null, tail: await build(files.tail, `${label} tail`),
        groups: await groupsOf(files, this.prefillGroupSize, label), act: null as any, sel: null, guards: [], indices: null,
      });
    }
    this.stats.buildMs = performance.now() - t;
    this.stats.graphBuilds = builds;
  }

  /** Change the session options of a loaded model: graphs are rebuilt and the state reallocated, the weights stay on the device. */
  async reconfigure(options: SessionOptions) {
    if (this.busy) throw new Error('a generation is running on this model');
    const progress = (options as LoadOptions).onProgress ?? (() => {});
    const config = this.resolve(options);   // throws before anything is released
    this.releaseSession();
    this.adopt(config);
    await this.buildGraphs(progress);
    progress({ stage: 'state', message: 'allocating the KV cache and activations' });
    await this.allocateState();
    progress({ stage: 'ready' });
  }

  private releaseSession() {
    for (const t of this.stateTensors) t.destroy?.();
    for (const g of this.builtGraphs) g.destroy?.();
    this.stateTensors = []; this.builtGraphs = []; this.verifySets = new Map();
    this.kv = []; this.kvSpare = []; this.stg = []; this.stgSpare = [];
    this.base = this.filled = this.position = this.pad = 0;
    this.cache.reset();
  }

  /** Forget what the KV cache holds: the next prompt is prefilled in full (a conversation was cleared, the page changed an option the cache depends on ...). */
  resetCache() { this.cache.reset(); }

  /** how many leading tokens of `tokens` the cache holds and may be reused: 0 when not reusable (reuse off, tensorScatter pads the prompt in FRONT, window rings) */
  private reusePoint(tokens: number[], reuse: boolean): number {
    if (!reuse || this.style === 'tensorScatter' || this.ring > 0) return 0;
    return this.cache.match(tokens);
  }

  /** make the caches hold exactly the first `lcp` tokens: rows >= lcp are stale (masked, overwritten by the prefill). Staged: the newest rows may still be in the staging buffer: flush it first. */
  private rollBack(lcp: number) {
    if (this.style === 'staged' && this.filled > 0 && lcp > this.base) this.flush();
    this.position = lcp;
  }

  private async allocateState() {
    const s = this.pkg.model, { P, R, N } = this;
    const zero = (n: number) => newHalf(n);
    const kvShape = (rows: number) => [1, s.num_kv_heads, rows, s.head_dim];
    const transposed = this.variant.value_layout === 'transposed';   // value cache [1, kvHeads, 128, rows] (one-hot variants)
    const valueShape = (rows: number) => (transposed ? [1, s.num_kv_heads, s.head_dim, rows] : kvShape(rows));
    const makeKv = async (rows: number) => {
      const t = { key: await this.writable('float16', kvShape(rows)), value: await this.writable('float16', valueShape(rows)) };
      const zeros = zero(s.num_kv_heads * rows * s.head_dim);
      this.ctx.writeTensor(t.key, zeros); this.ctx.writeTensor(t.value, zeros);
      return t;
    };
    const staged = this.style === 'staged';
    for (let l = 0; l < N; l++) {
      const rows = this.rowsOfType(s.layer_types[l]), cache = await makeKv(rows);   // a ring for the sliding layers of a window package
      this.kv.push(cache); this.kvSpare.push(this.inPlace ? cache : await makeKv(rows));   // in place: the "spare" IS the cache, the swaps change nothing
      if (staged) { this.stg.push(await makeKv(R)); this.stgSpare.push(await makeKv(R)); }
    }
    const activations = async (S: number, maskColumns: (type: string) => number): Promise<Activations> => {
      const a: Activations = { hidden: await this.writable('float16', [1, S, s.hidden]), ropeCos: {}, ropeSin: {}, mask: {}, residuals: [], attentionOutputs: [], finalHidden: null };
      for (const type of this.types) {
        a.ropeCos[type] = await this.writable('float16', [1, 1, S, s.head_dim]);
        a.ropeSin[type] = await this.writable('float16', [1, 1, S, s.head_dim]);
        a.mask[type] = await this.writable('float16', [1, 1, S, maskColumns(type)]);
      }
      for (let l = 0; l < N; l++) {
        a.residuals.push(await this.createTensor('float16', [1, S, s.hidden], l === N - 1 ? { readable: true } : {}));   // the last one is read between prefill chunks of an abortable generation
        a.attentionOutputs.push(await this.createTensor('float16', [1, S, s.num_heads * s.head_dim]));
      }
      a.finalHidden = await this.createTensor('float16', [1, 1, s.hidden]);
      return a;
    };
    const pair = async (rows: number, columns: number): Promise<Selectors> => ({ keep: await this.writable('float16', [1, 1, rows, 1]), select: await this.writable('float16', [1, 1, rows, columns]) });
    const scatter = this.style === 'tensorScatter', scatterND = this.style === 'scatterND', inCache = scatter || scatterND;   // attention reads the updated cache (P columns)
    for (const [size, set] of this.prefillSets) {
      set.act = await activations(size, (type) => (inCache ? P : this.rowsOfType(type) + size));
      if (!inCache) { set.sel = new Map(); for (const rows of this.cacheRowCounts()) set.sel.set(rows, await pair(rows, size)); }
      if (scatterND) set.indices = await this.writable('int32', [1, s.num_kv_heads, size, 3]);
      // transposed value cache: the prefill graphs have an attention_guard output per block (see decoder.py); the values are not needed, the tensors only receive them
      if (transposed) for (let i = 0; i <= this.prefillGroupSize; i++) set.guards.push(await this.createTensor('float16', [1, s.num_heads, P + size, 1]));
    }
    this.dec = await activations(1, (type) => (this.style === 'staged' ? this.rowsOfType(type) + R : inCache ? P : P + 1));
    this.decodeIndices = scatterND ? await this.writable('int32', [1, s.num_kv_heads, 1, 3]) : null;
    this.decodeSel = this.style === 'staged' ? await pair(R, 1) : this.style === 'onehot' ? await pair(P, 1) : null;
    if (staged) { this.flushSel = new Map(); for (const rows of this.cacheRowCounts()) this.flushSel.set(rows, await pair(rows, R)); }
    this.writeIndexTensor = scatter ? await this.writable(this.variant.scatter_index_type ?? 'int32', [1]) : null;
    this.logitsTensor = await this.createTensor('float16', [1, 1, s.vocab_padded], { readable: true });
    this.logits = newHalf(s.vocab_padded);
  }

  // ------------------------------------------------------------------------------------------------------------------------------- dispatch
  private bind(graph: Built, values: Record<string, ML>, outputs = false) {
    const out: Record<string, ML> = {};
    for (const name of outputs ? graph.outputs : graph.inputs) {
      if (values[name] === undefined) throw new Error(`graph ${graph.name}: no tensor is bound to ${outputs ? 'output' : 'input'} '${name}'`);
      out[name] = values[name];
    }
    return out;
  }
  private pick(layer: number, names: string[], prefix = '') {
    const out: Record<string, ML> = {};
    for (const n of names) out[prefix + n] = this.weights[layer][n];
    return out;
  }
  private swap(list: { key: ML; value: ML }[], spare: { key: ML; value: ML }[], layer: number) { [list[layer], spare[layer]] = [spare[layer], list[layer]]; }
  private writeIndex(row: number) {
    this.ctx.writeTensor(this.writeIndexTensor, this.variant.scatter_index_type === 'int64' ? BigInt64Array.of(BigInt(row)) : Int32Array.of(row));
  }

  /** One forward pass: HEAD, the BLOCKs and (last chunk / decode) TAIL + lm_head. All host inputs of the phase are already written. */
  private enqueue(size: number, lastChunk: boolean, verify?: VerifySet) {   // size 0 = decode, else the chunk size of the prefill set; `verify`: a verify pass (speculative decoding) = a decode step of several rows
    const decode = size === 0, set = (verify ?? (decode ? this.decodeSet : this.prefillSets.get(size))) as DecodeSet | PrefillSet, a = verify ? verify.act : decode ? this.dec : (set as PrefillSet).act;
    const w = this.pkg.plan.weights as { attention: string[]; ffn: string[] }, types = this.pkg.model.layer_types, N = this.N, stagedDecode = decode && this.style === 'staged';
    const caches = stagedDecode ? this.stg : this.kv, spare = stagedDecode ? this.stgSpare : this.kvSpare;
    // the one-hot selectors of a prefill chunk write the cache of the layer: one pair per distinct row count (a ring and the full cache differ); every other protocol has one set for all layers
    const selectorsOf = (layer: number): Record<string, ML> => {
      if (this.style === 'tensorScatter') return { kv_write_index: this.writeIndexTensor };
      if (this.style === 'scatterND') return { kv_indices: decode ? this.decodeIndices : (set as PrefillSet).indices };
      if (stagedDecode) { const pair = (verify ? verify.sel : this.decodeSel) as Selectors; return { staging_rows_to_keep: pair.keep, staging_row_selector: pair.select }; }
      if (decode) return { rows_to_keep: (this.decodeSel as Selectors).keep, row_selector: (this.decodeSel as Selectors).select };
      const pair = ((set as PrefillSet).sel as Map<number, Selectors>).get(this.rowsOfType(types[layer])) as Selectors;
      return { rows_to_keep: pair.keep, row_selector: pair.select };
    };
    const selectors = selectorsOf(0);   // the same for every layer, except for the prefill selectors of a window package (selectorsOf)
    const shared = (layer: number) => ({ rope_cos: a.ropeCos[types[layer]], rope_sin: a.ropeSin[types[layer]], attention_mask: a.mask[types[layer]], ...selectorsOf(layer) });
    const cacheInputs = (layer: number, prefix = '') => ({
      [prefix + 'past_key']: this.kv[layer].key, [prefix + 'past_value']: this.kv[layer].value,
      ...(stagedDecode ? { [prefix + 'staging_key']: this.stg[layer].key, [prefix + 'staging_value']: this.stg[layer].value } : {}),
    });
    const dispatch = (graph: Built, inputs: Record<string, ML>, outputs: Record<string, ML>) => this.ctx.dispatch(graph.graph, this.bind(graph, inputs), this.bind(graph, outputs, true));

    const guards = decode ? [] : (set as PrefillSet).guards, guardOut = (i: number, prefix = '') => (guards.length ? { [prefix + 'attention_guard']: guards[i] } : {});

    // HEAD: attention half of layer 0
    dispatch(set.head, { hidden_states: a.hidden, ...shared(0), ...cacheInputs(0), ...this.pick(0, w.attention) },
      { residual: a.residuals[0], attention_output: a.attentionOutputs[0], updated_key: spare[0].key, updated_value: spare[0].value, ...guardOut(0) });
    this.swap(caches, spare, 0);

    // BLOCK i: feed-forward half of layer i + attention half of layer i+1
    const groupSize = verify ? verify.groupSize : decode ? this.groupSize : this.prefillGroupSize, groups = groupSize > 1 ? set.groups : null;
    const windowSchedule = decode && groupSize > 1 ? this.decodeSet.schedule : null;   // window package: the graph of a group depends on the layer types of its blocks
    if (groups) {
      for (let start = 0; start < N - 1; start += groupSize) {
        const count = Math.min(groupSize, N - 1 - start), graph = (windowSchedule ? (windowSchedule.find((e) => e.first === start) as { built: Built }).built : groups.get(count)) as Built;
        const perBlock = this.pkg.plan.block_group_controls === 'per_block';
        const inputs: Record<string, ML> = { residual: a.residuals[start], attention_output: a.attentionOutputs[start], ...(perBlock ? selectors : shared(start + 1)) };
        const outputs: Record<string, ML> = { next_residual: a.residuals[start + count], next_attention_output: a.attentionOutputs[start + count] };
        for (let j = 0; j < count; j++) {
          const layer = start + j, prefix = `b${j}_`;
          Object.assign(inputs, this.pick(layer, w.ffn, prefix), this.pick(layer + 1, w.attention, prefix), cacheInputs(layer + 1, prefix));
          if (perBlock) {   // the attention half of layer + 1 has the rope tables / mask of ITS layer type
            Object.assign(inputs, { [prefix + 'rope_cos']: a.ropeCos[types[layer + 1]], [prefix + 'rope_sin']: a.ropeSin[types[layer + 1]], [prefix + 'attention_mask']: a.mask[types[layer + 1]] });
          }
          outputs[prefix + 'updated_key'] = spare[layer + 1].key; outputs[prefix + 'updated_value'] = spare[layer + 1].value;
          Object.assign(outputs, guardOut(j, prefix));
        }
        dispatch(graph, inputs, outputs);
        for (let j = 0; j < count; j++) this.swap(caches, spare, start + j + 1);
      }
    } else {
      for (let layer = 0; layer < N - 1; layer++) {
        dispatch(set.blocks ? (set.blocks.get(types[layer + 1]) as Built) : set.block, { residual: a.residuals[layer], attention_output: a.attentionOutputs[layer], ...shared(layer + 1), ...cacheInputs(layer + 1),
          ...this.pick(layer, w.ffn), ...this.pick(layer + 1, w.attention) },
        { next_residual: a.residuals[layer + 1], next_attention_output: a.attentionOutputs[layer + 1], updated_key: spare[layer + 1].key, updated_value: spare[layer + 1].value, ...guardOut(0) });
        this.swap(caches, spare, layer + 1);
      }
    }
    if (!lastChunk) return;
    // TAIL: feed-forward half of the last layer + final norm; lm_head
    dispatch(set.tail, { residual: a.residuals[N - 1], attention_output: a.attentionOutputs[N - 1], ...this.pick(N - 1, w.ffn), final_norm_gamma: this.finalGamma },
      { final_hidden_states: a.finalHidden });
    dispatch(verify ? verify.lmHead : this.lmHead, { final_hidden_states: a.finalHidden, ...(verify?.lmWeights ?? {}) }, { logits: verify ? verify.logits : this.logitsTensor });
  }

  private embedRow(token: number, out: Half, offset: number) {
    const { weight, zeroPoint, scale } = this.embed, hidden = this.pkg.model.hidden, start = token * hidden, zp = zeroPoint ? zeroPoint[token] : 0, s = scale[token];
    for (let i = 0; i < hidden; i++) out[offset + i] = (weight[start + i] - zp) * s;
  }

  private writeRope(tables: ReturnType<typeof ropeTables>, a: Activations) {
    for (const type of this.types) { this.ctx.writeTensor(a.ropeCos[type], tables[type].cos); this.ctx.writeTensor(a.ropeSin[type], tables[type].sin); }
  }

  private async readLogits(): Promise<Half> {
    await this.ctx.readTensor(this.logitsTensor, this.logits);
    return this.logits;
  }

  /** The chunk sizes the next prompt of `tokenCount` tokens would use. */
  planFor(tokenCount: number): number[] { return planPrefill(this.chunkSizes, tokenCount, this.fixedTokens); }

  /** No row left for the next decode step (tensorScatter: the padding rows in front of the prompt are used too). */
  private get cacheFull() { return this.position + (this.style === 'tensorScatter' ? this.pad : 0) >= this.P; }

  // ------------------------------------------------------------------------------------------------------------------------------- generation
  /** Chunked prefill of the prompt; returns the logits of the last prompt token (null: `signal` was aborted between two chunks; the next prefill starts from scratch anyway). */
  private async prefill(tokens: number[], signal?: AbortSignal, onProgress?: Progress, reuse = true): Promise<Half | null> {
    const s = this.pkg.model, { P } = this, n = tokens.length, scatter = this.style === 'tensorScatter';
    if (n === 0) throw new Error('empty prompt');
    const lcp = this.reusePoint(tokens, reuse), m = n - lcp;   // m: the tokens to prefill
    const plan = this.planFor(m), rows = plan.reduce((a, b) => a + b, 0);
    if (n >= P || (scatter && rows > P)) throw new Error(`the prompt has ${n} tokens (${rows} rows of chunks) but the KV cache holds ${P}: load the package with a larger max length`);
    this.reuseInfo = { cached: this.cache.tokens.length, reused: lcp, prefilled: m };
    if (lcp) this.rollBack(lcp); else this.cache.reset();
    this.stats.prefillPlan = plan;
    const padTotal = scatter ? rows - n : 0;
    let start = lcp;
    const stopped = () => { if (scatter || start === 0) this.cache.reset(); else { this.cache.commit(tokens.slice(0, start)); this.base = start; this.filled = 0; this.position = start; } return null; };   // the finished chunks stay in the cache
    for (let index = 0; index < plan.length; index++) {
      if (signal?.aborted) return stopped();
      const C = plan[index], last = index === plan.length - 1, set = this.prefillSets.get(C) as PrefillSet, a = set.act, hidden = newHalf(C * s.hidden);
      if (scatter) {   // the chunk covers cache rows start .. start+C-1, token i is in row padTotal + i
        for (let r = 0; r < C; r++) if (start + r - padTotal >= 0) this.embedRow(tokens[start + r - padTotal], hidden, r * s.hidden);
        this.ctx.writeTensor(a.hidden, hidden);
        this.writeRope(scatterPrefillRope(s, C, start, padTotal), a);
        const masks = scatterPrefillMasks(s, P, C, start, padTotal);
        for (const type of this.types) this.ctx.writeTensor(a.mask[type], masks[type]);
        this.writeIndex(start);
        start += C;
      } else {
        const valid = Math.min(C, n - start), pad = C - valid;
        for (let i = 0; i < valid; i++) this.embedRow(tokens[start + i], hidden, (pad + i) * s.hidden);
        this.ctx.writeTensor(a.hidden, hidden);
        this.writeRope(ropeTables(s, Array.from({ length: valid }, (_, i) => start + i), C, pad), a);
        if (this.style === 'scatterND') {
          const masks = scatterNDPrefillMasks(s, P, C, start, valid);
          for (const type of this.types) this.ctx.writeTensor(a.mask[type], masks[type]);
          this.ctx.writeTensor(set.indices, scatterNDPrefillIndices(s.num_kv_heads, P, C, start, valid));
        } else {
          const masks = prefillMasks(s, P, C, start, valid, this.ring);
          for (const type of this.types) this.ctx.writeTensor(a.mask[type], masks[type]);
          for (const [rows, sel] of set.sel as Map<number, Selectors>) {   // a ring writes slot (start + i) mod ring
            const { rowsToKeep, rowSelector } = prefillSelectors(rows, C, start, valid, rows < P);
            this.ctx.writeTensor(sel.keep, rowsToKeep); this.ctx.writeTensor(sel.select, rowSelector);
          }
        }
        start += valid;
      }
      this.enqueue(C, last);
      if (signal && !last) {   // abortable: wait for the device to finish this chunk (read back its last residual), then look at the signal; without a signal the chunks stay queued back to back
        await this.ctx.readTensor(a.residuals[this.N - 1], newHalf(C * s.hidden));
        if (signal.aborted) return stopped();
      }
      onProgress?.({ stage: 'prefill', loaded: index + 1, total: plan.length });
    }
    this.base = n; this.filled = 0; this.pad = padTotal; this.position = n;
    this.cache.commit(tokens);
    return this.readLogits();
  }

  /** move the staging rows into the main cache: all R of them, or (speculative decoding) only the first `count` valid ones */
  private flush(count = this.R) {
    for (const [rows, sel] of this.flushSel as Map<number, Selectors>) {   // one selector pair per cache size; a ring takes the staging rows at slots (base + i) mod ring
      const { rowsToKeep, rowSelector } = flushSelectors(rows, this.R, this.base, rows < this.P, count);
      this.ctx.writeTensor(sel.keep, rowsToKeep); this.ctx.writeTensor(sel.select, rowSelector);
    }
    for (let l = 0; l < this.N; l++) {
      const type = this.pkg.model.layer_types[l], sel = (this.flushSel as Map<number, Selectors>).get(this.rowsOfType(type)) as Selectors;
      const g = (this.decodeSet.flushes ? this.decodeSet.flushes.get(type) : this.decodeSet.flush) as Built;
      this.ctx.dispatch(g.graph, this.bind(g, { past_key: this.kv[l].key, past_value: this.kv[l].value, new_key: this.stg[l].key, new_value: this.stg[l].value,
        rows_to_keep: sel.keep, row_selector: sel.select }),
      this.bind(g, { updated_key: this.kvSpare[l].key, updated_value: this.kvSpare[l].value }, true));
      this.swap(this.kv, this.kvSpare, l);
    }
    this.base += count; this.filled = 0;
  }

  /** Feed one token at the current position; returns the logits for the next one. */
  private async step(token: number): Promise<Half> {
    const s = this.pkg.model, { P, R } = this;
    if (this.cacheFull) throw new Error('the KV cache is full');
    let flushMs = 0;
    if (this.style === 'staged' && this.filled === R) { const f = performance.now(); this.flush(); flushMs = performance.now() - f; this.stats.flushes++; }
    const t0 = performance.now();
    const pos = this.position, a = this.dec;
    const hidden = newHalf(s.hidden);
    this.embedRow(token, hidden, 0);
    this.ctx.writeTensor(a.hidden, hidden);
    this.writeRope(ropeTables(s, [pos], 1, 0), a);
    let masks: Record<string, Half>;
    if (this.style === 'staged') {
      masks = decodeMasks(s, P, R, pos, this.base, this.filled, this.ring);
      const { rowsToKeep, rowSelector } = decodeSelectors(R, this.filled);
      this.ctx.writeTensor((this.decodeSel as Selectors).keep, rowsToKeep); this.ctx.writeTensor((this.decodeSel as Selectors).select, rowSelector);
    } else if (this.style === 'onehot') {
      masks = decodeMasksOnehot(s, P, pos);
      const { rowsToKeep, rowSelector } = decodeSelectorsOnehot(P, pos);
      this.ctx.writeTensor((this.decodeSel as Selectors).keep, rowsToKeep); this.ctx.writeTensor((this.decodeSel as Selectors).select, rowSelector);
    } else if (this.style === 'scatterND') {
      masks = scatterNDDecodeMasks(s, P, pos);
      this.ctx.writeTensor(this.decodeIndices, scatterNDDecodeIndices(s.num_kv_heads, pos));
    } else {
      masks = scatterDecodeMasks(s, P, pos, this.pad);
      this.writeIndex(this.pad + pos);
    }
    for (const type of this.types) this.ctx.writeTensor(a.mask[type], masks[type]);
    const t1 = performance.now();
    this.enqueue(0, true);
    this.cache.feed(token);   // the cache holds the token now (the one sampled last is fed by the next step)
    const t2 = performance.now();
    this.filled++; this.position++;
    const logits = await this.readLogits();
    this.lastStep = { hostMs: t1 - t0, enqueueMs: t2 - t1 + flushMs, waitMs: performance.now() - t2 };
    return logits;
  }

  // ------------------------------------------------------------------------------------------------------------------------------- speculative decoding
  /** Can this session run speculative decoding (generate option `speculative`)? rows = the verify row counts it can use; reason says why not (a page greys the option out with it). */
  speculativeSupport(): SpeculativeSupport {
    const plan = this.pkg.plan;
    if (!plan.speculative) return { supported: false, rows: [], reason: 'this package has no verify graphs (m2w rebuild-graphs --spec-verify 4 8)' };
    if (this.style !== 'staged') return { supported: false, rows: [], reason: `speculative decoding needs the staged KV protocol (this session runs ${this.style})` };
    if (this.ring > 0) return { supported: false, rows: [], reason: 'speculative decoding is not available with sliding window caches' };
    const table = plan.graphs[this.variant.id].verify?.[String(this.maxLength)] ?? {};
    const rows = Object.keys(table).map(Number).filter((r) => r <= this.R).sort((a, b) => a - b);
    if (!rows.length) return { supported: false, rows: [], reason: `variant ${this.variant.id} has no verify graphs at max length ${this.maxLength} (they exist for staged variants with at least ${Math.max(...plan.speculative.verify_rows)} staging rows)` };
    return { supported: true, rows };
  }

  /** The graphs a verify pass of `rows` rows dispatches, and nothing else: HEAD, TAIL, the lm_head of `rows` rows and the BLOCKs: by default the single block graph; with grouped true the groups of this session's size
   *  (then the single block graph is never dispatched and not built; a package that lacks the group graphs falls back to the single block). A group size that does not divide the blocks needs the group of the remainder as well (Aion: 5 and 2). */
  private verifyPlan(rows: number, o: { grouped?: boolean; lmHead?: 'constant' | 'input' }) {
    const files = (this.pkg.plan.graphs[this.variant.id].verify as NonNullable<VariantGraphs['verify']>)[String(this.maxLength)][String(rows)];
    const blocks = this.N - 1, size = o.grouped === true ? this.groupSize : 1;   // default: single blocks (cheap to build, the speed is about the same); grouped: true = the groups of this session's size
    const counts = size > 1 ? [...new Set(Array.from({ length: Math.ceil(blocks / size) }, (_, k) => Math.min(size, blocks - k * size)))] : [];
    const groupFiles = files.block_groups ?? {}, grouped = size > 1 && counts.every((c) => !!groupFiles[String(c)]);
    const lmMode: 'constant' | 'input' = o.lmHead === 'input' && files.lm_head_input ? 'input' : 'constant';
    const tasks: { name: string; path: string; key: string }[] = [{ name: `verify c${rows} head`, path: files.head, key: 'head' }];
    if (grouped) for (const c of counts) tasks.push({ name: `verify c${rows} block x${c}`, path: groupFiles[String(c)], key: `group${c}` });
    else tasks.push({ name: `verify c${rows} block`, path: files.block, key: 'block' });
    tasks.push({ name: `verify c${rows} tail`, path: files.tail, key: 'tail' }, { name: `verify c${rows} lm_head${lmMode === 'input' ? ' (table as input)' : ''}`, path: lmMode === 'input' ? (files.lm_head_input as string) : files.lm_head, key: 'lm_head' });
    return { tasks, grouped, groupSize: grouped ? size : 1, counts, lmMode };
  }

  /** Build the verify graphs of `rows` rows and allocate what a pass needs (activations, selectors, logits; with lmHead 'input' also the embedding table as device tensors). Every graph build is timed
   *  (set.graphs: name + ms; the allocation / upload steps too); progress { stage: 'speculative', message, loaded, total } after every step. concurrency > 1 builds that many graphs at the same time (default 1:
   *  concurrent session creation hung in the ONNX Runtime Web experiments, direct concurrent MLGraphBuilder.build() calls are untested on the NPU). A failed or aborted build leaves nothing behind. */
  private async buildVerify(rows: number, o: { grouped?: boolean; lmHead?: 'constant' | 'input'; concurrency?: number; progress?: Progress; signal?: AbortSignal } = {}): Promise<VerifySet> {
    const plan = this.verifyPlan(rows, o), source = this.pkg.source, bytes = this.embedBytes, started = performance.now();
    const log: { name: string; ms: number }[] = [], created: ML[] = [], total = plan.tasks.length + 1 + (plan.lmMode === 'input' ? 1 : 0);
    let done = 0;
    const report = (message: string) => o.progress?.({ stage: 'speculative', message, loaded: done, total });
    const aborted = () => { if (o.signal?.aborted) throw o.signal.reason ?? new Error('speculative decoding preparation was aborted'); };
    const external = (c: { external?: string }) => {
      if (c.external === 'lm_head_weight') return bytes.weight;
      if (c.external === 'lm_head_scale') return new Uint8Array(bytes.scale);
      if (c.external === 'lm_head_zero_point' && bytes.zeroPoint) return bytes.zeroPoint;
      throw new Error(`the verify lm_head graph wants the external tensor '${c.external}' which this package does not have`);
    };
    const built = new Map<string, { graph: Built; doc: GraphDoc }>();
    const buildTask = async (task: { name: string; path: string; key: string }) => {
      aborted();
      const doc: GraphDoc = JSON.parse(await source.text(task.path));
      const builder = new (globalThis as any).MLGraphBuilder(this.ctx);
      const { inputs, outputs } = loadGraph(builder, doc, task.key === 'lm_head' && plan.lmMode === 'constant' ? external : undefined);
      const t = performance.now(), graph = await builder.build(outputs), ms = performance.now() - t;
      created.push(graph);
      log.push({ name: task.name, ms });
      built.set(task.key, { graph: { name: doc.name, graph, inputs: Object.keys(inputs), outputs: Object.keys(outputs) }, doc });
      done++; report(`built ${task.name} (${(ms / 1000).toFixed(1)} s)`);
    };
    const createdTensors = this.stateTensors.length;
    try {
      report(`building ${plan.tasks.length} verify graphs of ${rows} rows`);
      let next = 0;
      const worker = async () => { for (;;) { const task = plan.tasks[next++]; if (!task) return; await buildTask(task); } };
      const settled = await Promise.allSettled(Array.from({ length: Math.max(1, Math.min(Math.floor(o.concurrency ?? 1), plan.tasks.length)) }, worker));
      const failure = settled.find((r) => r.status === 'rejected') as PromiseRejectedResult | undefined;
      if (failure) throw failure.reason;
      aborted();
      const s = this.pkg.model, { R } = this, C = rows, N = this.N, allocStart = performance.now();
      const act: Activations = { hidden: await this.writable('float16', [1, C, s.hidden]), ropeCos: {}, ropeSin: {}, mask: {}, residuals: [], attentionOutputs: [], finalHidden: null };
      for (const type of this.types) {
        act.ropeCos[type] = await this.writable('float16', [1, 1, C, s.head_dim]);
        act.ropeSin[type] = await this.writable('float16', [1, 1, C, s.head_dim]);
        act.mask[type] = await this.writable('float16', [1, 1, C, this.rowsOfType(type) + R]);
      }
      for (let l = 0; l < N; l++) {
        act.residuals.push(await this.createTensor('float16', [1, C, s.hidden]));
        act.attentionOutputs.push(await this.createTensor('float16', [1, C, s.num_heads * s.head_dim]));
      }
      act.finalHidden = await this.createTensor('float16', [1, C, s.hidden]);
      const sel = { keep: await this.writable('float16', [1, 1, R, 1]), select: await this.writable('float16', [1, 1, R, C]) };
      const logits = await this.createTensor('float16', [1, C, s.vocab_padded], { readable: true });
      log.push({ name: `verify c${rows} tensors`, ms: performance.now() - allocStart });
      done++; report('allocated the activations of a verify pass');
      let lmWeights: Record<string, ML> | null = null;
      if (plan.lmMode === 'input') {   // EXPERIMENT: the embedding table as device tensors bound to the lm_head graph (instead of a copy baked into the graph)
        aborted();
        const t = performance.now(), doc = (built.get('lm_head') as { doc: GraphDoc }).doc, source = { lm_head_weight: bytes.weight, lm_head_scale: bytes.scale, lm_head_zero_point: bytes.zeroPoint } as Record<string, Uint8Array | null>;
        lmWeights = {};
        for (const spec of doc.inputs.filter((x: { name: string }) => x.name in source)) {
          const data = source[spec.name];
          if (!data) throw new Error(`the verify lm_head graph wants '${spec.name}' which this package does not have`);
          lmWeights[spec.name] = await this.writable(spec.dataType, spec.shape);
          this.ctx.writeTensor(lmWeights[spec.name], data);
        }
        log.push({ name: `verify c${rows} lm_head table upload`, ms: performance.now() - t });
        done++; report('uploaded the embedding table for the verify lm_head');
      }
      const get = (key: string) => (built.get(key) as { graph: Built }).graph;
      const groups = new Map<number, Built>(plan.counts.filter(() => plan.grouped).map((c) => [c, get(`group${c}`)] as [number, Built]));
      const buildMs = performance.now() - started;
      const set: VerifySet = { rows, groupSize: plan.groupSize, head: get('head'), block: plan.grouped ? null : get('block'), blocks: null, tail: get('tail'), groups, lmHead: get('lm_head'), lmWeights, lmMode: plan.lmMode,
        act, sel, logits, host: newHalf(C * s.vocab_padded), buildMs, graphs: log };
      this.builtGraphs.push(...created);
      for (const entry of log) if (entry.name.includes('verify') && !/tensors|upload/.test(entry.name)) this.stats.graphBuilds.push({ label: `speculative ${entry.name}`, ms: entry.ms });
      this.verifySets.set(rows, set);
      this.stats.buildMs += buildMs;
      report('ready');
      return set;
    } catch (error) {
      for (const g of created) g.destroy?.();
      for (const t of this.stateTensors.splice(createdTensors)) t.destroy?.();   // the tensors of an unfinished set (also those of the table upload)
      throw error;
    }
  }

  /** Build (once) the verify graphs that generate({ speculative }) will use, so the first answer does not wait for them: exactly the graphs a verify pass dispatches for the requested row count (nothing is built
   *  unless this is called or the option is used). Idempotent: a set that exists is reused (cached: true, nothing built; grouped / lmHead of a set that exists are not changed). Not supported (no verify graphs, not the
   *  staged protocol, a window package, another runtime): { supported: false, reason }, nothing happens. Progress: { stage: 'speculative', message, loaded, total } after every step. Rejects with the abort reason
   *  when `signal` fires (nothing is left behind). The weights and the KV cache are not touched; reconfigure() releases the graphs. */
  async prepareSpeculative(options: SpeculativePrepareOptions = {}): Promise<SpeculativePrepared> {
    if (this.busy) throw new Error('a generation is running on this model');
    const support = this.speculativeSupport();
    if (!support.supported) return { supported: false, reason: support.reason, cached: false, buildMs: 0, graphs: [] };
    const rows = pickVerifyRows(support.rows, options.rows ?? DEFAULT_SPECULATIVE_ROWS) as number, known = this.verifySets.get(rows);
    if (known) return { supported: true, rows, grouped: known.groupSize > 1, lmHead: known.lmMode, cached: true, buildMs: 0, graphs: [] };
    this.busy = true;   // the build allocates state tensors: not while a generation runs
    try {
      const started = performance.now(), set = await this.buildVerify(rows, { grouped: options.grouped, lmHead: options.lmHead, concurrency: options.concurrency, progress: options.onProgress, signal: options.signal });
      return { supported: true, rows, grouped: set.groupSize > 1, lmHead: set.lmMode, cached: false, buildMs: performance.now() - started, graphs: set.graphs };
    } finally { this.busy = false; }
  }

  /** What generate() does with its `speculative` option: null = plain decoding was asked for, { note } = asked for but ignored (say why), else the verify set to use (and what this generate had to build for it) */
  private async resolveSpeculative(option: SpeculativeOptions | undefined, progress?: Progress, signal?: AbortSignal): Promise<{ set: VerifySet; ngram: number; built: { buildMs: number; graphs: { name: string; ms: number }[] } | null } | { note: string } | null> {
    if (!option) return null;
    const support = this.speculativeSupport();
    if (!support.supported) { console.info(`[speculative decoding] ignored: ${support.reason}`); return { note: support.reason as string }; }
    const rows = pickVerifyRows(support.rows, option.rows ?? DEFAULT_SPECULATIVE_ROWS) as number, ngram = Math.max(1, Math.floor(option.ngram ?? DEFAULT_SPECULATIVE_NGRAM)), known = this.verifySets.get(rows);
    if (known) return { set: known, ngram, built: null };
    const set = await this.buildVerify(rows, { grouped: option.grouped, lmHead: option.lmHead, concurrency: option.buildConcurrency, progress, signal });
    return { set, ngram, built: { buildMs: set.buildMs, graphs: set.graphs } };
  }

  /** One verify pass: the rows [token] + draft (the unused rows of the graph are padding that writes nothing) through the verify graphs in ONE chain over the main cache and the staging buffer; returns the logits of
   *  all rows (row i at i * vocab_padded: the distribution after the i-th row). The rows are in the staging buffer afterwards but NOTHING is committed: commitVerify() keeps the accepted ones; the others stay
   *  hidden by the masks and are overwritten by the next pass / step. A staging buffer that has no room for the rows is flushed first, only its filled rows. */
  private async verifyPass(set: VerifySet, token: number, draft: number[]): Promise<Half> {
    const s = this.pkg.model, { P, R } = this, C = set.rows, a = set.act, valid = 1 + draft.length;
    if (valid > C) throw new Error(`a verify pass of ${valid} rows does not fit the verify graphs of ${C} rows`);
    if (this.position + valid > P) throw new Error('the KV cache has no room for the verify pass');
    let flushMs = 0;
    if (this.filled + valid > R) { const f = performance.now(); this.flush(this.filled); flushMs = performance.now() - f; this.stats.flushes++; }
    const t0 = performance.now();
    const hidden = newHalf(C * s.hidden);
    this.embedRow(token, hidden, 0);
    draft.forEach((d, i) => this.embedRow(d, hidden, (i + 1) * s.hidden));
    this.ctx.writeTensor(a.hidden, hidden);
    this.writeRope(verifyRopeTables(s, this.position, valid, C), a);
    const masks = verifyMasks(s, P, R, C, this.base, this.filled, valid, this.ring);
    for (const type of this.types) this.ctx.writeTensor(a.mask[type], masks[type]);
    const { rowsToKeep, rowSelector } = verifySelectors(R, C, this.filled, valid);
    this.ctx.writeTensor(set.sel.keep, rowsToKeep); this.ctx.writeTensor(set.sel.select, rowSelector);
    const t1 = performance.now();
    this.enqueue(0, true, set);
    const t2 = performance.now();
    await this.ctx.readTensor(set.logits, set.host);
    this.lastStep = { hostMs: t1 - t0, enqueueMs: t2 - t1 + flushMs, waitMs: performance.now() - t2 };
    return set.host;
  }

  /** after a verify pass: the first fed.length rows (the pending token and the accepted draft tokens) are really in the sequence; they stay in the staging buffer */
  private commitVerify(fed: number[]) {
    for (const t of fed) this.cache.feed(t);
    this.filled += fed.length; this.position += fed.length;
  }

  /** The decode loop of speculative decoding. Every round: the draft of the n-gram index (up to rows - 1 tokens, never more than the answer may still grow or the cache can take), one verify pass, then the
   *  tokens are drawn row by row with the normal sampler (greedy = argmax) and compared with the draft: a draw that equals the draft token is accepted and the next row is looked at, the first one that does not (or
   *  the row after the whole draft) is the round's last token. That is exact speculative sampling for a draft that is a point mass (the draw IS the replacement token, accepted with the probability of the draft token),
   *  and it consumes the sampler exactly like plain decoding: one draw per generated token, in order, with the presence-penalty set extended token by token. Rows are drawn lazily (up to the first mismatch).
   *  No draft: an ordinary decode step. A stop token / maxNewTokens inside a run ends the answer at that token; the cache holds the tokens a plain loop would have fed (the last one never). */
  private async *speculativeLoop(spec: { set: VerifySet; ngram: number }, tokens: number[], first: Half, stop: Set<number>, max: number, sampling: Sampling, seen: Set<number>, signal: AbortSignal | undefined, start: number): AsyncGenerator<number> {
    if (max < 1) return;
    const { set, ngram } = spec, vocab = this.pkg.model.vocab, stride = this.pkg.model.vocab_padded, index = new NgramIndex(ngram), stats = this.stats;
    for (const t of tokens) index.push(t);
    const record = (passMs: number, samplingMs: number, emitted: number) => {
      stats.stepMs.push(passMs);
      stats.steps.push({ ...this.lastStep, samplingMs, totalMs: passMs + samplingMs, tokens: emitted });
      stats.decodeSteps += emitted;   // tokens produced by decode passes (the first token comes from the prefill)
      stats.decodeMs = performance.now() - start;
      stats.tpotMs = stats.decodeMs / stats.decodeSteps;
      stats.tokensPerRound = stats.decodeSteps / ((stats.specRounds as number) + (stats.specPlainSteps as number));
    };
    let sampleStart = performance.now();
    let token = pickToken(first, vocab, sampling, seen);
    seen.add(token);
    let samplingMs = performance.now() - sampleStart, generated = 1;
    yield token;
    index.push(token);
    while (!(stop.has(token) || generated >= max || this.cacheFull || signal?.aborted)) {
      const draft = index.propose(Math.min(set.rows - 1, max - generated - 1, this.P - this.position - 1));
      const passStart = performance.now();
      if (!draft.length) {   // nothing to copy: an ordinary decode step
        const logits = await this.step(token);
        const passMs = performance.now() - passStart;
        sampleStart = performance.now();
        token = pickToken(logits, vocab, sampling, seen);
        seen.add(token);
        samplingMs = performance.now() - sampleStart;
        stats.specPlainSteps = (stats.specPlainSteps as number) + 1;
        record(passMs, samplingMs, 1);
        generated++; index.push(token);
        yield token;
        continue;
      }
      const rows = await this.verifyPass(set, token, draft), passMs = performance.now() - passStart;
      sampleStart = performance.now();
      const emitted: number[] = [];
      let hits = 0;
      for (let i = 0; i <= draft.length; i++) {
        const t = pickToken(rows.subarray(i * stride, i * stride + vocab), vocab, sampling, seen);
        seen.add(t); emitted.push(t);
        if (i < draft.length && t === draft[i]) hits++;
        if (stop.has(t) || generated + emitted.length >= max || i === draft.length || t !== draft[i]) break;
      }
      samplingMs = performance.now() - sampleStart;
      this.commitVerify([token, ...emitted.slice(0, -1)]);   // the pending token and the emitted ones but the last (the next pending token; a stop token is never fed)
      stats.specRounds = (stats.specRounds as number) + 1; stats.specDrafted = (stats.specDrafted as number) + draft.length; stats.specAccepted = (stats.specAccepted as number) + hits;
      record(passMs, samplingMs, emitted.length);
      for (const t of emitted) { generated++; index.push(t); yield t; }
      token = emitted[emitted.length - 1];
    }
  }

  /** Greedy (or sampled) generation from prompt token ids; yields each new token id (the stop token is yielded too, then the loop ends). */
  async *generate(tokens: number[], options: GenerateOptions = {}): AsyncGenerator<number> {
    if (this.busy) throw new Error('a generation is already running on this model');
    this.busy = true;
    try {
      const stop = new Set(options.stopTokens ?? this.pkg.model.eos_token_ids), max = options.maxNewTokens ?? 128;
      const speculative = await this.resolveSpeculative(options.speculative, options.onProgress, options.signal);   // builds the verify graphs on first use (before the prefill is timed); null = plain decoding
      let t = performance.now();
      let logits = await this.prefill(tokens, options.signal, options.onProgress, options.reuse !== false);
      if (!logits) return;   // aborted during the prefill: nothing was yielded
      this.stats = { ...emptyStats(), loadMs: this.stats.loadMs, buildMs: this.stats.buildMs, weightsMs: this.stats.weightsMs, prefillMs: performance.now() - t,
        prefillChunks: this.stats.prefillPlan.length, prefillPlan: this.stats.prefillPlan, promptTokens: tokens.length, graphBuilds: this.stats.graphBuilds,
        cachedTokens: this.reuseInfo.cached, reusedTokens: this.reuseInfo.reused, prefillTokens: this.reuseInfo.prefilled,
        ...(!speculative ? {} : 'set' in speculative ? { specActive: true, specRows: speculative.set.rows, specPrepared: !speculative.built, specBuildMs: speculative.built?.buildMs ?? 0, specBuild: speculative.built?.graphs ?? [], specRounds: 0, specDrafted: 0, specAccepted: 0, specPlainSteps: 0, tokensPerRound: 0 } : { specActive: false, specNote: speculative.note }) };
      t = performance.now();
      const seen = new Set<number>(), sampling = samplingOf(options, this.pkg.plan.recommended?.sampling);   // seen: the tokens generated so far (presence penalty)
      if (speculative && 'set' in speculative) { yield* this.speculativeLoop(speculative, tokens, logits, stop, max, sampling, seen, options.signal, t); return; }
      for (let i = 0; i < max; i++) {
        const sampleStart = performance.now();
        const token = pickToken(logits, this.pkg.model.vocab, sampling, seen);
        seen.add(token);
        const samplingMs = performance.now() - sampleStart;
        yield token;
        if (stop.has(token) || i === max - 1 || this.cacheFull || options.signal?.aborted) break;
        const stepStart = performance.now();
        logits = await this.step(token);
        const stepMs = performance.now() - stepStart;
        this.stats.stepMs.push(stepMs);   // host input writes + the whole dispatch chain + reading the logits
        this.stats.steps.push({ ...this.lastStep, samplingMs, totalMs: stepMs + samplingMs });
        this.stats.decodeSteps++;
        this.stats.decodeMs = performance.now() - t;
        this.stats.tpotMs = this.stats.decodeMs / this.stats.decodeSteps;
      }
    } catch (error) {
      this.cache.reset();   // a failed prefill / step leaves the cache in an unknown state: the next prompt is prefilled in full
      throw error;
    } finally { this.busy = false; }
  }

  destroy() {
    this.releaseSession();
    for (const t of this.weightTensors) t.destroy?.();
    this.weightTensors = []; this.weights = [];
  }
}
