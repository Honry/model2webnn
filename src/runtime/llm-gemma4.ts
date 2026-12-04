// LLM runtime for Gemma 4 packages (plan.architecture_kind === 'gemma4'): the same NPUW-style chain as llm.ts (HEAD / BLOCK x (N-1) / TAIL / lm_head, chunked prefill, staged KV), with
//  * one BLOCK graph per attention KIND (layer type x own / shared K / V): BLOCK i = feed-forward half of layer i + attention half of layer i + 1 of the kind of layer i + 1;
//  * KV caches only for the layers that have K / V of their own; a layer that shares K / V reads the cache of its producer (decode: main cache + the staging buffer AFTER this step's update,
//    prefill: the cache after the update of the chunk, mask columns = cache rows);
//  * per-layer embeddings: a row of the int8 table per token is read on the host (a byte range of the file: the table is gigabytes), HEAD turns it into the per-layer inputs ple_0 .. ple_{N-1};
//  * the embedding is multiplied by sqrt(hidden) on the host.
//  * decode block groups (blocksPerGraph = K > 1, a package built with --blocks-per-graph K): the N - 1 BLOCKs in runs of K, one dispatch per run (plan.chain.block_groups); the inputs of a group graph
//    are bound by NAME: residual / attention_output of its first block, <layer type>_rope_cos / _rope_sin / _attention_mask, and b<j>_ = the weights, per-layer input and caches of block j. Prefill has no groups.
// Speculative decoding by prompt lookup (generate option `speculative`, docs/models/speculative-decoding.md; staged KV, no ring caches): a verify pass is the decode chain with C-row activations, the verify graphs
// (HEAD, one block graph per attention kind, TAIL with all rows, the lm_head of C rows with its own baked copy of the embedding table, or with lmHead 'input' bound to the shared table tensors) and a [R, C] selector pair; speculative.ts runs the loop over this class.
// Session option lmHead 'input' (llm-common.ts LmHeadMode): the output table is uploaded once as device tensors (LmTable) and bound to the decode lm_head and to every verify lm_head, which are the plan's lm_head_input graphs (the table as graph inputs); no copy is baked anywhere. This is the DEFAULT when the package has the decode lm_head_input graph (else 'constant'); lmHead: 'constant' opts out (the table baked into each lm_head graph).
// Python counterpart (the executable specification): python/m2w/reference/gemma4_runner.py.
// Host cost of a decode step (what runs between two sampled tokens besides the device): the per-layer embedding row of a token is a byte-range read of a file (a network round trip on a served package), so the
// dequantized rows are kept in an LRU cache (LoadOptions.pleCacheMiB), the generator asks for the row of a sampled token before it hands the token to the caller (the read overlaps the caller's work) and
// step() waits for it last; the step inputs are built in buffers that live as long as the session (writeTensor copies), and the bindings of the decode dispatches are kept between steps: only the K / V
// tensors that alternate between two buffers are bound again.
// KV protocols (variant.kv_style, kv-protocol.ts): staged (staging buffer + flush graphs) and onehot / scatterND / tensorScatter (the attention graphs write the new rows into the main cache); a layer
// that shares K / V reads the UPDATED cache of its producer in every case except a staged decode step (main cache + staging buffer after the update).
// Sliding window caches (a package built with --sliding-cache window, plan.profile.sliding_cache): the caches of the sliding layers are rings of plan.profile.sliding_ring rows (protocol.ts cacheRows);
// their masks and the chunk / flush selectors are built for those rows, one selector pair per distinct cache size; the graphs already differ per kind, only the cache length of the sliding kinds changes.
import { loadGraph, type GraphDoc } from './ir-loader.js';
import { cosSinRowInto, invFreqFor } from './rope.js';
import { checkTensorSize, downloadTracker, emptyStats, LmTable, lmHeadPart, Prefetcher, resolveLmHead, type Built, type LmHeadMode, type Stats } from './llm-common.js';
import { pickToken, samplingOf, type Sampling } from './sampling.js';
import { PromptCache } from './kv-reuse.js';
import { DEFAULT_SPECULATIVE_NGRAM, DEFAULT_SPECULATIVE_ROWS, pickVerifyRows, speculativeLoop, type SpeculativeHost, type SpeculativeOptions, type SpeculativePrepared, type SpeculativePrepareOptions, type SpeculativeSupport } from './speculative.js';
import { resolveVariant, type GenerateOptions, type LoadOptions, type SessionOptions } from './llm.js';
import { chunkRows, decodeHost, maskColumns, prefillHost, promptPadding, type KvStyle } from './kv-protocol.js';
import { openPackage, type GemmaBlockGroup, type GemmaDecodeTable, type GraphTable, type ManifestFile, type ModelPackage, type PackageSource, type Progress, type Variant, type VerifyGraphs } from './package.js';
import {
  cacheRows, decodeMaskInto, decodeSelectors, flushSelectors, headDimOf, incachePrefillMasks, layerTypesOf, newHalf, planPrefill, prefillMasks, prefillSelectors, ringOf, ropeTables, verifyMasks, verifyRopeTables, verifySelectors, type Half,
} from './protocol.js';

/* eslint-disable @typescript-eslint/no-explicit-any */
type ML = any;

interface Activations {
  hidden: ML; pleToken: ML; ropeCos: Record<string, ML>; ropeSin: Record<string, ML>; mask: Record<string, ML>; maskShared: Record<string, ML>;
  residuals: ML[]; attentionOutputs: ML[]; ples: ML[]; finalHidden: ML;
}
interface Selectors { keep: ML; select: ML }
interface PrefillSet { head: Built; blocks: Map<string, Built>; tail: Built; act: Activations; sel: Map<number, Selectors> | null; indices: ML }   // sel: by the rows of the cache the chunk is written into (staged / onehot); indices: scatterND
type Cache = { key: ML; value: ML };
/** a binding of a decode dispatch that is looked up again before every dispatch (the K / V buffers alternate: main cache, staging buffer and the spare they are updated into) */
const KV = 0, STAGING = 1, UPDATED = 2;
class Ref { constructor(readonly source: number, readonly layer: number, readonly field: 'key' | 'value') {} }
/** one dispatch of a decode step with its input / output records: they are built once per session and reused, `dynamic` says which entries change; `swap`: the layers whose buffers swap after it */
interface DecodeDispatch { built: Built; inputs: Record<string, ML>; outputs: Record<string, ML>; dynamic: { record: Record<string, ML>; name: string; ref: Ref }[]; swap: number[] }
/** the buffers a decode step builds its inputs in (kept: writeTensor copies the bytes) and the constants of its rope rows */
interface DecodeBuffers { hidden: Half; masks: Record<string, Half>; ropeCos: Record<string, Half>; ropeSin: Record<string, Half>; inv32: Record<string, number[]>; attentionFactor: Record<string, number> }

/** The verify graphs of one row count C and what a pass needs on the device: activations of C rows, the staging selectors [R, C], the logits of C rows (built on first use, released with the session) */
interface VerifySet {
  rows: number; head: Built; blocks: Map<string, Built>; tail: Built; lmHead: Built; lmInput: boolean; act: Activations; sel: Selectors; logits: ML; host: Half; hidden: Half; pleToken: Half;   // lmInput: the lm_head reads the shared table tensors (lmHead 'input') instead of a copy of its own
  buildMs: number; graphs: { name: string; ms: number }[]; plan: DecodeDispatch[] | null;
}

export class Gemma4LLM {
  readonly pkg: ModelPackage;
  maxLength = 0;
  variant!: Variant;
  chunkSizes: number[] = [];
  stats: Stats = emptyStats();

  private ctx!: ML;
  private P = 0; private R = 0; private N: number; private ring = 0;   // ring: rows of the caches of the sliding layers of a window package (0: all P)
  private fixedTokens = 200; private groupSize = 1;
  private types: string[]; private kinds: string[]; private producer: number[];
  private weights: Record<string, ML>[] = [];
  private headExtra: Record<string, ML> = {};
  private finalGamma!: ML;
  private lmHead!: Built;
  private lmWanted: LmHeadMode = 'constant'; private lmMode: LmHeadMode = 'constant'; private lmTable: LmTable | null = null;   // session option lmHead: asked for / in effect; the output table as device tensors ('input': one set shared by the decode and the verify lm_head)
  private decodeSet!: { head: Built; blocks: Map<string, Built>; tail: Built; flush: Map<string, Built>; groups: { first: number; blocks: number; built: Built }[] };
  private prefillSets = new Map<number, PrefillSet>();
  private kv = new Map<number, Cache>(); private kvSpare = new Map<number, Cache>(); private stg = new Map<number, Cache>(); private stgSpare = new Map<number, Cache>();
  private dec!: Activations;
  private decodeSel: Selectors | null = null; private flushSel: Map<number, Selectors> | null = null;   // decodeSel: the staging selectors (staged) or the one-hot selectors of the new row (onehot); flushSel: by the rows of the cache
  private style: KvStyle = 'staged'; private pad = 0;   // pad: the rows in front of the prompt (tensorScatter)
  private decodeIndices: ML = null; private writeIndexTensor: ML = null;   // scatterND: kv_indices of the decode step; tensorScatter: the first cache row of the dispatch
  private logitsTensor!: ML; private logits!: Half;
  private embed!: { weight: Int8Array; scale: Half };
  private ple!: { path: string; weightOffset: number; width: number; scale: Half };
  private weightTensors: ML[] = []; private stateTensors: ML[] = []; private builtGraphs: ML[] = [];
  private base = 0; private filled = 0; private position = 0;
  private cache = new PromptCache();   // the tokens whose K / V are in the KV caches (KV reuse across turns)
  private reuseInfo = { cached: 0, reused: 0, prefilled: 0 };
  private busy = false;
  private lastStep: { hostMs: number; enqueueMs: number; waitMs: number; hostParts?: Record<string, number> } = { hostMs: 0, enqueueMs: 0, waitMs: 0 };
  private layerTypes: string[];
  private decodeBuffers: DecodeBuffers | null = null; private decodePlan: DecodeDispatch[] | null = null;
  private verifySets = new Map<number, VerifySet>();   // speculative decoding: built on first use (resolveSpeculative / prepareSpeculative), released with the session
  private pleCache = new Map<number, Half>(); private pleLoading = new Map<number, Promise<Half>>(); private pleCapacity = 0;   // dequantized per-layer embedding rows by token (the Map order is the use order), the reads in flight
  private pleCounts = { hits: 0, reads: 0 };

  get chunkSize(): number { return this.chunkSizes[0]; }

  private constructor(pkg: ModelPackage) {
    const s = pkg.model;
    this.pkg = pkg; this.N = s.num_layers; this.types = s.layer_types; this.layerTypes = layerTypesOf(s);
    this.producer = s.layer_types.map((_, i) => (s.kv_producer && s.kv_producer[i] >= 0 ? s.kv_producer[i] : i));
    this.kinds = s.layer_types.map((t, i) => `${t}_${this.producer[i] === i ? 'own' : 'shared'}`);
  }

  // ------------------------------------------------------------------------------------------------------------------------------- loading
  static async load(src: string | PackageSource, options: LoadOptions = {}): Promise<Gemma4LLM> {
    const progress = options.onProgress ?? (() => {});
    progress({ stage: 'package', message: 'reading the package index' });
    return Gemma4LLM.loadFrom(await openPackage(src, options.cache ?? true, { segments: options.downloadSegments }), options);
  }

  static async loadFrom(pkg: ModelPackage, options: LoadOptions = {}): Promise<Gemma4LLM> {
    const t0 = performance.now();
    const progress = options.onProgress ?? (() => {});
    if (pkg.plan.architecture_kind !== 'gemma4') throw new Error('not a Gemma 4 package');
    const llm = new Gemma4LLM(pkg);
    llm.adopt(llm.resolve(options));
    await llm.init(options, progress);
    llm.stats.loadMs = performance.now() - t0;
    return llm;
  }

  private resolve(o: SessionOptions) {
    const plan = this.pkg.plan, key = String(o.maxLength ?? Math.min(...plan.max_lengths));
    const variant = resolveVariant(plan, o);
    if (ringOf(plan) > 0 && variant.kv_style !== 'staged') throw new Error(`a package with sliding window caches has the staged KV protocol only (variant ${variant.id})`);
    const table = plan.graphs[variant.id];
    if (!table.decode[key]) throw new Error(`the package has no graphs for max length ${key} (it has ${plan.max_lengths.join(', ')})`);
    const available = Object.keys(table.prefill[key]).map(Number).sort((a, b) => a - b);
    const recommendedChunks = (plan.recommended?.prefill_chunks ?? []).filter((c) => available.includes(c));   // not chosen by the caller: the recommended chunk sizes of the package (a short suffix of a later turn runs a small chunk), else the smallest
    const sizes = [...new Set(o.chunkSizes?.length ? o.chunkSizes : o.chunkSize !== undefined ? [o.chunkSize] : recommendedChunks.length ? recommendedChunks : [available[0]])].sort((a, b) => a - b);
    for (const size of sizes) if (!available.includes(size)) throw new Error(`the package has no prefill graphs for chunk ${size} at max length ${key} (it has ${available.join(', ')})`);
    if ((o.prefillBlocksPerGraph ?? 0) > 1) throw new Error('Gemma 4 packages have block groups for decode only: prefillBlocksPerGraph must be 1');
    let group = o.blocksPerGraph ?? plan.recommended?.blocks_per_graph ?? 1;   // not chosen by the caller: the recommended group size, when this variant has it
    if (o.blocksPerGraph === undefined && group > 1 && !(table.decode[key] as unknown as GemmaDecodeTable).block_groups?.[String(group)]) group = 1;
    const groupSizes = Object.keys((table.decode[key] as unknown as GemmaDecodeTable).block_groups ?? {}).join(', ') || 'none';
    if (group > 1 && !(table.decode[key] as unknown as GemmaDecodeTable).block_groups?.[String(group)]) throw new Error(`the package has no decode block groups of ${group} blocks (it has ${groupSizes})`);
    return { maxLength: +key, variant, sizes, group, fixedTokens: o.prefillFixedTokens ?? 200, lmHead: resolveLmHead(o.lmHead, table) };
  }

  private adopt(c: ReturnType<Gemma4LLM['resolve']>) {
    this.maxLength = c.maxLength; this.variant = c.variant; this.chunkSizes = c.sizes; this.P = c.maxLength - 1; this.R = c.variant.staging_rows ?? 0; this.style = c.variant.kv_style; this.ring = ringOf(this.pkg.plan); this.fixedTokens = c.fixedTokens; this.groupSize = c.group; this.lmWanted = c.lmHead;
  }

  /** rows of the K / V cache of a layer type (the ring for the sliding layers of a window package) */
  private rowsOfType(type: string) { return cacheRows(type, this.P, this.ring); }
  /** the distinct row counts of the caches of this session */
  private cacheRowCounts() { return [...new Set(layerTypesOf(this.pkg.model).map((t) => this.rowsOfType(t)))]; }

  private async createTensor(dataType: string, shape: number[], flags: { writable?: boolean; readable?: boolean } = {}, into = this.stateTensors) {
    checkTensorSize(dataType, shape);
    const tensor = await this.ctx.createTensor({ dataType, shape, writable: flags.writable ?? false, readable: flags.readable ?? false });
    into.push(tensor);
    return tensor;
  }
  private writable = (dataType: string, shape: number[]) => this.createTensor(dataType, shape, { writable: true });
  private dims(type: string) {
    const s = this.pkg.model, o = s.layer_dims?.[type];
    return { heads: o?.num_heads ?? s.num_heads, kvHeads: o?.num_kv_heads ?? s.num_kv_heads, headDim: o?.head_dim ?? s.head_dim };
  }

  private async init(options: LoadOptions, progress: Progress) {
    const { pkg } = this, source = pkg.source;
    this.ctx = options.context ?? await (navigator as any).ml.createContext({ deviceType: options.device ?? 'npu' });
    const role = (r: ManifestFile['role']) => pkg.manifest.files.filter((f) => f.role === r);
    // weight files in the order they are needed; the per-layer embedding table is NOT downloaded: its rows are read as byte ranges
    const ordered = [...role('embedding'), ...role('final_norm'), ...role('head_extra'), ...role('layer').sort((a, b) => (a.layer as number) - (b.layer as number))];
    const tracker = downloadTracker(ordered, progress);
    await tracker.check(source);   // which weight files the local cache holds: they count as loaded from the start (the files are read lazily, a few ahead of the upload)
    const prefetch = new Prefetcher(ordered.map((f) => f.file), (file, i) => source.bytes(`weights/${file}`, (l, _total, cached) => tracker.file(file, l, cached), ordered[i].bytes).then((data) => { tracker.file(file, ordered[i].bytes); return data; }), options.parallelDownloads ?? 4);   // a finished read counts as fully loaded, whatever the source reported

    const weightsStart = performance.now();
    progress({ stage: 'embedding', message: 'loading the embedding table' });
    const part = async (name: string) => {
      const file = role('embedding').find((f) => f.tensors[0].name === name) as ManifestFile, tensor = file.tensors[0];
      return new Uint8Array(await prefetch.get(ordered.indexOf(file)), tensor.offset, tensor.bytes);
    };
    const weightBytes = await part('lm_head_weight'), scaleBytes = (await part('lm_head_scale')).slice();
    this.embed = { weight: new Int8Array(weightBytes.buffer, weightBytes.byteOffset, weightBytes.byteLength), scale: new (globalThis as any).Float16Array(scaleBytes.buffer) };
    // the per-layer embedding table: the scales are read once, the weights row by row
    const pleFile = role('ple_table')[0], pleWeight = pleFile.tensors.find((t) => t.name === 'ple_weight') as ManifestFile['tensors'][number], pleScale = pleFile.tensors.find((t) => t.name === 'ple_scale') as ManifestFile['tensors'][number];
    if (!source.slice) throw new Error('this package source cannot read byte ranges, which Gemma 4 needs for its per-layer embedding table');
    const scales = new Uint8Array(await source.slice(`weights/${pleFile.file}`, pleScale.offset, pleScale.offset + pleScale.bytes));
    this.ple = { path: `weights/${pleFile.file}`, weightOffset: pleWeight.offset, width: pleWeight.shape[1], scale: new (globalThis as any).Float16Array(scales.buffer) };
    this.pleCapacity = Math.floor(((options.pleCacheMiB ?? 64) * 2 ** 20) / (this.ple.width * 2));   // rows of the dequantized float16 row cache (0: no cache, every token is a read)

    await this.prepareLmHead();   // lmHead 'input': the table goes to the device now (it counts as weights time), before any graph is built
    await this.buildGraphs(progress, { weight: weightBytes, scale: new Uint8Array(scaleBytes) });

    const uploadShard = async (shard: ManifestFile, buffer: ArrayBuffer) => {
      const tensors: Record<string, ML> = {};
      for (const entry of shard.tensors) {
        const tensor = await this.createTensor(entry.dtype, entry.shape, { writable: true }, this.weightTensors);
        this.ctx.writeTensor(tensor, new Uint8Array(buffer, entry.offset, entry.bytes));
        tensors[entry.name] = tensor;
      }
      return tensors;
    };
    const finalFile = role('final_norm')[0], headFile = role('head_extra')[0];
    this.finalGamma = Object.values(await uploadShard(finalFile, await prefetch.get(ordered.indexOf(finalFile))))[0];
    this.headExtra = await uploadShard(headFile, await prefetch.get(ordered.indexOf(headFile)));
    const layers = role('layer').sort((a, b) => (a.layer as number) - (b.layer as number));
    for (const shard of layers) {
      progress({ stage: 'weights', message: `layer ${(shard.layer as number) + 1}/${layers.length}`, loaded: shard.layer as number, total: layers.length });
      this.weights.push(await uploadShard(shard, await prefetch.get(ordered.indexOf(shard))));
      prefetch.release(ordered.indexOf(shard));
    }
    this.stats.weightsMs = performance.now() - weightsStart - this.stats.buildMs;
    progress({ stage: 'state', message: 'allocating the KV caches and activations' });
    await this.allocateState();
    progress({ stage: 'ready' });
  }

  /** the graph of a file of the package, built on the device (the caller keeps it and destroys it) */
  private async compileGraph(path: string, provider?: (c: any) => ArrayBufferView): Promise<{ built: Built; ms: number }> {
    const doc: GraphDoc = JSON.parse(await this.pkg.source.text(path));
    const builder = new (globalThis as any).MLGraphBuilder(this.ctx);
    const { inputs, outputs } = loadGraph(builder, doc, provider);
    const started = performance.now();
    const graph = await builder.build(outputs);
    return { built: { name: doc.name, graph, inputs: Object.keys(inputs), outputs: Object.keys(outputs) }, ms: performance.now() - started };
  }

  /** the constants of an lm_head graph (decode and verify): the graph binds the table as row blocks lm_head_weight_<i> / lm_head_scale_<i> when it is too big for one WebNN tensor: contiguous views of the table */
  private lmHeadProvider(lmHead: { weight: Uint8Array; scale: Uint8Array }) {
    return (c: { external?: string; shape?: number[] }) => lmHeadPart(c.external ?? '', c.shape as number[], lmHead, this.pkg.model.hidden);
  }

  /** lmHead 'input' (session option): upload the output table ONCE as device tensors (kept across reconfigure as long as the variant's table inputs are the same, released with the model) and bind them to the decode
   *  lm_head and to every verify lm_head; or say why this session runs the constant form (a package without the lm_head_input graphs, tensors that cannot be created): never an error. */
  private async prepareLmHead(): Promise<void> {
    const table = this.pkg.plan.graphs[this.variant.id];
    let note: string | undefined;
    if (this.lmWanted === 'input') {
      if (!table.lm_head_input) note = `variant ${this.variant.id} has no lm_head_input graph (rebuild the package graphs with a current m2w)`;
      else {
        try {
          const doc: GraphDoc = JSON.parse(await this.pkg.source.text(table.lm_head_input));
          if (!this.lmTable?.matches(doc)) {
            this.lmTable?.destroy(); this.lmTable = null;
            const w = this.embed.weight, sc = this.embed.scale;
            this.lmTable = await LmTable.upload(this.ctx, doc, { weight: new Uint8Array(w.buffer, w.byteOffset, w.byteLength), scale: new Uint8Array(sc.buffer, sc.byteOffset, sc.byteLength) }, this.pkg.model.hidden);
          }
        } catch (error) { note = `the table tensors could not be created (${(error as Error)?.message ?? error})`; }
      }
    }
    if (note || this.lmWanted !== 'input') { this.lmTable?.destroy(); this.lmTable = null; }
    this.lmMode = this.lmTable ? 'input' : 'constant';
    if (note) console.info(`[lm_head input] ignored: ${note}; the lm_head graphs bake the table`);
    this.stats.lmHead = this.lmMode; this.stats.lmHeadNote = note; this.stats.lmHeadUploadMs = this.lmTable?.uploadMs;
  }

  private async buildGraphs(progress: Progress, lmHead: { weight: Uint8Array; scale: Uint8Array }) {
    const builds: { label: string; ms: number }[] = [], t = performance.now(), plan = this.pkg.plan, key = String(this.maxLength), table = plan.graphs[this.variant.id];
    const decode = table.decode[key] as unknown as GemmaDecodeTable;
    const external = this.lmHeadProvider(lmHead);
    let expected = 0;   // how many graphs this session builds (for the progress: n of m), set below
    const build = async (path: string, label: string, provider?: (c: any) => ArrayBufferView): Promise<Built> => {
      progress({ stage: 'build', message: label, loaded: builds.length, total: expected });
      const { built, ms } = await this.compileGraph(path, provider);
      builds.push({ label, ms });
      this.builtGraphs.push(built.graph);
      return built;
    };
    const kindsNeeded = [...new Set(this.kinds.slice(1))];
    expected = (this.groupSize > 1 ? new Set((decode.block_groups as Record<string, GemmaBlockGroup[]>)[String(this.groupSize)].map((e) => e.graph)).size : 0) + 1 + Object.keys(decode.flush ?? {}).length + 2
      + (this.groupSize > 1 ? 0 : kindsNeeded.length) + this.chunkSizes.length * (2 + kindsNeeded.length);
    const blocks = async (paths: Record<string, string>, label: string) => {
      const map = new Map<string, Built>();
      for (const kind of kindsNeeded) map.set(kind, await build(paths[kind], `${label} block ${kind}`));
      return map;
    };
    // decode block groups replace the single decode blocks; groups with the same sequence of kinds share one graph
    const groups: { first: number; blocks: number; built: Built }[] = [], byGraph = new Map<string, Built>();
    if (this.groupSize > 1) {
      for (const e of (decode.block_groups as Record<string, GemmaBlockGroup[]>)[String(this.groupSize)]) {
        if (!byGraph.has(e.graph)) byGraph.set(e.graph, await build(e.graph, `decode group ${e.key}`));
        groups.push({ first: e.first_block, blocks: e.blocks, built: byGraph.get(e.graph) as Built });
      }
    }
    this.lmHead = this.lmMode === 'input' ? await build(table.lm_head_input as string, 'lm_head') : await build(table.lm_head, 'lm_head', external);   // 'input': the table inputs are bound at the dispatch, nothing is baked
    const flush = new Map<string, Built>();
    for (const [type, path] of Object.entries(decode.flush ?? {})) flush.set(type, await build(path, `kv flush ${type}`));   // only the staged protocol has flush graphs
    this.decodeSet = { head: await build(decode.head, 'decode head'), blocks: this.groupSize > 1 ? new Map() : await blocks(decode.blocks, 'decode'), tail: await build(decode.tail, 'decode tail'), flush, groups };
    this.prefillSets = new Map();
    for (const size of this.chunkSizes) {
      const files = table.prefill[key][String(size)] as unknown as GraphTable & { blocks: Record<string, string> }, label = `prefill c${size}`;
      this.prefillSets.set(size, { head: await build(files.head, `${label} head`), blocks: await blocks(files.blocks, label), tail: await build(files.tail, `${label} tail`), act: null as any, sel: null, indices: null });
    }
    this.stats.buildMs = performance.now() - t;
    this.stats.graphBuilds = builds;
  }

  /** Change the session options of a loaded model: graphs are rebuilt and the state reallocated, the weights stay on the device. */
  async reconfigure(options: SessionOptions) {
    if (this.busy) throw new Error('a generation is running on this model');
    const progress = (options as LoadOptions).onProgress ?? (() => {});
    const config = this.resolve(options);
    this.releaseSession();
    this.adopt(config);
    await this.prepareLmHead();
    const scale = this.embed;
    await this.buildGraphs(progress, { weight: new Uint8Array(scale.weight.buffer, scale.weight.byteOffset, scale.weight.byteLength), scale: new Uint8Array(scale.scale.buffer.slice(0)) });
    await this.allocateState();
    progress({ stage: 'ready' });
  }

  private releaseSession() {
    for (const t of this.stateTensors) t.destroy?.();
    for (const g of this.builtGraphs) g.destroy?.();
    this.stateTensors = []; this.builtGraphs = []; this.decodeBuffers = null; this.decodePlan = null; this.verifySets = new Map();
    this.kv.clear(); this.kvSpare.clear(); this.stg.clear(); this.stgSpare.clear();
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

  /** the activation tensors of a chain of S rows; finalRows: the rows of the tail's output (prefill and decode: 1, the verify tail keeps all rows); readableLast: the last residual is read between prefill chunks */
  private async activations(S: number, ownColumns: (type: string) => number, sharedColumns: (type: string) => number, finalRows = 1, readableLast = true): Promise<Activations> {
    const s = this.pkg.model, N = this.N, ple = s.ple_dim as number;
    const a: Activations = { hidden: await this.writable('float16', [1, S, s.hidden]), pleToken: await this.writable('float16', [1, S, N * ple]), ropeCos: {}, ropeSin: {}, mask: {}, maskShared: {},
      residuals: [], attentionOutputs: [], ples: [], finalHidden: null };
    for (const type of layerTypesOf(s)) {
      const d = this.dims(type);
      a.ropeCos[type] = await this.writable('float16', [1, 1, S, d.headDim]);
      a.ropeSin[type] = await this.writable('float16', [1, 1, S, d.headDim]);
      a.mask[type] = await this.writable('float16', [1, 1, S, ownColumns(type)]);
      a.maskShared[type] = sharedColumns(type) === ownColumns(type) ? a.mask[type] : await this.writable('float16', [1, 1, S, sharedColumns(type)]);
    }
    for (let l = 0; l < N; l++) {
      a.residuals.push(await this.createTensor('float16', [1, S, s.hidden], l === N - 1 && readableLast ? { readable: true } : {}));   // the last one is read between prefill chunks of an abortable generation
      a.attentionOutputs.push(await this.createTensor('float16', [1, S, s.hidden]));
      a.ples.push(await this.createTensor('float16', [1, S, ple]));
    }
    a.finalHidden = await this.createTensor('float16', [1, finalRows, s.hidden]);
    return a;
  }

  private async allocateState() {
    const s = this.pkg.model, { R, N } = this;
    const makeCache = async (layer: number, rows: number): Promise<Cache> => {
      const d = this.dims(this.types[layer]), shape = [1, d.kvHeads, rows, d.headDim], zeros = newHalf(d.kvHeads * rows * d.headDim);
      const c = { key: await this.writable('float16', shape), value: await this.writable('float16', shape) };
      this.ctx.writeTensor(c.key, zeros); this.ctx.writeTensor(c.value, zeros);
      return c;
    };
    for (let l = 0; l < N; l++) {
      if (this.producer[l] !== l) continue;   // a layer that shares K / V has no cache
      const rows = this.rowsOfType(this.types[l]);
      this.kv.set(l, await makeCache(l, rows)); this.kvSpare.set(l, await makeCache(l, rows));
      if (this.style === 'staged') { this.stg.set(l, await makeCache(l, R)); this.stgSpare.set(l, await makeCache(l, R)); }
    }
    const pair = async (rows: number, columns: number): Promise<Selectors> => ({ keep: await this.writable('float16', [1, 1, rows, 1]), select: await this.writable('float16', [1, 1, rows, columns]) });
    const style = this.style;
    for (const [size, set] of this.prefillSets) {
      // a layer with K / V of its own attends over concat(cache, chunk rows) (staged / onehot) or the updated cache (scatter styles); a shared layer over the updated cache of its producer
      set.act = await this.activations(size, (type) => maskColumns(style, false, false, this.rowsOfType(type), size), (type) => maskColumns(style, true, false, this.rowsOfType(type), size));
      set.sel = null;
      if (style === 'staged' || style === 'onehot') { set.sel = new Map(); for (const rows of this.cacheRowCounts()) set.sel.set(rows, await pair(rows, size)); }
      if (style === 'scatterND') set.indices = await this.writable('int32', [1, this.dims(layerTypesOf(s)[0]).kvHeads, size, 3]);
    }
    this.dec = await this.activations(1, (type) => maskColumns(style, false, true, this.rowsOfType(type), R), (type) => maskColumns(style, true, true, this.rowsOfType(type), R));
    this.decodeSel = style === 'staged' ? await pair(R, 1) : style === 'onehot' ? await pair(this.P, 1) : null;
    this.decodeIndices = style === 'scatterND' ? await this.writable('int32', [1, this.dims(layerTypesOf(s)[0]).kvHeads, 1, 3]) : null;
    this.writeIndexTensor = style === 'tensorScatter' ? await this.writable(this.variant.scatter_index_type ?? 'int32', [1]) : null;
    if (style === 'staged') { this.flushSel = new Map(); for (const rows of this.cacheRowCounts()) this.flushSel.set(rows, await pair(rows, R)); }
    this.logitsTensor = await this.createTensor('float16', [1, 1, s.vocab_padded], { readable: true });
    this.logits = newHalf(s.vocab_padded);
    // the decode step builds its inputs in these (the staged masks have one value per column of the mask tensor)
    const buffers: DecodeBuffers = { hidden: newHalf(s.hidden), masks: {}, ropeCos: {}, ropeSin: {}, inv32: {}, attentionFactor: {} };
    for (const type of this.layerTypes) {
      const dim = headDimOf(s, type), { invFreq, attentionFactor } = invFreqFor(s.rope[type], dim);
      buffers.ropeCos[type] = newHalf(dim); buffers.ropeSin[type] = newHalf(dim); buffers.inv32[type] = invFreq.map(Math.fround); buffers.attentionFactor[type] = attentionFactor;
      if (style === 'staged') buffers.masks[type] = newHalf(this.rowsOfType(type) + R);
    }
    this.decodeBuffers = buffers; this.decodePlan = null;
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
  private pick(names: string[], layer: number) {
    const out: Record<string, ML> = {};
    for (const n of names) if (this.weights[layer][n] !== undefined) out[n] = this.weights[layer][n];
    return out;
  }
  private swap(list: Map<number, Cache>, spare: Map<number, Cache>, layer: number) { const a = list.get(layer) as Cache; list.set(layer, spare.get(layer) as Cache); spare.set(layer, a); }

  /** The selectors of the protocol as inputs of a dispatch: staged decode = the staging selectors, scatterND = kv_indices, tensorScatter = kv_write_index, the one-hot style (decode: the new row; a prefill
   *  chunk, staged too: the chunk) = rows_to_keep / row_selector of the cache of the layer type (a ring and the full cache have different rows) */
  private selectorsOf(type: string, set: PrefillSet | null): Record<string, ML> {
    const decode = set === null;
    if (this.style === 'tensorScatter') return { kv_write_index: this.writeIndexTensor };
    if (this.style === 'scatterND') return { kv_indices: decode ? this.decodeIndices : (set as PrefillSet).indices };
    if (decode && this.style === 'staged') return { staging_rows_to_keep: (this.decodeSel as Selectors).keep, staging_row_selector: (this.decodeSel as Selectors).select };
    if (decode) return { rows_to_keep: (this.decodeSel as Selectors).keep, row_selector: (this.decodeSel as Selectors).select };
    const sel = ((set as PrefillSet).sel as Map<number, Selectors>).get(this.rowsOfType(type)) as Selectors;
    return { rows_to_keep: sel.keep, row_selector: sel.select };
  }

  /** One forward pass of a prefill chunk: HEAD, the BLOCKs and (last chunk) TAIL + lm_head. All host inputs of the chunk are already written. The decode step has its own (enqueueDecode). */
  private enqueue(size: number, lastChunk: boolean) {
    const set = this.prefillSets.get(size) as PrefillSet, a = set.act;
    const plan = this.pkg.plan, N = this.N, attentionNames = plan.weights.attention as Record<string, string[]>, ffnNames = plan.weights.ffn;
    const dispatch = (graph: Built, inputs: Record<string, ML>, outputs: Record<string, ML>) => this.ctx.dispatch(graph.graph, this.bind(graph, inputs), this.bind(graph, outputs, true));
    // the inputs of the attention half of `layer`: rope / mask of its type, its weights, the cache it reads (its own or its producer's)
    const attentionInputs = (layer: number) => {
      const type = this.types[layer], p = this.producer[layer], shared = p !== layer;
      return {
        rope_cos: a.ropeCos[type], rope_sin: a.ropeSin[type], attention_mask: shared ? a.maskShared[type] : a.mask[type], ...this.selectorsOf(type, set),
        past_key: (this.kv.get(p) as Cache).key, past_value: (this.kv.get(p) as Cache).value,
        ...this.pick(attentionNames[this.kinds[layer]], layer),
      };
    };
    const kvOutputs = (layer: number) => (this.producer[layer] === layer ? { updated_key: (this.kvSpare.get(layer) as Cache).key, updated_value: (this.kvSpare.get(layer) as Cache).value } : {});
    const swapIfOwn = (layer: number) => { if (this.producer[layer] === layer) this.swap(this.kv, this.kvSpare, layer); };

    // HEAD: the per-layer inputs + the attention half of layer 0
    const pleOutputs: Record<string, ML> = {};
    a.ples.forEach((t, i) => { pleOutputs[`ple_${i}`] = t; });
    dispatch(set.head, { hidden_states: a.hidden, ple_token: a.pleToken, ...this.headExtra, ...attentionInputs(0) },
      { residual: a.residuals[0], attention_output: a.attentionOutputs[0], ...pleOutputs, ...kvOutputs(0) });
    swapIfOwn(0);
    // BLOCK i: feed-forward half of layer i + attention half of layer i + 1
    for (let layer = 0; layer < N - 1; layer++) {
      dispatch(set.blocks.get(this.kinds[layer + 1]) as Built,
        { residual: a.residuals[layer], attention_output: a.attentionOutputs[layer], per_layer_input: a.ples[layer], ...this.pick(ffnNames, layer), ...attentionInputs(layer + 1) },
        { next_residual: a.residuals[layer + 1], next_attention_output: a.attentionOutputs[layer + 1], ...kvOutputs(layer + 1) });
      swapIfOwn(layer + 1);
    }
    if (!lastChunk) return;
    dispatch(set.tail, { residual: a.residuals[N - 1], attention_output: a.attentionOutputs[N - 1], per_layer_input: a.ples[N - 1], ...this.pick(ffnNames, N - 1), final_norm_gamma: this.finalGamma },
      { final_hidden_states: a.finalHidden });
    dispatch(this.lmHead, { final_hidden_states: a.finalHidden, ...this.lmTable?.tensors }, { logits: this.logitsTensor });
  }

  /** the input / output records of one dispatch: the names the graph declares, looked up in `inputs` / `outputs` (a missing one is an error); `Ref`s are filled in again before every dispatch (`dynamic`) */
  private dispatchRecord(built: Built, inputs: Record<string, ML>, outputs: Record<string, ML>, swap: number[]): DecodeDispatch {
    const dynamic: DecodeDispatch['dynamic'] = [];
    const fill = (names: string[], values: Record<string, ML>, side: string) => {
      const record: Record<string, ML> = {};
      for (const name of names) {
        const value = values[name];
        if (value === undefined) throw new Error(`graph ${built.name}: no tensor is bound to ${side} '${name}'`);
        if (value instanceof Ref) { dynamic.push({ record, name, ref: value }); record[name] = this.refTensor(value); } else record[name] = value;
      }
      return record;
    };
    return { built, inputs: fill(built.inputs, inputs, 'input'), outputs: fill(built.outputs, outputs, 'output'), dynamic, swap };
  }

  /** The dispatches of a decode step (HEAD, the BLOCKs or the block groups, TAIL, lm_head) with their input / output records, built once per session. Everything that stays the same between two steps is bound
   *  here; the K / V buffers (main cache after a flush, staging buffer and the spare it is updated into after every step) are `Ref`s that enqueueDecode looks up again before the dispatch. WebNN reads the
   *  records when dispatch() is called, so the same objects can be filled again for the next dispatch / step. */
  private compileDecode(): DecodeDispatch[] {
    const a = this.dec, N = this.N, plan = this.pkg.plan, attentionNames = plan.weights.attention as Record<string, string[]>, ffnNames = plan.weights.ffn;
    const staged = this.style === 'staged', groupSelectors = this.selectorsOf(this.types[0], null);   // decode: the same for every layer
    const out: DecodeDispatch[] = [];
    const add = (built: Built, inputs: Record<string, ML>, outputs: Record<string, ML>, swap: number[]) => { out.push(this.dispatchRecord(built, inputs, outputs, swap)); };
    // the inputs of the attention half of `layer`
    const attentionInputs = (layer: number) => {
      const type = this.types[layer], p = this.producer[layer], shared = p !== layer;
      return {
        rope_cos: a.ropeCos[type], rope_sin: a.ropeSin[type], attention_mask: shared ? a.maskShared[type] : a.mask[type], ...this.selectorsOf(type, null),
        past_key: new Ref(KV, p, 'key'), past_value: new Ref(KV, p, 'value'),
        ...(staged ? { staging_key: new Ref(STAGING, p, 'key'), staging_value: new Ref(STAGING, p, 'value') } : {}),
        ...this.pick(attentionNames[this.kinds[layer]], layer),
      };
    };
    const kvOutputs = (layer: number) => (this.producer[layer] === layer ? { updated_key: new Ref(UPDATED, layer, 'key'), updated_value: new Ref(UPDATED, layer, 'value') } : {});
    const own = (...layers: number[]) => layers.filter((l) => this.producer[l] === l);

    // HEAD: the per-layer inputs + the attention half of layer 0
    const pleOutputs: Record<string, ML> = {};
    a.ples.forEach((t: ML, i: number) => { pleOutputs[`ple_${i}`] = t; });
    add(this.decodeSet.head, { hidden_states: a.hidden, ple_token: a.pleToken, ...this.headExtra, ...attentionInputs(0) },
      { residual: a.residuals[0], attention_output: a.attentionOutputs[0], ...pleOutputs, ...kvOutputs(0) }, own(0));
    // BLOCK i: feed-forward half of layer i + attention half of layer i + 1
    if (this.groupSize > 1) {
      // a block group: BLOCKs first .. first + blocks - 1 in one dispatch; the inputs are bound by name
      const bindGroup = (first: number, name: string): ML => {
        if (name === 'residual') return a.residuals[first];
        if (name === 'attention_output') return a.attentionOutputs[first];
        if (name in groupSelectors) return groupSelectors[name];
        const block = /^b(\d+)_(.+)$/.exec(name);
        if (block) {
          const ffnLayer = first + +block[1], layer = ffnLayer + 1, rest = block[2], p = this.producer[layer];
          if (rest === 'per_layer_input') return a.ples[ffnLayer];
          if (rest === 'past_key' || rest === 'past_value') return new Ref(KV, p, rest === 'past_key' ? 'key' : 'value');
          if (rest === 'staging_key' || rest === 'staging_value') return new Ref(STAGING, p, rest === 'staging_key' ? 'key' : 'value');
          return ffnNames.includes(rest) ? this.weights[ffnLayer][rest] : attentionNames[this.kinds[layer]].includes(rest) ? this.weights[layer][rest] : undefined;
        }
        const control = /^(.+)_(rope_cos|rope_sin|attention_mask|attention_mask_shared)$/.exec(name);
        return control ? (control[2] === 'rope_cos' ? a.ropeCos : control[2] === 'rope_sin' ? a.ropeSin : control[2] === 'attention_mask' ? a.mask : a.maskShared)[control[1]] : undefined;
      };
      for (const { first, blocks, built } of this.decodeSet.groups) {
        const inputs: Record<string, ML> = {}, outputs: Record<string, ML> = { next_residual: a.residuals[first + blocks], next_attention_output: a.attentionOutputs[first + blocks] };
        for (const name of built.inputs) inputs[name] = bindGroup(first, name);
        for (let j = 0; j < blocks; j++) {
          const layer = first + j + 1;   // a block with K / V of its own writes the spare staging buffer of its layer
          if (this.producer[layer] === layer) { outputs[`b${j}_updated_key`] = new Ref(UPDATED, layer, 'key'); outputs[`b${j}_updated_value`] = new Ref(UPDATED, layer, 'value'); }
        }
        add(built, inputs, outputs, own(...Array.from({ length: blocks }, (_, j) => first + j + 1)));
      }
    } else {
      for (let layer = 0; layer < N - 1; layer++) {
        add(this.decodeSet.blocks.get(this.kinds[layer + 1]) as Built,
          { residual: a.residuals[layer], attention_output: a.attentionOutputs[layer], per_layer_input: a.ples[layer], ...this.pick(ffnNames, layer), ...attentionInputs(layer + 1) },
          { next_residual: a.residuals[layer + 1], next_attention_output: a.attentionOutputs[layer + 1], ...kvOutputs(layer + 1) }, own(layer + 1));
      }
    }
    add(this.decodeSet.tail, { residual: a.residuals[N - 1], attention_output: a.attentionOutputs[N - 1], per_layer_input: a.ples[N - 1], ...this.pick(ffnNames, N - 1), final_norm_gamma: this.finalGamma },
      { final_hidden_states: a.finalHidden }, []);
    add(this.lmHead, { final_hidden_states: a.finalHidden, ...this.lmTable?.tensors }, { logits: this.logitsTensor }, []);
    return out;
  }

  /** the tensor a Ref names right now (staged decode: the staging buffer and the spare it is updated into; the other styles update the main cache into its spare) */
  private refTensor(ref: Ref): ML {
    const staged = this.style === 'staged', map = ref.source === KV ? this.kv : ref.source === STAGING ? this.stg : staged ? this.stgSpare : this.kvSpare;
    return (map.get(ref.layer) as Cache)[ref.field];
  }

  /** One decode step's forward pass: the dispatches of compileDecode() in order, the K / V bindings looked up before each one and the buffers that were written swapped after it. */
  private enqueueDecode() { this.enqueuePlan(this.decodePlan ?? (this.decodePlan = this.compileDecode())); }

  /** The dispatches of a plan (a decode step or a verify pass) in order, the K / V bindings looked up before each one and the buffers that were written swapped after it. */
  private enqueuePlan(plan: DecodeDispatch[]) {
    const staged = this.style === 'staged', caches = staged ? this.stg : this.kv, spare = staged ? this.stgSpare : this.kvSpare;
    for (const d of plan) {
      for (const { record, name, ref } of d.dynamic) record[name] = ((ref.source === KV ? this.kv : ref.source === STAGING ? this.stg : spare).get(ref.layer) as Cache)[ref.field];
      this.ctx.dispatch(d.built.graph, d.inputs, d.outputs);
      for (const layer of d.swap) this.swap(caches, spare, layer);
    }
  }

  // ------------------------------------------------------------------------------------------------------------------------------- host side
  private embedRow(token: number, out: Half, offset: number) {
    const s = this.pkg.model, hidden = s.hidden, weight = this.embed.weight, start = token * hidden, scale = this.embed.scale[token] * (s.embed_scale as number);
    for (let i = 0; i < hidden; i++) out[offset + i] = weight[start + i] * scale;
  }

  // The per-layer embedding row of a token (int8 row * row scale as float16) is a byte-range read of the table file: on a served package a network round trip per token. Rows are kept (LRU, a byte budget:
  // pleCapacity rows), a read in flight is shared by everyone who asks for the same token, and a cached row is returned at once, without awaiting anything.
  /** the row of `token` when it is in memory (it becomes the most recently used) */
  private pleCached(token: number): Half | undefined {
    const row = this.pleCache.get(token);
    if (row !== undefined) { this.pleCache.delete(token); this.pleCache.set(token, row); }
    return row;
  }
  /** the row of `token`: the read in flight or a new one; the dequantized row is cached when it arrives */
  private pleLoad(token: number): Promise<Half> {
    let loading = this.pleLoading.get(token);
    if (!loading) {
      loading = this.pleRead(token).finally(() => this.pleLoading.delete(token));
      this.pleLoading.set(token, loading);
    }
    return loading;
  }
  private async pleRead(token: number): Promise<Half> {
    const { path, weightOffset, width, scale } = this.ple, source = this.pkg.source as PackageSource & { slice: NonNullable<PackageSource['slice']> };
    const start = weightOffset + token * width, quantized = new Int8Array(await source.slice(path, start, start + width)), s = scale[token], row = newHalf(width);
    for (let j = 0; j < width; j++) row[j] = quantized[j] * s;
    if (this.pleCapacity > 0) {
      this.pleCache.set(token, row);
      while (this.pleCache.size > this.pleCapacity) this.pleCache.delete(this.pleCache.keys().next().value as number);
    }
    return row;
  }
  /** start reading the row of a token that will be fed to the next decode step (the generator knows it before it hands the token to the caller); only with a cache: the row has to be kept until the step asks */
  private pleAhead(token: number) {
    if (this.pleCapacity === 0 || this.pleCache.has(token) || this.pleLoading.has(token)) return;
    this.pleLoad(token).catch(() => {});   // a failed read is reported by the step that needs the row (it reads again)
  }

  /** the per-layer embedding rows of the tokens into `out` at `offsets[i]`; a few reads at a time */
  private async pleRows(tokens: number[], out: Half, offsets: number[]) {
    let next = 0;
    const worker = async () => {
      while (next < tokens.length) {
        const i = next++, token = tokens[i];
        out.set(this.pleCached(token) ?? await this.pleLoad(token), offsets[i]);
      }
    };
    await Promise.all(Array.from({ length: Math.min(8, tokens.length) }, worker));
  }

  private writeRope(tables: ReturnType<typeof ropeTables>, a: Activations) {
    for (const type of this.layerTypes) { this.ctx.writeTensor(a.ropeCos[type], tables[type].cos); this.ctx.writeTensor(a.ropeSin[type], tables[type].sin); }
  }
  private async readLogits(): Promise<Half> {
    await this.ctx.readTensor(this.logitsTensor, this.logits);
    return this.logits;
  }

  planFor(tokenCount: number): number[] { return planPrefill(this.chunkSizes, tokenCount, this.fixedTokens); }

  /** No row left for the next decode step (tensorScatter: the padding rows in front of the prompt are used too). */
  private get cacheFull() { return this.position + (this.style === 'tensorScatter' ? this.pad : 0) >= this.P; }
  private writeIndex(row: number) {
    this.ctx.writeTensor(this.writeIndexTensor, this.variant.scatter_index_type === 'int64' ? BigInt64Array.of(BigInt(row)) : Int32Array.of(row));
  }

  // ------------------------------------------------------------------------------------------------------------------------------- generation
  /** returns the logits of the last prompt token (null: `signal` was aborted between two chunks) */
  private async prefill(tokens: number[], signal?: AbortSignal, onProgress?: Progress, reuse = true): Promise<Half | null> {
    const s = this.pkg.model, { P } = this, n = tokens.length, pleSize = this.N * (s.ple_dim as number);
    if (n === 0) throw new Error('empty prompt');
    const lcp = this.reusePoint(tokens, reuse), m = n - lcp;   // m: the tokens to prefill (the per-layer embedding rows and the shared-KV layers see these only)
    const plan = this.planFor(m);
    const rows = plan.reduce((a, b) => a + b, 0);
    if (n >= P || (this.style === 'tensorScatter' && rows > P)) throw new Error(`the prompt has ${n} tokens (${rows} rows of chunks) but the KV cache holds ${P}: load the package with a larger max length`);
    this.reuseInfo = { cached: this.cache.tokens.length, reused: lcp, prefilled: m };
    if (lcp) this.rollBack(lcp); else this.cache.reset();
    this.stats.prefillPlan = plan;
    const padTotal = promptPadding(this.style, plan, n), kvHeads = this.dims(layerTypesOf(s)[0]).kvHeads;
    let start = lcp;
    const stopped = () => { if (this.style === 'tensorScatter' || start === 0) this.cache.reset(); else { this.cache.commit(tokens.slice(0, start)); this.base = start; this.filled = 0; this.position = start; } return null; };   // the finished chunks stay in the cache
    for (let index = 0; index < plan.length; index++) {
      if (signal?.aborted) return stopped();
      const C = plan[index], last = index === plan.length - 1, set = this.prefillSets.get(C) as PrefillSet, a = set.act;
      let valid: number, pad: number, first: number, own: Record<string, Half>, shared: Record<string, Half>;
      if (this.style === 'staged') {
        ({ valid, pad, first } = chunkRows('staged', C, start, n, 0));
        own = prefillMasks(s, P, C, start, valid, this.ring); shared = incachePrefillMasks(s, P, C, start, valid, this.ring);
        for (const [rows, sel] of set.sel as Map<number, Selectors>) {   // a ring writes slot (start + i) mod ring
          const { rowsToKeep, rowSelector } = prefillSelectors(rows, C, start, valid, rows < P);
          this.ctx.writeTensor(sel.keep, rowsToKeep); this.ctx.writeTensor(sel.select, rowSelector);
        }
      } else {
        const host = prefillHost(s, this.style, P, C, start, n, padTotal, kvHeads);
        ({ valid, pad, first } = host); own = host.masks; shared = host.sharedMasks;
        if (host.selectors) for (const sel of (set.sel as Map<number, Selectors>).values()) { this.ctx.writeTensor(sel.keep, host.selectors.rowsToKeep); this.ctx.writeTensor(sel.select, host.selectors.rowSelector); }
        if (host.indices) this.ctx.writeTensor(set.indices, host.indices);
        if (host.writeIndex !== undefined) this.writeIndex(host.writeIndex);
      }
      const hidden = newHalf(C * s.hidden), pleToken = newHalf(C * pleSize);
      for (let i = 0; i < valid; i++) this.embedRow(tokens[first + i], hidden, (pad + i) * s.hidden);
      await this.pleRows(tokens.slice(first, first + valid), pleToken, Array.from({ length: valid }, (_, i) => (pad + i) * pleSize));
      this.ctx.writeTensor(a.hidden, hidden); this.ctx.writeTensor(a.pleToken, pleToken);
      this.writeRope(ropeTables(s, Array.from({ length: valid }, (_, i) => first + i), C, pad), a);
      for (const type of layerTypesOf(s)) { this.ctx.writeTensor(a.mask[type], own[type]); if (a.maskShared[type] !== a.mask[type]) this.ctx.writeTensor(a.maskShared[type], shared[type]); }
      this.enqueue(C, last);
      if (signal && !last) {   // abortable: wait for the device to finish this chunk (read back its last residual), then look at the signal; without a signal the chunks stay queued back to back
        await this.ctx.readTensor(a.residuals[this.N - 1], newHalf(C * s.hidden));
        if (signal.aborted) { start += this.style === 'tensorScatter' ? C : valid; return stopped(); }
      }
      onProgress?.({ stage: 'prefill', loaded: index + 1, total: plan.length });
      start += this.style === 'tensorScatter' ? C : valid;
    }
    this.base = n; this.filled = 0; this.position = n; this.pad = padTotal;
    this.cache.commit(tokens);
    return this.readLogits();
  }

  /** move the staging rows into the main caches: all R of them, or (speculative decoding) only the first `count` valid ones */
  private flush(count = this.R) {
    const flushSel = this.flushSel as Map<number, Selectors>;
    for (const [rows, sel] of flushSel) {   // one selector pair per cache size; a ring takes the staging rows at slots (base + i) mod ring
      const { rowsToKeep, rowSelector } = flushSelectors(rows, this.R, this.base, rows < this.P, count);
      this.ctx.writeTensor(sel.keep, rowsToKeep); this.ctx.writeTensor(sel.select, rowSelector);
    }
    for (const layer of this.kv.keys()) {
      const g = this.decodeSet.flush.get(this.types[layer]) as Built, main = this.kv.get(layer) as Cache, staging = this.stg.get(layer) as Cache;
      const sel = flushSel.get(this.rowsOfType(this.types[layer])) as Selectors;
      this.ctx.dispatch(g.graph, this.bind(g, { past_key: main.key, past_value: main.value, new_key: staging.key, new_value: staging.value, rows_to_keep: sel.keep, row_selector: sel.select }),
        this.bind(g, { updated_key: (this.kvSpare.get(layer) as Cache).key, updated_value: (this.kvSpare.get(layer) as Cache).value }, true));
      this.swap(this.kv, this.kvSpare, layer);
    }
    this.base += count; this.filled = 0;
  }

  private async step(token: number): Promise<Half> {
    const s = this.pkg.model, { P, R } = this;
    if (this.cacheFull) throw new Error('the KV cache is full');
    let flushMs = 0;
    if (this.style === 'staged' && this.filled === R) { const f = performance.now(); this.flush(); flushMs = performance.now() - f; this.stats.flushes++; }
    const t0 = performance.now();
    const pos = this.position, a = this.dec, buf = this.decodeBuffers as DecodeBuffers, ctx = this.ctx;
    // the per-layer embedding row: in memory, or read already (the generator asked for it before it yielded the token), or read now; it is awaited after everything else is written
    const cachedRow = this.pleCached(token), ahead = cachedRow ?? this.pleLoad(token);
    if (cachedRow) this.pleCounts.hits++; else { this.pleCounts.reads++; (ahead as Promise<Half>).catch(() => {}); }   // (a failed read throws below, where it is awaited)
    this.embedRow(token, buf.hidden, 0);
    ctx.writeTensor(a.hidden, buf.hidden);
    const t1 = performance.now();
    for (const type of this.layerTypes) {
      cosSinRowInto(pos, buf.inv32[type], buf.attentionFactor[type], buf.ropeCos[type], buf.ropeSin[type]);
      ctx.writeTensor(a.ropeCos[type], buf.ropeCos[type]); ctx.writeTensor(a.ropeSin[type], buf.ropeSin[type]);
    }
    const t2 = performance.now();
    if (this.style === 'staged') {
      const { rowsToKeep, rowSelector } = decodeSelectors(R, this.filled);
      ctx.writeTensor((this.decodeSel as Selectors).keep, rowsToKeep); ctx.writeTensor((this.decodeSel as Selectors).select, rowSelector);
      for (const type of this.layerTypes) {   // own and shared layers read the same columns (main cache + staging buffer): one mask tensor
        ctx.writeTensor(a.mask[type], decodeMaskInto(s, type, buf.masks[type], P, pos, this.base, this.filled, this.ring));
        if (a.maskShared[type] !== a.mask[type]) ctx.writeTensor(a.maskShared[type], buf.masks[type]);
      }
    } else {
      const host = decodeHost(s, this.style, P, pos, this.pad, this.dims(this.layerTypes[0]).kvHeads);
      if (host.selectors) { ctx.writeTensor((this.decodeSel as Selectors).keep, host.selectors.rowsToKeep); ctx.writeTensor((this.decodeSel as Selectors).select, host.selectors.rowSelector); }
      if (host.indices) ctx.writeTensor(this.decodeIndices, host.indices);
      if (host.writeIndex !== undefined) this.writeIndex(host.writeIndex);
      for (const type of this.layerTypes) { ctx.writeTensor(a.mask[type], host.masks[type]); if (a.maskShared[type] !== a.mask[type]) ctx.writeTensor(a.maskShared[type], host.sharedMasks[type]); }
    }
    const t3 = performance.now();
    ctx.writeTensor(a.pleToken, cachedRow ?? await ahead);
    const t4 = performance.now();
    this.enqueueDecode();
    this.cache.feed(token);   // the cache holds the token now (the one sampled last is fed by the next step)
    const t5 = performance.now();
    this.filled++; this.position++;
    const logits = await this.readLogits();
    this.lastStep = { hostMs: t4 - t0, enqueueMs: t5 - t4 + flushMs, waitMs: performance.now() - t5, hostParts: { embed: t1 - t0, rope: t2 - t1, masks: t3 - t2, ple: t4 - t3 } };
    return logits;
  }

  // ------------------------------------------------------------------------------------------------------------------------------- speculative decoding
  /** Can this session run speculative decoding (generate option `speculative`)? rows = the verify row counts it can use; reason says why not (a page greys the option out with it). Needs verify graphs
   *  (plan.speculative, m2w rebuild-graphs --spec-verify 4 8) of this variant and max length, the staged KV protocol, no ring caches, and a staging buffer of at least the row count. */
  speculativeSupport(): SpeculativeSupport {
    const plan = this.pkg.plan;
    if (!plan.speculative) return { supported: false, rows: [], reason: 'this package has no verify graphs (m2w rebuild-graphs --spec-verify 4 8)' };
    if (this.style !== 'staged') return { supported: false, rows: [], reason: `speculative decoding needs the staged KV protocol (this session runs ${this.style})` };
    if (this.ring > 0) return { supported: false, rows: [], reason: 'speculative decoding is not available with sliding window caches' };
    const table = plan.graphs[this.variant.id].verify?.[String(this.maxLength)] ?? {}, kinds = [...new Set(this.kinds.slice(1))];
    const rows = Object.entries(table).filter(([, f]) => !!f.lm_head && !!f.blocks && kinds.every((k) => !!(f.blocks as Record<string, string>)[k])).map(([r]) => +r).filter((r) => r <= this.R).sort((a, b) => a - b);
    if (!rows.length) return { supported: false, rows: [], reason: `variant ${this.variant.id} has no verify graphs at max length ${this.maxLength} (they exist for staged variants with at least ${Math.max(...plan.speculative.verify_rows)} staging rows)` };
    return { supported: true, rows };
  }

  /** Build the verify graphs of `rows` rows (HEAD, one block graph per attention kind, TAIL with all rows, the lm_head of `rows` rows) and allocate what a pass needs (activations, selectors, logits). Every graph build is
   *  timed (set.graphs: name + ms; the allocation too); progress { stage: 'speculative', message, loaded, total } after every step. The lm_head bakes its own copy of the embedding table (not with the session option lmHead 'input': it binds the shared table tensors): this is why the set is
   *  built on first use only. concurrency > 1 builds that many graphs at the same time (default 1). A failed or aborted build leaves nothing behind. */
  private async buildVerify(rows: number, o: { concurrency?: number; progress?: Progress; signal?: AbortSignal } = {}): Promise<VerifySet> {
    const files = (this.pkg.plan.graphs[this.variant.id].verify as Record<string, Record<string, VerifyGraphs>>)[String(this.maxLength)][String(rows)], started = performance.now();
    const kinds = [...new Set(this.kinds.slice(1))], blockFiles = files.blocks as Record<string, string>;
    const lmInput = this.lmMode === 'input' && !!files.lm_head_input;   // lmHead 'input': this verify lm_head reads the shared table tensors, no second copy is baked
    if (this.lmMode === 'input' && !lmInput) this.noteLmHead('this package has no verify lm_head_input graph: the verify lm_head bakes a copy of the table');
    const tasks: { name: string; path: string; key: string }[] = [{ name: `verify c${rows} head`, path: files.head, key: 'head' }];
    for (const kind of kinds) tasks.push({ name: `verify c${rows} block ${kind}`, path: blockFiles[kind], key: `block ${kind}` });
    tasks.push({ name: `verify c${rows} tail`, path: files.tail, key: 'tail' }, { name: `verify c${rows} lm_head`, path: lmInput ? files.lm_head_input as string : files.lm_head, key: 'lm_head' });
    const log: { name: string; ms: number }[] = [], created: ML[] = [], total = tasks.length + 1, built = new Map<string, Built>();
    let done = 0;
    const report = (message: string) => o.progress?.({ stage: 'speculative', message, loaded: done, total });
    const aborted = () => { if (o.signal?.aborted) throw o.signal.reason ?? new Error('speculative decoding preparation was aborted'); };
    const w = this.embed.weight, sc = this.embed.scale, external = this.lmHeadProvider({ weight: new Uint8Array(w.buffer, w.byteOffset, w.byteLength), scale: new Uint8Array(sc.buffer, sc.byteOffset, sc.byteLength) });
    const buildTask = async (task: { name: string; path: string; key: string }) => {
      aborted();
      const { built: graph, ms } = await this.compileGraph(task.path, task.key === 'lm_head' && !lmInput ? external : undefined);
      created.push(graph.graph);
      log.push({ name: task.name, ms });
      built.set(task.key, graph);
      done++; report(`built ${task.name} (${(ms / 1000).toFixed(1)} s)`);
    };
    const createdTensors = this.stateTensors.length;
    try {
      report(`building ${tasks.length} verify graphs of ${rows} rows`);
      let next = 0;
      const worker = async () => { for (;;) { const task = tasks[next++]; if (!task) return; await buildTask(task); } };
      const settled = await Promise.allSettled(Array.from({ length: Math.max(1, Math.min(Math.floor(o.concurrency ?? 1), tasks.length)) }, worker));
      const failure = settled.find((r) => r.status === 'rejected') as PromiseRejectedResult | undefined;
      if (failure) throw failure.reason;
      aborted();
      const s = this.pkg.model, { R } = this, C = rows, allocStart = performance.now();
      const act = await this.activations(C, (type) => this.rowsOfType(type) + R, (type) => this.rowsOfType(type) + R, C, false);   // staged: own and shared layers read the same columns (main cache + staging buffer)
      const sel = { keep: await this.writable('float16', [1, 1, R, 1]), select: await this.writable('float16', [1, 1, R, C]) };
      const logits = await this.createTensor('float16', [1, C, s.vocab_padded], { readable: true });
      log.push({ name: `verify c${rows} tensors`, ms: performance.now() - allocStart });
      done++; report('allocated the activations of a verify pass');
      const buildMs = performance.now() - started, get = (key: string) => built.get(key) as Built;
      const set: VerifySet = { rows, head: get('head'), blocks: new Map(kinds.map((k) => [k, get(`block ${k}`)] as [string, Built])), tail: get('tail'), lmHead: get('lm_head'), lmInput, act, sel, logits,
        host: newHalf(C * s.vocab_padded), hidden: newHalf(C * s.hidden), pleToken: newHalf(C * this.N * (s.ple_dim as number)), buildMs, graphs: log, plan: null };
      this.builtGraphs.push(...created);
      for (const entry of log) if (!/tensors/.test(entry.name)) this.stats.graphBuilds.push({ label: `speculative ${entry.name}`, ms: entry.ms });
      this.verifySets.set(rows, set);
      this.stats.buildMs += buildMs;
      report('ready');
      return set;
    } catch (error) {
      for (const g of created) g.destroy?.();
      for (const t of this.stateTensors.splice(createdTensors)) t.destroy?.();   // the tensors of an unfinished set
      throw error;
    }
  }

  /** Build (once) the verify graphs that generate({ speculative }) will use, so the first answer does not wait for them (nothing is built unless this is called or the option is used). Idempotent: a set that
   *  exists is reused (cached: true, nothing built). Not supported (no verify graphs, not the staged protocol, a window package): { supported: false, reason }, nothing happens. Progress: { stage: 'speculative',
   *  message, loaded, total } after every step. Rejects with the abort reason when `signal` fires (nothing is left behind). The weights and the KV cache are not touched; reconfigure() releases the graphs.
   *  `grouped` and `lmHead` of these options are options of the Qwen3-like runtime and are ignored here (single blocks); the table of the verify lm_head follows the SESSION option lmHead (the shared device tensors with 'input', else a copy baked into the graph). */
  async prepareSpeculative(options: SpeculativePrepareOptions = {}): Promise<SpeculativePrepared> {
    if (this.busy) throw new Error('a generation is running on this model');
    const support = this.speculativeSupport();
    if (!support.supported) return { supported: false, reason: support.reason, cached: false, buildMs: 0, graphs: [] };
    const rows = pickVerifyRows(support.rows, options.rows ?? DEFAULT_SPECULATIVE_ROWS) as number, known = this.verifySets.get(rows);
    if (known) return { supported: true, rows, grouped: false, lmHead: known.lmInput ? 'input' : 'constant', cached: true, buildMs: 0, graphs: [] };
    this.busy = true;   // the build allocates state tensors: not while a generation runs
    try {
      const started = performance.now(), set = await this.buildVerify(rows, { concurrency: options.concurrency, progress: options.onProgress, signal: options.signal });
      return { supported: true, rows, grouped: false, lmHead: set.lmInput ? 'input' : 'constant', cached: false, buildMs: performance.now() - started, graphs: set.graphs };
    } finally { this.busy = false; }
  }

  /** say (once) why the verify lm_head does not share the table although lmHead 'input' was asked for */
  private noteLmHead(note: string) {
    if (this.stats.lmHeadNote?.includes(note)) return;
    this.stats.lmHeadNote = [this.stats.lmHeadNote, note].filter(Boolean).join('; ');
    console.info(`[lm_head input] ${note}`);
  }

  /** What generate() does with its `speculative` option: null = plain decoding was asked for, { note } = asked for but ignored (say why), else the verify set to use (and what this generate had to build for it) */
  private async resolveSpeculative(option: SpeculativeOptions | undefined, progress?: Progress, signal?: AbortSignal): Promise<{ set: VerifySet; ngram: number; built: { buildMs: number; graphs: { name: string; ms: number }[] } | null } | { note: string } | null> {
    if (!option) return null;
    const support = this.speculativeSupport();
    if (!support.supported) { console.info(`[speculative decoding] ignored: ${support.reason}`); return { note: support.reason as string }; }
    const rows = pickVerifyRows(support.rows, option.rows ?? DEFAULT_SPECULATIVE_ROWS) as number, ngram = Math.max(1, Math.floor(option.ngram ?? DEFAULT_SPECULATIVE_NGRAM)), known = this.verifySets.get(rows);
    if (known) return { set: known, ngram, built: null };
    const set = await this.buildVerify(rows, { concurrency: option.buildConcurrency, progress, signal });
    return { set, ngram, built: { buildMs: set.buildMs, graphs: set.graphs } };
  }

  /** The dispatches of a verify pass (HEAD, one block per layer of the kind of its attention half, TAIL, lm_head: N + 2 in all) with their records: the decode chain with the verify graphs and C-row activations.
   *  A shared-KV layer reads the main cache of its producer and the producer's staging buffer AFTER the producer's update in this pass (the Ref of the staging buffer is looked up after the producer's swap). */
  private compileVerify(set: VerifySet): DecodeDispatch[] {
    const a = set.act, N = this.N, plan = this.pkg.plan, attentionNames = plan.weights.attention as Record<string, string[]>, ffnNames = plan.weights.ffn;
    const selectors = { staging_rows_to_keep: set.sel.keep, staging_row_selector: set.sel.select };
    const out: DecodeDispatch[] = [];
    const attentionInputs = (layer: number) => {
      const type = this.types[layer], p = this.producer[layer], shared = p !== layer;
      return {
        rope_cos: a.ropeCos[type], rope_sin: a.ropeSin[type], attention_mask: shared ? a.maskShared[type] : a.mask[type], ...selectors,
        past_key: new Ref(KV, p, 'key'), past_value: new Ref(KV, p, 'value'), staging_key: new Ref(STAGING, p, 'key'), staging_value: new Ref(STAGING, p, 'value'),
        ...this.pick(attentionNames[this.kinds[layer]], layer),
      };
    };
    const kvOutputs = (layer: number) => (this.producer[layer] === layer ? { updated_key: new Ref(UPDATED, layer, 'key'), updated_value: new Ref(UPDATED, layer, 'value') } : {});
    const own = (layer: number) => (this.producer[layer] === layer ? [layer] : []);
    const pleOutputs: Record<string, ML> = {};
    a.ples.forEach((t: ML, i: number) => { pleOutputs[`ple_${i}`] = t; });
    out.push(this.dispatchRecord(set.head, { hidden_states: a.hidden, ple_token: a.pleToken, ...this.headExtra, ...attentionInputs(0) },
      { residual: a.residuals[0], attention_output: a.attentionOutputs[0], ...pleOutputs, ...kvOutputs(0) }, own(0)));
    for (let layer = 0; layer < N - 1; layer++) {
      out.push(this.dispatchRecord(set.blocks.get(this.kinds[layer + 1]) as Built,
        { residual: a.residuals[layer], attention_output: a.attentionOutputs[layer], per_layer_input: a.ples[layer], ...this.pick(ffnNames, layer), ...attentionInputs(layer + 1) },
        { next_residual: a.residuals[layer + 1], next_attention_output: a.attentionOutputs[layer + 1], ...kvOutputs(layer + 1) }, own(layer + 1)));
    }
    out.push(this.dispatchRecord(set.tail, { residual: a.residuals[N - 1], attention_output: a.attentionOutputs[N - 1], per_layer_input: a.ples[N - 1], ...this.pick(ffnNames, N - 1), final_norm_gamma: this.finalGamma },
      { final_hidden_states: a.finalHidden }, []));
    out.push(this.dispatchRecord(set.lmHead, { final_hidden_states: a.finalHidden, ...(set.lmInput ? this.lmTable?.tensors : {}) }, { logits: set.logits }, []));
    return out;
  }

  /** One verify pass: the rows [token] + draft (the unused rows of the graph repeat the last real row and write nothing) through the verify graphs in ONE chain over the main cache and the staging buffer; returns the
   *  logits of all rows (row i at i * vocab_padded: the distribution after the i-th row). The rows are in the staging buffer afterwards but NOTHING is committed: commitVerify() keeps the accepted ones; the others
   *  stay hidden by the masks and are overwritten by the next pass / step. A staging buffer that has no room for the rows is flushed first, only its filled rows. */
  private async verifyPass(set: VerifySet, token: number, draft: number[]): Promise<Half> {
    const s = this.pkg.model, { P, R } = this, C = set.rows, a = set.act, ctx = this.ctx, valid = 1 + draft.length, hidden = s.hidden, pleSize = this.N * (s.ple_dim as number);
    if (valid > C) throw new Error(`a verify pass of ${valid} rows does not fit the verify graphs of ${C} rows`);
    if (this.position + valid > P) throw new Error('the KV cache has no room for the verify pass');
    let flushMs = 0;
    if (this.filled + valid > R) { const f = performance.now(); this.flush(this.filled); flushMs = performance.now() - f; this.stats.flushes++; }
    const t0 = performance.now(), tokens = [token, ...draft];
    for (const t of new Set(tokens)) { if (this.pleCache.has(t)) this.pleCounts.hits++; else this.pleCounts.reads++; }   // per distinct row token: in memory, or read (the draft was asked for by beforeVerify: a read in flight counts as a read)
    tokens.forEach((t, i) => this.embedRow(t, set.hidden, i * hidden));
    for (let i = valid; i < C; i++) set.hidden.copyWithin(i * hidden, (valid - 1) * hidden, valid * hidden);
    ctx.writeTensor(a.hidden, set.hidden);
    const t1 = performance.now();
    this.writeRope(verifyRopeTables(s, this.position, valid, C), a);
    const t2 = performance.now();
    const masks = verifyMasks(s, P, R, C, this.base, this.filled, valid, this.ring);
    for (const type of this.layerTypes) { ctx.writeTensor(a.mask[type], masks[type]); if (a.maskShared[type] !== a.mask[type]) ctx.writeTensor(a.maskShared[type], masks[type]); }   // staged: own and shared layers read the same columns
    const { rowsToKeep, rowSelector } = verifySelectors(R, C, this.filled, valid);
    ctx.writeTensor(set.sel.keep, rowsToKeep); ctx.writeTensor(set.sel.select, rowSelector);
    const t3 = performance.now();
    await this.pleRows(tokens, set.pleToken, tokens.map((_, i) => i * pleSize));   // the rows were asked for already (the pending token when it was sampled, the draft in beforeVerify): this waits for the reads still in flight
    for (let i = valid; i < C; i++) set.pleToken.copyWithin(i * pleSize, (valid - 1) * pleSize, valid * pleSize);
    ctx.writeTensor(a.pleToken, set.pleToken);
    const t4 = performance.now();
    this.enqueuePlan(set.plan ?? (set.plan = this.compileVerify(set)));
    const t5 = performance.now();
    await ctx.readTensor(set.logits, set.host);
    this.lastStep = { hostMs: t4 - t0, enqueueMs: t5 - t4 + flushMs, waitMs: performance.now() - t5, hostParts: { embed: t1 - t0, rope: t2 - t1, masks: t3 - t2, ple: t4 - t3 } };
    return set.host;
  }

  /** after a verify pass: the first fed.length rows (the pending token and the accepted draft tokens) are really in the sequence; they stay in the staging buffer */
  private commitVerify(fed: number[]) {
    for (const t of fed) this.cache.feed(t);
    this.filled += fed.length; this.position += fed.length;
  }

  /** The host of the shared decode loop of speculative decoding (speculative.ts speculativeLoop): this session with the verify set `set`, and the sampler of the running generation (every pick extends `seen`, the
   *  presence penalty set). The per-layer embedding rows are asked for early: the draft before the pass (beforeVerify), every sampled token that is not a stop token as soon as it is drawn (it is fed next). */
  private speculativeHost(set: VerifySet, sampling: Sampling, seen: Set<number>, stop: Set<number>): SpeculativeHost {
    const llm = this, vocab = this.pkg.model.vocab;
    const publish = () => { this.stats.pleHits = this.pleCounts.hits; this.stats.pleReads = this.pleCounts.reads; };
    return {
      stats: this.stats, vocab, stride: this.pkg.model.vocab_padded,
      get cacheFull() { return llm.cacheFull; },
      get room() { return llm.P - llm.position; },
      get lastStep() { return llm.lastStep; },
      step: async (token) => { const logits = await this.step(token); publish(); return logits; },
      beforeVerify: (draft) => { for (const t of draft) if (this.pleCached(t) === undefined) this.pleAhead(t); },   // a row in memory becomes the most recently used (the reads below must not evict it), the others are read now
      verifyPass: async (token, draft) => { const rows = await this.verifyPass(set, token, draft); publish(); return rows; },
      commitVerify: (fed) => this.commitVerify(fed),
      sample: (logits) => { const token = pickToken(logits, vocab, sampling, seen); seen.add(token); if (!stop.has(token)) this.pleAhead(token); return token; },
    };
  }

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
        lmHead: this.stats.lmHead, lmHeadNote: this.stats.lmHeadNote, lmHeadUploadMs: this.stats.lmHeadUploadMs,
        cachedTokens: this.reuseInfo.cached, reusedTokens: this.reuseInfo.reused, prefillTokens: this.reuseInfo.prefilled,
        ...(!speculative ? {} : 'set' in speculative ? { specActive: true, specRows: speculative.set.rows, specPrepared: !speculative.built, specBuildMs: speculative.built?.buildMs ?? 0, specBuild: speculative.built?.graphs ?? [], specRounds: 0, specDrafted: 0, specAccepted: 0, specPlainSteps: 0, tokensPerRound: 0 } : { specActive: false, specNote: speculative.note }) };
      this.pleCounts = { hits: 0, reads: 0 };
      t = performance.now();
      const seen = new Set<number>(), sampling = samplingOf(options, this.pkg.plan.recommended?.sampling);   // seen: the tokens generated so far (presence penalty)
      if (speculative && 'set' in speculative) { yield* speculativeLoop(this.speculativeHost(speculative.set, sampling, seen, stop), { rows: speculative.set.rows, ngram: speculative.ngram, tokens, first: logits, stop, max, signal: options.signal, start: t }); return; }
      for (let i = 0; i < max; i++) {
        const sampleStart = performance.now();
        const token = pickToken(logits, this.pkg.model.vocab, sampling, seen);
        seen.add(token);
        const samplingMs = performance.now() - sampleStart;
        if (!(stop.has(token) || i === max - 1 || this.cacheFull)) this.pleAhead(token);   // the read of its per-layer embedding row overlaps whatever the caller does with the token
        yield token;
        if (stop.has(token) || i === max - 1 || this.cacheFull || options.signal?.aborted) break;
        const stepStart = performance.now();
        logits = await this.step(token);
        const stepMs = performance.now() - stepStart;
        this.stats.stepMs.push(stepMs);
        this.stats.steps.push({ ...this.lastStep, samplingMs, totalMs: stepMs + samplingMs });
        this.stats.pleHits = this.pleCounts.hits; this.stats.pleReads = this.pleCounts.reads;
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
    this.pleCache.clear();
    for (const t of this.weightTensors) t.destroy?.();
    this.weightTensors = []; this.weights = [];
    this.lmTable?.destroy(); this.lmTable = null;
  }
}

