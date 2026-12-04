// LLM runtime for Qwen3.5 packages (plan.architecture_kind === 'qwen35'): the NPUW-style chain of llm.ts (HEAD / BLOCK x (N-1) / TAIL / lm_head, chunked prefill, staged KV) for a HYBRID model:
//  * two kinds of attention half = two BLOCK graphs: `full_attention` (KV caches + staging buffers, only for these layers) and `linear_attention` (Gated DeltaNet, no KV cache: a conv state
//    [1,3,channels] and a recurrent state [1,vHeads,kDim,vDim], float16, that the layer's graph reads and writes: every state tensor has a spare and the two are swapped after the dispatch);
//  * the states are zeroed at the start of every prompt; prefill graphs of linear layers take two controls built by protocol.linearPrefillControls (valid_mask, conv_perm) for the left-padded
//    last chunk;
//  * the embedding is not scaled; the lm_head is built in row blocks of the table (it is too big for one WebNN tensor).
//  * session option lmHead 'input' (llm-common.ts LmHeadMode): the output table is uploaded once as device tensors (LmTable) and bound to the decode lm_head and to every verify lm_head, which are the plan's lm_head_input
//    graphs (the table as graph inputs); no copy is baked anywhere. This is the DEFAULT when the package has the decode lm_head_input graph (else 'constant'); lmHead: 'constant' opts out (the table baked into each lm_head graph).
//  * images (a package with an image tower, LoadOptions.vision): `generate(tokens, { images })` with one <|image_pad|> per image in `tokens`: the pad is expanded to one token per merge block of the
//    grid, the image tower (vision.ts) turns the patches into image tokens whose rows REPLACE the embedding rows of the pad tokens in the prefill chunks, the full attention layers get 3-position
//    interleaved MRoPE tables (protocol.ts ropeTablesMrope) and decode token i has the rope position i + ropeDelta. Without images everything is as before.
//  * videos (`generate(tokens, { videos })`, prepareVideo / videoPrompt): the prompt holds per temporal group "<t seconds>", start, the group's pad tokens (<|video_pad|>), end; the tower runs once per group
//    (a run of pad tokens takes the tokens of the next group), the MRoPE position continues after every group (the time is in the text). Python: qwen35_runner.prefill(videos=...), protocol.prepare_video.
//  * decode block groups (blocksPerGraph = K > 1, a package built with --blocks-per-graph K): the N - 1 BLOCKs in runs of K, one dispatch per run (plan.chain.block_groups); the inputs of a group graph
//    are bound by NAME: residual / attention_output of its first block, the shared controls of the full attention layers, and b<j>_ = the weights and the state / caches of block j. Prefill has no groups.
// Speculative decoding by prompt lookup (generate option `speculative`, docs/models/speculative-decoding.md, docs/superpowers/specs/2026-12-04-speculative-decoding-qwen35-design.md; staged KV): a verify pass is the decode
// chain with C-row activations over the verify graphs (HEAD, one block per kind, TAIL with all rows, the lm_head of C rows); the Gated DeltaNet layers READ their states from the current tensors and WRITE the states after ALL
// fed rows into the spare ones (they cannot be rolled back), controls valid_mask / conv_select. commitVerify(fed): all rows accepted -> swap the states; fewer -> the SAME pass runs again with only the
// accepted rows valid, then swap (stats.specReruns counts these). The re-run has two modes (option `rerun`): 'full' (option (a): HEAD + every block again) and 'linear' (option (a'), the default: ONLY HEAD and the blocks
// whose attention half is a Gated DeltaNet layer, each reading the residual / attention_output the first pass produced for it; the activations are per-layer tensors (act.residuals[l] / attentionOutputs[l]), so the
// first pass keeps every block's inputs for free, and the re-run writes the outputs nobody needs into a scratch pair (VerifySet.scratch) so that it never overwrites an input of a later re-run dispatch;
// stats.specRerunDispatches counts the dispatches spent on re-runs). The full attention layers write the rows into the staging buffer like Gemma / Qwen3 (partial flush(count) when it has no room). speculative.ts runs the loop.
// Python counterpart (the executable specification): python/m2w/reference/qwen35_runner.py.
// KV protocols (variant.kv_style, kv-protocol.ts) of the full attention layers: staged (staging buffer + flush graph), onehot / scatterND / tensorScatter (the attention graphs write the new rows into the
// main cache). The Gated DeltaNet layers do not care: a pad row of a chunk (in front of the last chunk; with tensorScatter in front of the whole prompt, a chunk may be all padding) is a no-op of the
// recurrence and skipped by the conv state, linearPrefillControls(C, the real rows of the chunk) builds that for every style.
import { loadGraph, type GraphDoc } from './ir-loader.js';
import { imageKey, VisionTower, videoKeys, type PreparedImage, type PreparedVideo } from './vision.js';
import { PromptCache, visionRuns, type VisionRun } from './kv-reuse.js';
import { checkTensorSize, downloadTracker, emptyStats, LmTable, lmHeadPart, Prefetcher, resolveLmHead, type Built, type LmHeadMode, type Stats } from './llm-common.js';
import { pickToken, samplingOf, type Sampling } from './sampling.js';
import { DEFAULT_SPECULATIVE_NGRAM, DEFAULT_SPECULATIVE_ROWS, pickVerifyRows, speculativeLoop, type SpeculativeHost, type SpeculativeOptions, type SpeculativePrepared, type SpeculativePrepareOptions, type SpeculativeSupport } from './speculative.js';
import { resolveVariant, type GenerateOptions, type LoadOptions, type SessionOptions } from './llm.js';
import { decodeHost, maskColumns, prefillHost, promptPadding, type KvStyle } from './kv-protocol.js';
import { openPackage, type GemmaBlockGroup, type GraphTable, type ManifestFile, type ModelPackage, type PackageSource, type Progress, type QwenDecodeTable, type Qwen35VerifyGraphs, type Variant } from './package.js';
import {
  decodeMasks, decodeSelectors, expandImageTokens, flushSelectors, layerTypesOf, linearPrefillControls, mropePositions, newHalf, orderedGrids, planPrefill, ringOf,
  ropeTables, ropeTablesMrope, verifyControls, verifyMasks, verifyRopeTables, verifySelectors, type Detail, type Grid, type Half, type LayoutSpec,
} from './protocol.js';

/* eslint-disable @typescript-eslint/no-explicit-any */
type ML = any;

interface Activations { hidden: ML; ropeCos: ML; ropeSin: ML; mask: ML; residuals: ML[]; attentionOutputs: ML[]; finalHidden: ML }
interface Selectors { keep: ML; select: ML }
interface PrefillSet { head: Built; blocks: Map<string, Built>; tail: Built; act: Activations; sel: Selectors | null; indices: ML; validMask: ML; convPerm: ML }   // sel: the one-hot selectors of the chunk (staged / onehot); indices: scatterND
type Cache = { key: ML; value: ML };
type LinearState = { conv: ML; rec: ML };
type Snapshot = Map<number, LinearState>;   // linear layer -> the state tensors frozen at a position

/** The verify graphs of one row count C and what a pass needs on the device: activations of C rows, the staging selectors [R, C], the two controls of the linear blocks, the logits of C rows (built on first use, released with the session) */
interface VerifySet {
  rows: number; head: Built; blocks: Map<string, Built>; tail: Built; lmHead: Built; lmInput: boolean; act: Activations; sel: Selectors; validMask: ML; convSelect: ML; logits: ML; host: Half; hidden: Half;
  scratch: { residual: ML; attention: ML };   // the outputs of the dispatches of a 'linear' re-run that nothing reads (a block's residual / attention_output): the saved inputs of the first pass must not be overwritten
  buildMs: number; graphs: { name: string; ms: number }[];
}
/** a verify pass that commitVerify() has not seen yet: its set, the rows it fed and how a re-run would be done */
interface PendingPass { set: VerifySet; valid: number; rerun: RerunMode }
/** what commitVerify dispatches again when fewer rows were kept than fed: 'full' = HEAD + every block (option (a)), 'linear' = HEAD + the blocks of the Gated DeltaNet layers (option (a')) */
type RerunMode = 'full' | 'linear';

export class Qwen35LLM {
  /** debugging (bench/raw/qwen35check.html): create the per-layer residual tensors readable so that debugTrace() can read them back; set BEFORE load */
  static debugReadback = false;
  readonly pkg: ModelPackage;
  maxLength = 0;
  variant!: Variant;
  chunkSizes: number[] = [];
  stats: Stats = emptyStats();

  private ctx!: ML;
  private P = 0; private R = 0; private N: number;
  private fixedTokens = 200; private groupSize = 1;
  private kinds: string[];
  private weights: Record<string, ML>[] = [];
  private finalGamma!: ML;
  private lmHead!: Built;
  private lmWanted: LmHeadMode = 'constant'; private lmMode: LmHeadMode = 'constant'; private lmTable: LmTable | null = null;   // session option lmHead: asked for / in effect; the output table as device tensors ('input': one set shared by the decode and the verify lm_head)
  private decodeSet!: { head: Built; blocks: Map<string, Built>; tail: Built; flush: Built | null; groups: { first: number; blocks: number; built: Built }[] };
  private prefillSets = new Map<number, PrefillSet>();
  private kv = new Map<number, Cache>(); private kvSpare = new Map<number, Cache>(); private stg = new Map<number, Cache>(); private stgSpare = new Map<number, Cache>();
  private state = new Map<number, LinearState>(); private stateSpare = new Map<number, LinearState>();
  private dec!: Activations;
  private decodeSel: Selectors | null = null; private flushSel: Selectors | null = null;   // decodeSel: the staging selectors (staged) or the one-hot selectors of the new row (onehot)
  private style: KvStyle = 'staged'; private pad = 0;   // pad: the rows in front of the prompt (tensorScatter)
  private decodeIndices: ML = null; private writeIndexTensor: ML = null;   // scatterND: kv_indices of the decode step; tensorScatter: the first cache row of the dispatch
  private logitsTensor!: ML; private logits!: Half;
  private embed!: { weight: Int8Array; scale: Half };
  private weightTensors: ML[] = []; private stateTensors: ML[] = []; private builtGraphs: ML[] = [];
  private base = 0; private filled = 0; private position = 0; private ropeDelta = 0;
  // KV reuse across turns: the tokens whose K / V are in the caches (and whose effect the linear states carry), the snapshots of the states (position -> frozen tensors: zero copy, see freeze()), the
  // state tensors that nothing uses (pool) and the frozen ones (held: never an output of a dispatch)
  private cache = new PromptCache();
  private snapshots = new Map<number, Snapshot>(); private held = new Set<LinearState>(); private pool = new Set<LinearState>();
  private reuseInfo = { cached: 0, reused: 0, prefilled: 0 };
  /** the image tower when the model was loaded with LoadOptions.vision */
  vision: VisionTower | null = null;
  private busy = false;
  private verifySets = new Map<number, VerifySet>();   // speculative decoding: built on first use (resolveSpeculative / prepareSpeculative), released with the session
  private pending: PendingPass | null = null;
  private lastStep = { hostMs: 0, enqueueMs: 0, waitMs: 0 };
  private queue: { label: string; run: () => void; sync?: ML }[] | null = null;   // debugTrace(stepwise): dispatches are collected and run one by one, each followed by a readback
  private onDispatch: ((label: string) => void | Promise<void>) | null = null;

  get chunkSize(): number { return this.chunkSizes[0]; }

  private constructor(pkg: ModelPackage) {
    this.pkg = pkg; this.N = pkg.model.num_layers; this.kinds = pkg.model.layer_types;
  }

  // ------------------------------------------------------------------------------------------------------------------------------- loading
  static async load(src: string | PackageSource, options: LoadOptions = {}): Promise<Qwen35LLM> {
    const progress = options.onProgress ?? (() => {});
    progress({ stage: 'package', message: 'reading the package index' });
    return Qwen35LLM.loadFrom(await openPackage(src, options.cache ?? true, { segments: options.downloadSegments }), options);
  }

  static async loadFrom(pkg: ModelPackage, options: LoadOptions = {}): Promise<Qwen35LLM> {
    const t0 = performance.now();
    const progress = options.onProgress ?? (() => {});
    if (pkg.plan.architecture_kind !== 'qwen35') throw new Error('not a Qwen3.5 package');
    const llm = new Qwen35LLM(pkg);
    llm.adopt(llm.resolve(options));
    await llm.init(options, progress);
    if (options.vision) {
      const vision = typeof options.vision === 'object' ? options.vision : {};
      llm.vision = await VisionTower.create(llm.ctx, pkg, { grids: vision.grids as Grid[] | undefined, preload: vision.preload as Grid[] | undefined }, progress);
    }
    llm.stats.loadMs = performance.now() - t0;
    return llm;
  }

  private resolve(o: SessionOptions) {
    const plan = this.pkg.plan, key = String(o.maxLength ?? Math.min(...plan.max_lengths));
    const variant = resolveVariant(plan, o);
    const table = plan.graphs[variant.id];
    if (!table.decode[key]) throw new Error(`the package has no graphs for max length ${key} (it has ${plan.max_lengths.join(', ')})`);
    const available = Object.keys(table.prefill[key]).map(Number).sort((a, b) => a - b);
    const recommendedChunks = (plan.recommended?.prefill_chunks ?? []).filter((c) => available.includes(c));   // not chosen by the caller: the recommended chunk sizes of the package
    const sizes = [...new Set(o.chunkSizes?.length ? o.chunkSizes : o.chunkSize !== undefined ? [o.chunkSize] : recommendedChunks.length ? recommendedChunks : [available[0]])].sort((a, b) => a - b);
    for (const size of sizes) if (!available.includes(size)) throw new Error(`the package has no prefill graphs for chunk ${size} at max length ${key} (it has ${available.join(', ')})`);
    if ((o.prefillBlocksPerGraph ?? 0) > 1) throw new Error('Qwen3.5 packages have block groups for decode only: prefillBlocksPerGraph must be 1');
    const groupsOf = (table.decode[key] as unknown as QwenDecodeTable).block_groups ?? {};
    let group = o.blocksPerGraph ?? plan.recommended?.blocks_per_graph ?? 1;   // not chosen by the caller: the recommended group size, when this variant has it
    if (o.blocksPerGraph === undefined && group > 1 && !groupsOf[String(group)]) group = 1;
    if (group > 1 && !groupsOf[String(group)]) throw new Error(`the package has no decode block groups of ${group} blocks (it has ${Object.keys(groupsOf).join(', ') || 'none'})`);
    return { maxLength: +key, variant, sizes, group, fixedTokens: o.prefillFixedTokens ?? 200, lmHead: resolveLmHead(o.lmHead, table) };
  }

  private adopt(c: ReturnType<Qwen35LLM['resolve']>) {
    this.maxLength = c.maxLength; this.variant = c.variant; this.chunkSizes = c.sizes; this.P = c.maxLength - 1; this.R = c.variant.staging_rows ?? 0; this.style = c.variant.kv_style; this.fixedTokens = c.fixedTokens; this.groupSize = c.group; this.lmWanted = c.lmHead;
  }

  private async createTensor(dataType: string, shape: number[], flags: { writable?: boolean; readable?: boolean } = {}, into = this.stateTensors) {
    checkTensorSize(dataType, shape);
    const tensor = await this.ctx.createTensor({ dataType, shape, writable: flags.writable ?? false, readable: flags.readable ?? false });
    into.push(tensor);
    return tensor;
  }
  private writable = (dataType: string, shape: number[]) => this.createTensor(dataType, shape, { writable: true });

  private async init(options: LoadOptions, progress: Progress) {
    const { pkg } = this, source = pkg.source;
    this.ctx = options.context ?? await (navigator as any).ml.createContext({ deviceType: options.device ?? 'npu' });
    const role = (r: ManifestFile['role']) => pkg.manifest.files.filter((f) => f.role === r);
    const ordered = [...role('embedding'), ...role('final_norm'), ...role('layer').sort((a, b) => (a.layer as number) - (b.layer as number))];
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
    const finalFile = role('final_norm')[0];
    this.finalGamma = Object.values(await uploadShard(finalFile, await prefetch.get(ordered.indexOf(finalFile))))[0];
    const layers = role('layer').sort((a, b) => (a.layer as number) - (b.layer as number));
    for (const shard of layers) {
      progress({ stage: 'weights', message: `layer ${(shard.layer as number) + 1}/${layers.length}`, loaded: shard.layer as number, total: layers.length });
      this.weights.push(await uploadShard(shard, await prefetch.get(ordered.indexOf(shard))));
      prefetch.release(ordered.indexOf(shard));
    }
    this.stats.weightsMs = performance.now() - weightsStart - this.stats.buildMs;
    progress({ stage: 'state', message: 'allocating the KV caches, the linear attention states and the activations' });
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
    const decode = table.decode[key] as unknown as QwenDecodeTable;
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
    expected = (this.groupSize > 1 ? new Set((decode.block_groups as Record<string, GemmaBlockGroup[]>)[String(this.groupSize)].map((e) => e.graph)).size : 0) + 1 + (decode.flush ? 1 : 0) + 2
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
    const flush = decode.flush ? await build(decode.flush, 'kv flush') : null;   // only the staged protocol has a flush graph
    this.decodeSet = { head: await build(decode.head, 'decode head'), blocks: this.groupSize > 1 ? new Map() : await blocks(decode.blocks, 'decode'), tail: await build(decode.tail, 'decode tail'), flush, groups };
    this.prefillSets = new Map();
    for (const size of this.chunkSizes) {
      const files = table.prefill[key][String(size)] as unknown as GraphTable & { blocks: Record<string, string> }, label = `prefill c${size}`;
      this.prefillSets.set(size, { head: await build(files.head, `${label} head`), blocks: await blocks(files.blocks, label), tail: await build(files.tail, `${label} tail`),
        act: null as any, sel: null, indices: null, validMask: null, convPerm: null });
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
    const table = this.embed;
    await this.buildGraphs(progress, { weight: new Uint8Array(table.weight.buffer, table.weight.byteOffset, table.weight.byteLength), scale: new Uint8Array(table.scale.buffer.slice(0)) });
    await this.allocateState();
    progress({ stage: 'ready' });
  }

  private releaseSession() {
    for (const t of this.stateTensors) t.destroy?.();
    for (const g of this.builtGraphs) g.destroy?.();
    this.stateTensors = []; this.builtGraphs = []; this.verifySets = new Map(); this.pending = null;
    this.kv.clear(); this.kvSpare.clear(); this.stg.clear(); this.stgSpare.clear(); this.state.clear(); this.stateSpare.clear();
    this.base = this.filled = this.position = this.pad = 0;
    this.cache.reset(); this.snapshots = new Map(); this.held.clear(); this.pool.clear();
  }

  /** Forget what the KV cache and the linear states hold: the next prompt is prefilled in full (a conversation was cleared, the page changed an option the cache depends on ...). */
  resetCache() { this.cache.reset(); this.releaseSnapshots(); }

  private async makeState(): Promise<LinearState> {
    const ld = this.pkg.plan.state as NonNullable<typeof this.pkg.plan.state>;
    return { conv: await this.writable('float16', [1, 3, ld.conv_channels]), rec: await this.writable('float16', [1, ld.v_heads, ld.k_dim, ld.v_dim]) };
  }

  /** state tensors in use: the current ones and their spares */
  private liveStates() { return new Set<LinearState>([...this.state.values(), ...this.stateSpare.values()]); }

  /** the snapshots of the last generation are not needed any more: their tensors (those not in use) go back to the pool */
  private releaseSnapshots() {
    const live = this.liveStates();
    for (const snap of this.snapshots.values()) for (const st of snap.values()) if (!live.has(st)) this.pool.add(st);
    this.snapshots = new Map(); this.held.clear();
  }

  /** free state tensors for the spares that a snapshot takes out of the rotation (two snapshots per generation, one set each) */
  private async ensurePool() {
    const need = 2 * this.state.size;
    while (this.pool.size < need) this.pool.add(await this.makeState());
  }

  /** keep the current state tensors as the snapshot of `position` without copying: they are never written again (a swap that would make one the spare takes a pool tensor instead, see swapState) */
  private freeze(snapshots: Map<number, Snapshot>, position: number) {
    if (snapshots.has(position)) return;
    const snap: Snapshot = new Map();
    for (const [layer, st] of this.state) { snap.set(layer, st); this.held.add(st); }
    snapshots.set(position, snap);
  }

  /** the swap of a linear layer after its dispatch: the spare is the tensor the next dispatch writes, which must not be a frozen one */
  private swapLinear(layer: number) {
    this.swap(this.state, this.stateSpare, layer);
    if (this.held.has(this.stateSpare.get(layer) as LinearState)) {
      const free = this.pool.values().next().value as LinearState | undefined;
      if (!free) throw new Error('internal error: no free state tensor for a spare (the pool is sized before every prefill)');
      this.pool.delete(free);
      this.stateSpare.set(layer, free);
    }
  }

  /** the family state at a cut: the current states when the cache is a prefix of the prompt (a continuation), else the snapshot at the largest position <= the common prefix (the linear states cannot be rolled back) */
  private reuseDecision(tokens: number[], runs: VisionRun[], reuse: boolean): { lcp: number; restore: Snapshot | null } {
    if (!reuse || this.style === 'tensorScatter') return { lcp: 0, restore: null };
    const lcp = this.cache.match(tokens, runs);
    if (!lcp || lcp === this.cache.tokens.length) return { lcp, restore: null };
    const usable = [...this.snapshots.keys()].filter((p) => p <= lcp);
    const at = usable.length ? Math.max(...usable) : 0;
    return { lcp: at, restore: at ? this.snapshots.get(at) as Snapshot : null };
  }

  /** make the KV caches hold exactly the first `lcp` tokens: rows >= lcp are stale (masked, overwritten by the prefill). Staged: the newest rows may still be in the staging buffer: flush it first. */
  private rollBack(lcp: number) {
    if (this.style === 'staged' && this.filled > 0 && lcp > this.base) this.flush();
    this.position = lcp;
  }

  /** the activation tensors of a chain of S rows; finalRows: the rows of the tail's output (prefill and decode: 1, the verify tail keeps all rows); readableLast: the last residual is read between prefill chunks */
  private async activations(S: number, columns: number, finalRows = 1, readableLast = true): Promise<Activations> {
    const s = this.pkg.model, N = this.N;
    const a: Activations = { hidden: await this.writable('float16', [1, S, s.hidden]), ropeCos: await this.writable('float16', [1, 1, S, s.head_dim]), ropeSin: await this.writable('float16', [1, 1, S, s.head_dim]),
      mask: await this.writable('float16', [1, 1, S, columns]), residuals: [], attentionOutputs: [], finalHidden: null };
    const readable = { readable: Qwen35LLM.debugReadback };
    for (let l = 0; l < N; l++) {
      a.residuals.push(await this.createTensor('float16', [1, S, s.hidden], l === N - 1 && readableLast ? { readable: true } : readable));   // the last one is read between prefill chunks of an abortable generation
      a.attentionOutputs.push(await this.createTensor('float16', [1, S, s.hidden]));
    }
    a.finalHidden = await this.createTensor('float16', [1, finalRows, s.hidden], readable);
    return a;
  }

  private async allocateState() {
    const s = this.pkg.model, { P, R, N } = this;
    const makeCache = async (rows: number): Promise<Cache> => {
      const shape = [1, s.num_kv_heads, rows, s.head_dim], zeros = newHalf(s.num_kv_heads * rows * s.head_dim);
      const c = { key: await this.writable('float16', shape), value: await this.writable('float16', shape) };
      this.ctx.writeTensor(c.key, zeros); this.ctx.writeTensor(c.value, zeros);
      return c;
    };
    const makeState = () => this.makeState();
    for (let l = 0; l < N; l++) {
      if (this.kinds[l] === 'linear_attention') { this.state.set(l, await makeState()); this.stateSpare.set(l, await makeState()); continue; }
      this.kv.set(l, await makeCache(P)); this.kvSpare.set(l, await makeCache(P));
      if (this.style === 'staged') { this.stg.set(l, await makeCache(R)); this.stgSpare.set(l, await makeCache(R)); }
    }
    const activations = (S: number, columns: number) => this.activations(S, columns);
    const pair = async (rows: number, columns: number): Promise<Selectors> => ({ keep: await this.writable('float16', [1, 1, rows, 1]), select: await this.writable('float16', [1, 1, rows, columns]) });
    const style = this.style;
    for (const [size, set] of this.prefillSets) {
      set.act = await activations(size, maskColumns(style, false, false, P, size));
      set.sel = style === 'staged' || style === 'onehot' ? await pair(P, size) : null;
      if (style === 'scatterND') set.indices = await this.writable('int32', [1, s.num_kv_heads, size, 3]);
      set.validMask = await this.writable('float16', [1, 1, size, 1]);
      set.convPerm = await this.writable('float16', [1, size + 3, size + 3]);
    }
    this.dec = await activations(1, maskColumns(style, false, true, P, R));
    this.decodeSel = style === 'staged' ? await pair(R, 1) : style === 'onehot' ? await pair(P, 1) : null;
    this.decodeIndices = style === 'scatterND' ? await this.writable('int32', [1, s.num_kv_heads, 1, 3]) : null;
    this.writeIndexTensor = style === 'tensorScatter' ? await this.writable(this.variant.scatter_index_type ?? 'int32', [1]) : null;
    this.flushSel = style === 'staged' ? await pair(P, R) : null;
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
  private pick(names: string[], layer: number) {
    const out: Record<string, ML> = {};
    for (const n of names) if (this.weights[layer][n] !== undefined) out[n] = this.weights[layer][n];
    return out;
  }
  private swap<T>(list: Map<number, T>, spare: Map<number, T>, layer: number) { const a = list.get(layer) as T; list.set(layer, spare.get(layer) as T); spare.set(layer, a); }

  /** One forward pass: HEAD, the BLOCKs and (last chunk / decode) TAIL + lm_head. size 0 = decode, else the chunk size of the prefill set. All host inputs of the phase are already written. */
  private enqueue(size: number, lastChunk: boolean) {
    const decode = size === 0, set = decode ? this.decodeSet : (this.prefillSets.get(size) as PrefillSet), a = decode ? this.dec : (set as PrefillSet).act;
    const plan = this.pkg.plan, N = this.N, attentionNames = plan.weights.attention as Record<string, string[]>, ffnNames = plan.weights.ffn;
    const stagedDecode = decode && this.style === 'staged';
    // the selectors of the protocol: staged decode = the staging selectors, scatterND = kv_indices, tensorScatter = kv_write_index, onehot (decode: the new row) / a prefill chunk = rows_to_keep / row_selector
    const sel = decode ? this.decodeSel : (set as PrefillSet).sel;
    const selectors: Record<string, ML> = this.style === 'tensorScatter' ? { kv_write_index: this.writeIndexTensor }
      : this.style === 'scatterND' ? { kv_indices: decode ? this.decodeIndices : (set as PrefillSet).indices }
        : stagedDecode ? { staging_rows_to_keep: (sel as Selectors).keep, staging_row_selector: (sel as Selectors).select } : { rows_to_keep: (sel as Selectors).keep, row_selector: (sel as Selectors).select };
    const controls = decode ? {} : { valid_mask: (set as PrefillSet).validMask, conv_perm: (set as PrefillSet).convPerm };
    const caches = stagedDecode ? this.stg : this.kv, spare = stagedDecode ? this.stgSpare : this.kvSpare;
    const dispatch = (graph: Built, inputs: Record<string, ML>, outputs: Record<string, ML>) => {
      const ins = this.bind(graph, inputs), outs = this.bind(graph, outputs, true);
      if (this.queue) this.queue.push({ label: graph.name, run: () => this.ctx.dispatch(graph.graph, ins, outs), sync: Object.values(outs).find((t: ML) => t.readable) });
      else this.ctx.dispatch(graph.graph, ins, outs);
    };
    // the inputs / outputs of the attention half of `layer`
    const attentionInputs = (layer: number) => {
      const kind = this.kinds[layer], names = attentionNames[kind];
      if (kind === 'linear_attention') {
        const st = this.state.get(layer) as LinearState;
        return { conv_state: st.conv, recurrent_state: st.rec, ...controls, ...this.pick(names, layer) };
      }
      return {
        rope_cos: a.ropeCos, rope_sin: a.ropeSin, attention_mask: a.mask, ...selectors,
        past_key: (this.kv.get(layer) as Cache).key, past_value: (this.kv.get(layer) as Cache).value,
        ...(stagedDecode ? { staging_key: (this.stg.get(layer) as Cache).key, staging_value: (this.stg.get(layer) as Cache).value } : {}),
        ...this.pick(names, layer),
      };
    };
    const stateOutputs = (layer: number) => {
      if (this.kinds[layer] === 'linear_attention') { const sp = this.stateSpare.get(layer) as LinearState; return { new_conv_state: sp.conv, new_recurrent_state: sp.rec }; }
      return { updated_key: (spare.get(layer) as Cache).key, updated_value: (spare.get(layer) as Cache).value };
    };
    const swapState = (layer: number) => { if (this.kinds[layer] === 'linear_attention') this.swapLinear(layer); else this.swap(caches, spare, layer); };

    dispatch(set.head, { hidden_states: a.hidden, ...attentionInputs(0) }, { residual: a.residuals[0], attention_output: a.attentionOutputs[0], ...stateOutputs(0) });
    swapState(0);
    // BLOCK i: feed-forward half of layer i + attention half of layer i + 1
    if (decode && this.groupSize > 1) {
      // a block group (decode only): BLOCKs first .. first + blocks - 1 in one dispatch; the inputs are bound by name: b<j>_<name> = block j's weight / state / cache, the rest is shared
      const shared: Record<string, ML> = { rope_cos: a.ropeCos, rope_sin: a.ropeSin, attention_mask: a.mask, ...selectors };   // the controls and selectors are inputs of the group graph, shared by its full attention blocks
      for (const { first, blocks, built } of this.decodeSet.groups) {
        const inputs: Record<string, ML> = { residual: a.residuals[first], attention_output: a.attentionOutputs[first] };
        const outputs: Record<string, ML> = { next_residual: a.residuals[first + blocks], next_attention_output: a.attentionOutputs[first + blocks] };
        for (let j = 0; j < blocks; j++) {
          const layer = first + j + 1, own = { ...this.pick(ffnNames, first + j), ...attentionInputs(layer) };
          for (const [name, tensor] of Object.entries(own)) { if (!(name in shared)) inputs[`b${j}_${name}`] = tensor; }
          for (const [name, tensor] of Object.entries(stateOutputs(layer))) outputs[`b${j}_${name}`] = tensor;
        }
        for (const name of built.inputs) if (name in shared) inputs[name] = shared[name];
        dispatch(built, inputs, outputs);
        for (let j = 0; j < blocks; j++) swapState(first + j + 1);
      }
    } else {
      for (let layer = 0; layer < N - 1; layer++) {
        dispatch(set.blocks.get(this.kinds[layer + 1]) as Built, { residual: a.residuals[layer], attention_output: a.attentionOutputs[layer], ...this.pick(ffnNames, layer), ...attentionInputs(layer + 1) },
          { next_residual: a.residuals[layer + 1], next_attention_output: a.attentionOutputs[layer + 1], ...stateOutputs(layer + 1) });
        swapState(layer + 1);
      }
    }
    if (!lastChunk) return;
    dispatch(set.tail, { residual: a.residuals[N - 1], attention_output: a.attentionOutputs[N - 1], ...this.pick(ffnNames, N - 1), final_norm_gamma: this.finalGamma }, { final_hidden_states: a.finalHidden });
    dispatch(this.lmHead, { final_hidden_states: a.finalHidden, ...this.lmTable?.tensors }, { logits: this.logitsTensor });
  }

  // ------------------------------------------------------------------------------------------------------------------------------- host side
  /** a picture -> the patches of the image tower (the grid preset is chosen automatically from its size and `detail`, canvas resize, normalise, patchify); needs LoadOptions.vision */
  prepareImage(image: { width: number; height: number }, grid?: Grid, detail?: Detail): PreparedImage {
    if (!this.vision) throw new Error('this model was loaded without the image tower: pass { vision: true } to load()');
    return this.vision.prepare(image, grid, detail);
  }

  /** the (already sampled and decoded) frames of a video -> the patches of its temporal groups for the image tower, one preset for the whole video (chosen from the first frame and `detail`, or `grid`);
   *  `fps` and `frameIndices` give the time stamps of the groups. Needs LoadOptions.vision. See PreparedVideo / videoBudget for what it costs in prompt tokens. */
  prepareVideo(frames: { width: number; height: number }[], options: { fps: number; frameIndices?: number[]; grid?: Grid; detail?: Detail }): PreparedVideo {
    if (!this.vision) throw new Error('this model was loaded without the image tower: pass { vision: true } to load()');
    return this.vision.prepareVideo(frames, options);
  }

  /** the text a video takes in the prompt: per temporal group "<t seconds>", <|vision_start|>, the group's <|video_pad|> tokens, <|vision_end|> (put it into the user turn: Turn.videos) */
  videoPrompt(video: PreparedVideo): string {
    this.visionLayout(true);
    return (this.vision as VisionTower).videoPrompt(video);
  }

  /** the prompt with its <|image_pad|> tokens expanded for these images */
  expandPrompt(tokens: number[], images: PreparedImage[]): number[] {
    return expandImageTokens(this.visionLayout(), tokens, images.map((i) => i.grid));
  }

  private visionLayout(video = false) {
    const v = this.pkg.model.vision;
    if (!v) throw new Error('this package has no image tower');
    if (video && v.video_token_id === undefined) throw new Error('this package was compiled before video input (model.json has no vision.video_token_id): run `m2w refresh-vision`');
    return { image_token_id: v.image_token_id, merge_size: v.merge_size, video_token_id: v.video_token_id, video_prompt: v.video_prompt };
  }

  private embedRow(token: number, out: Half, offset: number) {
    const hidden = this.pkg.model.hidden, start = token * hidden, scale = this.embed.scale[token] * (this.pkg.model.embed_scale ?? 1);
    for (let i = 0; i < hidden; i++) out[offset + i] = this.embed.weight[start + i] * scale;
  }

  private writeRope(tables: ReturnType<typeof ropeTables>, a: Activations) {
    const type = layerTypesOf(this.pkg.model)[0];
    this.ctx.writeTensor(a.ropeCos, tables[type].cos); this.ctx.writeTensor(a.ropeSin, tables[type].sin);
  }
  private async readLogits(): Promise<Half> {
    await this.ctx.readTensor(this.logitsTensor, this.logits);
    return this.logits;
  }

  /** a new prompt starts with zero conv / recurrent states in every linear attention layer */
  private resetStates() {
    const ld = this.pkg.plan.state as NonNullable<typeof this.pkg.plan.state>, conv = newHalf(3 * ld.conv_channels), rec = newHalf(ld.v_heads * ld.k_dim * ld.v_dim);
    for (const st of this.state.values()) { this.ctx.writeTensor(st.conv, conv); this.ctx.writeTensor(st.rec, rec); }
  }

  planFor(tokenCount: number): number[] { return planPrefill(this.chunkSizes, tokenCount, this.fixedTokens); }

  /** stepwise debugging: run the collected dispatches one by one, waiting for each (so that a crash / lost context names the graph that caused it) */
  private async flushQueue() {
    const queue = this.queue as NonNullable<typeof this.queue>;
    this.queue = [];
    const scratch = new Map<ML, Half>();
    for (const [i, entry] of queue.entries()) {
      await this.onDispatch?.(`${i + 1}/${queue.length} ${entry.label}`);
      entry.run();
      const t = entry.sync;
      if (t) { if (!scratch.has(t)) scratch.set(t, newHalf(t.shape.reduce((x: number, y: number) => x * y, 1))); await this.ctx.readTensor(t, scratch.get(t)); }
    }
  }

  /** Debugging: prefill `tokens`, then one decode step with `decodeToken` (not sampled), reading back after each of the two the hidden state that enters every layer (and the final hidden state).
   *  -> per phase an array of N + 1 float16 arrays ([rows * hidden]: all rows of the last prefill chunk, left-padded, | the one row of the decode step) and the logits. Needs Qwen35LLM.debugReadback. */
  async debugTrace(tokens: number[], decodeToken: number, options: { stepwise?: boolean; onDispatch?: (label: string) => void | Promise<void> } = {}) {
    if (!Qwen35LLM.debugReadback) throw new Error('set Qwen35LLM.debugReadback = true before loading the model');
    if (options.stepwise) { this.queue = []; this.onDispatch = options.onDispatch ?? null; }
    try {
      return await this.debugTraceRun(tokens, decodeToken);
    } finally { this.queue = null; this.onDispatch = null; }
  }

  private async debugTraceRun(tokens: number[], decodeToken: number) {
    const readAll = async (a: Activations) => {
      const out: Half[] = [];
      for (const t of [...a.residuals, a.finalHidden]) { const h = newHalf(t.shape.reduce((x: number, y: number) => x * y, 1)); await this.ctx.readTensor(t, h); out.push(h); }
      return out;
    };
    const plan = this.planFor(tokens.length), last = this.prefillSets.get(plan[plan.length - 1]) as PrefillSet;
    const prefillLogits = (await this.prefill(tokens, [], undefined, undefined, [], false)).slice();   // the whole prompt: the trace needs every chunk
    const prefill = await readAll(last.act);
    const decodeLogits = (await this.step(decodeToken)).slice();
    return { plan, prefill, prefillLogits, decode: await readAll(this.dec), decodeLogits };
  }

  /** No row left for the next decode step (tensorScatter: the padding rows in front of the prompt are used too). */
  private get cacheFull() { return this.position + (this.style === 'tensorScatter' ? this.pad : 0) >= this.P; }
  private writeIndex(row: number) {
    this.ctx.writeTensor(this.writeIndexTensor, this.variant.scatter_index_type === 'int64' ? BigInt64Array.of(BigInt(row)) : Int32Array.of(row));
  }

  // ------------------------------------------------------------------------------------------------------------------------------- generation
  /** returns the logits of the last prompt token (null: `signal` was aborted before or between the chunks, or between two image encodes) */
  private async prefill(tokens: number[], images: PreparedImage[] = [], signal?: AbortSignal, onProgress?: Progress, videos: PreparedVideo[] = [], reuse = true): Promise<Half | null> {
    const s = this.pkg.model, { P } = this;
    this.pending = null;   // a verify pass that was not committed is dropped
    let positions: [Int32Array, Int32Array, Int32Array] | null = null, ropeDelta = 0, imageRows: Map<number, Half> | null = null, visionMs = 0;
    let runs: VisionRun[] = [], reuseAt: { lcp: number; restore: Snapshot | null } | null = null;
    if (images.length || videos.length) {
      if (!this.vision) throw new Error('this model was loaded without the image tower: pass { vision: true } to load()');
      const layout = this.visionLayout(videos.length > 0), imageGrids = images.map((i) => i.grid);
      const groups = videos.flatMap((v, vi) => videoKeys(v).map((key, g) => ({ video: v, index: vi, g, key, patches: v.groups[g] })));
      tokens = expandImageTokens(layout, tokens, imageGrids);
      const videoTokens = videos.reduce((x, v) => x + v.tokens, 0);
      if (videos.length && tokens.length >= P) {   // the budget: say what the video takes before the tower runs
        throw new Error(`the prompt has ${tokens.length} tokens (${videos.length > 1 ? `${videos.length} videos: ` : 'the video: '}${groups.length} temporal groups x ${videos[0].tokensPerGroup} vision tokens = ${videoTokens}, plus the text around each group) `
          + `but the KV cache holds ${P}: use fewer frames, a smaller grid (lower detail), or load the package with a larger max length`);
      }
      const ordered = orderedGrids(layout, tokens, imageGrids, groups.map((g) => g.video.grid));
      ({ positions, ropeDelta } = mropePositions(layout, tokens, ordered));
      runs = visionRuns(tokens, layout.image_token_id, layout.video_token_id, { image: images.map(imageKey), video: groups.map((g) => g.key) });
      reuseAt = this.reuseDecision(tokens, runs, reuse);
      const lcp = reuseAt.lcp, started = performance.now(), hidden = s.hidden, rows = new Map<number, Half>();
      // the tower runs for the pictures / groups that have a token past the reused prefix; their rows are used from there on
      const needed = runs.filter((r) => r.start + r.length > lcp), encodeGroups = needed.filter((r) => r.kind === 'video');
      for (const run of needed) {
        const pixels = run.kind === 'image' ? images[run.index].patches : groups[run.index].patches;
        if (!pixels) throw new Error(`${run.kind === 'image' ? `picture ${run.index + 1}` : `group ${groups[run.index].g + 1} of video ${groups[run.index].index + 1}`} has no pixel data (withoutPixels) but its tokens are not in the KV cache (${lcp} tokens are reused, it starts at token ${run.start}): pass its pixels`);
      }
      let buildMs = 0, done = 0;
      if (encodeGroups.length) onProgress?.({ stage: 'video', message: `video ${groups[encodeGroups[0].index].index + 1} of ${videos.length}: group 0 of ${videos[groups[encodeGroups[0].index].index].groups.length}`, loaded: 0, total: encodeGroups.length });
      for (const run of needed) {   // in prompt order; a group runs on the preset of its video, once
        let embeds: Half;
        if (run.kind === 'image') embeds = await this.vision.encode(images[run.index]);
        else {
          const group = groups[run.index];
          embeds = await this.vision.encode({ patches: group.patches, grid: group.video.grid, tokens: group.video.tokensPerGroup, width: group.video.width, height: group.video.height });
        }
        buildMs += this.vision.lastEncode.buildMs;
        for (let r = 0; r < embeds.length / hidden; r++) rows.set(run.start + r, embeds.subarray(r * hidden, (r + 1) * hidden));
        if (run.kind === 'video') {
          const group = groups[run.index];
          onProgress?.({ stage: 'video', message: `video ${group.index + 1} of ${videos.length}: group ${group.g + 1} of ${group.video.groups.length}`, loaded: ++done, total: encodeGroups.length });
        }
        if (signal?.aborted) return null;
      }
      imageRows = rows; visionMs = performance.now() - started - buildMs;
      this.stats.imageTokens = images.reduce((x, i) => x + i.tokens, 0); this.stats.videoTokens = videoTokens; this.stats.videoGroups = groups.length;
      this.stats.visionMs = visionMs; this.stats.visionBuildMs = buildMs;
    }
    const n = tokens.length;
    if (n === 0) throw new Error('empty prompt');
    this.stats.promptTokens = n;
    const { lcp, restore } = reuseAt ?? this.reuseDecision(tokens, runs, reuse), m = n - lcp;   // m: the tokens to prefill
    const plan = this.planFor(m);
    const rowsOfChunks = plan.reduce((x, y) => x + y, 0);
    if (n >= P || (this.style === 'tensorScatter' && rowsOfChunks > P)) throw new Error(`the prompt has ${n} tokens (${rowsOfChunks} rows of chunks) but the KV cache holds ${P}: load the package with a larger max length`);
    this.stats.prefillPlan = plan;
    this.reuseInfo = { cached: this.cache.tokens.length, reused: lcp, prefilled: m };
    // the caches and the linear states at the cut: a continuation keeps both, an edit / regenerate restores the states of a snapshot and rolls the KV position back, anything else starts from nothing
    if (lcp) { if (restore) this.restoreStates(restore); this.rollBack(lcp); this.releaseSnapshots(); }
    else { this.releaseSnapshots(); this.cache.reset(); this.resetStates(); }
    const reusable = reuse && this.style !== 'tensorScatter', snapshots = new Map<number, Snapshot>();
    this.snapshots = snapshots;   // owned by the instance from the start: a prefill that throws (resetCache in generate) hands the frozen tensors back to the pool
    if (reusable) await this.ensurePool();
    const padTotal = promptPadding(this.style, plan, n);
    let start = lcp;
    const stopped = () => {   // the finished chunks stay in the cache and in the states
      this.snapshots = snapshots;
      if (this.style === 'tensorScatter' || start === 0) { this.cache.reset(); this.releaseSnapshots(); } else { this.cache.commit(tokens.slice(0, start), runs); this.base = start; this.filled = 0; this.position = start; }
      return null;
    };
    if (reusable && lcp > 0) this.freeze(snapshots, lcp);   // the start of the suffix: editing the last message resumes from it
    for (let index = 0; index < plan.length; index++) {
      if (signal?.aborted) return stopped();
      if (reusable && index > 0 && index === plan.length - 1) this.freeze(snapshots, start);   // before the last chunk: regenerating the same prompt resumes from it and prefills one chunk
      const C = plan[index], last = index === plan.length - 1, set = this.prefillSets.get(C) as PrefillSet, a = set.act;
      const host = prefillHost(s, this.style, P, C, start, n, padTotal, s.num_kv_heads), { valid, pad, first } = host;   // the pad rows are in front of the chunk (the last chunk; tensorScatter: the first chunk(s) of the prompt)
      const hidden = newHalf(C * s.hidden);
      for (let i = 0; i < valid; i++) {
        const row = imageRows?.get(first + i);
        if (row) hidden.set(row, (pad + i) * s.hidden); else this.embedRow(tokens[first + i], hidden, (pad + i) * s.hidden);
      }
      this.ctx.writeTensor(a.hidden, hidden);
      this.writeRope(positions ? ropeTablesMrope(s as LayoutSpec & { mrope: { section: number[] } }, positions.map((p) => p.subarray(first, first + valid)), C, pad)
        : ropeTables(s, Array.from({ length: valid }, (_, i) => first + i), C, pad), a);
      this.ctx.writeTensor(a.mask, host.masks[layerTypesOf(s)[0]]);
      if (host.selectors && set.sel) { this.ctx.writeTensor(set.sel.keep, host.selectors.rowsToKeep); this.ctx.writeTensor(set.sel.select, host.selectors.rowSelector); }
      if (host.indices) this.ctx.writeTensor(set.indices, host.indices);
      if (host.writeIndex !== undefined) this.writeIndex(host.writeIndex);
      const { validMask, convPerm } = linearPrefillControls(C, valid);
      this.ctx.writeTensor(set.validMask, validMask); this.ctx.writeTensor(set.convPerm, convPerm);
      this.enqueue(C, last);
      start += this.style === 'tensorScatter' ? C : valid;
      if (this.queue) await this.flushQueue();
      if (signal && !last) {   // abortable: wait for the device to finish this chunk (read back its last residual), then look at the signal; without a signal the chunks stay queued back to back
        await this.ctx.readTensor(a.residuals[this.N - 1], newHalf(C * s.hidden));
        if (signal.aborted) return stopped();
      }
      onProgress?.({ stage: 'prefill', loaded: index + 1, total: plan.length });
    }
    this.snapshots = snapshots;
    this.base = n; this.filled = 0; this.position = n; this.ropeDelta = ropeDelta; this.pad = padTotal;
    this.cache.commit(tokens, runs);
    return this.readLogits();
  }

  /** the linear states become those of a snapshot (the tensors that were current go back to the pool unless a snapshot still holds them) */
  private restoreStates(snapshot: Snapshot) {
    for (const [layer, st] of snapshot) {
      const current = this.state.get(layer) as LinearState;
      if (current === st) continue;
      this.state.set(layer, st);
      if (!this.held.has(current)) this.pool.add(current);
    }
  }

  /** move the staging rows into the main caches: all R of them, or (speculative decoding) only the first `count` valid ones */
  private flush(count = this.R) {
    const flushSel = this.flushSel as Selectors, { rowsToKeep, rowSelector } = flushSelectors(this.P, this.R, this.base, false, count);
    this.ctx.writeTensor(flushSel.keep, rowsToKeep); this.ctx.writeTensor(flushSel.select, rowSelector);
    const g = this.decodeSet.flush as Built;
    for (const layer of this.kv.keys()) {
      const main = this.kv.get(layer) as Cache, staging = this.stg.get(layer) as Cache;
      this.ctx.dispatch(g.graph, this.bind(g, { past_key: main.key, past_value: main.value, new_key: staging.key, new_value: staging.value, rows_to_keep: flushSel.keep, row_selector: flushSel.select }),
        this.bind(g, { updated_key: (this.kvSpare.get(layer) as Cache).key, updated_value: (this.kvSpare.get(layer) as Cache).value }, true));
      this.swap(this.kv, this.kvSpare, layer);
    }
    this.base += count; this.filled = 0;
  }

  private async step(token: number): Promise<Half> {
    const s = this.pkg.model, { P, R } = this;
    if (this.cacheFull) throw new Error('the KV cache is full');
    this.pending = null;
    let flushMs = 0;
    if (this.style === 'staged' && this.filled === R) { const f = performance.now(); this.flush(); flushMs = performance.now() - f; this.stats.flushes++; }
    const t0 = performance.now();
    const pos = this.position, a = this.dec, hidden = newHalf(s.hidden);
    this.embedRow(token, hidden, 0);
    this.ctx.writeTensor(a.hidden, hidden);
    this.writeRope(ropeTables(s, [pos + this.ropeDelta], 1, 0), a);   // after an image the rope position is shifted by ropeDelta; the cache rows and masks use the sequence index
    const type = layerTypesOf(s)[0];
    if (this.style === 'staged') {
      this.ctx.writeTensor(a.mask, decodeMasks(s, P, R, pos, this.base, this.filled)[type]);
      const { rowsToKeep, rowSelector } = decodeSelectors(R, this.filled);
      this.ctx.writeTensor((this.decodeSel as Selectors).keep, rowsToKeep); this.ctx.writeTensor((this.decodeSel as Selectors).select, rowSelector);
    } else {
      const host = decodeHost(s, this.style, P, pos, this.pad, s.num_kv_heads);
      this.ctx.writeTensor(a.mask, host.masks[type]);
      if (host.selectors) { this.ctx.writeTensor((this.decodeSel as Selectors).keep, host.selectors.rowsToKeep); this.ctx.writeTensor((this.decodeSel as Selectors).select, host.selectors.rowSelector); }
      if (host.indices) this.ctx.writeTensor(this.decodeIndices, host.indices);
      if (host.writeIndex !== undefined) this.writeIndex(host.writeIndex);
    }
    const t1 = performance.now();
    this.enqueue(0, true);
    this.cache.feed(token);   // the cache holds the token now (the one sampled last is fed by the next step)
    if (this.queue) await this.flushQueue();
    const t2 = performance.now();
    this.filled++; this.position++;
    const logits = await this.readLogits();
    this.lastStep = { hostMs: t1 - t0, enqueueMs: t2 - t1 + flushMs, waitMs: performance.now() - t2 };
    return logits;
  }

  // ------------------------------------------------------------------------------------------------------------------------------- speculative decoding
  /** Can this session run speculative decoding (generate option `speculative`)? rows = the verify row counts it can use; reason says why not (a page greys the option out with it). Needs verify graphs
   *  (plan.speculative, m2w rebuild-graphs --spec-verify 4 8) of this variant and max length, the staged KV protocol, no ring caches, and a staging buffer of at least the row count. */
  speculativeSupport(): SpeculativeSupport {
    const plan = this.pkg.plan;
    if (!plan.speculative) return { supported: false, rows: [], reason: 'this package has no verify graphs (m2w rebuild-graphs --spec-verify 4 8)' };
    if (this.style !== 'staged') return { supported: false, rows: [], reason: `speculative decoding needs the staged KV protocol (this session runs ${this.style})` };
    if (ringOf(plan) > 0) return { supported: false, rows: [], reason: 'speculative decoding is not available with sliding window caches' };
    const table = (plan.graphs[this.variant.id].verify?.[String(this.maxLength)] ?? {}) as Record<string, Partial<Qwen35VerifyGraphs>>, kinds = [...new Set(this.kinds.slice(1))];
    const rows = Object.entries(table).filter(([, f]) => !!f.head && !!f.tail && !!f.lm_head && !!f.blocks && kinds.every((k) => !!(f.blocks as Record<string, string>)[k])).map(([r]) => +r).filter((r) => r <= this.R).sort((a, b) => a - b);
    if (!rows.length) return { supported: false, rows: [], reason: `variant ${this.variant.id} has no verify graphs at max length ${this.maxLength} (they exist for staged variants with at least ${Math.max(...plan.speculative.verify_rows)} staging rows)` };
    return { supported: true, rows };
  }

  /** Build the verify graphs of `rows` rows (HEAD, one block graph per attention kind, TAIL with all rows, the lm_head of `rows` rows) and allocate what a pass needs (activations, selectors, controls, logits). Every graph build is
   *  timed (set.graphs: name + ms; the allocation too); progress { stage: 'speculative', message, loaded, total } after every step. The lm_head bakes its own copy of the embedding table (not with the session option lmHead 'input': it binds the shared table tensors): this is why the set is built on first
   *  use only. concurrency > 1 builds that many graphs at the same time (default 1). A failed or aborted build leaves nothing behind. */
  private async buildVerify(rows: number, o: { concurrency?: number; progress?: Progress; signal?: AbortSignal } = {}): Promise<VerifySet> {
    const files = (this.pkg.plan.graphs[this.variant.id].verify as Record<string, Record<string, Qwen35VerifyGraphs>>)[String(this.maxLength)][String(rows)], started = performance.now();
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
      const s = this.pkg.model, { P, R } = this, C = rows, allocStart = performance.now();
      const act = await this.activations(C, P + R, C, false);   // staged: the mask columns are the main cache + the staging buffer
      const sel = { keep: await this.writable('float16', [1, 1, R, 1]), select: await this.writable('float16', [1, 1, R, C]) };
      const validMask = await this.writable('float16', [1, 1, C, 1]), convSelect = await this.writable('float16', [1, 3, C + 3, 1]);
      const logits = await this.createTensor('float16', [1, C, s.vocab_padded], { readable: true });
      const scratch = { residual: await this.createTensor('float16', [1, C, s.hidden]), attention: await this.createTensor('float16', [1, C, s.hidden]) };
      log.push({ name: `verify c${rows} tensors`, ms: performance.now() - allocStart });
      done++; report('allocated the activations of a verify pass');
      const buildMs = performance.now() - started, get = (key: string) => built.get(key) as Built;
      const set: VerifySet = { rows, head: get('head'), blocks: new Map(kinds.map((k) => [k, get(`block ${k}`)] as [string, Built])), tail: get('tail'), lmHead: get('lm_head'), lmInput, act, sel, validMask, convSelect, logits, scratch,
        host: newHalf(C * s.vocab_padded), hidden: newHalf(C * s.hidden), buildMs, graphs: log };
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
   *  exists is reused (cached: true, nothing built). Not supported (no verify graphs, not the staged protocol): { supported: false, reason }, nothing happens. Progress: { stage: 'speculative', message, loaded, total }
   *  after every step. Rejects with the abort reason when `signal` fires (nothing is left behind). The weights, the KV cache and the linear states are not touched; reconfigure() releases the graphs.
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
  private async resolveSpeculative(option: SpeculativeOptions | undefined, progress?: Progress, signal?: AbortSignal): Promise<{ set: VerifySet; ngram: number; rerun: RerunMode; built: { buildMs: number; graphs: { name: string; ms: number }[] } | null } | { note: string } | null> {
    if (!option) return null;
    const support = this.speculativeSupport();
    if (!support.supported) { console.info(`[speculative decoding] ignored: ${support.reason}`); return { note: support.reason as string }; }
    const rows = pickVerifyRows(support.rows, option.rows ?? DEFAULT_SPECULATIVE_ROWS) as number, ngram = Math.max(1, Math.floor(option.ngram ?? DEFAULT_SPECULATIVE_NGRAM)), known = this.verifySets.get(rows);
    const wanted = option.rerun, rerun: RerunMode = wanted === 'full' ? 'full' : 'linear';   // default 'linear' (option (a')); 'full' (option (a)) only when asked for
    if (wanted !== undefined && wanted !== 'full' && wanted !== 'linear') console.info(`[speculative decoding] unknown rerun mode '${String(wanted)}': using 'linear'`);
    if (known) return { set: known, ngram, rerun, built: null };
    const set = await this.buildVerify(rows, { concurrency: option.buildConcurrency, progress, signal });
    return { set, ngram, rerun, built: { buildMs: set.buildMs, graphs: set.graphs } };
  }

  /** The token ids a draft must never contain (and an n-gram of the history must not contain): the placeholders of pictures and videos. A prompt with images holds runs of the same pad id (a run matches itself and its
   *  draft is always rejected), and the start / end markers around a run would be copied from one picture to the next. Their rows are not text: the index of the text does not know what the picture shows. */
  private placeholders(): Set<number> {
    const v = this.pkg.model.vision;
    return new Set([v?.image_token_id, v?.video_token_id, v?.vision_start_token_id, v?.vision_end_token_id].filter((t): t is number => typeof t === 'number'));
  }

  /** One verify pass dispatch chain (decode with C-row activations): HEAD, one block per layer with the graph of its kind, and (mode 'pass') TAIL + lm_head, N + 2 dispatches in all. The Gated DeltaNet layers READ the
   *  current states and WRITE the spare ones: NOT swapped here (commitVerify swaps them once per round, after the re-run if there is one); the full attention layers write their staging buffer into its spare and swap it
   *  as a decode step does (a re-run of the pass reads the staging buffer the pass wrote: the rows of the accepted part are the same values again).
   *  mode 'full' = the re-run of option (a): HEAD + every block again (no TAIL, no lm_head), N dispatches.
   *  mode 'linear' = the re-run of option (a'): ONLY HEAD and the blocks whose attention half is a Gated DeltaNet layer (the only layers whose state depends on how many rows are valid); a block reads the residual /
   *  attention_output the FIRST pass wrote for it (act.residuals[layer] / attentionOutputs[layer]: per-layer tensors, so they are still there; the rows below the kept count are right whatever was valid in the
   *  pass), the old states, the controls of the kept rows, and writes the spare states again; its other outputs go to the scratch pair so that no saved input is ever overwritten. No full attention block runs
   *  (the staging rows of the pass stay as they are: the rows of the kept part are right, the rest is masked and overwritten later). Returns the number of dispatches. */
  private enqueueVerify(set: VerifySet, mode: 'pass' | RerunMode): number {
    const a = set.act, N = this.N, plan = this.pkg.plan, attentionNames = plan.weights.attention as Record<string, string[]>, ffnNames = plan.weights.ffn;
    const selectors = { staging_rows_to_keep: set.sel.keep, staging_row_selector: set.sel.select }, controls = { valid_mask: set.validMask, conv_select: set.convSelect };
    let dispatched = 0;
    const dispatch = (graph: Built, inputs: Record<string, ML>, outputs: Record<string, ML>) => { this.ctx.dispatch(graph.graph, this.bind(graph, inputs), this.bind(graph, outputs, true)); dispatched++; };
    const linearOnly = mode === 'linear', scratch = set.scratch;
    const attentionInputs = (layer: number) => {
      const kind = this.kinds[layer], names = attentionNames[kind];
      if (kind === 'linear_attention') { const st = this.state.get(layer) as LinearState; return { conv_state: st.conv, recurrent_state: st.rec, ...controls, ...this.pick(names, layer) }; }
      return {
        rope_cos: a.ropeCos, rope_sin: a.ropeSin, attention_mask: a.mask, ...selectors,
        past_key: (this.kv.get(layer) as Cache).key, past_value: (this.kv.get(layer) as Cache).value, staging_key: (this.stg.get(layer) as Cache).key, staging_value: (this.stg.get(layer) as Cache).value,
        ...this.pick(names, layer),
      };
    };
    const stateOutputs = (layer: number) => {
      if (this.kinds[layer] === 'linear_attention') { const sp = this.stateSpare.get(layer) as LinearState; return { new_conv_state: sp.conv, new_recurrent_state: sp.rec }; }
      return { updated_key: (this.stgSpare.get(layer) as Cache).key, updated_value: (this.stgSpare.get(layer) as Cache).value };
    };
    const afterwards = (layer: number) => { if (this.kinds[layer] !== 'linear_attention') this.swap(this.stg, this.stgSpare, layer); };
    if (!linearOnly || this.kinds[0] === 'linear_attention') {
      dispatch(set.head, { hidden_states: a.hidden, ...attentionInputs(0) }, { residual: linearOnly ? scratch.residual : a.residuals[0], attention_output: linearOnly ? scratch.attention : a.attentionOutputs[0], ...stateOutputs(0) });
      afterwards(0);
    }
    for (let layer = 0; layer < N - 1; layer++) {
      if (linearOnly && this.kinds[layer + 1] !== 'linear_attention') continue;   // (a'): the full attention layers keep what the first pass wrote
      dispatch(set.blocks.get(this.kinds[layer + 1]) as Built, { residual: a.residuals[layer], attention_output: a.attentionOutputs[layer], ...this.pick(ffnNames, layer), ...attentionInputs(layer + 1) },
        { next_residual: linearOnly ? scratch.residual : a.residuals[layer + 1], next_attention_output: linearOnly ? scratch.attention : a.attentionOutputs[layer + 1], ...stateOutputs(layer + 1) });
      afterwards(layer + 1);
    }
    if (mode !== 'pass') return dispatched;
    dispatch(set.tail, { residual: a.residuals[N - 1], attention_output: a.attentionOutputs[N - 1], ...this.pick(ffnNames, N - 1), final_norm_gamma: this.finalGamma }, { final_hidden_states: a.finalHidden });
    dispatch(set.lmHead, { final_hidden_states: a.finalHidden, ...(set.lmInput ? this.lmTable?.tensors : {}) }, { logits: set.logits });
    return dispatched;
  }

  /** One verify pass: the rows [token] + draft (the unused rows of the graph repeat the last real row and are not valid: valid_mask 0) through the verify graphs in ONE chain over the main cache and the staging buffer; returns
   *  the logits of all rows (row i at i * vocab_padded: the distribution after the i-th row). The rows are in the staging buffer afterwards, the new linear states in the SPARE state tensors, but NOTHING is committed:
   *  commitVerify() keeps the accepted rows. The rope position of row i is decode's (position + the rope delta of picture / video positions + i). A staging buffer that has no room for the rows is flushed first, only its filled rows.
   *  `rerun` says how commitVerify() would run the pass again (see enqueueVerify): the inputs of every linear block are kept in either case (they are per-layer tensors, nothing is copied). */
  private async verifyPass(set: VerifySet, token: number, draft: number[], rerun: RerunMode = 'linear'): Promise<Half> {
    const s = this.pkg.model, { P, R } = this, C = set.rows, a = set.act, ctx = this.ctx, valid = 1 + draft.length, hidden = s.hidden;
    if (valid > C) throw new Error(`a verify pass of ${valid} rows does not fit the verify graphs of ${C} rows`);
    if (this.position + valid > P) throw new Error('the KV cache has no room for the verify pass');
    let flushMs = 0;
    if (this.filled + valid > R) { const f = performance.now(); this.flush(this.filled); flushMs = performance.now() - f; this.stats.flushes++; }
    const t0 = performance.now(), tokens = [token, ...draft];
    tokens.forEach((t, i) => this.embedRow(t, set.hidden, i * hidden));
    for (let i = valid; i < C; i++) set.hidden.copyWithin(i * hidden, (valid - 1) * hidden, valid * hidden);
    ctx.writeTensor(a.hidden, set.hidden);
    this.writeRope(verifyRopeTables(s, this.position + this.ropeDelta, valid, C), a);   // decode's positions: the sequence index + the rope delta; the cache rows / masks use the sequence index
    ctx.writeTensor(a.mask, verifyMasks(s, P, R, C, this.base, this.filled, valid)[layerTypesOf(s)[0]]);
    const { rowsToKeep, rowSelector } = verifySelectors(R, C, this.filled, valid);
    ctx.writeTensor(set.sel.keep, rowsToKeep); ctx.writeTensor(set.sel.select, rowSelector);
    const { validMask, convSelect } = verifyControls(C, valid);
    ctx.writeTensor(set.validMask, validMask); ctx.writeTensor(set.convSelect, convSelect);
    const t1 = performance.now();
    this.enqueueVerify(set, 'pass');
    this.pending = { set, valid, rerun };
    const t2 = performance.now();
    await ctx.readTensor(set.logits, set.host);
    this.lastStep = { hostMs: t1 - t0, enqueueMs: t2 - t1 + flushMs, waitMs: performance.now() - t2 };
    return set.host;
  }

  /** After a verify pass: the first fed.length rows (the pending token and the accepted draft tokens) are really in the sequence. All the rows that were fed: the spare states become the states (swap). Fewer: the pass
   *  states are those after ALL its rows, so the pass runs again from the unchanged states with only the first fed.length rows valid, then its states are swapped in (stats.specReruns; stats.specRerunDispatches counts
   *  the dispatches of the re-runs). Mode 'full' (option (a)): the SAME pass again, HEAD + every block, the inputs are still on the device. Mode 'linear' (option (a')): only HEAD and the blocks of the Gated DeltaNet
   *  layers, each from the inputs the first pass produced for it (see enqueueVerify). The staging rows, `filled`, `position` and the prompt cache advance by fed.length, as decode steps would. The snapshots of KV
   *  reuse are not touched (they are frozen during the prefill). */
  private commitVerify(fed: number[]) {
    const pass = this.pending, n = fed.length;
    if (!pass) throw new Error('commitVerify() without a verify pass');
    if (n < 1 || n > pass.valid) throw new Error(`cannot commit ${n} rows of a pass of ${pass.valid} rows`);
    if (n < pass.valid) {
      const t = performance.now(), { validMask, convSelect } = verifyControls(pass.set.rows, n);
      this.ctx.writeTensor(pass.set.validMask, validMask); this.ctx.writeTensor(pass.set.convSelect, convSelect);
      const dispatched = this.enqueueVerify(pass.set, pass.rerun);
      this.stats.specReruns = (this.stats.specReruns ?? 0) + 1;
      this.stats.specRerunDispatches = (this.stats.specRerunDispatches ?? 0) + dispatched;
      this.lastStep = { ...this.lastStep, enqueueMs: this.lastStep.enqueueMs + performance.now() - t };
    }
    for (const layer of this.state.keys()) this.swapLinear(layer);
    for (const t of fed) this.cache.feed(t);
    this.filled += n; this.position += n;
    this.pending = null;
  }

  /** The host of the shared decode loop of speculative decoding (speculative.ts speculativeLoop): this session with the verify set `set`, and the sampler of the running generation (every pick extends `seen`, the presence penalty set) */
  private speculativeHost(set: VerifySet, rerun: RerunMode, sampling: Sampling, seen: Set<number>): SpeculativeHost {
    const llm = this, vocab = this.pkg.model.vocab;
    return {
      stats: this.stats, vocab, stride: this.pkg.model.vocab_padded,
      get cacheFull() { return llm.cacheFull; },
      get room() { return llm.P - llm.position; },
      get lastStep() { return llm.lastStep; },
      step: (token) => this.step(token),
      verifyPass: (token, draft) => this.verifyPass(set, token, draft, rerun),
      commitVerify: (fed) => this.commitVerify(fed),
      sample: (logits) => { const token = pickToken(logits, vocab, sampling, seen); seen.add(token); return token; },
    };
  }

  async *generate(tokens: number[], options: GenerateOptions = {}): AsyncGenerator<number> {
    if (this.busy) throw new Error('a generation is already running on this model');
    this.busy = true;
    try {
      const stop = new Set(options.stopTokens ?? this.pkg.model.eos_token_ids), max = options.maxNewTokens ?? 128;
      const speculative = await this.resolveSpeculative(options.speculative, options.onProgress, options.signal);   // builds the verify graphs on first use (before the prefill is timed); null = plain decoding
      let t = performance.now();
      this.stats.imageTokens = undefined; this.stats.videoTokens = undefined; this.stats.videoGroups = undefined; this.stats.visionMs = undefined; this.stats.visionBuildMs = undefined;
      let logits = await this.prefill(tokens, options.images ?? [], options.signal, options.onProgress, options.videos ?? [], options.reuse !== false);
      if (!logits) return;   // aborted during the prefill: nothing was yielded
      this.stats = { ...emptyStats(), loadMs: this.stats.loadMs, buildMs: this.stats.buildMs, weightsMs: this.stats.weightsMs, prefillMs: performance.now() - t,
        prefillChunks: this.stats.prefillPlan.length, prefillPlan: this.stats.prefillPlan, promptTokens: this.stats.promptTokens, graphBuilds: this.stats.graphBuilds,
        lmHead: this.stats.lmHead, lmHeadNote: this.stats.lmHeadNote, lmHeadUploadMs: this.stats.lmHeadUploadMs,
        cachedTokens: this.reuseInfo.cached, reusedTokens: this.reuseInfo.reused, prefillTokens: this.reuseInfo.prefilled,
        ...(options.images?.length || options.videos?.length ? { imageTokens: this.stats.imageTokens, videoTokens: this.stats.videoTokens, videoGroups: this.stats.videoGroups, visionMs: this.stats.visionMs, visionBuildMs: this.stats.visionBuildMs } : {}),
        ...(!speculative ? {} : 'set' in speculative ? { specActive: true, specRows: speculative.set.rows, specPrepared: !speculative.built, specBuildMs: speculative.built?.buildMs ?? 0, specBuild: speculative.built?.graphs ?? [], specRounds: 0, specDrafted: 0, specAccepted: 0, specPlainSteps: 0, specReruns: 0, specRerunDispatches: 0, specRerun: speculative.rerun, tokensPerRound: 0 } : { specActive: false, specNote: speculative.note }) };
      t = performance.now();
      const seen = new Set<number>(), sampling = samplingOf(options, this.pkg.plan.recommended?.sampling);   // seen: the tokens generated so far (presence penalty)
      if (speculative && 'set' in speculative) {   // the history of the lookup is the prompt as the cache holds it (pictures / videos expanded); the placeholders are never matched
        yield* speculativeLoop(this.speculativeHost(speculative.set, speculative.rerun, sampling, seen), { rows: speculative.set.rows, ngram: speculative.ngram, tokens: this.cache.tokens.slice(), first: logits, stop, max, signal: options.signal, start: t, excluded: this.placeholders() });
        return;
      }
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
        this.stats.stepMs.push(stepMs);
        this.stats.steps.push({ ...this.lastStep, samplingMs, totalMs: stepMs + samplingMs });
        this.stats.decodeSteps++;
        this.stats.decodeMs = performance.now() - t;
        this.stats.tpotMs = this.stats.decodeMs / this.stats.decodeSteps;
      }
    } catch (error) {
      this.resetCache();   // a failed prefill / step / verify pass / re-run leaves the cache and the states in an unknown state: the next prompt is prefilled in full
      this.pending = null;
      throw error;
    } finally { this.busy = false; }
  }

  destroy() {
    this.vision?.destroy(); this.vision = null;
    this.releaseSession();
    for (const t of this.weightTensors) t.destroy?.();
    this.weightTensors = []; this.weights = [];
    this.lmTable?.destroy(); this.lmTable = null;
  }
}
