// The chat page runs model packages written by `m2w compile` (chat-package.js; the list is packages/models.json, the default is the entry flagged `default`). This file also holds the hand-written Qwen3-4B graphs: the
// regression baseline of the NPU work, no longer in the model list; it opens only with ?model=js&dev=1 (without dev=1, model=js shows the default package).
// Qwen3-4B text generation with the NPUW-style WebNN subgraphs (qwen3_subgraphs.js) and REAL weights.
//
// Weights come from the OpenVINO GenAI model, exported by bench/tools/extract_ov_weights.py into
// <root>/weights/qwen3_4b/ (manifest.json + one file per layer + the embedding table).
//
// Pipeline (see the diagram on the page):
//   1. tokenizer (transformers.js)            prompt text -> token ids
//   2. host embedding lookup                  token id -> row of the u8 table -> dequantize -> f16 hidden_states
//   3. PREFILL, CHUNKED  the prompt is processed `prefillChunkSize` tokens at a time. Every chunk runs
//        HEAD -> BLOCK x 35 (-> TAIL -> LM HEAD on the last chunk only), attends to the KV cache (everything written by the
//        earlier chunks) plus its own rows, and writes its own key/value rows into the cache (KV UPDATE after every attention half).
//        The LAST chunk is left-padded so that its last row is the last prompt token; its logits give the first output token.
//   4. DECODE   (one token per step; the KV cache holds `maxLength - 1` rows + the new token)  the same chain with S = 1
//   5. read back the logits, greedy argmax, loop to step 2
// All weights are MLTensors that the prefill and decode graphs share (weights-as-inputs). Hidden state, attention output and
// the KV cache stay on the device; only the logits come back to the host.
//
// What depends on what:
//   shared for every setting     : weights, embedding table, lm_head graph
//   rebuilt when max length or chunk size changes ("session"): prefill HEAD/BLOCK/TAIL (chunk size, past = max length - 1), decode
//                                  HEAD/BLOCK/TAIL (S = 1), both KV-update graphs, the KV cache tensors, the activation tensors
//
// URL parameters (long name | legacy alias; the session options kvStyle, stagingRows, blocksPerGraph, prefillBlocksPerGraph, prefillChunkSizes, computeType can also be picked on the page):
//   device=npu|gpu     maxLength = 1024 (= pastLength|P + 1)     prefillChunkSize|chunk = 256     maxNewTokens|maxNew = (default: the answer may use the rest of the cache)     layers|L = 36
//   video=<url, relative to this page or absolute>   a video attached to the message (packages with video input: Qwen3.5 with an image tower; e.g. video=samples/sample-squares.webm)   videoFps=0.5|1|2   frames per second of the clip that are sampled (default 1)
//   reuse=0   do not reuse the KV cache across turns (default: on; packages with a chat format: every turn prefills only what is new)   turns=<n>   with autoRun: after the first answer send n - 1 scripted follow-ups (one after the other)
//   followups=<message 1>|<message 2>|...   the follow-up messages (default texts when only turns is given); every turn logs "turn i/n: TTFT .. · tokens/s · prompt .. (reused .., prefilled ..) + output .." in the result block
//   promptInstruction=<text>   with promptFile: the instruction written after the file text (default: Summarize the text above in two sentences.)
//   spec=lookup|off   speculative decoding by prompt lookup (experimental, default off; Qwen3, Aion, Gemma 4 and Qwen3.5 packages built with verify graphs, staged KV update, no window caches)   specRows=4|8 (default 8)   specNgram=1..8 (default 3)
//   specRerun=linear|full   Qwen3.5 only: what a round that kept only part of its guesses runs again to rebuild the linear-attention states: linear = only the head and the linear-attention
//                           layers, from what the first pass computed (cheaper; the default), full = the whole pass again (kept for comparison); the other families ignore it
//   lmHead=constant|input   (URL only; Gemma 4 and Qwen3.5 packages) how the model's output table reaches the lm_head graphs. Not given = the default: input when the package has the lm_head_input graphs (the table is uploaded ONCE as device tensors and bound
//                  to the decode lm_head and to the speculative decoding verify lm_head: one copy instead of two, and the set-up is shorter), else constant (an older package; no message). lmHead=constant opts out: the table is baked into each lm_head
//                  graph (a second copy when speculative decoding is on). lmHead=input says the default explicitly (a package without the graphs: ignored with a note in the log). Qwen3 and Aion always bake the table. The memory hint of the max lengths follows.
//   (experiments, URL only; the set-up and the answers use the same options)   specGrouped=0|1 (not given: the runtime default, today 0; 1 = the verify blocks compiled in groups)   specLmHead=input|constant (default constant)
//   system=<text>   a system prompt for the whole conversation (packages with a chat format)   question=<text>   the message in the box   image=<url>   a picture attached to it (packages with an image tower)   detail=auto|low|high
//   prompt=...  |  promptFile=long-prompt.txt&promptChars=N (the first N characters of a text file + an instruction)     autoRun|auto = 1 (load immediately, generate once, finish; otherwise the page waits for the "Load model" button)
//   kvStyle=staged (default: decode updates a small staging buffer, flushed into the main cache every stagingRows=64 steps) | onehot (whole-cache update) | scatterND (in-graph KV update as scatterND, value cache in natural layout)   kvInPlace=1 (KV update writes into the tensor it reads, no second cache)   tag=<label for the result file>     parallelDownloads=6 (weight files downloaded at the same time into the OPFS cache)
//   matmulStyle|mm = gemm|matmul    zeroPoint|zp = const|none    dequantStyle|deq = dequantizeLinear|castMultiply|scaleAfterMatmul
//   computeType|dt = float32 (default) | float16 (no f32 inside the graphs; the RMSNorm x^2 can overflow where it is not fused, e.g. on a GPU)
//   weightFormat|wf = int4 (default) | float16 (build-time dequantization, see above)    dequantizeAt = device|host
import { AutoTokenizer, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
import { CFG, ropeRows } from "./layer.js?v=20261119x";
import { listPackages, peekPackage, loadPackageModel, setupPackageControls, clearPackageCache, annotateMaxLengths } from "./chat-package.js?v=36";
import { looksLikeMemoryError, nextSmallerLength, chooseGrid, imageTokenCount } from "../../lib/runtime/index.js";
import { buildPromptOfTokens, minLengthForPrompt } from "./prompt-text.js?v=7";
import { cacheCapacity, answerReserve, reserveRows, autoMaxNewTokens, rowsUsed, contextText, contextParts, cacheText, liveSpeed, contextLevel, contextPreview, contextNote, CONTEXT_FULL_HINT, CACHE_ALMOST_FULL_NOTE, CACHE_CUT_NOTE, lastPositionHint } from "./context-math.js?v=7";
import { plainStatus, plainError, withTechnical, approxWords, packageInfoText } from "./plain-text.js?v=8";
import { createConversation, createAttachments, renderImageRows, icon, actionButton } from "./chat-ui.js?v=25";
import { chipGroup, formats } from "./chips.js?v=8";
import { chunksSummary, currentSelection, ignoredSizes } from "./chunk-select.js?v=1";
import { perfLevel, perfLegend, perfTrend } from "./perf-levels.js?v=1";
import { createPillRow } from "./pill-row.js?v=3";
import { createCameraUi } from "./camera-ui.js?v=6";
import { createFileAttach } from "./file-attach.js?v=4";
import { createVideoAttach } from "./video-attach.js?v=3";
import { SAMPLE_FPS, noRoomText } from "./video-plan.js?v=1";
import { parseLmHead, parseSpecParams, specOptionOf, specPreloadReason, specReasonText, specReruns, specRerunCell, specLine, specTip, specStateText, specTurnText, runSpecPrep, specReadyText, specSetupTip, specPreparedLog, specPrepareOptions } from "./spec-text.js?v=11";
import { parseFollowups, followupAction, reuseSplit, reuseSummary, reuseDetail, reuseTipText, firstPromptText, reuseReason, reuseAvailability, turnLine } from "./turn-script.js?v=7";
import { composeUserText, rejection } from "./file-kinds.js?v=2";
import { createLiveUi } from "./live-ui.js?v=15";
import { cameraOmissions, LEFT_OUT_NOTE, parseLiveParams } from "./camera-logic.js?v=1";
import { createLoadProgress } from "./progress-ui.js?v=13";
import { createOverlays, placePopover, createTooltips } from "./overlay.js?v=1";
import { renderPipeline, updatePipelineSession } from "./pipeline.js?v=1";
import { setRawOutput, rawOutputOn } from "./answer-view.js?v=6";
import {
    attentionWeightSpecs, feedForwardWeightSpecs,
    buildHeadGraph, buildBlockGraph, buildTailGraph, buildLmHeadGraph, buildKvUpdateGraph, buildDequantizeWeightGraph, setWeightLayout, setMergedProjections, buildBlockGroupGraph,
} from "./qwen3_subgraphs.js?v=20261124a";

// ---------------------------------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------------------------------
const query = new URLSearchParams(location.search);
const param = (name, legacyName, fallback) => query.get(name) ?? (legacyName ? query.get(legacyName) : null) ?? fallback;
const deviceType = param("device", null, "npu");
const requestedModel = param("model", null, null), devMode = query.get("dev") === "1";   // model=<package id> from ../packages/models.json (m2w compile); none: the default package; "js" (the hand-written Qwen3-4B graphs, every option below) only with dev=1
// default prefill chunk 256 (was 64): every prefill dispatch dequantizes the int4 weights again whatever the chunk size, so a bigger chunk is much cheaper per token (05 notes 27.20-27.22; a short
// prompt costs somewhat more than with 64). NPUW does the same with one static prefill graph (its default is 1024, too slow for us).
const defaultChunkSize = +param("prefillChunkSize", "chunk", 256);
const defaultMaxLength = query.get("maxLength") ? +query.get("maxLength") : +param("pastLength", "P", 1023) + 1;   // KV cache capacity

const layerCount = +param("layers", "L", 36);
const autoRun = param("autoRun", "auto", "0") === "1";
const reuseFromUrl = !["0", "false", "off", "no"].includes(String(param("reuse", null, "1")).toLowerCase());   // reuse=0 switches "Reuse earlier turns" off at load (every turn then prefills the whole conversation: A/B test of the KV cache reuse)
const resultTag = param("tag", null, "");
// profile=1: after a generation, time the decode step in segments (head / blocks / tail / lm_head, each followed by a sync) and as one chain; shown in the "Decode segment profile" card.
// It makes the residual / final-hidden tensors readable (the syncs read them), so it is a page-load option, not a session option.
const profileEnabled = param("profile", null, "0") === "1";
// scatterIndexType=int32|int64: the data type of the write index of kvStyle=tensorScatter (the op follows ONNX TensorScatter, whose write_indices are int64)
const scatterIndexType = param("scatterIndexType", null, "int32") === "int64" ? "int64" : "int32";
const writeIndexData = (row) => (scatterIndexType === "int64" ? BigInt64Array.of(BigInt(row)) : Int32Array.of(row));
// the head / block graphs update the KV cache themselves (extra inputs / outputs): there is no separate KV-update dispatch (only the flush of the staged KV cache)
// kvStyle=scatterND (experiment): the in-graph KV update is a scatterND of the new rows (kv_indices input) instead of the one-hot
// multiply-add; the value cache then has the natural layout [1,kvHeads,T,128] like the key cache. Combine with kvInPlace=1 for "same tensor in and out".
// kvStyle: staged (DEFAULT, decode only; see below) | onehot (the whole-cache update: past*keep + selector@new) | broadcast (decode: selector*new, no matmul) | select (decode: where(selector>0, new, past))
// attendInCache=1: attention reads the updated cache (length P) instead of concat(cache, new rows) (length P+S); always the case for scatterND
// kvStyle, stagingRows, blocksPerGraph, prefillBlocksPerGraph, prefillChunkSizesParam and everything derived from them are SESSION options: the page can change them (selectors under the "Load model"
// button) and they are applied by applySessionOptions() when the session is (re)built; the URL values below are only the initial ones. All others (weightFormat, computeType, mergeProjections, ...) are fixed at page load.
let kvStyle, scatterKv, tensorScatterKv, attendInCache, stagedKv, stagingRows, naturalValueLayout, prefillGuard, blocksPerGraph, prefillBlocksPerGraph, prefillChunkSizesParam, graphOptions, computeType;
// kvStyle=staged (decode only): the O(cache) one-hot update is replaced by an update of a small STAGING buffer with the newest `stagingRows` rows; attention reads
// concat(main cache, staging). The main cache is written by a flush graph (per layer) once every `stagingRows` decode steps, and by the prefill chunks as before.
// attention guard of the PREFILL chunk graphs: a tiny extra output that keeps the NPU compiler from fusing the attention. With the TRANSPOSED value cache that fused path returned wrong
// results for S > 1 with a past cache (05 notes ch. 17); with the natural value layout (the default) it is not needed (kvcheck.html: identical outputs on the devices checked). prefillGuard=1 forces it.
// blocksPerGraph=K (default 1): K consecutive BLOCKs in one graph (35 blocks -> ceil(35/K) dispatches); needs weights/KV names with a "b<j>_" prefix
// mergeProjections (default 1): q/k/v are ONE projection and gate/up ONE projection (NPUW's parallel MatMul merge): fewer weight inputs and MatMuls per block. The weight files stay as they
// are; the int4 weights / f16 scales are concatenated along the output channels when a layer is loaded.
const mergeProjections = param("mergeProjections", "mp", "1") === "1" && param("weightFormat", "wf", "int4") === "int4";   // ON by default (fewer dispatches per token); mergeProjections=0 turns it off; not with weightFormat=float16
setMergedProjections(mergeProjections);
// attention guard of the PREFILL chunk graphs (extra tiny output that keeps the NPU compiler from fusing the attention: with the TRANSPOSED value cache that fused path gave wrong
// results for S > 1 with a past cache, 05 notes ch. 17). With the natural value layout (the default) it is not needed (checked with kvcheck.html on the devices tried): prefillGuard=1 forces it.
// prefillChunkSizes|chunks (default: only the chunk size picked on the page): several prefill chunk sizes, e.g. 64,256. One set of prefill graphs is built per size and every prompt uses the
// chunk sequence with the lowest estimated cost. A prefill dispatch costs about (prefillFixedTokens + chunk size) "token units": the int4 weights are dequantized again by EVERY dispatch,
// whatever the chunk size (05 notes 27.20: the time per block is a fixed part plus a part linear in S), which makes big chunks cheaper per token but wasteful for short prompts.
const prefillFixedTokens = +param("prefillFixedTokens", null, 200);
// prefillBlocksPerGraph|pbpg (default: same as blocksPerGraph): blocks per graph of the PREFILL chunk graphs only, e.g. blocksPerGraph=5&prefillBlocksPerGraph=1 groups only the decode graphs
const groupSizeOf = (phase) => (phase === "prefill" ? prefillBlocksPerGraph : blocksPerGraph);
const SESSION_KV_STYLES = ["onehot", "broadcast", "select", "scatterND", "tensorScatter", "staged"];
const parseChunkSizes = (text) => String(text ?? "").split(",").map(Number).filter((size) => size > 0);
// requested: { kvStyle, stagingRows, blocksPerGraph, prefillBlocksPerGraph (0 = same as blocksPerGraph), chunkSizes, computeType }
function applySessionOptions(requested) {
    kvStyle = SESSION_KV_STYLES.includes(requested.kvStyle) ? requested.kvStyle : "staged";
    scatterKv = kvStyle === "scatterND";
    tensorScatterKv = kvStyle === "tensorScatter";   // MLGraphBuilder.tensorScatter(cache, rows, write_index, {axis: 2}): ONE start row per dispatch, the rows go in contiguously (see writePrefillChunkInputsTensorScatter)
    attendInCache = scatterKv || tensorScatterKv || param("attendInCache", null, "0") === "1";
    stagedKv = kvStyle === "staged";
    stagingRows = requested.stagingRows;
    naturalValueLayout = stagedKv || scatterKv || tensorScatterKv || param("valueLayout", null, "transposed") === "natural";   // staged needs it: with the transposed value cache the NPU compiler returns NaN for concat(main, staging) along the last axis
    prefillGuard = !naturalValueLayout || param("prefillGuard", null, "0") === "1" ? "values" : null;
    blocksPerGraph = Math.max(1, requested.blocksPerGraph);
    prefillBlocksPerGraph = Math.max(1, requested.prefillBlocksPerGraph || blocksPerGraph);
    prefillChunkSizesParam = requested.chunkSizes;
    computeType = requested.computeType === "float16" ? "float16" : "float32";
    graphOptions = {
        matmulStyle: param("matmulStyle", "mm", "gemm"), zeroPoint: param("zeroPoint", "zp", "const"),
        dequantStyle: param("dequantStyle", "deq", "dequantizeLinear"), computeType, fuseKvUpdate: true, ...(kvStyle !== "onehot" ? { kvStyle } : {}), ...(attendInCache ? { attendInCache: true } : {}), ...(tensorScatterKv ? { scatterIndexType } : {}), ...(stagedKv ? { stagingRows } : {}), ...(naturalValueLayout ? { valueLayout: "natural" } : {}),
    };
}
const sessionOptionKey = () => [kvStyle, stagingRows, blocksPerGraph, prefillBlocksPerGraph, computeType].join("|");
const urlSessionOptions = { kvStyle: param("kvStyle", null, "staged"), stagingRows: +param("stagingRows", null, 64), blocksPerGraph: +param("blocksPerGraph", "bpg", 1),
    prefillBlocksPerGraph: +param("prefillBlocksPerGraph", "pbpg", 0), chunkSizes: parseChunkSizes(param("prefillChunkSizes", "chunks", "")), computeType: param("computeType", "dt", "float32") };
applySessionOptions(urlSessionOptions);
// weightFormat=float16: dequantize int4 -> f16 ONCE while loading (a small graph per projection shape, output kept on the device, no readback)
// and bind the f16 weights to the block graphs (no dequantization inside the graphs). dequantizeAt=device|host chooses where that happens.
const weightFormat = param("weightFormat", "wf", "int4"), dequantizeAt = param("dequantizeAt", null, "device");
// kvInPlace=1: the KV-update graph reads and writes the SAME MLTensor (past_key == updated_key, past_value == updated_value) instead of ping-ponging
// between two buffers; saves the spare cache (about 0.3 GB at max length 1024). Whether the runtime accepts an input tensor as an output is what this tests.
const keyValueInPlace = param("kvInPlace", null, "0") === "1";
if (weightFormat === "float16") setWeightLayout("float16");
const { E: hiddenSize, NH: numAttentionHeads, KVH: numKeyValueHeads, D: headDim, VOCAB: vocabularySize } = CFG;
const attentionWidth = numAttentionHeads * headDim;
const downProjectionElementCount = hiddenSize * CFG.FF;   // f16 down_projection weight [2560, 9728]
// paths are resolved relative to this script (<root>/raw/chat.js -> <root>/weights/...), so any server root works
const rootPath = new URL("../", import.meta.url).pathname;
const weightsPath = rootPath + "weights/qwen3_4b/";
const END_OF_TEXT_TOKENS = new Set([151645, 151643]);                   // <|im_end|>, <|endoftext|>

// ---------------------------------------------------------------------------------------------------------------------
// Page helpers: readable log + structured result line (the result file is read by the benchmark scripts)
// ---------------------------------------------------------------------------------------------------------------------
const byId = (id) => document.getElementById(id);
const modelName = (label) => String(label).split(/\s+·\s+/)[0];   // "Qwen3.5-4B · text · image · camera" -> "Qwen3.5-4B": the parts after the name are tags
const pageStartTime = performance.now();
const seconds = (milliseconds) => (milliseconds / 1000).toFixed(1) + " s";
const rounded = (value) => Math.round(value * 10) / 10;
{   // a copy button in the title row of the Log: the whole text of the log goes to the clipboard (a click must not fold the section)
    const summary = byId("log").closest("details")?.querySelector("summary");
    if (summary) {
        const copyLog = actionButton("copy", "Copy the log", (event) => {
            event.preventDefault(); event.stopPropagation();
            navigator.clipboard?.writeText(byId("log").textContent).then(() => { copyLog.classList.add("done"); setTimeout(() => copyLog.classList.remove("done"), 1500); }, () => {});
        });
        copyLog.id = "logCopy"; summary.classList.add("logbar"); summary.append(copyLog);
    }
}
function log(eventName, message, fields = {}) {
    const elapsed = ((performance.now() - pageStartTime) / 1000).toFixed(1).padStart(7);
    byId("log").textContent += `[${elapsed} s] ${message}\n`;
    byId("log").scrollTop = byId("log").scrollHeight;
    const record = JSON.stringify({ experiment: "chat", tag: resultTag, device: deviceType, layers: layerCount, weight_format: weightFormat, kv_in_place: keyValueInPlace, kv_style: kvStyle, value_layout: naturalValueLayout ? 'natural' : 'transposed', blocks_per_graph: blocksPerGraph, ...graphOptions, event: eventName, message, ...fields });
    console.log(record);
    fetch("/log", { method: "POST", body: record }).catch(() => {});
}
// the status pill: idle (nothing loaded yet) | busy (a spinner while something runs) | ready | error
let progressUi = null;   // the load progress bars of the page (set in run())
const IDLE_STATUS = "Not loaded";
const STATUS_ICONS = { idle: "circle", busy: "loader", ready: "check-circle", error: "alert", live: "live" };
const setStatus = (text) => {
    const pill = byId("status"), plain = plainStatus(text);
    pill.firstElementChild.textContent = plain; pill.title = plain === text ? text : withTechnical(plain, text.replace(/^FAILED:\s*/, ""));   // the exact status is the second line of the tooltip
    if (/^FAILED/.test(text)) progressUi?.fail("Loading failed");   // the progress bars turn red; the plain sentence and the technical text are in the hint above the composer, the status pill says "Something went wrong"
    pill.dataset.state = /^FAILED/.test(text) ? "error" : text === "ready" ? "ready" : text === "live" ? "live" : text === IDLE_STATUS ? "idle" : "busy";
    pill.querySelector("use")?.setAttribute("href", `#i-${STATUS_ICONS[pill.dataset.state]}`);
};
// summary cell: a short value, the long explanation as a hover tip; headline tile: big value + one line below it
const setCell = (id, value, tip = "") => { const cell = byId(id); cell.textContent = value; if (tip) cell.dataset.tip = tip; else delete cell.dataset.tip; };
// the speed numbers get a level (green / amber / red by perf-levels.js), a gauge of the value against the thresholds, a legend in the tooltip and, for the stat row, a trend arrow against the previous turn
const REDUCED_MOTION = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
const PERF_OF = { "metric-ttft": { metric: "ttft", toBase: (v) => v * 1000 }, "metric-tps": { metric: "tps", toBase: (v) => v } };   // ttft is shown in seconds, the level is in ms
const lastFinal = {};   // the previous turn's value of each metric, for the trend arrow
function tweenNumber(span, to, decimals) {   // the number counts to its new value in ~250 ms
    const from = parseFloat(span.textContent);
    cancelAnimationFrame(span._tween);
    if (REDUCED_MOTION || !Number.isFinite(from) || from === to) { span.textContent = to.toFixed(decimals); return; }
    const start = performance.now(), step = (now) => { const t = Math.min(1, (now - start) / 250); span.textContent = (from + (to - from) * t).toFixed(decimals); if (t < 1) span._tween = requestAnimationFrame(step); };
    span._tween = requestAnimationFrame(step);
}
/** the value is not known yet (the prompt is still being read): a pulsing "…" instead of the old number */
const setPending = (id) => { const out = byId(id), chip = out.closest(".stat"); out.innerHTML = '<span class="n">…</span><small></small>'; if (!chip) return; chip.dataset.pending = "1"; delete chip.dataset.level; chip.classList.remove("gauge"); chip.querySelector(".trend")?.remove(); };
const setMetric = (id, value, unit = "", sub = "", { live = false } = {}) => {
    const out = byId(id), chip = out.closest(".stat"), perf = PERF_OF[id], number = parseFloat(value), isNumber = Number.isFinite(number) && /^[0-9.]+$/.test(String(value));
    if (chip) delete chip.dataset.pending;
    if (isNumber && unit) {   // the number in its own span (it counts up / down), the unit small after it
        let span = out.querySelector(".n");
        if (!span) { out.innerHTML = `<span class="n"></span><small></small>`; span = out.querySelector(".n"); span.textContent = String(value); }
        out.querySelector("small").textContent = unit;
        tweenNumber(span, number, (String(value).split(".")[1] ?? "").length);
    } else out.innerHTML = unit ? `<span class="n">${value}</span><small>${unit}</small>` : value;
    byId(id + "-sub").textContent = sub;
    if (!chip) return;
    const level = perf && isNumber ? perfLevel(perf.metric, perf.toBase(number)) : null;
    if (level) { chip.dataset.level = level; chip.classList.add("gauge"); }   // the level shows as 1 to 3 small bars in front of the value (a level meter, not an underline: see .stat.gauge .v::before)
    else { delete chip.dataset.level; chip.classList.remove("gauge"); }
    let trend = chip.querySelector(".trend");
    if (perf && isNumber && !live) {   // a finished turn: the arrow compares it with the previous finished turn
        const direction = perfTrend(perf.metric, lastFinal[id], number); lastFinal[id] = number;
        if (direction && direction !== "same") { if (!trend) { trend = document.createElement("span"); trend.className = "trend"; out.append(trend); } trend.dataset.direction = direction; trend.textContent = (direction === "better") === (perf.metric === "tps") ? "↑" : "↓"; trend.title = direction === "better" ? "better than the previous answer" : "worse than the previous answer"; }
        else trend?.remove();
    } else if (!perf || !isNumber) { trend?.remove(); if (!isNumber) delete lastFinal[id]; }
    const parts = [chip.dataset.plain ?? "", perf ? perfLegend(perf.metric) : "", sub ? `Technical: ${sub}` : ""].filter(Boolean);
    if (parts.length) chip.dataset.tip = parts.join("\n"); else delete chip.dataset.tip;   // the tooltip: what it means, the legend of the levels, the exact numbers
};
// rows: [label, ms, tip (hover), kind (colour)]; the last row is the total, every other row gets a bar for its share of it
function fillTimingTable(rows) {
    const table = byId("timingTable");
    while (table.rows.length > 1) table.deleteRow(1);
    const total = rows[rows.length - 1][1] || 1;
    for (const [label, value, tip, kind] of rows) {
        const row = table.insertRow(); row.className = `t-${kind}`;
        const name = row.insertCell(); name.textContent = label; name.dataset.tip = tip; name.classList.add("has-tip");
        const number = row.insertCell(); number.textContent = value; number.className = "num";
        const share = row.insertCell(); share.className = "share";
        const percent = Math.min(100, Math.round((value / total) * 100));
        share.innerHTML = `<span class="bar"><i style="width:${percent}%"></i></span><span class="pct">${percent}%</span>`;
    }
}
function highlight(...ids) { // mark the pipeline steps that are running right now
    document.querySelectorAll(".active").forEach((element) => element.classList.remove("active"));
    for (const id of ids) byId(id)?.classList.add("active");
}

// ---------------------------------------------------------------------------------------------------------------------
// Weight files: downloaded in parallel into the Origin Private File System (OPFS) and read back from there.
// The second visit needs no network at all. Modeled after getModelOPFS() in webnn-developer-preview/assets/js/common_utils.js.
// ---------------------------------------------------------------------------------------------------------------------
const OPFS_CACHE_DIRECTORY = "webnn-qwen3-4b-weights", PARALLEL_DOWNLOADS = +param("parallelDownloads", null, 6);
async function openCacheFile(fileName, create) {
    const directory = await (await navigator.storage.getDirectory()).getDirectoryHandle(OPFS_CACHE_DIRECTORY, { create });
    return directory.getFileHandle(fileName, { create });
}
async function clearWeightCache() {
    try { await (await navigator.storage.getDirectory()).removeEntry(OPFS_CACHE_DIRECTORY, { recursive: true }); } catch { /* nothing cached */ }
}
// make sure `fileName` is in the OPFS cache (stream network -> disk, never holding the whole file in memory); resolves to { fromCache, bytes }
async function ensureCachedFile(fileName) {
    const url = weightsPath + fileName;
    try {   // cache hit: same size as on the server (a HEAD request that cannot tell the size counts as a match)
        const file = await (await openCacheFile(fileName, false)).getFile();
        let serverSize = 0;
        try { serverSize = +(await fetch(url, { method: "HEAD", cache: "no-store" })).headers.get("Content-Length") || 0; } catch { /* offline: trust the cache */ }
        if (file.size > 0 && (serverSize === 0 || serverSize === file.size)) return { fromCache: true, bytes: file.size };
    } catch { /* not cached yet */ }
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) throw new Error(`failed to fetch ${url}: ${response.status}`);
    const total = +response.headers.get("Content-Length") || 0;
    const writable = await (await openCacheFile(fileName, true)).createWritable();
    let written = 0;
    try {
        const reader = response.body.getReader();
        for (;;) { const chunk = await reader.read(); if (chunk.done) break; await writable.write(chunk.value); written += chunk.value.byteLength; }
        await writable.close();
    } catch (error) { await writable.abort().catch(() => {}); throw error; }
    if (total > 0 && written !== total) throw new Error(`incomplete download of ${fileName}: ${written} of ${total} bytes`);
    return { fromCache: false, bytes: written };
}
const readCachedFile = async (fileName) => (await (await openCacheFile(fileName, false)).getFile()).arrayBuffer();
// run the downloads with at most PARALLEL_DOWNLOADS in flight; returns { fileName -> promise } so consumers can wait for exactly the file they need
function startDownloads(fileNames) {
    const promises = new Map(), queue = [];
    let running = 0;
    const pump = () => {
        while (running < PARALLEL_DOWNLOADS && queue.length) {
            const { fileName, resolve, reject } = queue.shift();
            running++;
            ensureCachedFile(fileName).then(resolve, reject).finally(() => { running--; pump(); });
        }
    };
    for (const fileName of fileNames) promises.set(fileName, new Promise((resolve, reject) => { queue.push({ fileName, resolve, reject }); }));
    pump();
    return promises;
}
const keyValueCacheMegabytes = (maxLength) => (layerCount * 2 /* key+value */ * 2 /* double buffer */ * numKeyValueHeads * (attendInCache ? maxLength : maxLength - 1) * headDim * 2 /* f16 bytes */) / 2 ** 20;

// Loads everything that does not depend on max length / chunk size and returns the functions the page needs.
async function loadSharedModel() {
    document.querySelectorAll(".hiddenSize").forEach((e) => (e.textContent = hiddenSize));
    document.querySelectorAll(".vocabSize").forEach((e) => (e.textContent = vocabularySize));
    document.querySelectorAll(".cacheLayerCount").forEach((e) => (e.textContent = layerCount));
    document.querySelectorAll(".layerCount").forEach((e) => (e.textContent = layerCount));
    document.querySelectorAll(".layerCountMinusOne").forEach((e) => (e.textContent = layerCount - 1));

    // -------------------------------------------------------------------------------------------------------------------
    // Startup: tokenizer, WebNN context, embedding table, lm_head graph, weights
    // -------------------------------------------------------------------------------------------------------------------
    setStatus("loading tokenizer");
    env.localModelPath = rootPath + "weights/tok/"; env.allowRemoteModels = false; env.allowLocalModels = true;
    const tokenizer = await AutoTokenizer.from_pretrained("qwen3");
    log("tokenizer_loaded", "Tokenizer loaded");

    const mlContext = await navigator.ml.createContext({ deviceType });
    log("context_created", `WebNN context created (device=${deviceType})`, { user_agent: navigator.userAgent });
    // While a session is being built, every tensor and graph is also recorded here (see createSession) so that all of it can be released, also after a failed build.
    let tensorSink = null, graphSink = null;
    const createTensor = async (dataType, shape, { writable = false, readable = false } = {}) => {
        const tensor = await mlContext.createTensor({ dataType, shape, writable, readable });
        tensorSink?.push(tensor);
        return tensor;
    };
    const createWritableTensor = (dataType, shape) => createTensor(dataType, shape, { writable: true });

    let weightLoadMs = 0, sharedBuildMs = 0;
    // start downloading EVERY weight file right away (embedding first, then layer 0, 1, ...); the graphs are compiled while they arrive
    const manifest = await (await fetch(weightsPath + "manifest.json", { cache: "no-store" })).json();
    const embeddingFiles = ["embed.bin", "embed_zp.bin", "embed_s.bin", "final_norm.bin"];
    const downloadStart = performance.now(), downloads = startDownloads([...embeddingFiles, ...manifest.layers.slice(0, layerCount).map((layer) => layer.file)]);
    let cachedFileCount = 0, downloadedFileCount = 0, downloadedBytes = 0;
    let filesDone = 0;
    for (const promise of downloads.values()) promise.then(() => progressUi?.files(++filesDone, downloads.size)).catch(() => {});
    for (const promise of downloads.values()) promise.then((result) => { if (result.fromCache) cachedFileCount++; else { downloadedFileCount++; downloadedBytes += result.bytes; } }).catch(() => {});
    Promise.all(downloads.values()).then(() => log("downloads_finished",
        `All ${downloads.size} weight files are in the OPFS cache after ${seconds(performance.now() - downloadStart)} (${cachedFileCount} from cache, ${downloadedFileCount} downloaded, ${Math.round(downloadedBytes / 2 ** 20)} MB; ${PARALLEL_DOWNLOADS} parallel)`,
        { download_wall_ms: Math.round(performance.now() - downloadStart), files_from_cache: cachedFileCount, files_downloaded: downloadedFileCount, downloaded_mb: Math.round(downloadedBytes / 2 ** 20) })).catch(() => {});
    setStatus("loading embedding table (389 MB)");
    let stepStart = performance.now();
    await Promise.all(embeddingFiles.map((fileName) => downloads.get(fileName)));
    const embeddingWeight = new Uint8Array(await readCachedFile("embed.bin")), embeddingZeroPoint = new Uint8Array(await readCachedFile("embed_zp.bin"));
    const embeddingScale = new Float16Array(await readCachedFile("embed_s.bin")), finalNormBytes = new Uint8Array(await readCachedFile("final_norm.bin"));
    weightLoadMs += performance.now() - stepStart;
    log("embedding_table_loaded", `Embedding table loaded (${seconds(performance.now() - stepStart)}); also used as the lm_head weight`);
    // host lookup: dequantize one u8 row (per-row zero point and scale) into f16 at `outputOffset`
    const lookupEmbeddingRow = (tokenId, output, outputOffset) => {
        const zeroPoint = embeddingZeroPoint[tokenId], scale = embeddingScale[tokenId], rowStart = tokenId * hiddenSize;
        for (let i = 0; i < hiddenSize; i++) output[outputOffset + i] = (embeddingWeight[rowStart + i] - zeroPoint) * scale;
    };

    // build one graph, log it, add it to the per-graph table; returns { graph, buildMs }
    const buildGraph = async (label, createGraph, timeLabelId) => {
        setStatus(`building graph: ${label}`); progressUi?.event({ stage: "build", message: label });
        const builder = new MLGraphBuilder(mlContext), description = createGraph(builder), start = performance.now();
        const graph = await builder.build(description.outputs), elapsed = performance.now() - start;
        graphSink?.push(graph);
        log("graph_built", `Built graph ${label.padEnd(30)} ${seconds(elapsed)}`, { graph: label, build_ms: Math.round(elapsed) });
        const row = byId("buildTable").insertRow(); row.insertCell().textContent = label; row.insertCell().textContent = Math.round(elapsed);
        const timeLabel = timeLabelId && byId(timeLabelId);
        if (timeLabel) timeLabel.textContent = ` built in ${seconds(elapsed)}`;
        return { graph, buildMs: elapsed };
    };
    const lmHeadProvider = ([name]) => (name === "lm_head_weight" ? embeddingWeight : name === "lm_head_zero_point" ? embeddingZeroPoint : new Uint8Array(embeddingScale.buffer));
    // lm_head is shared by all sessions, but its inner compute type follows the page option: rebuilt (outside any session) when that changes
    let lmHeadGraph = null, lmHeadComputeType = null, lmHeadBuildMs = 0;
    const ensureLmHead = async () => {
        if (lmHeadGraph && lmHeadComputeType === computeType) return;
        if (lmHeadGraph) {
            lmHeadGraph.destroy?.();
            const table = byId("buildTable");
            for (let i = table.rows.length - 1; i >= 1; i--) if (table.rows[i].cells[0].textContent === "lm_head") table.deleteRow(i);
        }
        const built = await buildGraph("lm_head", (b) => buildLmHeadGraph(b, { weightMode: "constant", weightProvider: lmHeadProvider, options: graphOptions }), "time-lm_head");
        lmHeadGraph = built.graph; lmHeadComputeType = computeType; sharedBuildMs += built.buildMs - lmHeadBuildMs; lmHeadBuildMs = built.buildMs;
    };
    await ensureLmHead();

    // weights: one set of MLTensors per layer, shared by the prefill and decode graphs
    const layerWeights = [];
    const specByName = Object.fromEntries([...attentionWeightSpecs(), ...feedForwardWeightSpecs()].map((spec) => [spec[0], spec]));
    const projectionNames = ["query", "key", "value", "output_projection", "gate_projection", "up_projection", "down_projection"];
    // ---- build-time dequantization (weightFormat=float16 only) ----
    const mergeBuffers = {};
    let dequantizeMs = 0, dequantizeOnHost = dequantizeAt === "host", mergeCopyMs = 0, mergeUploadMs = 0, mergeCreateMs = 0;   // mergeProjections: JS concatenation / tensor creation + upload
    const dequantizeGraphs = new Map(), temporaries = [];
    let syncBuffer = null;
    async function dequantizeGraphFor(inputChannels, outputChannels) {
        const key = `${inputChannels}x${outputChannels}`;
        if (!dequantizeGraphs.has(key)) {
            const builder = new MLGraphBuilder(mlContext), start = performance.now();
            dequantizeGraphs.set(key, await builder.build(buildDequantizeWeightGraph(builder, { inputChannels, outputChannels }).outputs));
            log("graph_built", `Built graph ${("dequantize_" + key).padEnd(30)} ${seconds(performance.now() - start)}`, { graph: "dequantize_" + key, build_ms: Math.round(performance.now() - start) });
        }
        return dequantizeGraphs.get(key);
    }
    // packed int4 [groups, outputChannels, 128] (low nibble first) -> f16 [outputChannels, groups * 128]
    function dequantizeOnHostToF16(packed, scales, groups, outputChannels) {
        const inputChannels = groups * 128, output = new Float16Array(outputChannels * inputChannels);
        for (let group = 0; group < groups; group++) for (let channel = 0; channel < outputChannels; channel++) {
            const scale = scales[group * outputChannels + channel], base = (group * outputChannels + channel) * 128, outBase = channel * inputChannels + group * 128;
            for (let j = 0; j < 128; j++) {
                const element = base + j, nibble = (packed[element >> 1] >> ((element & 1) * 4)) & 15;
                output[outBase + j] = (nibble >= 8 ? nibble - 16 : nibble) * scale;
            }
        }
        return output;
    }
    stepStart = performance.now();
    for (let layer = 0; layer < layerCount; layer++) {
        setStatus(`loading weights: layer ${layer + 1}/${layerCount}`); progressUi?.event({ stage: "weights", loaded: layer, total: layerCount });
        await downloads.get(manifest.layers[layer].file);                              // wait for exactly this layer (later layers keep downloading)
        const bytes = await readCachedFile(manifest.layers[layer].file), tensors = {}, quantized = {}, partsToMerge = {}, uploads = [];   // uploads: { name, dataType, shape, data } of this layer, created concurrently below
        for (const entry of manifest.layers[layer].tensors) {
            if (mergeProjections && /^(query|key|value|gate_projection|up_projection)_(weight|scale)$/.test(entry.name)) { partsToMerge[entry.name] = entry; continue; }   // merged below
            if (weightFormat === "float16" && (entry.name.endsWith("_weight") || entry.name.endsWith("_scale"))) { quantized[entry.name] = entry; continue; }
            const spec = specByName[entry.name];
            const gammaFromF32 = spec && spec[1] === "float16" && entry.dtype === "float32";   // gammas: the weight file holds f32, the graphs take f16
            if (!spec || JSON.stringify(spec[2]) !== JSON.stringify(entry.shape) || (spec[1] !== entry.dtype && !gammaFromF32)) throw new Error(`weight mismatch for ${entry.name}: manifest ${entry.dtype} ${entry.shape}`);
            uploads.push({ name: entry.name, dataType: spec[1], shape: entry.shape,
                           data: gammaFromF32 ? Float16Array.from(new Float32Array(bytes.slice(entry.offset, entry.offset + entry.bytes))) : new Uint8Array(bytes, entry.offset, entry.bytes) });
        }
        if (mergeProjections) {   // int4 weights [groups, N, 128] and f16 scales [groups, N, 1]: concatenate the parts along N, group by group
            for (const [mergedName, parts] of [["qkv_projection", ["query", "key", "value"]], ["gate_up_projection", ["gate_projection", "up_projection"]]]) {
                const groups = partsToMerge[`${parts[0]}_weight`].shape[0], rowCounts = parts.map((part) => partsToMerge[`${part}_weight`].shape[1]), totalRows = rowCounts.reduce((a, b) => a + b, 0);
                for (const [kind, bytesPerRow, dataType, trailing] of [["weight", 64, "int4", 128], ["scale", 2, "float16", 1]]) {   // 128 int4 values = 64 bytes per (group, row); one f16 scale = 2 bytes
                    const copyStart = performance.now();
                    const mergedKey = `${mergedName}_${kind}`, mergedBytes = groups * totalRows * bytesPerRow;
                    const merged = (mergeBuffers[mergedKey] ??= new Uint8Array(mergedBytes));   // one buffer per merged tensor kind, reused for every layer (writeTensor copies the data when it is called)
                    for (let group = 0; group < groups; group++) {
                        let row = 0;
                        parts.forEach((part, index) => {
                            const entry = partsToMerge[`${part}_${kind}`];
                            merged.set(new Uint8Array(bytes, entry.offset + group * rowCounts[index] * bytesPerRow, rowCounts[index] * bytesPerRow), (group * totalRows + row) * bytesPerRow);
                            row += rowCounts[index];
                        });
                    }
                    mergeCopyMs += performance.now() - copyStart;
                    uploads.push({ name: mergedKey, dataType, shape: [groups, totalRows, trailing], data: merged });
                }
            }
        }
        {   // create all tensors of the layer at once (one round trip instead of one per tensor), then write them
            const uploadStart = performance.now();
            const created = await Promise.all(uploads.map((upload) => createWritableTensor(upload.dataType, upload.shape)));
            const writeStart = performance.now(); mergeCreateMs += writeStart - uploadStart;
            uploads.forEach((upload, index) => { tensors[upload.name] = created[index]; mlContext.writeTensor(created[index], upload.data); });
            mergeUploadMs += performance.now() - uploadStart;
        }
        if (weightFormat === "float16") {
            const dequantizeStart = performance.now();
            for (const name of projectionNames) {
                const weightEntry = quantized[`${name}_weight`], scaleEntry = quantized[`${name}_scale`];
                const [groups, outputChannels] = weightEntry.shape, inputChannels = groups * 128;
                const packed = new Uint8Array(bytes, weightEntry.offset, weightEntry.bytes), scaleBytes = new Uint8Array(bytes, scaleEntry.offset, scaleEntry.bytes);
                if (!dequantizeOnHost) {
                    try { await dequantizeGraphFor(inputChannels, outputChannels); }
                    catch (error) { log("dequantize_fallback", `Dequantization graph failed to build (${String(error).slice(0, 120)}); dequantizing on the host instead`); dequantizeOnHost = true; }
                }
                if (dequantizeOnHost) {
                    tensors[`${name}_weight`] = await createWritableTensor("float16", [outputChannels, inputChannels]);
                    mlContext.writeTensor(tensors[`${name}_weight`], dequantizeOnHostToF16(packed, new Float16Array(scaleBytes.slice().buffer), groups, outputChannels));
                } else {
                    const weightTensor = await createWritableTensor("int4", weightEntry.shape), scaleTensor = await createWritableTensor("float16", scaleEntry.shape);
                    mlContext.writeTensor(weightTensor, packed); mlContext.writeTensor(scaleTensor, scaleBytes);
                    const output = await createTensor("float16", [outputChannels, inputChannels], { readable: name === "down_projection" });   // the last projection is read back as the sync point
                    mlContext.dispatch(await dequantizeGraphFor(inputChannels, outputChannels), { weight: weightTensor, scale: scaleTensor }, { weight_f16: output });
                    tensors[`${name}_weight`] = output; temporaries.push(weightTensor, scaleTensor);
                }
            }
            if (!dequantizeOnHost) {                 // wait until this layer's dequantization has really run, then release the int4 temporaries
                syncBuffer = syncBuffer ?? new Float16Array(downProjectionElementCount);
                await mlContext.readTensor(tensors.down_projection_weight, syncBuffer);
                temporaries.splice(0).forEach((tensor) => tensor.destroy?.());
            }
            dequantizeMs += performance.now() - dequantizeStart;
        }
        layerWeights.push(tensors);
    }
    const finalNormGamma = await createWritableTensor("float16", [1, 1, hiddenSize]);
    mlContext.writeTensor(finalNormGamma, Float16Array.from(new Float32Array(finalNormBytes.slice().buffer)));   // the weight file holds f32 gammas
    weightLoadMs += performance.now() - stepStart;
    log("weights_loaded", `Loaded weights of ${layerCount} layers (${seconds(performance.now() - stepStart)})` +
        (weightFormat === "float16" ? `; build-time int4 -> f16 dequantization ${seconds(dequantizeMs)} (${dequantizeOnHost ? "on the host" : "on the device"})` : ""),
        { dequantize_ms: Math.round(dequantizeMs), dequantize_on_host: dequantizeOnHost, tensor_copy_ms: Math.round(mergeCopyMs), tensor_create_and_upload_ms: Math.round(mergeUploadMs), tensor_create_ms: Math.round(mergeCreateMs) });
    const pickWeights = (layer, specs) => Object.fromEntries(specs.map(([name]) => [name, layerWeights[layer][name]]));
    const attentionWeights = (layer) => pickWeights(layer, attentionWeightSpecs());
    const feedForwardWeights = (layer) => pickWeights(layer, feedForwardWeightSpecs());

    const logitsTensor = await createTensor("float16", [1, 1, vocabularySize], { readable: true }), logits = new Float16Array(vocabularySize);

    // Activation tensors of one phase: everything the chain passes between graphs (all stay on the device)
    const createActivations = async (sequenceLength, totalMaskLength, maskDataType) => {
        const state = { sequenceLength };
        state.hiddenStates = await createWritableTensor("float16", [1, sequenceLength, hiddenSize]);
        state.ropeCos = await createWritableTensor("float16", [1, 1, sequenceLength, headDim]);
        state.ropeSin = await createWritableTensor("float16", [1, 1, sequenceLength, headDim]);
        state.attentionMask = await createWritableTensor(maskDataType, [1, 1, sequenceLength, totalMaskLength]);
        state.residuals = []; state.attentionOutputs = []; state.presentRows = [];
        for (let layer = 0; layer < layerCount; layer++) {
            state.residuals.push(await createTensor("float16", [1, sequenceLength, hiddenSize], { readable: profileEnabled }));
            state.attentionOutputs.push(await createTensor("float16", [1, sequenceLength, attentionWidth]));
            state.presentRows.push({});
        }
        state.finalHiddenStates = await createTensor("float16", [1, 1, hiddenSize], { readable: profileEnabled });
        if (tensorScatterKv) state.kvWriteIndex = await createWritableTensor(scatterIndexType, [1]);   // first cache row this dispatch writes
        if (scatterKv) state.kvIndices = await createWritableTensor("int32", [1, numKeyValueHeads, sequenceLength, 3]);   // (0, kv head, cache row) of every new row
        if (sequenceLength > 1 && prefillGuard) {   // sinks of the attention guard outputs (one per block of a group)
            const guardShape = sequenceLength > 1 ? [1, numAttentionHeads, totalMaskLength, 1] : [1, numKeyValueHeads, headDim, 1];   // prefill guard: max over the expanded values; staged decode guard: max over the un-expanded value cache
            state.attentionGuard = await createTensor("float16", guardShape);
            state.attentionGuards = [];
            for (let i = 0; i < prefillBlocksPerGraph; i++) state.attentionGuards.push(await createTensor("float16", guardShape));
        }
        state.tensors = () => [state.hiddenStates, state.ropeCos, state.ropeSin, state.attentionMask, state.finalHiddenStates,
            ...(state.attentionGuard ? [state.attentionGuard, ...state.attentionGuards] : []), ...state.residuals, ...state.attentionOutputs, ...state.presentRows.flatMap((rows) => [rows.present_key, rows.present_value]).filter(Boolean)];
        return state;
    };

    // -------------------------------------------------------------------------------------------------------------------
    // A "session" = everything that depends on the max length (KV cache capacity) and the prefill chunk size.
    // Only one session is kept alive at a time.
    // -------------------------------------------------------------------------------------------------------------------
    let currentSession = null;
    async function buildSession(maxLength, requestedChunkSizes) {
        const chunkSizes = [...new Set(requestedChunkSizes)].sort((a, b) => a - b), chunkSize = chunkSizes[0];   // chunkSize: the smallest one (the active set is switched per chunk)
        // cache rows: the concat forms (one-hot, staged) attend over cache + 1 new row, so the cache has maxLength - 1 rows; the in-cache forms (attendInCache, scatterND) attend over the
        // cache itself, so it has maxLength rows: the attention total length is then maxLength (a multiple of 64 for the usual 512 / 1024 / 1152 / 2048 / 4096; NPU decode attention
        // returned NaN for totals that are not, see 05 notes 27.4 / 27.14)
        const pastLength = attendInCache ? maxLength : maxLength - 1, session = { maxLength, chunkSize, chunkSizes, chunkKey: chunkSizes.join(","), optionKey: sessionOptionKey(), pastLength };
        if (maxLength % 64 !== 0 && deviceType === "npu" && !stagedKv) log("warning", `max length ${maxLength} is not a multiple of 64: on the NPU the decode attention (S=1) returned NaN for such total lengths in our tests (see 05 notes, chapter 27); kvStyle=staged (default, natural value layout) is not affected`);
        if (pastLength < chunkSizes[chunkSizes.length - 1]) throw new Error(`max length ${maxLength} is too small for prefill chunk size ${chunkSizes[chunkSizes.length - 1]}`);
        byId("pastLengthLabel").textContent = `${pastLength}`; byId("chunkSizeLabel").textContent = chunkSizes.join(" / ");
        let sessionBuildMs = 0;
        const label = (name, size = null) => `${name} (max ${maxLength}${size ? `, chunk ${size}` : ""})`;
        // prefill chunk graphs: S = chunk size, past = the whole KV cache (rows not written yet are masked); f32 mask as in the NPUW dump
        // attentionGuard "values": the NPU compiler returned WRONG attention results for S > 1 with a past cache unless the expanded value tensor has a
        // second (tiny) consumer; that extra output keeps it from fusing the value path into the attention matmul (see 05 notes, chapter 17)
        const prefillOptions = prefillGuard ? { ...graphOptions, attentionGuard: prefillGuard } : graphOptions;
        const decodeSettings = { sequenceLength: 1, pastLength, maskDataType: "float16", options: graphOptions };
        session.prefillSets = new Map(); session.decodeGraphs = {};   // prefillSets: chunk size -> { size, graphs, activations, selectors }
        const phaseEntries = [...chunkSizes.map((size) => {
            const set = { size, graphs: {} }; session.prefillSets.set(size, set);
            return ["prefill", { sequenceLength: size, pastLength, maskDataType: "float16", options: prefillOptions }, set.graphs, size];
        }), ["decode", decodeSettings, session.decodeGraphs, null]];
        for (const [phase, settings, graphs, size] of phaseEntries) {
            for (const [name, createGraph] of [["head", buildHeadGraph], ["block", buildBlockGraph], ["tail", buildTailGraph]]) {
                const groupSize = groupSizeOf(phase);
                if (name === "block" && groupSize > 1) {   // groups of K blocks (+ one smaller group for the remainder)
                    const totalBlocks = layerCount - 1, remainder = totalBlocks % groupSize;
                    graphs.blockGroups = {};
                    for (const count of [groupSize, ...(remainder ? [remainder] : [])]) {
                        if (count > totalBlocks) continue;
                        const built = await buildGraph(label(`${phase}_block_x${count}`, size), (b) => buildBlockGroupGraph(b, { ...settings, blockCount: count }), `time-${phase}-block`);
                        graphs.blockGroups[count] = built.graph; sessionBuildMs += built.buildMs;
                    }
                    continue;
                }
                const built = await buildGraph(label(`${phase}_${name}`, size), (b) => createGraph(b, settings), `time-${phase}-${name}`);
                graphs[name] = built.graph; sessionBuildMs += built.buildMs;
            }
        }
        if (stagedKv) {   // flush graph: main cache <- the staging rows (same math as the prefill chunk update with S = stagingRows)
            const flush = await buildGraph(label("kv_flush"), (b) => buildKvUpdateGraph(b, { sequenceLength: stagingRows, pastLength, valueLayout: naturalValueLayout ? "natural" : "transposed" }), "time-decode-kv_flush");
            session.flushGraph = flush.graph; sessionBuildMs += flush.buildMs;
        }
        session.buildMs = sessionBuildMs;

        // device state: KV cache (double buffered per layer, the update graph cannot write in place) + activations of both phases
        session.keyValueCache = []; session.keyValueCacheSpare = [];
        for (let layer = 0; layer < layerCount; layer++) {
            const create = async () => ({
                key: await createWritableTensor("float16", [1, numKeyValueHeads, pastLength, headDim]),
                value: await createWritableTensor("float16", naturalValueLayout ? [1, numKeyValueHeads, pastLength, headDim] : [1, numKeyValueHeads, headDim, pastLength]),   // value cache: transposed (default) or natural
            });
            const first = await create(), second = keyValueInPlace ? first : await create();   // in place: the "spare" cache IS the cache
            for (const tensor of new Set([first.key, first.value, second.key, second.value])) mlContext.writeTensor(tensor, new Float16Array(numKeyValueHeads * pastLength * headDim));
            session.keyValueCache.push(first); session.keyValueCacheSpare.push(second);
        }
        const attentionLength = (newRows) => (attendInCache ? pastLength : pastLength + newRows);   // attendInCache: attention reads the updated cache itself (length P); else concat(cache, new rows)
        const createSelectors = async (sequenceLength) => ({
            rowsToKeep: await createWritableTensor("float16", [1, 1, pastLength, 1]), rowSelector: await createWritableTensor("float16", [1, 1, pastLength, sequenceLength]) });
        for (const set of session.prefillSets.values()) { set.activations = await createActivations(set.size, attentionLength(set.size), "float16"); set.selectors = await createSelectors(set.size); }
        session.decodeActivations = await createActivations(1, stagedKv ? pastLength + stagingRows : attentionLength(1), "float16");
        session.decodeSelectors = await createSelectors(1);
        session.activatePrefill = (size) => {   // the prefill code reads session.prefillGraphs / prefillActivations / prefillSelectors / chunkSize: point them at the set of this chunk size
            const set = session.prefillSets.get(size);
            session.prefillGraphs = set.graphs; session.prefillActivations = set.activations; session.prefillSelectors = set.selectors; session.chunkSize = size;
        };
        session.activatePrefill(chunkSize);
        if (stagedKv) {   // staging buffers (double buffered per layer like the main cache) and their selectors; the flush graph has its own selectors
            const createStaging = async () => ({ key: await createWritableTensor("float16", [1, numKeyValueHeads, stagingRows, headDim]),
                                                 value: await createWritableTensor("float16", naturalValueLayout ? [1, numKeyValueHeads, stagingRows, headDim] : [1, numKeyValueHeads, headDim, stagingRows]) });
            session.stagingCache = []; session.stagingSpare = [];
            for (let layer = 0; layer < layerCount; layer++) {
                const first = await createStaging(), second = await createStaging();
                for (const tensor of [first.key, first.value, second.key, second.value]) mlContext.writeTensor(tensor, new Float16Array(numKeyValueHeads * headDim * stagingRows));
                session.stagingCache.push(first); session.stagingSpare.push(second);
            }
            session.stagingSelectors = { rowsToKeep: await createWritableTensor("float16", [1, 1, stagingRows, 1]), rowSelector: await createWritableTensor("float16", [1, 1, stagingRows, 1]) };
            session.flushSelectors = await createSelectors(stagingRows);
            session.staging = { base: 0, filled: 0 };   // main cache holds positions < base; the staging buffer holds base .. base+filled-1
            session.flushCount = 0;
        }
        log("session_ready", `Session ready: max length ${maxLength}, prefill chunk ${chunkSizes.join("+")}; build ${seconds(sessionBuildMs)}, KV cache ${Math.round(keyValueCacheMegabytes(maxLength))} MB`,
            { max_length: maxLength, prefill_chunk_size: chunkSize, prefill_chunk_sizes: chunkSizes, session_build_ms: Math.round(sessionBuildMs), kv_cache_mb: Math.round(keyValueCacheMegabytes(maxLength)) });
        return session;
    }
    // Release everything one session created: its MLTensors (KV cache, staging buffers, activations, selectors, ...) and, where the browser has MLGraph.destroy(), its compiled graphs
    // (otherwise they go with the garbage collector). Weights, the embedding table and the lm_head graph belong to the page, not to a session.
    const releaseSession = (tensors, graphs, reason = "") => {
        tensors.forEach((tensor) => tensor.destroy?.());
        let destroyedGraphs = 0;
        for (const graph of graphs) if (typeof graph.destroy === "function") { graph.destroy(); destroyedGraphs++; }
        const hasGraphDestroy = typeof MLGraph !== "undefined" && "destroy" in MLGraph.prototype;
        log("session_released", `Session released${reason ? " " + reason : ""}: ${tensors.length} tensors destroyed, ${hasGraphDestroy ? `${destroyedGraphs} graphs destroyed` : `${graphs.length} graphs left to the garbage collector (this browser has no MLGraph.destroy())`}`);
    };
    async function createSession(maxLength, requestedChunkSizes) {
        await ensureLmHead();   // not recorded as part of the session
        const tensors = [], graphs = [];
        const table = byId("buildTable");
        for (let i = table.rows.length - 1; i >= 1; i--) if (table.rows[i].cells[0].textContent !== "lm_head") table.deleteRow(i);   // the table lists the graphs of the current session (and the shared lm_head)
        tensorSink = tensors; graphSink = graphs;
        try {
            const session = await buildSession(maxLength, requestedChunkSizes);
            session.destroy = () => releaseSession(tensors, graphs);
            return session;
        } catch (error) {
            releaseSession(tensors, graphs, "after a failed build");   // a failed build must not leave tensors / graphs behind
            throw error;
        } finally { tensorSink = null; graphSink = null; }
    }
    // requested: the session options picked on the page (see applySessionOptions); a different option set rebuilds the session (graphs + KV cache), the weights stay
    async function getSession(maxLength, chunkSize, requested) {
        applySessionOptions(requested);
        const chunkSizes = prefillChunkSizesParam.length ? prefillChunkSizesParam : [chunkSize];
        if (currentSession && currentSession.maxLength === maxLength && currentSession.optionKey === sessionOptionKey() && currentSession.chunkKey === [...new Set(chunkSizes)].sort((a, b) => a - b).join(",")) return currentSession;
        currentSession?.destroy(); currentSession = null;
        currentSession = await createSession(maxLength, chunkSizes);
        return currentSession;
    }
    // Which chunk sizes to use for a prompt of `tokenCount` tokens: every chunk but the last is full, the last one is left-padded. Minimises sum(prefillFixedTokens + size); ties: fewer chunks,
    // bigger chunks first (so the padded one is the small one).
    function planPrefill(session, tokenCount) {
        const sizes = [...session.chunkSizes].sort((a, b) => b - a), memo = new Map();
        const best = (remaining) => {
            if (memo.has(remaining)) return memo.get(remaining);
            let result = null;
            for (const size of sizes) {
                const cost = prefillFixedTokens + size;
                const candidate = size >= remaining ? { cost, plan: [size] } : (() => { const rest = best(remaining - size); return { cost: cost + rest.cost, plan: [size, ...rest.plan] }; })();
                if (!result || candidate.cost < result.cost || (candidate.cost === result.cost && candidate.plan.length < result.plan.length)) result = candidate;
            }
            memo.set(remaining, result); return result;
        };
        return best(tokenCount).plan;
    }

    // -------------------------------------------------------------------------------------------------------------------
    // One forward pass: enqueue every subgraph of the chain (all host inputs of the phase are already written).
    // `lastChunk` false (non-final prefill chunk): only the KV cache matters, so TAIL and LM HEAD are skipped.
    // -------------------------------------------------------------------------------------------------------------------
    function enqueueForwardPass(session, phase, lastChunk = true, parts = null) {   // parts: { head, blocks, tail, lmHead } = run only these segments (profile=1); null = all
        const run = (name) => !parts || parts[name];
        const isPrefill = phase === "prefill";
        const graphs = isPrefill ? session.prefillGraphs : session.decodeGraphs;
        const state = isPrefill ? session.prefillActivations : session.decodeActivations, selectors = isPrefill ? session.prefillSelectors : session.decodeSelectors;
        const dispatch = (graph, inputs, outputs) => mlContext.dispatch(graph, inputs, outputs);
        // fused: the attention half writes the updated cache to the spare buffers (extra inputs/outputs of head/block); afterwards only swap
        const stagedDecode = stagedKv && !isPrefill;   // decode with a staging buffer: the fused update writes the STAGING buffer, the main cache is only read
        const updatedCaches = stagedDecode ? session.stagingSpare : session.keyValueCacheSpare, currentCaches = stagedDecode ? session.stagingCache : session.keyValueCache;
        const stagingOfLayer = (layer) => (stagedDecode ? { staging_key: session.stagingCache[layer].key, staging_value: session.stagingCache[layer].value } : {});
        const fusedInputs = stagedDecode ? { staging_rows_to_keep: session.stagingSelectors.rowsToKeep, staging_row_selector: session.stagingSelectors.rowSelector } : tensorScatterKv ? { kv_write_index: state.kvWriteIndex } : scatterKv ? { kv_indices: state.kvIndices } : { ...(kvStyle === "select" && !isPrefill ? {} : { rows_to_keep: selectors.rowsToKeep }), row_selector: selectors.rowSelector };   // decode "select" graphs have no rows_to_keep input
        const fusedOutputs = (layer) => ({ updated_key: updatedCaches[layer].key, updated_value: updatedCaches[layer].value });
        const updateKeyValueCache = (layer) => { [currentCaches[layer], updatedCaches[layer]] = [updatedCaches[layer], currentCaches[layer]]; };   // the graph wrote the updated cache into the spare tensors: swap
        const pastOfLayer = (layer) => ({ past_key: session.keyValueCache[layer].key, past_value: session.keyValueCache[layer].value });
        const shared = { rope_cos: state.ropeCos, rope_sin: state.ropeSin, attention_mask: state.attentionMask };
        const guardOutput = state.attentionGuard ? { attention_guard: state.attentionGuard } : {};

        // HEAD: embedding -> attention half of layer 0
        if (run("head")) dispatch(graphs.head, { hidden_states: state.hiddenStates, ...shared, ...pastOfLayer(0), ...stagingOfLayer(0), ...fusedInputs, ...attentionWeights(0) },
            { residual: state.residuals[0], attention_output: state.attentionOutputs[0], ...state.presentRows[0], ...guardOutput, ...fusedOutputs(0) });
        if (run("head")) updateKeyValueCache(0);
        // BLOCK i: feed-forward half of layer i + attention half of layer i+1
        const groupSize = groupSizeOf(phase);
        if (!run("blocks")) { /* skipped */ } else if (groupSize > 1) {
            for (let start = 0; start < layerCount - 1; start += groupSize) {
                const count = Math.min(groupSize, layerCount - 1 - start), inputs = { residual: state.residuals[start], attention_output: state.attentionOutputs[start], ...shared, ...fusedInputs };
                const outputs = { next_residual: state.residuals[start + count], next_attention_output: state.attentionOutputs[start + count] };
                for (let j = 0; j < count; j++) {   // block j of the group: feed-forward half of layer start+j, attention half of layer start+j+1
                    const layer = start + j, prefix = `b${j}_`, attentionLayer = layer + 1;
                    for (const [name, tensor] of Object.entries({ ...feedForwardWeights(layer), ...attentionWeights(attentionLayer), ...pastOfLayer(attentionLayer), ...stagingOfLayer(attentionLayer) })) inputs[prefix + name] = tensor;
                    if (state.attentionGuards) outputs[prefix + "attention_guard"] = state.attentionGuards[j];
                    outputs[prefix + "updated_key"] = updatedCaches[attentionLayer].key; outputs[prefix + "updated_value"] = updatedCaches[attentionLayer].value;
                }
                dispatch(graphs.blockGroups[count], inputs, outputs);
                for (let j = 0; j < count; j++) updateKeyValueCache(start + j + 1);
            }
        } else
        for (let layer = 0; layer < layerCount - 1; layer++) {
            dispatch(graphs.block,
                { residual: state.residuals[layer], attention_output: state.attentionOutputs[layer], ...shared, ...pastOfLayer(layer + 1), ...stagingOfLayer(layer + 1), ...fusedInputs, ...feedForwardWeights(layer), ...attentionWeights(layer + 1) },
                { next_residual: state.residuals[layer + 1], next_attention_output: state.attentionOutputs[layer + 1], ...state.presentRows[layer + 1], ...guardOutput, ...fusedOutputs(layer + 1) });
            updateKeyValueCache(layer + 1);
        }
        if (!lastChunk) return;
        // TAIL: feed-forward half of the last layer + final norm; LM HEAD: logits
        const last = layerCount - 1;
        if (run("tail")) dispatch(graphs.tail, { residual: state.residuals[last], attention_output: state.attentionOutputs[last], ...feedForwardWeights(last), final_norm_gamma: finalNormGamma },
            { final_hidden_states: state.finalHiddenStates });
        if (run("lmHead")) dispatch(lmHeadGraph, { final_hidden_states: state.finalHiddenStates }, { logits: logitsTensor });
    }
    const argmaxOfLogits = () => { let best = 0, bestValue = -Infinity; for (let i = 0; i < vocabularySize; i++) if (logits[i] > bestValue) { bestValue = logits[i]; best = i; } return best; };

    // -------------------------------------------------------------------------------------------------------------------
    // Prefill and decode: write the host inputs, run the chain, (read the logits)
    // -------------------------------------------------------------------------------------------------------------------
    async function runPhase(session, phase, writeHostInputs, { lastChunk = true } = {}) {
        const timing = {};
        let t = performance.now();
        highlight("stage-embedding", "stage-inputs");
        writeHostInputs();
        timing.hostPrepareMs = performance.now() - t; t = performance.now();
        highlight(`phase-${phase}`, `${phase}-head`, `${phase}-block`, `${phase}-tail`, `${phase}-lm_head`);
        enqueueForwardPass(session, phase, lastChunk);
        timing.enqueueMs = performance.now() - t; t = performance.now();
        if (!lastChunk) return { token: null, timing };        // non-final chunk: keep queueing, the next chunk's inputs are ordered after this work
        highlight(`phase-${phase}`, "stage-readback");
        await mlContext.readTensor(logitsTensor, logits);        // waits for the whole device chain
        timing.deviceWaitMs = performance.now() - t; t = performance.now();
        highlight("stage-sampling");
        const token = argmaxOfLogits();
        timing.samplingMs = performance.now() - t;
        return { token, timing };
    }

    // Chunk layout: chunks 0..k-2 are full (chunkSize tokens each, in order); the last chunk holds the remaining tokens
    // RIGHT-aligned (left padded) so that its last row is the last prompt token.
    //   chunk rows:  [ pad ... pad | token ... token ]           padCount = chunkSize - validCount
    //   attention mask row r (columns = [cache rows 0..pastLength-1 | chunk rows 0..chunkSize-1]):
    //       pad row   : sees only itself
    //       real row  : sees the cache rows written by earlier chunks (columns < startPosition) and the real rows of this chunk up to itself
    //   KV update   : cache row startPosition+i receives chunk row padCount+i  (i < validCount)
    // kvStyle=tensorScatter writes the S rows of a chunk CONTIGUOUSLY from one start row, so the left padding cannot sit in the last chunk (it would overwrite the rows of the
    // chunk before). Instead the whole prompt is padded at its FRONT: with n chunks, pad = sum(chunk sizes) - prompt length rows of padding come first, then the prompt:
    //   cache row of prompt token t = pad + t          (the pad rows sit in cache rows 0..pad-1 and are masked for every real row; RoPE uses the true position t)
    // Every chunk is full, the last chunk ends with the last prompt token (the TAIL graph still takes the last row), and decode writes row pad + position.
    function writePrefillChunkInputsTensorScatter(session, tokenIds, startPosition) {   // startPosition = first cache row of this chunk
        const { chunkSize, pastLength } = session, state = session.prefillActivations, pad = session.promptPad;
        const hiddenStates = new Float16Array(chunkSize * hiddenSize), cos = new Float16Array(chunkSize * headDim), sin = new Float16Array(chunkSize * headDim);
        const mask = new Float16Array(chunkSize * pastLength).fill(-65504);
        const firstReal = Math.max(0, pad - startPosition), firstToken = Math.max(0, startPosition - pad);   // first real row of this chunk, and its prompt token index
        const rope = ropeRows(firstToken, chunkSize - firstReal);
        for (let row = 0; row < chunkSize; row++) {
            const cacheRow = startPosition + row, token = cacheRow - pad, base = row * pastLength, index = Math.max(0, row - firstReal);
            cos.set(rope.cos.subarray(index * headDim, (index + 1) * headDim), row * headDim);
            sin.set(rope.sin.subarray(index * headDim, (index + 1) * headDim), row * headDim);
            if (token >= 0) { lookupEmbeddingRow(tokenIds[token], hiddenStates, row * hiddenSize); mask.fill(0, base + pad, base + cacheRow + 1); }   // real row: the real rows up to itself
            else mask[base + cacheRow] = 0;                                                                                                       // pad row: only itself (keeps the softmax finite)
        }
        mlContext.writeTensor(state.hiddenStates, hiddenStates); mlContext.writeTensor(state.ropeCos, cos); mlContext.writeTensor(state.ropeSin, sin);
        mlContext.writeTensor(state.attentionMask, mask); mlContext.writeTensor(state.kvWriteIndex, writeIndexData(startPosition));
    }
    function writePrefillChunkInputs(session, tokenIds, startPosition) {
        if (tensorScatterKv) return writePrefillChunkInputsTensorScatter(session, tokenIds, startPosition);
        const { chunkSize, pastLength } = session, state = session.prefillActivations;   // chunkSize: the size of the ACTIVE prefill set
        const validCount = Math.min(chunkSize, tokenIds.length - startPosition), padCount = chunkSize - validCount;
        const totalLength = attendInCache ? pastLength : pastLength + chunkSize;
        const hiddenStates = new Float16Array(chunkSize * hiddenSize);
        for (let i = 0; i < validCount; i++) lookupEmbeddingRow(tokenIds[startPosition + i], hiddenStates, (padCount + i) * hiddenSize);
        const rope = ropeRows(startPosition, validCount), cos = new Float16Array(chunkSize * headDim), sin = new Float16Array(chunkSize * headDim);
        for (let row = 0; row < chunkSize; row++) {                 // padded rows reuse the first real position
            const index = Math.max(0, row - padCount);
            cos.set(rope.cos.subarray(index * headDim, (index + 1) * headDim), row * headDim);
            sin.set(rope.sin.subarray(index * headDim, (index + 1) * headDim), row * headDim);
        }
        const mask = new Float16Array(chunkSize * totalLength).fill(-65504);
        for (let row = 0; row < chunkSize; row++) {
            const base = row * totalLength;
            if (attendInCache) {   // columns are cache rows only: the chunk's rows were written into the cache before attention
                if (row < padCount) mask[base + (scatterKv ? Math.min(pastLength - 1, startPosition + validCount + row) : 0)] = 0;   // pad row: sees only the cache row it is parked in (one-hot: pad rows are not stored, it sees row 0 just to keep the softmax finite)
                else mask.fill(0, base, base + startPosition + (row - padCount) + 1);                               // real row: earlier chunks + this chunk's real rows up to itself
                continue;
            }
            if (row < padCount) { mask[base + pastLength + row] = 0; continue; }
            mask.fill(0, base, base + startPosition);                                        // cache rows from earlier chunks
            mask.fill(0, base + pastLength + padCount, base + pastLength + row + 1);         // real rows of this chunk up to the row itself
        }
        const rowsToKeep = new Float16Array(pastLength).fill(1), rowSelector = new Float16Array(pastLength * chunkSize);
        for (let i = 0; i < validCount; i++) { rowsToKeep[startPosition + i] = 0; rowSelector[(startPosition + i) * chunkSize + padCount + i] = 1; }
        mlContext.writeTensor(state.hiddenStates, hiddenStates); mlContext.writeTensor(state.ropeCos, cos); mlContext.writeTensor(state.ropeSin, sin);
        mlContext.writeTensor(state.attentionMask, mask);
        if (scatterKv) {   // real rows go to cache rows startPosition.., pad rows are parked behind them (those rows are masked / overwritten later)
            const indices = new Int32Array(numKeyValueHeads * chunkSize * 3);
            for (let h = 0; h < numKeyValueHeads; h++) for (let row = 0; row < chunkSize; row++) {
                const cacheRow = row < padCount ? Math.min(pastLength - 1, startPosition + validCount + row) : startPosition + (row - padCount);
                const at = (h * chunkSize + row) * 3; indices[at] = 0; indices[at + 1] = h; indices[at + 2] = cacheRow;
            }
            mlContext.writeTensor(state.kvIndices, indices);
        } else {
            mlContext.writeTensor(session.prefillSelectors.rowsToKeep, rowsToKeep); mlContext.writeTensor(session.prefillSelectors.rowSelector, rowSelector);
        }
    }
    function writeDecodeInputs(session, tokenId, position) {
        const state = session.decodeActivations, { pastLength } = session, totalLength = stagedKv ? pastLength + stagingRows : attendInCache ? pastLength : pastLength + 1;
        const hiddenStates = new Float16Array(hiddenSize); lookupEmbeddingRow(tokenId, hiddenStates, 0);
        const rope = ropeRows(position, 1);
        const mask = new Float16Array(totalLength).fill(-65504);
        if (stagedKv) {   // columns = [main cache rows 0..P-1 | staging rows 0..R-1]: main rows below `base` and the staging rows up to (and including) the new token
            const { base, filled } = session.staging;
            mask.fill(0, 0, base); mask.fill(0, pastLength, pastLength + filled + 1);
            const stagingKeep = new Float16Array(stagingRows).fill(1), stagingSelector = new Float16Array(stagingRows);
            stagingKeep[filled] = 0; stagingSelector[filled] = 1;
            mlContext.writeTensor(session.stagingSelectors.rowsToKeep, stagingKeep); mlContext.writeTensor(session.stagingSelectors.rowSelector, stagingSelector);
        } else if (attendInCache) mask.fill(0, tensorScatterKv ? session.promptPad : 0, (tensorScatterKv ? session.promptPad : 0) + position + 1);           // cache rows 0..position (the new token was written into row `position`)
        else { mask.fill(0, 0, position); mask[pastLength] = 0; }          // valid past rows + the new token (last column)
        const rowsToKeep = new Float16Array(pastLength).fill(1), rowSelector = new Float16Array(pastLength);
        rowsToKeep[position] = 0; rowSelector[position] = 1;                                                   // the new token's row goes to cache row `position`
        mlContext.writeTensor(state.hiddenStates, hiddenStates); mlContext.writeTensor(state.ropeCos, rope.cos); mlContext.writeTensor(state.ropeSin, rope.sin);
        mlContext.writeTensor(state.attentionMask, mask);
        if (stagedKv) {
            // nothing else: the update of the staging buffer uses the staging selectors written above
        } else if (tensorScatterKv) {
            mlContext.writeTensor(state.kvWriteIndex, writeIndexData(session.promptPad + position));   // cache row of the new token
        } else if (scatterKv) {
            const indices = new Int32Array(numKeyValueHeads * 3);
            for (let h = 0; h < numKeyValueHeads; h++) { indices[h * 3] = 0; indices[h * 3 + 1] = h; indices[h * 3 + 2] = position; }
            mlContext.writeTensor(state.kvIndices, indices);
        } else {
            mlContext.writeTensor(session.decodeSelectors.rowsToKeep, rowsToKeep); mlContext.writeTensor(session.decodeSelectors.rowSelector, rowSelector);
        }
    }

    // staged KV: when the staging buffer is full, move its rows into the main cache (one flush dispatch per layer, enqueued like everything else)
    function flushStaging(session) {
        const { base } = session.staging, rows = session.pastLength;
        const rowsToKeep = new Float16Array(rows).fill(1), rowSelector = new Float16Array(rows * stagingRows);
        for (let i = 0; i < stagingRows && base + i < rows; i++) { rowsToKeep[base + i] = 0; rowSelector[(base + i) * stagingRows + i] = 1; }   // staging row i -> main cache row base+i
        mlContext.writeTensor(session.flushSelectors.rowsToKeep, rowsToKeep); mlContext.writeTensor(session.flushSelectors.rowSelector, rowSelector);
        for (let layer = 0; layer < layerCount; layer++) {
            mlContext.dispatch(session.flushGraph, {
                past_key: session.keyValueCache[layer].key, past_value: session.keyValueCache[layer].value,
                new_key: session.stagingCache[layer].key, new_value: session.stagingCache[layer].value,
                rows_to_keep: session.flushSelectors.rowsToKeep, row_selector: session.flushSelectors.rowSelector,
            }, { updated_key: session.keyValueCacheSpare[layer].key, updated_value: session.keyValueCacheSpare[layer].value });
            [session.keyValueCache[layer], session.keyValueCacheSpare[layer]] = [session.keyValueCacheSpare[layer], session.keyValueCache[layer]];
        }
        session.staging.base += stagingRows; session.staging.filled = 0; session.flushCount++;
    }

    // -------------------------------------------------------------------------------------------------------------------
    // Generation
    // -------------------------------------------------------------------------------------------------------------------
    const blockDispatchCount = () => (blocksPerGraph > 1 ? Math.ceil((layerCount - 1) / blocksPerGraph) : layerCount - 1);
    const dispatchCountPerStep = () => 1 + blockDispatchCount() + 1 + 1 + 0;   // head + blocks + tail + lm_head
    // profile=1: where does a decode step go? Re-runs the step the next token would take (same inputs, results are discarded; the real generation is over) in two ways:
    //  (a) segment by segment, each followed by a readTensor sync: head | blocks | tail | lm_head  -> JS enqueue time and device wait of every segment
    //  (b) as one chain with a single sync at the end, exactly like a normal step
    // plus the round trip of a readTensor on an idle device. sum(a) - (b) is what the three extra syncs cost.
    async function profileDecode(session, token, position) {
        setStatus("profiling decode segments");
        if (stagedKv && session.staging.filled >= stagingRows) flushStaging(session);
        const decodeState = session.decodeActivations, last = layerCount - 1, hiddenBuffer = new Float16Array(hiddenSize);
        const segments = [
            ["HEAD", { head: true }, decodeState.residuals[0], hiddenBuffer, "layer 0 attention half: 1 dispatch"],
            [`BLOCKs (${blockDispatchCount()} dispatches)`, { blocks: true }, decodeState.residuals[last], hiddenBuffer, "FFN of layer i + attention of layer i+1, 35 times"],
            ["TAIL", { tail: true }, decodeState.finalHiddenStates, hiddenBuffer, "last FFN + final RMSNorm"],
            ["LM HEAD + read logits", { lmHead: true }, logitsTensor, logits, "389 MB weights; the sync reads 151936 logits"],
        ];
        const totals = segments.map(() => ({ enqueue: 0, wait: 0 })), full = { host: 0, enqueue: 0, wait: 0 }, idle = { wait: 0 };
        const warmup = 3, runs = 20;
        for (let i = 0; i < warmup + runs; i++) {
            const measure = i >= warmup;
            let start = performance.now();
            writeDecodeInputs(session, token, position);
            if (measure) full.host += performance.now() - start;
            for (let k = 0; k < segments.length; k++) {      // (a) every segment followed by a sync
                const [, parts, target, buffer] = segments[k];
                start = performance.now(); enqueueForwardPass(session, "decode", true, parts); const enqueued = performance.now();
                await mlContext.readTensor(target, buffer); const done = performance.now();
                if (measure) { totals[k].enqueue += enqueued - start; totals[k].wait += done - enqueued; }
            }
            start = performance.now(); await mlContext.readTensor(logitsTensor, logits);     // the device is idle: this is the pure round trip
            if (measure) idle.wait += performance.now() - start;
            start = performance.now(); enqueueForwardPass(session, "decode", true); const enqueued = performance.now();   // (b) one chain, one sync
            await mlContext.readTensor(logitsTensor, logits); const done = performance.now();
            if (measure) { full.enqueue += enqueued - start; full.wait += done - enqueued; }
        }
        const mean = (value) => rounded(value / runs);
        const rows = segments.map(([name, , , , tip], k) => [name, mean(totals[k].enqueue), mean(totals[k].wait), mean(totals[k].enqueue + totals[k].wait), tip, "segment"]);
        const sumTotal = totals.reduce((sum, t) => sum + t.enqueue + t.wait, 0), fullTotal = full.enqueue + full.wait;
        rows.push(["Sum of the 4 segments (4 syncs)", mean(totals.reduce((sum, t) => sum + t.enqueue, 0)), mean(totals.reduce((sum, t) => sum + t.wait, 0)), mean(sumTotal), "each segment waits for the device before the next one is queued", "sum"]);
        rows.push(["Whole chain, 1 sync (= a normal step)", mean(full.enqueue), mean(full.wait), mean(fullTotal), "all dispatches queued back to back, one readTensor at the end; host input writing is not included", "full"]);
        rows.push(["Cost of the 3 extra syncs", "", "", mean(sumTotal - fullTotal), "sum of segments minus the whole chain", "diff"]);
        rows.push(["Idle readTensor round trip", "", mean(idle.wait), mean(idle.wait), "readTensor of the logits when nothing is queued: the floor of every sync", "idle"]);
        rows.push(["Host: write step inputs", "", "", mean(full.host), "embedding lookup + writing rope / mask / selectors", "host"]);
        const table = byId("profileTable");
        while (table.rows.length > 1) table.deleteRow(1);
        for (const [name, enqueue, wait, total, tip, kind] of rows) {
            const row = table.insertRow(); row.className = `p-${kind}`;
            const nameCell = row.insertCell(); nameCell.textContent = name; nameCell.dataset.tip = tip; nameCell.classList.add("has-tip");
            for (const value of [enqueue, wait, total]) { const cell = row.insertCell(); cell.textContent = value; cell.className = "num"; }
        }
        byId("profileCard").style.display = "";
        log("decode_profile", `Decode profile (${runs} runs): ` + rows.map(([name, , , total]) => `${name} ${total} ms`).join("; "),
            { runs, segments: rows.map(([name, enqueue, wait, total]) => ({ name, enqueue_ms: enqueue, wait_ms: wait, total_ms: total })) });
    }
    // options: { onText(text) (the answer so far), signal (AbortSignal: stop) }; this graph set answers every message on its own (no conversation history)
    async function generate(session, userText, maxNewTokens, options = {}) {
        const limitText = options.autoMax ? "" : `/${maxNewTokens}`, showText = options.onText ?? (() => {});
        const prompt = `<|im_start|>user\n${userText}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`;   // Qwen3, thinking disabled
        highlight("stage-tokenizer");
        const tokenIds = Array.from(tokenizer.encode(prompt));
        if (tokenIds.length >= session.pastLength) throw new Error(`prompt has ${tokenIds.length} tokens but max length is ${session.maxLength}`);
        const plan = planPrefill(session, tokenIds.length), chunkCount = plan.length, chunkDescription = plan.join("+");
        const planRows = plan.reduce((sum, size) => sum + size, 0);
        session.promptPad = tensorScatterKv ? planRows - tokenIds.length : 0;   // tensorScatter: padding rows in FRONT of the prompt (see writePrefillChunkInputsTensorScatter)
        if (tensorScatterKv && planRows > session.pastLength) throw new Error(`the prefill chunks (${planRows} rows) do not fit into the ${session.pastLength}-row cache`);
        showText(""); byId("summaryLine").textContent = `prompt: ${tokenIds.length} tokens …`;
        log("generation_started", `Generation started: max length ${session.maxLength}, ${tokenIds.length} prompt tokens in ${chunkCount} chunk(s) (${chunkDescription}), up to ${maxNewTokens} new tokens`,
            { max_length: session.maxLength, prompt_tokens: tokenIds.length, prefill_chunks: chunkCount, prefill_plan: plan });
        const generationStart = performance.now();

        // prefill: chunk by chunk; only the last chunk reads back logits
        let prefill = null;
        const chunkEnqueueMs = [];
        let chunkStart = 0;
        for (let chunk = 0; chunk < chunkCount; chunk++) {
            options.onPrefill?.(chunk, chunkCount);
            if (options.signal?.aborted) { highlight(); setStatus("ready"); return { text: "", stopped: true, promptTokens: tokenIds.length, imageTokens: 0, generated: 0, prefillMs: 0, visionMs: 0, buildMs: 0, preprocessMs: 0, tpotMs: 0, tps: 0, inferenceMs: 0, grid: null, pixels: "", detail: "", images: [], capacity: session.pastLength }; }
            setStatus(`prefill chunk ${chunk + 1}/${chunkCount}`);
            const lastChunk = chunk === chunkCount - 1, startPosition = chunkStart;
            session.activatePrefill(plan[chunk]); chunkStart += plan[chunk];
            const result = await runPhase(session, "prefill", () => writePrefillChunkInputs(session, tokenIds, startPosition), { lastChunk });
            chunkEnqueueMs.push(result.timing.hostPrepareMs + result.timing.enqueueMs);
            if (lastChunk) prefill = result;
        }
        const prefillMs = performance.now() - generationStart;
        options.onFirstToken?.({ prefillMs });
        log("prefill_finished", `Prefill finished in ${seconds(prefillMs)} (time to first token): ${chunkCount} chunk(s), last chunk host=${rounded(prefill.timing.hostPrepareMs)}ms enqueue=${rounded(prefill.timing.enqueueMs)}ms device wait=${rounded(prefill.timing.deviceWaitMs)}ms`,
            { max_length: session.maxLength, prefill_chunks: chunkCount, prefill_ms: Math.round(prefillMs), ...prefill.timing });

        const generated = [], stepTimings = [];
        let token = prefill.token, position = tokenIds.length;
        if (stagedKv) { session.staging.base = tokenIds.length; session.staging.filled = 0; session.flushCount = 0; }   // the prompt is in the main cache, the staging buffer is empty
        for (let step = 0; step < maxNewTokens && !END_OF_TEXT_TOKENS.has(token) && session.promptPad + position < session.pastLength && !options.signal?.aborted; step++) {
            generated.push(token);
            showText(tokenizer.decode(generated, { skip_special_tokens: true }), generated.length);   // rendered as Markdown, at most every 100 ms; the count feeds the live numbers
            setStatus(`decode step ${step + 1}${limitText}`);
            const stepStart = performance.now();
            if (stagedKv && session.staging.filled === stagingRows) flushStaging(session);   // counted in this step's time
            const result = await runPhase(session, "decode", () => writeDecodeInputs(session, token, position));
            token = result.token; position++;
            if (stagedKv) session.staging.filled++;
            result.timing.totalMs = performance.now() - stepStart;
            stepTimings.push(result.timing);
            if (step < 3 || (step + 1) % 16 === 0) log("decode_step", `Decode step ${step + 1}: ${rounded(result.timing.totalMs)} ms (host ${rounded(result.timing.hostPrepareMs)}, enqueue ${rounded(result.timing.enqueueMs)}, device wait ${rounded(result.timing.deviceWaitMs)}, sampling ${rounded(result.timing.samplingMs)})`, { max_length: session.maxLength, step: step + 1, ...result.timing });
        }
        if (!END_OF_TEXT_TOKENS.has(token)) generated.push(token);
        const answer = tokenizer.decode(generated, { skip_special_tokens: true });
        showText(answer);   // the log below gets the RAW text
        highlight();

        const inferenceMs = performance.now() - generationStart;
        const average = (key) => (stepTimings.length ? stepTimings.reduce((sum, timing) => sum + timing[key], 0) / stepTimings.length : 0);
        const timePerOutputTokenMs = average("totalMs"), tokensPerSecond = timePerOutputTokenMs ? 1000 / timePerOutputTokenMs : 0;
        const blockDispatches = blockDispatchCount();
        setCell("sum-prefill", seconds(prefillMs), `${tokenIds.length} prompt tokens in ${chunkCount} chunk(s): ${chunkDescription}`);
        setCell("sum-decode", `${rounded(timePerOutputTokenMs)} ms/token`, `${rounded(tokensPerSecond)} tokens/s over ${stepTimings.length} decode steps`);
        setCell("sum-inference", seconds(inferenceMs));
        setMetric("metric-ttft", (prefillMs / 1000).toFixed(2), "s", `${tokenIds.length} prompt tokens · ${chunkCount} chunk${chunkCount > 1 ? "s" : ""} (${chunkDescription})`);
        setMetric("metric-tpot", rounded(timePerOutputTokenMs), "ms/token", `${stepTimings.length} decode steps · ${dispatchCountPerStep()} dispatches per step`);
        setMetric("metric-tps", rounded(tokensPerSecond), "tokens/s", `KV ${kvStyle}${stagedKv ? ` ${stagingRows}` : ""} · blocks/graph ${blocksPerGraph}${prefillBlocksPerGraph !== blocksPerGraph ? ` (prefill ${prefillBlocksPerGraph})` : ""}`);
        byId("summaryLine").textContent = `max length ${session.maxLength} · prompt ${tokenIds.length} tokens · ${generated.length} generated · total inference ${seconds(inferenceMs)}`;
        fillTimingTable([
            ["Host: inputs", rounded(average("hostPrepareMs")), "JavaScript work before the dispatches: embedding lookup + writing the step inputs", "host"],
            ["Enqueue", rounded(average("enqueueMs")), `${dispatchCountPerStep()} dispatches (head, ${blockDispatches} block graph(s)${blocksPerGraph > 1 ? ` of up to ${blocksPerGraph} blocks` : ""}, tail, lm_head); only queued here`, "enqueue"],
            ["Device wait", rounded(average("deviceWaitMs")), "read logits: time until the device finished the whole chain", "device"],
            ["Host: argmax", rounded(average("samplingMs")), "greedy sampling over 151936 logits", "sample"],
            ["Total = TPOT", rounded(timePerOutputTokenMs), "time per generated token", "total"],
        ]);
        log("generation_finished", `Generated ${generated.length} tokens: TTFT ${seconds(prefillMs)}, TPOT ${rounded(timePerOutputTokenMs)} ms/token (${rounded(tokensPerSecond)} tokens/s)`,
            { max_length: session.maxLength, prefill_chunk_size: session.chunkSize, prefill_plan: plan, prompt_tokens: tokenIds.length, prefill_chunks: chunkCount, ttft_ms: Math.round(prefillMs),
              tpot_ms: rounded(timePerOutputTokenMs), tokens_per_second: rounded(tokensPerSecond), decode_steps: stepTimings.length, inference_ms: Math.round(inferenceMs),
              generated_token_ids: generated, text: answer, ...(stagedKv ? { kv_flushes: session.flushCount, staging_rows: stagingRows } : {}) });
        if (profileEnabled && !options.signal?.aborted && session.promptPad + position < session.pastLength) await profileDecode(session, token, position);
        setStatus("ready");
        return { text: answer, stopped: !!options.signal?.aborted, promptTokens: tokenIds.length, imageTokens: 0, generated: generated.length, prefillMs, visionMs: 0, buildMs: 0, preprocessMs: 0, tpotMs: timePerOutputTokenMs, tps: tokensPerSecond, inferenceMs, grid: null, pixels: "", detail: "", images: [], capacity: session.pastLength };
    }

    byId("sum-load").textContent = seconds(weightLoadMs);
    log("shared_ready", `Shared part ready in ${seconds(performance.now() - pageStartTime)}: load weights ${seconds(weightLoadMs)} + lm_head graph ${seconds(sharedBuildMs)} + other`,
        { load_weights_ms: Math.round(weightLoadMs), shared_build_ms: Math.round(sharedBuildMs) });
    const countPromptTokens = (userText) => tokenizer.encode(`<|im_start|>user
${userText}<|im_end|>
<|im_start|>assistant
<think>

</think>

`).length;
    return { getSession, currentSession: () => currentSession, generate, get sharedBuildMs() { return sharedBuildMs; }, countPromptTokens, multiTurn: false, countTurns: (turns) => countPromptTokens(turns[turns.length - 1].user) };
}

// ---------------------------------------------------------------------------------------------------------------------
// Page flow: nothing is loaded until the user picks a max length / chunk size and presses "Load model".
// ---------------------------------------------------------------------------------------------------------------------
async function run() {
    const overlays = createOverlays();   // ONE transient overlay at a time: the Details popover, the picture lightbox, the drawer of the left column (overlay.js)
    createTooltips();
    const maxLengthSelect = byId("maxLengthSelect"), chunkSizeSelect = byId("chunkSizeSelect");
    for (const length of [512, 1024, 2048, 4096, defaultMaxLength].sort((a, b) => a - b)) {
        if (![...maxLengthSelect.options].some((option) => +option.value === length)) maxLengthSelect.add(new Option("", length));
    }
    for (const option of maxLengthSelect.options) option.textContent = `${option.value} tokens  (KV cache ${Math.round(keyValueCacheMegabytes(+option.value))} MB)`;
    for (const size of [32, 64, 128, 256, 512, defaultChunkSize].sort((a, b) => a - b)) {
        if (![...chunkSizeSelect.options].some((option) => +option.value === size)) chunkSizeSelect.add(new Option(`${size} tokens`, size));
    }
    maxLengthSelect.value = defaultMaxLength; chunkSizeSelect.value = defaultChunkSize;
    // session options (applied when the session is (re)built, i.e. at "Load model" / the next "Generate"): initial values come from the URL, changes are written back to the URL
    const deviceSelect = byId("deviceSelect");
    for (const device of ["npu", "gpu", "cpu"]) deviceSelect.add(new Option(device.toUpperCase(), device));
    deviceSelect.value = deviceType;
    if (deviceType !== "npu") { const tag = byId("deviceTag"); tag.textContent = deviceType.toUpperCase(); tag.className = `devtag ${deviceType}`; tag.hidden = false; }   // the device is chosen by the URL only; anything but the NPU is shown as a tag
    deviceSelect.addEventListener("change", () => { syncUrl(); location.reload(); });   // a different device needs a new WebNN context and new weight tensors: simplest and safest is a fresh page
    // model: the built-in hand-written Qwen3-4B graphs (all options) or a package written by `m2w compile` (see chat-package.js); a different model reloads the page
    const modelSelect = byId("modelSelect");
    const listed = await listPackages(), packages = listed.filter((entry) => !entry.dev || devMode || entry.id === requestedModel);
    // the model of a page opened without model=: the entry flagged `default` in models.json (bench/tools/sync-packages.sh: Aion), else the Aion package by name, else the first one listed; without any package the hand-written graphs (dev baseline) are all there is
    const defaults = listed.filter((entry) => !entry.dev), fallback = defaults.find((entry) => entry.default) ?? defaults.find((entry) => entry.id === "aion-2.3b-i8") ?? defaults[0] ?? null;
    let modelId = requestedModel ?? fallback?.id ?? "js", retiredNote = "";
    if (requestedModel === "js" && !devMode && fallback) { modelId = fallback.id; retiredNote = `The built-in Qwen3-4B was retired; showing ${modelName(fallback.label)}.`; }
    const devEntries = packages.filter((entry) => entry.dev);   // experiments and test models (?dev=1, or the one the URL names): their own group at the end
    for (const entry of packages) if (!entry.dev) modelSelect.add(new Option(entry.label, entry.id));
    if (devEntries.length || devMode || modelId === "js") {
        const group = document.createElement("optgroup"); group.label = "Experiments and tests";
        if (devMode || modelId === "js") group.append(new Option("Qwen3-4B · hand-written graphs (dev)", "js"));
        for (const entry of devEntries) group.append(new Option(entry.label, entry.id));
        modelSelect.append(group);
    }
    if (![...modelSelect.options].some((option) => option.value === modelId)) modelSelect.add(new Option(`${modelId} (not found in packages/models.json)`, modelId));
    modelSelect.value = modelId;
    modelSelect.addEventListener("change", () => {
        const url = new URL(location.href);
        url.searchParams.set("model", modelSelect.value);
        for (const key of ["maxLength", "prefillChunkSize", "blocksPerGraph", "prefillBlocksPerGraph", "prefillChunkSizes", "kvStyle", "stagingRows", "computeType", "pastLength", "P", "chunk", "bpg", "pbpg", "chunks", "dt"]) url.searchParams.delete(key);
        liveUi?.stop(); cameraUi?.stop(); location.href = url;
    });
    const packageEntry = modelId === "js" ? null : packages.find((entry) => entry.id === modelId);
    const packageMode = !!packageEntry;
    const computeTypeSelect = byId("computeTypeSelect"), kvStyleSelect = byId("kvStyleSelect"), stagingRowsSelect = byId("stagingRowsSelect"), blocksSelect = byId("blocksPerGraphSelect"), prefillBlocksSelect = byId("prefillBlocksPerGraphSelect"), chunkSizesInput = byId("chunkSizesInput");
    const addChoice = (select, value, text = String(value)) => { if (![...select.options].some((option) => option.value === String(value))) select.add(new Option(text, value)); };
    const kvStyleLabels = { staged: "staged (default)", onehot: "one-hot (whole cache every step)", scatterND: "scatterND (in-graph)", tensorScatter: "tensorScatter (in-graph)" };
    for (const style of ["staged", "onehot", "scatterND", "tensorScatter"]) addChoice(kvStyleSelect, style, kvStyleLabels[style]);
    for (const rows of [32, 64, 128]) addChoice(stagingRowsSelect, rows);
    for (const count of [1, 2, 3, 5, 7, 35]) { addChoice(blocksSelect, count); addChoice(prefillBlocksSelect, count); }
    addChoice(kvStyleSelect, kvStyle); addChoice(stagingRowsSelect, urlSessionOptions.stagingRows); addChoice(blocksSelect, urlSessionOptions.blocksPerGraph);
    if (urlSessionOptions.prefillBlocksPerGraph) addChoice(prefillBlocksSelect, urlSessionOptions.prefillBlocksPerGraph);
    for (const [value, text] of [["float32", "float32 (default)"], ["float16", "float16"]]) addChoice(computeTypeSelect, value, text);
    computeTypeSelect.value = computeType;
    kvStyleSelect.value = kvStyle; stagingRowsSelect.value = urlSessionOptions.stagingRows; blocksSelect.value = urlSessionOptions.blocksPerGraph;
    prefillBlocksSelect.value = urlSessionOptions.prefillBlocksPerGraph || 0; chunkSizesInput.value = urlSessionOptions.chunkSizes.join(",");
    let chunkGroup = null, cameraUi = null, liveUi = null, fileAttach = null, closeCamOptions = () => {}, offerSmaller = () => {}, packageControls = null, attachments = null, videoAttach = null, busy = false, packageInfo = "", packagePeek = null, packageChatFormat = false, attachmentsChanged = () => {}, annotateLengths = () => {}, specMemoryOn = () => false;
    // the image tower (a package that has one): loaded with the model, a picture attached to a message gets the grid preset the runtime chooses from its size and the Detail level; graphs of a preset are built on first use.
    // URL: visionGrids=24x24,16x24 (advanced: only these presets may be chosen)   vision=0 | visionGrids=none (load no image tower)   detail=auto|low|high   image=<url> (attached to the first message)   question=<text> (the message; with autoRun it is sent)   tab=vision (kept: autoRun then needs image=)
    const visionSetting = () => {   // true: every preset of the package | [[h, w], ...] the override | null: no image tower
        const text = (query.get("visionGrids") ?? "").trim().toLowerCase();
        if (query.get("vision") === "0" || text === "none") return null;
        return text ? text.split(/[\s,]+/).filter(Boolean).map((g) => g.split("x").map(Number)) : true;
    };
    if (packageMode) {   // the options of a package are what it was compiled with: fill the selects from its plan and lock the rest
        const peek = await peekPackage(packageEntry.url);
        packagePeek = peek; packageChatFormat = !!peek.chatFormat;
        renderPipeline(byId("pipelineBody"), byId("pipelineSummary"), peek);   // the diagram of THIS package (layer kinds, KV sharing, host work, image tower ...), written from its model.json / plan.json
        packageControls = setupPackageControls(peek, { maxLengthSelect, chunkSizeSelect, blocksSelect, prefillBlocksSelect, kvStyleSelect, stagingRowsSelect, computeTypeSelect, chunkSizesInput },
            { kvStyle: query.get("kvStyle"), computeType: query.get("computeType") ?? query.get("dt"), stagingRows: query.get("stagingRows"), blocksPerGraph: query.get("blocksPerGraph") ?? query.get("bpg"), prefillBlocksPerGraph: query.get("prefillBlocksPerGraph") ?? query.get("pbpg"),
              chunkGiven: !!(query.get("prefillChunkSize") ?? query.get("chunk")), chunkSizes: urlSessionOptions.chunkSizes });
        const want = (select, value) => { if (value && [...select.options].some((option) => option.value === String(value))) select.value = value; };
        // every max length chip shows the memory it is expected to need (an estimate); the default is what the plan recommends (plan.recommended.max_length), else the first length; the URL maxLength wins
        annotateLengths = () => annotateMaxLengths(maxLengthSelect, peek, peek.plan.vision && visionSetting() !== null, specMemoryOn(), parseLmHead((name) => query.get(name), true).option);   // again whenever the speculative decoding switch / support changes
        annotateLengths();
        want(maxLengthSelect, query.get("maxLength") ?? peek.plan.recommended?.max_length); maxLengthSelect.dispatchEvent(new Event("change"));
        if (query.get("maxLength") && maxLengthSelect.value !== query.get("maxLength")) {   // the package only has the lengths it was compiled with: say so instead of silently using another one
            const have = [...maxLengthSelect.options].map((option) => option.value).join(", ");
            byId("optionWarning").textContent = `Max length ${query.get("maxLength")} is not available for this model (it has ${have}): using ${maxLengthSelect.value}.`;
            log("option_not_available", byId("optionWarning").textContent, { requested_max_length: +query.get("maxLength"), available_max_lengths: [...maxLengthSelect.options].map((option) => +option.value) });
        }
        want(chunkSizeSelect, query.get("prefillChunkSize") ?? query.get("chunk"));
        {   // sizes a URL asks for that the package has no graphs for cannot work (they are compiled ahead of time): say so, in plain words
            const have = [...chunkSizeSelect.options].map((option) => +option.value), missing = ignoredSizes([...urlSessionOptions.chunkSizes, +(query.get("prefillChunkSize") ?? query.get("chunk")) || 0], have);
            if (missing.length) {
                const text = `Prefill chunk size${missing.length > 1 ? "s" : ""} ${missing.join(", ")} ${missing.length > 1 ? "are" : "is"} not in this model package (it has ${have.join(", ")}): ignored.`;
                byId("optionWarning").textContent = [byId("optionWarning").textContent, text].filter(Boolean).join(" ");
                log("option_not_available", text, { requested_chunk_sizes: missing, available_chunk_sizes: have });
            }
        }
        const fitBox = byId("fitWarning");
        offerSmaller = (error, length) => {   // a load that fails with a memory / size error: one click to the next smaller length
            const smaller = nextSmallerLength([...maxLengthSelect.options].map((option) => +option.value), length);
            if (!smaller || !looksLikeMemoryError(error)) return;
            const button = document.createElement("button"); button.type = "button"; button.className = "btn"; button.textContent = `Try ${smaller}`;
            fitBox.hidden = false; fitBox.replaceChildren(`Loading failed at max length ${length}. A shorter length uses less memory. `, button);
            button.onclick = () => { maxLengthSelect.value = String(smaller); maxLengthSelect.dispatchEvent(new Event("change")); loadModel(); };
        };
        if (peek.plan.vision && visionSetting() !== null) {   // Qwen3.5 with an image tower: Attach image in the composer
            for (const element of document.querySelectorAll(".vision-only")) element.hidden = false;
            const override = visionSetting(), detail = ["low", "auto", "high"].includes(query.get("detail")) ? query.get("detail") : "auto";
            attachments = createAttachments({ byId, overlays, log, spec: peek.model.vision, video: peek.model.vision.video_token_id !== undefined, presets: override === true ? peek.plan.vision.presets.map((p) => p.grid) : override, detail,
                onChange: () => attachmentsChanged(), onDetail: () => { syncUrl(); videoAttach?.refresh(); }, setText: (text) => { byId("prompt").value = text; byId("promptPreset").value = "custom"; attachmentsChanged(); } });
            if (peek.model.vision.video_token_id !== undefined) {   // Qwen3.5: a video in the composer (video-attach.js); the sampling rate is a small control in Advanced
                for (const element of document.querySelectorAll(".video-only")) element.hidden = false;
                chipGroup(byId("videoFpsSelect"), { variant: "segmented", label: "Video frames per second" });
                byId("videoFpsSelect").value = String(SAMPLE_FPS.includes(+query.get("videoFps")) ? +query.get("videoFps") : 1);
                videoAttach = createVideoAttach({ byId, host: { spec: peek.model.vision, presets: attachments.presets, detail: () => attachments.detail, fps: () => +byId("videoFpsSelect").value || 1, budget: () => videoBudgetNow(), log, notify: (text, warn) => setHint(text, warn), onChange: () => attachmentsChanged() } });
                byId("videoFpsSelect").addEventListener("change", () => videoAttach.refresh());
            }
            cameraUi = createCameraUi({ byId, attachments, log, onChange: () => attachmentsChanged(), onClose: () => { liveUi?.show(false); closeCamOptions(); } });   // the camera: a snapshot is a picture like any other
            const visionSpec = peek.model.vision;
            liveUi = createLiveUi({ byId, camera: cameraUi, attachments, params: parseLiveParams(query), log, host: {   // the live mode: captions of the latest camera frame, no history (live-ui.js, live-loop.js)
                ensureLoaded: async () => { if (!model) await loadModel(); return !!model; },
                isBusy: () => busy || generating,
                lock: (width, height, detail) => { const grid = chooseGrid(attachments.presets, width, height, visionSpec.patch_size, detail); return { grid, tokens: imageTokenCount(grid, visionSpec.merge_size) }; },
                prepare: (grid) => model.vision.ensure(grid),   // the vision graphs of the locked grid are built now, not at the first frame
                ask: ({ frame, grid, detail, maxNewTokens, instruction, signal, onText }) => model.generate(model.currentSession(), instruction, maxNewTokens, { turns: [{ user: instruction, images: 1 }], images: [{ source: frame.image, name: "camera", detail, grid }],
                    system, sampling: greedyBox.checked ? { temperature: 0 } : undefined, signal, onText: (text) => onText(text), quiet: true, speculative: specOption() }),
                setStatus: (text) => setStatus(text),
                notify: (text, warn) => { if (warn) setHint(text, true); else conversation.addNotice(text); },
                addNote: (text, time) => { const note = conversation.addAssistant(); note.view.set(text); note.view.flush(); note.setMeta([{ label: `live caption ${time}`, kind: "tokens", tip: "A caption of the live view that you added to the chat. It is not part of the conversation the model reads." }]); },
            } });
            if (parseLiveParams(query).camera !== "off") cameraUi.start();   // camera=1 (or live) opens the preview at load
        }
        if (retiredNote) { byId("optionWarning").textContent = [byId("optionWarning").textContent, retiredNote].filter(Boolean).join(" "); log("model_retired", retiredNote); }
        byId("pageTitle").textContent = modelName(packageEntry.label);   // the name only: the parts after it are tags (text, image, camera)
        document.title = `${modelName(packageEntry.label)} · WebNN chat`;
        packageInfo = `compiled by m2w (${peek.index.compiler}), target ${peek.index.target}`;
    }
    const sessionSummary = () => {   // what the next generation uses: the loaded session, else the option selects
        const loaded = model?.currentSession?.();
        if (loaded) return `session: ${loaded.label}`;
        const chunks = chunkGroup ? chunkGroup.selection().join("+") : chunkSizeSelect.value;
        return `session (not loaded yet): max length ${maxLengthSelect.value}, prefill chunk ${chunks}, blocks/graph ${blocksSelect.value}, ${computeTypeSelect.value}`;
    };
    // the closed "Advanced" section says what is set in it (the values that differ from a plain default stay visible)
    const showSession = (text) => { byId("sessionLine").textContent = text; };   // the session line above the numbers of the last turn
    // the chunk selection a model starts with: the package's recommended set (when it has sizes for this length), else the single default size
    const defaultChunks = () => {
        const have = [...chunkSizeSelect.options].map((option) => +option.value), recommended = packageMode ? (packagePeek?.plan.recommended?.prefill_chunks ?? []).filter((size) => have.includes(size)) : [];
        return recommended.length ? recommended : currentSelection("", have, defaultChunkSize);
    };
    const updateAdvancedSummary = () => {
        const parts = [];
        if (chunkGroup) { const text = chunksSummary(chunkGroup.selection(), defaultChunks()); if (text) parts.push(text); }   // only a selection that is not the default
        if (+blocksSelect.value > 1) parts.push(`${blocksSelect.value} blocks/graph`);
        if (+prefillBlocksSelect.value > 1) parts.push(`prefill ${prefillBlocksSelect.value} blocks/graph`);
        if (kvStyleSelect.value && kvStyleSelect.value !== "staged") parts.push(`KV ${kvStyleSelect.value}`);
        if (computeTypeSelect.value && computeTypeSelect.value !== "float32") parts.push(computeTypeSelect.value);
        byId("advancedSummary").textContent = parts.length ? `· ${parts.join(" · ")}` : "";
    };
    // the one filled primary button of the Session card: Load model while nothing is loaded, Apply options only while the session options differ from the loaded session; else a quiet secondary button
    let loadedKey = null;
    const selectionKey = () => JSON.stringify([+maxLengthSelect.value, chunkGroup ? chunkGroup.selection() : [], +blocksSelect.value, +prefillBlocksSelect.value, kvStyleSelect.value, +stagingRowsSelect.value, computeTypeSelect.value]);
    const renderLoadButton = () => {
        const button = byId("loadButton"), needed = !model || selectionKey() !== loadedKey;
        button.classList.toggle("primary", needed);
        button.querySelector(".lbl").textContent = model ? "Apply options" : "Load model";
        button.title = model ? (needed ? "Reload the model with the settings above. The downloaded files stay." : "The model is loaded with these settings.") : "";
    };
    const updateOptionControls = () => {
        renderLoadButton();
        updateAdvancedSummary();
        showSession(sessionSummary());
        if (packageMode && !model) updatePipelineSession(byId("pipelineBody"), packagePeek, { blocksPerGraph: +blocksSelect.value || 1, prefillBlocksPerGraph: +prefillBlocksSelect.value || +blocksSelect.value || 1, kvStyle: kvStyleSelect.value, stagingRows: +stagingRowsSelect.value, chunks: chunkGroup.selection().join(" / "), pastLength: +maxLengthSelect.value - 1 });   // before the first load: what the options on the page would build
        if (packageMode) { packageControls.lock(); return; }
        stagingRowsSelect.disabled = kvStyleSelect.value !== "staged";
    };
    byId("fixedLabel").textContent = packageMode ? "Model files" : "Fixed at page load";
    if (packageMode) {   // plain words: what it was built for, what the settings are, and the address of the files with a copy icon (the raw target and compiler are in the tooltip)
        const info = packageInfoText({ compiler: packagePeek.index.compiler, target: packagePeek.index.target }), box = byId("fixedOptions"), line = (text) => { const p = document.createElement("p"); p.textContent = text; return p; };
        const files = document.createElement("p"); files.className = "files";
        const address = document.createElement("span"); address.textContent = `Files: ${packageEntry.url}`;
        const copy = actionButton("copy", "Copy the address", () => { navigator.clipboard?.writeText(packageEntry.url).then(() => { copy.classList.add("done"); setTimeout(() => copy.classList.remove("done"), 1500); }, () => {}); });
        files.append(address, copy);
        const first = line(info.first); first.dataset.tip = info.tip;
        box.className = "plain"; box.replaceChildren(first, line(info.second), files);
    } else byId("fixedOptions").textContent = `Fixed at page load (URL): profile=${profileEnabled ? 1 : 0}  weightFormat=${weightFormat}  mergeProjections=${mergeProjections ? 1 : 0}  matmulStyle=${graphOptions.matmulStyle}  zeroPoint=${graphOptions.zeroPoint}  dequantStyle=${graphOptions.dequantStyle}  layers=${layerCount}`;
    const givenMaxNewTokens = query.get("maxNewTokens") ?? query.get("maxNew");
    byId("maxNewTokensInput").value = givenMaxNewTokens ?? "";   // empty: the answer may use all the rows of the cache that are left (maxNewTokens=<n> in the URL fixes it)
    byId("visionGreedy").checked = query.get("temperature") === "0";
    setStatus(IDLE_STATUS);
    if (!packageMode) byId("pipelineSummary").textContent = `Qwen3-4B (hand-written graphs): ${layerCount} layers, all full attention · hidden ${hiddenSize} · ${numAttentionHeads} heads (${numKeyValueHeads} KV, head dim ${headDim}) · FFN ${CFG.FF} · vocab ${vocabularySize} · int4 weights, group 128`;

    // prompt presets: two short ones and 1k / 2k / 4k-token prompts (built for the tokenizer in use, see prompt-text.js); a long one is enabled only while the selected max length holds it and the room for the answer
    const presets = [
        { name: "Poem", text: "Write a short poem about the sea." },
        { name: "Capital", text: "What is the capital of France?" },
        { name: "1k", tokens: 1024 }, { name: "2k", tokens: 2048 }, { name: "4k", tokens: 4096 }, { name: "8k", tokens: 8192 },
    ];
    const presetCache = new Map();   // preset index -> { text, exact } (exact: counted with the loaded tokenizer; before the first load the length is estimated from the characters)
    let pendingPreset = null;
    const presetText = (index) => {
        const preset = presets[index];
        if (!preset.tokens) return preset.text;
        const cached = presetCache.get(index);
        if (cached && (cached.exact || !model)) return cached.text;
        const count = model ? (text) => model.countTurns([{ user: text, images: 0 }], system) : (text) => Math.round(text.length / 4.1) + 40;
        const built = buildPromptOfTokens(preset.tokens, count);
        presetCache.set(index, { text: built.text, exact: !!model });
        return built.text;
    };
    const presetNeeds = (index) => minLengthForPrompt(presets[index].tokens, [...maxLengthSelect.options].map((option) => +option.value));
    const presetFits = (index) => { const capacity = +maxLengthSelect.value - 1; return presets[index].tokens + answerReserve(capacity) <= capacity; };
    const QUESTIONS = {   // the quick questions of a picture
        describe: "Describe this image in detail.",
        ocr: "Read all the text in this image. Reply with the text only.",
        count: "How many distinct objects are in this image? Count them and list them.",
        colors: "What are the main colors in this image, and where do they appear?",
    };
    const promptBox = byId("prompt"), presetSelect = byId("promptPreset"), runButton = byId("runButton"), greedyBox = byId("visionGreedy");
    presets.forEach((preset, index) => presetSelect.add(new Option(preset.name, index)));
    presetSelect.add(new Option("Custom", "custom"));
    presetSelect.onchange = () => {
        if (presetSelect.value === "custom") return;
        const index = +presetSelect.value;
        promptBox.value = presetText(index); pendingPreset = presets[index].tokens && !model ? index : null;
        scheduleContext(); promptBox.focus();
    };
    // the long presets follow the selected max length (and the suggestions of the empty state do too)
    const suggestionButtons = [];
    const refreshPresets = () => {
        presets.forEach((preset, index) => {
            if (!preset.tokens) { presetSelect.options[index].title = preset.text; return; }
            const fits = presetFits(index), option = presetSelect.options[index];
            option.disabled = !fits;
            option.title = fits ? `A prompt of ${preset.tokens} tokens: numbered sections of text and a short question (3 bullets).` : `Needs max length >= ${presetNeeds(index)}: the prompt plus room for the answer must fit.`;
        });
        for (const { button, index } of suggestionButtons) { const fits = presetFits(index); button.classList.toggle("dim", !fits); button.title = fits ? "" : `Needs max length >= ${presetNeeds(index)}`; }
    };
    maxLengthSelect.addEventListener("change", refreshPresets);
    if (query.get("promptFile")) {   // a long prompt: the first promptChars characters of a text file (long-prompt.txt: ~3.5 characters per token) + an instruction
        const text = await (await fetch(query.get("promptFile"))).text();
        promptBox.value = `${text.slice(0, +query.get("promptChars") || text.length)}

${query.get("promptInstruction") ?? "Summarize the text above in two sentences."}`; presetSelect.value = "custom";
    } else if (query.get("prompt")) { promptBox.value = query.get("prompt"); presetSelect.value = "custom"; }
    else { presetSelect.value = "custom"; }   // no text given: the default prompt is the grey placeholder of the empty box (Send / Enter on it sends the example), not text to delete
    if (query.get("question")) { promptBox.value = query.get("question"); presetSelect.value = "custom"; }   // question=<text> (the picture question of the old Vision tab) is the message
    else if (query.get("image") && attachments && !query.get("prompt") && !query.get("promptFile")) { promptBox.value = QUESTIONS.describe; presetSelect.value = "custom"; }
    else if (query.get("video") && videoAttach && !query.get("prompt") && !query.get("promptFile")) { promptBox.value = "Describe what happens in this video."; presetSelect.value = "custom"; }
    // the example of an empty box: the default prompt, or the natural question when a picture / video / the automatic camera view goes along. It is only the placeholder (grey); Send / Enter on the empty box sends it
    const VIDEO_QUESTION = "Describe what happens in this video.";
    function exampleText() { return videoAttach?.items.length ? VIDEO_QUESTION : attachments?.items.length || (cameraUi?.auto && cameraUi.active) ? QUESTIONS.describe : presets[0].text; }
    function refreshExample() {
        const example = exampleText();
        promptBox.placeholder = example;
        if (promptBox.value) delete promptBox.dataset.tip; else promptBox.dataset.tip = "Press Enter to send this example";
    }
    refreshExample();
    for (const button of document.querySelectorAll("[data-question]")) button.onclick = () => { promptBox.value = QUESTIONS[button.dataset.question]; presetSelect.value = "custom"; scheduleContext(); promptBox.focus(); };

    // ---- load progress bars (the stepper in the session card and the empty chat, a line along the top bar) and the bars inside the assistant message while the prompt is read
    progressUi = createLoadProgress({ roots: [byId("loadProgress"), byId("emptyProgress")], topBar: byId("topProgress"), device: deviceType.toUpperCase() });
    let activeBubble = null;
    const onProgress = (p) => {   // the runtime's events: while a message is answered the prefill and the first use of a picture grid go to its bubble, everything else to the load bars
        if (p.stage === "begin") { progressUi.begin(p.fresh); return; }
        if (p.stage === "build" && /^speculative verify/.test(p.message ?? "")) { activeBubble?.setProgress({ label: "Preparing speculative decoding…", fraction: null }); return; }   // the first use builds the verify graphs: say it in words, never as a load step
        const visionBuild = p.stage === "build" && /^build vision/.test(p.message ?? "");
        if (activeBubble && p.stage === "prefill") { activeBubble.setProgress(p.total > 1 ? { label: `Reading the prompt · ${p.loaded} / ${p.total}`, fraction: p.loaded / p.total } : { label: "Reading the prompt…", fraction: null }); return; }
        if (activeBubble && p.stage === "video") {   // the image tower runs once per temporal group: "video 1 of 2: group 3 of 8" (loaded = groups done of all videos)
            const m = /^video (\d+) of (\d+): group (\d+) of (\d+)/.exec(p.message ?? ""), several = m && +m[2] > 1;
            activeBubble.setProgress({ label: `Looking at ${several ? `video ${m[1]} of ${m[2]}` : "the video"} · group ${Math.min(p.loaded + 1, p.total)} of ${p.total}`, fraction: p.total ? p.loaded / p.total : null }); return;
        }
        if (activeBubble && visionBuild) { activeBubble.setProgress({ label: `Preparing the picture · step ${Math.min(p.loaded + 1, p.total)} of ${p.total}`, fraction: p.loaded / p.total }); return; }
        if (!activeBubble) progressUi.event(p);
    };
    // ---- the controls of the page are chip groups over the (hidden) selects: the selects stay the source of truth for every script
    chipGroup(modelSelect, { variant: "rows", format: formats.model, label: "Model" });
    chipGroup(deviceSelect, { variant: "segmented", format: (option) => ({ main: option.textContent }), label: "Device" });
    chipGroup(maxLengthSelect, { format: formats.maxLength, label: "Max length" });
    chunkGroup = chipGroup(chunkSizeSelect, { label: "Prefill chunks", multi: { input: chunkSizesInput } });
    for (const [select, label] of [[blocksSelect, "Decode blocks per graph"], [prefillBlocksSelect, "Prefill blocks per graph"], [computeTypeSelect, "Compute type"], [kvStyleSelect, "KV update"], [stagingRowsSelect, "Staging rows"]]) chipGroup(select, { label });
    chipGroup(presetSelect, { label: "Prompt preset", format: (option) => ({ main: option.textContent, title: option.title || presets[+option.value]?.text?.slice(0, 120) || "" }) });
    presetSelect.parentElement.querySelector(".cg")?.classList.add("cg-presets");
    if (attachments) { chipGroup(byId("sampleSelect"), { label: "Sample picture", format: (option) => (option.value ? { main: option.value } : null) }); chipGroup(byId("detailSelect"), { variant: "segmented", label: "Image detail", format: (option) => ({ main: option.textContent, tip: option.dataset.tip }) }); }
    // the empty state: a few things to try
    const suggestions = byId("suggestions");
    const suggest = (iconName, text, action, index = null) => {
        const button = document.createElement("button"); button.type = "button"; button.className = "sg"; button.append(icon(iconName), text);
        button.onclick = () => { if (!button.classList.contains("dim")) action(); };
        suggestions.append(button); if (index !== null) suggestionButtons.push({ button, index });
    };
    const usePreset = (index) => { presetSelect.value = index; presetSelect.dispatchEvent(new Event("change")); };
    suggest("text", "Write a short poem about the sea", () => usePreset(0));
    suggest("text", "What is the capital of France?", () => usePreset(1));
    suggest("text", "Summarize a 1k-token text", () => usePreset(2), 2);
    suggest("text", "Summarize a 4k-token text", () => usePreset(4), 4);
    refreshPresets();
    if (attachments) {
        suggest("image", "Describe a picture", () => { promptBox.value = QUESTIONS.describe; presetSelect.value = "custom"; scheduleContext(); byId("attachButton").click(); });
        suggest("image", "Read the text in a picture", () => { promptBox.value = QUESTIONS.ocr; presetSelect.value = "custom"; scheduleContext(); byId("attachButton").click(); });
    }
    // sidebar drawer (narrow screens), the details of the last answer, a growing message box
    const closeDrawer = () => { document.body.classList.remove("sidebar-open"); overlays.release("drawer"); };
    byId("sidebarToggle").onclick = () => {
        if (document.body.classList.contains("sidebar-open")) { closeDrawer(); return; }
        overlays.open("drawer", { close: closeDrawer, contains: (target) => !!target.closest?.(".sidebar, #sidebarToggle") });
        document.body.classList.add("sidebar-open");
    };
    // Under the hood: a slide-over from the top bar, over the page (it never pushes the layout); one overlay at a time, Esc and a click outside close it
    const slideButtons = { hood: byId("hoodButton") };
    const closeSlide = (id) => { byId(id).classList.remove("open"); slideButtons[id].setAttribute("aria-expanded", "false"); overlays.release(`slide-${id}`); if (!document.querySelector(".slideover.open")) document.body.classList.remove("slide-open"); };
    const openSlide = (id) => {
        overlays.open(`slide-${id}`, { close: () => closeSlide(id), contains: (target) => !!target.closest?.(`#${id}, #${slideButtons[id].id}`) });   // closes the popover / the other slide-over first
        byId(id).classList.add("open"); slideButtons[id].setAttribute("aria-expanded", "true"); document.body.classList.add("slide-open");
    };
    for (const id of Object.keys(slideButtons)) slideButtons[id].onclick = () => (byId(id).classList.contains("open") ? closeSlide(id) : openSlide(id));
    for (const button of document.querySelectorAll("[data-close]")) button.onclick = () => closeSlide(button.dataset.close);
    // the developer option "Show raw output" (Under the hood; raw=1 in the URL starts with it on): answers as plain preformatted text
    const rawSwitch = byId("showRaw"); rawSwitch.checked = rawOutputOn(); rawSwitch.onchange = () => setRawOutput(rawSwitch.checked);
    // the Details popover: next to its button, above the composer (Send / Stop stay free), inside the main column and the window
    const perfPanel = byId("perfPanel"), perfToggle = byId("perfToggle");
    const placePerf = () => placePopover(perfPanel, { anchor: perfToggle, avoid: byId("composer"), bounds: document.querySelector(".main"), top: document.querySelector(".topbar").getBoundingClientRect().bottom + 8, width: 880 });
    const closePerf = () => { perfPanel.hidden = true; perfToggle.setAttribute("aria-expanded", "false"); overlays.release("details"); };
    const openPerf = () => {
        overlays.open("details", { close: closePerf, contains: (target) => !!target.closest?.("#perfPanel, #perfToggle, #pillMore") });
        perfPanel.hidden = false; perfToggle.setAttribute("aria-expanded", "true"); placePerf();
    };
    perfToggle.onclick = () => (perfPanel.hidden ? openPerf() : closePerf());
    // the bottom row and the live pills are ONE line: what does not fit goes behind a "+N" pill (hover: the list, click: the Details popover, which shows them too)
    byId("pillMore").onclick = perfToggle.onclick;
    const overflowBox = byId("overflowNumbers");
    createPillRow(document.querySelector(".statsbar"), { more: byId("pillMore"), trailing: perfToggle, onOverflow: (hidden) => {
        overflowBox.hidden = !hidden.length;
        overflowBox.replaceChildren(...hidden.map((pill) => { const copy = pill.cloneNode(true); copy.classList.remove("pill-off"); copy.removeAttribute("id"); copy.querySelectorAll("[id]").forEach((node) => node.removeAttribute("id")); return copy; }));
    } });
    createPillRow(document.querySelector(".live-pills"), { more: byId("liveMore") });
    window.addEventListener("resize", () => { if (!perfPanel.hidden) placePerf(); });
    document.addEventListener("scroll", () => { if (!perfPanel.hidden) placePerf(); }, true);
    // the sample prompts: a popover above the composer (the chips are drawn over the hidden #promptPreset)
    const presetPanel = byId("presetPanel"), presetButton = byId("presetButton");
    const placePresets = () => placePopover(presetPanel, { anchor: presetButton, avoid: byId("composer"), bounds: document.querySelector(".main"), top: document.querySelector(".topbar").getBoundingClientRect().bottom + 8, width: 520 });
    const closePresets = () => { presetPanel.hidden = true; presetButton.setAttribute("aria-expanded", "false"); overlays.release("presets"); };
    presetButton.onclick = () => {
        if (!presetPanel.hidden) { closePresets(); return; }
        overlays.open("presets", { close: closePresets, contains: (target) => !!target.closest?.("#presetPanel, #presetButton") });
        presetPanel.hidden = false; presetButton.setAttribute("aria-expanded", "true"); placePresets();
    };
    presetSelect.addEventListener("change", () => { if (!presetPanel.hidden) closePresets(); });   // a chip was chosen: the text is in the box
    window.addEventListener("resize", () => { if (!presetPanel.hidden) placePresets(); });
    // the camera options: one popover above the composer (Camera, Messages, Live)
    const camOptions = byId("camOptions"), camOptionsButton = byId("camOptionsButton");
    const placeCamOptions = () => placePopover(camOptions, { anchor: camOptionsButton, avoid: byId("composer"), bounds: document.querySelector(".main"), top: document.querySelector(".topbar").getBoundingClientRect().bottom + 8, width: 460 });
    closeCamOptions = () => { camOptions.hidden = true; camOptionsButton.setAttribute("aria-expanded", "false"); overlays.release("camoptions"); };
    camOptionsButton.onclick = () => {
        if (!camOptions.hidden) { closeCamOptions(); return; }
        overlays.open("camoptions", { close: closeCamOptions, contains: (target) => !!target.closest?.("#camOptions, #camOptionsButton") });
        camOptions.hidden = false; camOptionsButton.setAttribute("aria-expanded", "true"); placeCamOptions();
    };
    window.addEventListener("resize", () => { if (!camOptions.hidden) placeCamOptions(); });
    const autosize = () => { promptBox.style.height = "auto"; promptBox.style.height = Math.min(promptBox.scrollHeight, 220) + "px"; };
    promptBox.addEventListener("input", autosize);

    // ---- the conversation: the turns stay on the page; every send re-reads the whole history (no KV reuse across turns)
    let model = null;
    const conversation = createConversation(byId("conversation"), { onView: (image, from) => attachments?.view(image, from), jumpButton: byId("jumpLatest") });
    let turnCounter = 0, lastResult = null, sending = false;
    /** a turn that will never be sent again (dropped to fit the context): its decoded frames, video elements and picture bitmaps go (the thumbnails on the screen stay; the lightbox ignores a released picture) */
    const releaseTurnMedia = (turn) => { for (const image of turn.images ?? []) { image.bitmap.close?.(); image.released = true; } for (const video of turn.videos ?? []) videoAttach?.release(video); };
    const reuseFlags = { reset: false, edited: false };   // what the page knows about a low reuse of the next turn (settings changed / the last message was edited)
    const turns = [];   // { id, text, images: [{ bitmap, name, detail, grid, tokens, ... }], assistant (the answer, also a stopped one), dropped, elements: [message elements] }
    const system = query.get("system") || undefined;   // system=<text>: a system prompt for the whole conversation (packages with a chat format)
    const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
    const setHint = (text, warn = false, detail = "") => {   // a warning shows above the composer (with the technical text behind "Details"); the standing hint is the tooltip of the (i) next to the send button
        const hint = byId("runHint");
        hint.hidden = !warn; hint.textContent = warn ? text : "";
        if (warn && detail) { const more = document.createElement("details"), pre = document.createElement("pre"); pre.textContent = detail; more.append(Object.assign(document.createElement("summary"), { textContent: "Details" }), pre); hint.append(more); }
        if (!warn) byId("composerInfo").dataset.tip = text;
    };
    const showError = (error, phase) => { const { summary, detail } = plainError(error, { phase, memory: looksLikeMemoryError(error) }); setHint(summary, true, detail); return { summary, detail }; };
    const baseHint = () => (packageMode && packageChatFormat ? "Every message re-reads the whole conversation: TTFT grows with the history."
        : packageMode ? "This package has no chat format: every message is answered on its own." : "The built-in Qwen3-4B answers every message on its own (no history); pick another model for a conversation.") + (model ? "" : " The first Send loads the model.");
    byId("emptyModel").textContent = packageMode ? modelName(packageEntry.label) : "Qwen3-4B";
    setHint(baseHint());
    const liveTurns = () => (model?.multiTurn ? turns.filter((turn) => !turn.dropped) : []);   // what the next prompt contains (the dropped turns stay on the screen only)
    // camera frames in the history: only the newest N stay as pictures (Advanced), older ones are replaced by one line so that the prompt does not grow with every message
    const keepFrames = () => 1, NO_OMIT = new Set();   // the newest automatically attached camera view stays as a picture, earlier ones are left out (camera-logic.js: cameraOmissions)
    const imagesOf = (turn, omit) => (omit.has(turn) ? turn.images.filter((image) => !image.camera) : turn.images);
    const userText = (turn) => composeUserText(turn.text, turn.files ?? []);   // the typed text, then a fenced block per attached file
    const runtimeTurn = (turn, answered, omit = NO_OMIT) => { const shown = imagesOf(turn, omit); return { id: turn.id, user: shown.length < turn.images.length ? `${userText(turn)}\n${LEFT_OUT_NOTE}` : userText(turn), images: shown.length, ...(turn.videos?.length ? { videos: turn.videos.map((video) => video.prompt) } : {}), ...(answered ? { assistant: turn.assistant ?? "" } : {}) }; };
    const imageExtra = (list, omit = NO_OMIT) => list.reduce((n, turn) => n + imagesOf(turn, omit).reduce((m, image) => m + image.tokens - 1, 0), 0);   // the pad token of a picture becomes `tokens` tokens
    // the prompt room a video may use now: the max length minus the answer's reserve minus the history and the message without its video (before the first load only a guess: the tokenizer is not there yet)
    const videoBudgetNow = () => {
        const capacity = selectedCapacity(), reserve = reserveOf(capacity, +byId("maxNewTokensInput").value || 0);
        const own = model ? countConversation(liveTurns(), { text: promptBox.value, files: fileAttach?.files ?? [], images: attachments?.items ?? [], videos: [] }) : 48;
        return Math.max(0, capacity - reserve - own);
    };
    const countConversation = (history, message) => { const omit = cameraOmissions(history, message, keepFrames()); return model.countTurns([...history.map((turn) => runtimeTurn(turn, true, omit)), runtimeTurn(message, false, omit)], system) + imageExtra([...history, message], omit); };
    // KV rows: the prompt and the answer must fit. The capacity of a SESSION (the loaded one, or the one a send builds) and the capacity of the max length that is SELECTED now (what the next session will have) come from one rule (context-math.js)
    const capacityOf = (session) => session.pastLength ?? cacheCapacity(session.maxLength);
    const selectedCapacity = () => cacheCapacity(+maxLengthSelect.value, !packageMode && attendInCache);
    const selectedLimit = () => +maxLengthSelect.value;   // what the page shows as the denominator: the max length itself (the rules use the real rows, capacity)
    // room for the answer: an explicit maxNewTokens (URL) is reserved as it is; otherwise the answer may use every row that is left, and the history is trimmed so that at least min(512, a quarter of the cache) rows stay free
    const reserveOf = (capacity, explicit) => reserveRows(capacity, explicit);

    // the line under the composer: how full the context is (needs the tokenizer, so after the first load)
    let contextTimer = null;
    const scheduleContext = () => { autosize(); refreshExample(); clearTimeout(contextTimer); contextTimer = setTimeout(() => updateContext(), 150); };
    // the numbers of the turn that is being answered, updated at most once per frame while tokens stream in (the final values come from the runtime's result)
    const live = { active: false, prompt: 0, capacity: 0, limit: 0, generated: 0, firstAt: 0, frame: 0, ttftMs: null };
    let lastTurn = null;   // { used, full, capacity, limit } of the last (or the running) turn: shown in the Cache chip only while its capacity is the one of the selected max length
    const showCache = () => {
        const capacity = selectedCapacity(), limit = selectedLimit(), match = lastTurn && lastTurn.capacity === capacity;
        const positionHint = lastPositionHint(capacity, limit);
        setCell("sum-cache", match ? cacheText(lastTurn.used, capacity, lastTurn.full, limit) : "–", match ? `${lastTurn.full ? "the KV cache is full: the answer was cut" : `rows of the KV cache this turn used, of the max length ${limit}`}${positionHint ? `. ${positionHint}` : ""}` : "the last turn ran with another max length");
        byId("chip-cache").classList.toggle("full", !!match && lastTurn.full);
        byId("chip-cache").dataset.level = match ? (lastTurn.full ? "full" : contextLevel(lastTurn.used, capacity)) : "ok";   // neutral / amber from 80% / red from 95%
    };
    const positionTip = (capacity, limit) => { const hint = lastPositionHint(capacity, limit); return hint ? ` ${hint}` : ""; };
    const levelHint = (level) => (level === "ok" ? "" : ` ${level === "full" ? "The context is (almost) full." : "The context is getting full."} ${CONTEXT_FULL_HINT}`);
    // the context chip: the value big, the unit and the label small ("53 / 1024 tokens Context"), " · full" after a turn that filled it
    const setContext = (out, used, capacity, limit, full = false) => {
        const parts = contextParts(used, capacity, limit), unit = document.createElement("span"), label = document.createElement("span"), value = document.createElement("b");
        value.textContent = parts.value; unit.className = "mu"; unit.textContent = parts.unit; label.className = "k"; label.textContent = full ? `${parts.label} · full` : parts.label;
        value.className = "v"; value.append(unit);   // the right segment: "812 / 4096 tokens"; the left one: the gauge icon and "Context"
        const seg = document.createElement("span"); seg.className = "seg"; seg.append(icon("gauge"), label);
        out.replaceChildren(seg, value);
    };
    const renderLive = () => {
        live.frame = 0;
        if (!live.active) return;
        const { used, full } = rowsUsed(live.prompt, live.generated, live.capacity);
        lastTurn = { used, full, capacity: live.capacity, limit: live.limit };
        setCell("sum-tokens", `${live.prompt} + ${live.generated}`);
        showCache(); updateContext();
        if (activeBubble) activeBubble.setNote(contextLevel(used, live.capacity) === "full" ? CACHE_ALMOST_FULL_NOTE : null, "warn");   // dimmed, removed when the turn ends normally
        const speed = liveSpeed(live.generated, performance.now() - live.firstAt);
        if (speed) { setMetric("metric-tpot", rounded(speed.tpotMs), "ms/token", "", { live: true }); setMetric("metric-tps", rounded(speed.tps), "tokens/s", "", { live: true }); }
        if (activeBubble && live.generated > 0) activeBubble.setMeta(liveMeta(speed));   // TTFT from the first token on, the speed from the second, the tokens as they come
    };
    // the pills under the answer while it is written: TTFT is known at the FIRST token (the runtime has the prefill time then), pending before
    const liveMeta = (speed) => [
        live.ttftMs != null ? { value: seconds(live.ttftMs), label: "TTFT", kind: "ttft", level: perfLevel("ttft", live.ttftMs), tip: `Time to first token: how long the prompt took to process before the first token appeared.\n${perfLegend("ttft")}` } : { label: "TTFT", kind: "ttft", pending: true },
        speed && { value: String(rounded(speed.tps)), unit: "tokens/s", kind: "speed", level: perfLevel("tps", speed.tps), tip: `Decode speed so far.\n${perfLegend("tps")}` },
        { value: `${live.prompt} + ${live.generated}`, unit: "tokens", kind: "tokens", tip: "Prompt tokens + generated tokens so far." },
    ].filter(Boolean);
    const noteTokens = (count) => { if (!live.active || !count) return; live.generated = count; if (!live.firstAt) live.firstAt = performance.now(); if (!live.frame) live.frame = requestAnimationFrame(renderLive); };
    const startLive = (prompt, capacity, limit) => { Object.assign(live, { active: true, prompt, capacity, limit, generated: 0, firstAt: 0, ttftMs: null }); };
    const stopLive = () => { live.active = false; cancelAnimationFrame(live.frame); live.frame = 0; };
    // the context meter: "Used 53 of 1024" tokens of the chat memory (the real rows are one fewer: lastPositionHint). Before the first load only the capacity is known; while an answer streams it shows the running turn; otherwise the history + the draft in the box (+ attached pictures)
    const updateContext = () => {
        const out = byId("promptTokenCount");
        const note = byId("ctxHint"), setNote = (value) => { note.hidden = !value; note.textContent = value?.text ?? ""; note.dataset.level = value?.level ?? ""; };
        if (live.active) { setNote(null); const level = contextLevel(live.prompt + live.generated, live.capacity); out.dataset.level = level; setContext(out, live.prompt + live.generated, live.capacity, live.limit); out.title = withTechnical(`The running answer: ${live.prompt} prompt tokens + ${live.generated} generated, of the max length ${live.limit}.${levelHint(level)}`, `${live.prompt + live.generated} of ${live.capacity} KV cache rows.${positionTip(live.capacity, live.limit)}`); return; }
        const capacity = selectedCapacity(), limit = selectedLimit();
        if (!model) { setNote(null); out.dataset.level = "ok"; setContext(out, null, capacity, limit); out.title = withTechnical(`The context holds ${limit} tokens (about ${approxWords(limit)} words): prompt + answer. Token counts appear after the model is loaded.`, `max length ${limit} = ${capacity} KV cache rows`); return; }
        const explicit = +byId("maxNewTokensInput").value || 0, reserve = reserveOf(capacity, explicit), message = { text: promptBox.value, files: fileAttach?.files ?? [], images: [...(attachments?.items ?? []), ...(cameraUi?.auto && cameraUi.active ? [cameraUi.estimate()].filter(Boolean) : [])], videos: videoAttach?.items ?? [] };
        const idle = !message.text.trim() && !message.images.length && !message.files.length && !message.videos.length && lastTurn && lastTurn.capacity === capacity;   // nothing being composed: the rows the last turn used
        if (idle) {
            const level = contextLevel(lastTurn.used, capacity);
            setNote(null); out.dataset.level = level; setContext(out, lastTurn.used, capacity, limit, lastTurn.full);
            out.title = withTechnical(`The last turn used ${lastTurn.used} of the max length ${limit} (prompt + answer).${levelHint(level)}`, `${lastTurn.used} of ${capacity} KV cache rows.${positionTip(capacity, limit)}`);
            return;
        }
        // composing: what the next prompt will hold = the history that is kept after the oldest turns that do not fit are dropped + the draft (+ picture tokens), clamped to the capacity
        const fit = fitHistory(capacity, message, explicit), total = countConversation(liveTurns(), message), alone = countConversation([], message);
        const preview = contextPreview({ total, kept: fit.own, own: alone, capacity, reserve });
        const level = preview.level, shown = contextNote(preview);
        setNote(shown); out.dataset.level = level; setContext(out, preview.used, capacity, limit);
        const technical = `${preview.used} of ${capacity} KV cache rows (history ${Math.max(0, preview.used - alone)} + this message ${alone}); ${reserve} rows are kept free for the answer.${positionTip(capacity, limit)}`;
        out.title = preview.tooLong ? withTechnical(`This message alone needs ${alone} tokens: it leaves no room for an answer within the max length ${limit}. Shorten it or load with a longer max length.`, technical)
            : withTechnical(`The next prompt holds ${preview.used} tokens (history ${Math.max(0, preview.used - alone)} + this message ${alone}) of the max length ${limit}; the answer may use the rest.${shown ? ` Older messages will be dropped to fit (${preview.overflow} tokens).` : ""}${levelHint(level)}`, technical);
    };
    // another max length chip: the capacity everywhere follows at once (meter, Cache chip, the long presets)
    maxLengthSelect.addEventListener("change", () => { updateContext(); showCache(); videoAttach?.refresh(); });
    attachmentsChanged = scheduleContext;
    promptBox.oninput = () => { const preset = presets[+presetSelect.value]; if (!preset || (preset.tokens ? presetCache.get(+presetSelect.value)?.text : preset.text) !== promptBox.value) { presetSelect.value = "custom"; pendingPreset = null; } scheduleContext(); };
    updateContext();
    // files in the composer (all models): text files go into the message as fenced blocks, PDFs become pages as pictures or text; the token counts use the tokenizer once it is loaded
    const countText = (text) => model ? { tokens: Math.max(1, model.countTurns([{ user: text, images: 0 }], system) - model.countTurns([{ user: "", images: 0 }], system)), approx: false } : { tokens: Math.ceil(text.length / 4), approx: true };
    fileAttach = createFileAttach({ byId, host: { vision: !!attachments, videos: videoAttach, attachments, countText, contextLimit: selectedLimit, log, notify: (text, warn) => setHint(text, warn), onChange: () => attachmentsChanged() } });

    const sessionOptionsOnPage = () => ({ kvStyle: kvStyleSelect.value, stagingRows: +stagingRowsSelect.value, blocksPerGraph: +blocksSelect.value, prefillBlocksPerGraph: +prefillBlocksSelect.value, chunkSizes: chunkGroup.selection(), computeType: computeTypeSelect.value });
    const selected = () => ({ maxLength: +maxLengthSelect.value, chunkSize: +chunkSizeSelect.value, maxNewTokens: +byId("maxNewTokensInput").value || 0, options: sessionOptionsOnPage() });   // 0: automatic
    const optionControls = [maxLengthSelect, chunkSizeSelect, computeTypeSelect, kvStyleSelect, stagingRowsSelect, blocksSelect, prefillBlocksSelect, chunkSizesInput];
    let generating = false, stopping = false, controller = null;
    const renderRunButton = () => {   // one button: Generate, then Stop while a generation runs
        runButton.classList.toggle("stop", generating);
        const label = stopping ? "Stopping…" : generating ? "Stop" : "Send";
        runButton.querySelector(".sr").textContent = label; runButton.title = generating ? "Stop" : "Send (Enter)"; runButton.setAttribute("aria-label", label);
        runButton.disabled = stopping || (busy && !generating);
        byId("newChatButton").disabled = busy;
    };
    const setBusy = (value) => { busy = value; byId("loadButton").disabled = value; optionControls.forEach((control) => (control.disabled = value)); if (!value) { generating = false; stopping = false; updateOptionControls(); } renderRunButton(); updateActions(); };
    // keep the URL in step with the page so that a link to it reproduces the setting (long names only)
    const syncUrl = () => {
        const url = new URL(location.href), { maxLength, chunkSize, options } = selected();
        for (const key of ["bpg", "pbpg", "chunk", "chunks", "P", "pastLength", "dt"]) url.searchParams.delete(key);
        const set = (key, value, keep) => (keep ? url.searchParams.set(key, value) : url.searchParams.delete(key));
        set("model", modelId, modelId !== "js"); set("device", deviceSelect.value, true); set("maxLength", maxLength, true); set("prefillChunkSize", chunkSize, true); set("kvStyle", options.kvStyle, true); set("stagingRows", options.stagingRows, options.kvStyle === "staged");
        set("blocksPerGraph", options.blocksPerGraph, options.blocksPerGraph > 1); set("prefillBlocksPerGraph", options.prefillBlocksPerGraph, options.prefillBlocksPerGraph > 0);
        set("prefillChunkSizes", options.chunkSizes.join(","), options.chunkSizes.length > 1); set("computeType", options.computeType, options.computeType !== "float32");
        set("detail", attachments?.detail, attachments && attachments.detail !== "auto");
        set("spec", query.get("spec") && byId("specSelect").disabled ? query.get("spec") : byId("specSelect").value, byId("specSelect").disabled ? !!query.get("spec") : byId("specSelect").value !== "off");   // an unsupported model keeps what the URL asked
        history.replaceState(null, "", url);
    };
    optionControls.forEach((control) => control.addEventListener("change", () => { updateOptionControls(); syncUrl(); }));
    updateOptionControls();
    let loadPromise = null;
    const loadModel = () => (loadPromise ??= loadModelNow().finally(() => { loadPromise = null; }));   // a second Send / Load while the first one waits shares it
    const loadModelNow = async () => {
        await liveUi?.stopAndWait("loading");   // the runtime is never asked twice
        overlays.closeAll();   // nothing floats over the load state: no lightbox, popover or drawer stays open
        setBusy(true);
        try {
            const { maxLength, chunkSize, options } = selected();
            if (!packageMode) applySessionOptions(options);   // before the first load: lm_head is built with the compute type picked on the page
            const loadStart = performance.now(), firstLoad = !model, previousSession = model?.currentSession?.();   // startup time = this load only, not the time since the page was opened
            if (!packageMode) progressUi.begin(!model);   // the hand-written path reports its steps itself (files, graphs, layers)
            if (!model) model = packageMode ? await loadPackageModel({ byId, log, setStatus, setCell, setMetric, fillTimingTable, seconds, rounded, progress: onProgress }, { url: packageEntry.url, deviceType, vision: attachments ? visionSetting() : null })
                : await loadSharedModel();             // first time: tokenizer, weights, lm_head graph
            const session = await model.getSession(maxLength, chunkSize, options);   // builds the max-length / chunk-size / session-option specific graphs + KV cache
            refreshSpec();
            if (!firstLoad && session !== previousSession) resetResults();   // another session: the numbers of the old one do not stay
            if (packageMode) updatePipelineSession(byId("pipelineBody"), packagePeek, { blocksPerGraph: session.blocksPerGraph, prefillBlocksPerGraph: session.prefillBlocksPerGraph, kvStyle: session.variant?.kv_style, stagingRows: session.variant?.staging_rows });
            else { byId("flushRow").style.display = stagedKv ? "" : "none"; byId("stagingRowsLabel").textContent = stagingRows; }   // the flush box of the pipeline exists for the staged KV cache only
            const startupMs = performance.now() - loadStart, reused = !firstLoad && session === previousSession;
            setCell("sum-build", seconds(model.sharedBuildMs + session.buildMs), `shared ${seconds(model.sharedBuildMs)} + max-length / chunk / option specific ${seconds(session.buildMs)}`);
            setCell("sum-startup", seconds(startupMs), firstLoad ? "tokenizer + load weights + build graphs" : reused ? "same settings: the session was already loaded" : "reload: weights were already loaded, only the session graphs were rebuilt");
            setMetric("metric-startup", (startupMs / 1000).toFixed(1), "s", firstLoad ? `incl. weights; graphs built in ${seconds(model.sharedBuildMs + session.buildMs)}` : reused ? "already loaded" : `reload, weights kept; graphs ${seconds(session.buildMs)}`);
            byId("loadedLabel").textContent = `Loaded · max length ${maxLength}`;   // not "Ready": that word is the status pill's   // the full session is the tooltip and the session line of the details
            byId("loadedLabel").title = packageMode ? session.label : `max length ${maxLength}, chunk ${session.chunkSizes.join("+")}, kv ${kvStyle}${stagedKv ? ` (${stagingRows} rows)` : ""}, ${computeType}, blocks/graph ${blocksPerGraph}${prefillBlocksPerGraph !== blocksPerGraph ? ` (prefill ${prefillBlocksPerGraph})` : ""}`;
            loadedKey = selectionKey(); fileAttach?.refreshTokens();   // the Load button turns into a quiet "Apply options"; the file chips count with the tokenizer now (renderLoadButton, from setBusy)
            setStatus("ready"); progressUi.done(); videoAttach?.refresh();
            if (specOption() !== false) { try { await prepareSpecStopable(); } catch (error) { log("fatal", "Speculative decoding setup failed: " + error); setHint(`Speculative decoding could not be prepared: ${error?.message ?? error}`, true); } }   // spec=lookup (or the option) with a load: the set-up is part of it, before the first answer
            if (pendingPreset !== null && presetCache.get(pendingPreset)?.text === promptBox.value) { promptBox.value = presetText(pendingPreset); pendingPreset = null; scheduleContext(); }   // a long preset chosen before the load: counted again with the real tokenizer
            refreshPresets();
        } catch (error) { log("fatal", "Load failed: " + String(error && error.stack ? error.stack : error).slice(0, 1500)); setStatus("FAILED: " + error); showError(error, "load"); offerSmaller(error, +maxLengthSelect.value); }
        finally { setBusy(false); showSession(sessionSummary()); updateContext(); }
    };

    // what the page shows about the LAST turn (a text prompt and a prompt with pictures fill the same block; pictures only add rows to the Summary)
    const visualLabel = (result) => (result.videoTokens ? ` (${result.videoTokens} video)` : result.imageTokens ? ` (${result.imageTokens} image)` : "");   // how much of the prompt the pictures / the video are
    const showRunResult = (result, session) => {
        const capacity = capacityOf(session), { used, full } = rowsUsed(result.promptTokens, result.generated, capacity);
        setCell("sum-tokens", `${result.promptTokens}${visualLabel(result)} + ${result.generated}`);
        lastTurn = { used, full, capacity, limit: session.maxLength }; showCache();
        lastResult = result;
        {   // speculative decoding: the Details rows
            const spec = result.spec, on = !!spec?.active;
            byId("sum-spec").textContent = specStateText(spec ?? (specWanted === "lookup" && specState.reason ? { active: false, note: specState.reason } : undefined), specWanted);
            for (const id of ["row-spec-rate", "row-spec-accept", "row-spec-plain"]) byId(id).hidden = !on;
            const again = specReruns(spec);   // Qwen3.5: rounds that kept only some of the guesses ran their pass a second time
            byId("row-spec-rerun").hidden = !again;
            if (again) byId("sum-spec-rerun").textContent = specRerunCell(again);
            if (on) { byId("sum-spec-rate").textContent = spec.tokensPerRound.toFixed(2); byId("sum-spec-accept").textContent = `${spec.accepted} / ${spec.drafted}`; byId("sum-spec-plain").textContent = `${spec.plainSteps} of ${spec.rounds + spec.plainSteps} passes`; }
        }
        byId("sum-prompt").textContent = String(result.promptTokens);
        const split = result.split, first = !(result.reusedTokens > 0);   // the first prompt has nothing to reuse: no reuse wording, but its parts in the tooltip
        byId("sum-reused").textContent = first ? "–" : String(result.reusedTokens);
        const fresh = byId("sum-prefilled"); fresh.textContent = String(split ? split.fresh : result.promptTokens);
        const notes = [split && !first ? reuseDetail(split) : "", result.reuseReason].filter(Boolean);   // 3 yours + 15 format; and why the reuse is low when the page knows
        if (notes.length) { const note = document.createElement("small"); note.textContent = ` (${notes.join("; ")})`; fresh.append(note); }
        if (split) byId("sum-prompt").dataset.tip = first ? firstPromptText(split, result.promptTokens) : `${result.promptTokens} tokens: ${result.reusedTokens} from earlier turns + ${split.fresh} new`;
        else delete byId("sum-prompt").dataset.tip;
        byId("chip-images").hidden = !(result.images ?? []).length && !result.videoTokens; byId("chip-images-v").textContent = result.videoTokens ? `${result.videoTokens} video tok` : `${result.imageTokens ?? 0} tok`;
        renderImageRows(byId("sumImages"), result.images ?? [], packagePeek?.model.vision, result.visionMs);
        return full;
    };
    const resetResults = () => {
        lastTurn = null;
        for (const id of ["metric-ttft", "metric-tpot", "metric-tps"]) setMetric(id, "–", "", "");
        for (const id of ["sum-prefill", "sum-decode", "sum-inference", "sum-tokens", "sum-cache"]) setCell(id, "–");
        byId("summaryLine").textContent = ""; byId("sumImages").replaceChildren();
        byId("chip-cache").classList.remove("full"); byId("chip-images").hidden = true;
        stopLive();
        const table = byId("timingTable");
        while (table.rows.length > 1) table.deleteRow(1);
        const row = table.insertRow(); row.className = "empty"; row.insertCell().textContent = "Send a message to see the split."; row.cells[0].colSpan = 3;
    };
    // the small line under an answer: parts { text, tip, warn } (the plain words first; the exact terms are in the tooltip)
    const turnMeta = (result, full) => [result.stopped && { label: "stopped", warn: true, tip: "You stopped this answer." },
        result.prefillMs > 0 && { value: seconds(result.prefillMs), label: "TTFT", kind: "ttft", level: perfLevel("ttft", result.prefillMs), tip: `Time to first token: how long the prompt took to process before the first token appeared.\n${perfLegend("ttft")}` },
        result.tps > 0 && { value: String(rounded(result.tps)), unit: "tokens/s", kind: "speed", level: perfLevel("tps", result.tps), tip: `Decode speed.\n${perfLegend("tps")}\nTechnical: TPOT ${rounded(result.tpotMs)} ms/token` },
        { value: `${result.promptTokens}${visualLabel(result)} + ${result.generated}`, unit: "tokens", kind: "tokens", tip: "Prompt tokens + generated tokens." },
        result.spec?.active && { label: specLine(result.spec), kind: "spec", tip: specTip(result.spec) },
        result.split && result.reusedTokens > 0 && { label: reuseSummary(result.split, result.reuseReason), kind: "reuse", tip: reuseTipText(result.split) },
        full && { label: "context full: answer cut", warn: true, tip: "The answer stopped because the context (max length) was full." }].filter(Boolean);

    /** which turns the next prompt contains: the live history + the new message must fit the cache with the answer reserved; the OLDEST whole turns go first (the system prompt and the newest message never).
     *  The newest message alone: it is sent when at least a short answer fits (`room`: the tokens left, the answer may be cut), else it is not sent. */
    const fitHistory = (capacity, message, explicit) => {   // the oldest whole turns go until the rest + the message + the reserve fit
        const reserve = reserveOf(capacity, explicit), kept = liveTurns(), dropped = [];
        while (countConversation(kept, message) + reserve > capacity && kept.length) dropped.push(kept.shift());
        return { reserve, kept, dropped, own: countConversation(kept, message) };
    };
    const planHistory = (session, message, explicit) => {
        const capacity = capacityOf(session), { reserve, kept, dropped, own } = fitHistory(capacity, message, explicit);
        if (own + reserve <= capacity) return { ok: true, kept, dropped, used: own };
        if (own + Math.min(reserve, 16) <= capacity) return { ok: true, kept, dropped, room: capacity - own, used: own };
        return { ok: false, overflow: own + Math.min(reserve, 16) - capacity, message: `Not sent: this message needs ${own} tokens, more than the context length (${session.maxLength}) leaves for an answer. Shorten it, load with a longer max length${message.images.length ? " or use a lower image detail" : ""}.`, detail: `${own} prompt tokens do not fit max length ${session.maxLength} (${capacity} KV cache rows) with room for an answer.` };
    };
    const sendNow = async () => {
        if (busy) return;
        const text = promptBox.value.trim() || exampleText();   // an empty box sends its grey example
        if (!text) { setHint("Write a message first.", true); return; }
        overlays.closeAll();
        await liveUi?.stopAndWait("sending a message");   // a running live caption is aborted first
        if (!model) { await loadModel(); if (!model) return; }
        setBusy(true); generating = true; renderRunButton();
        controller = new AbortController();
        let turn = null, bubble = null, notice = null, plan = null;
        const undo = () => {   // the send did not produce an answer: take the message back (history, screen, composer)
            if (!turn) return;
            turns.splice(turns.indexOf(turn), 1);
            for (const element of turn.elements) element.remove();
            bubble?.view.dispose(); notice?.remove();
            if (plan) { plan.dropped.forEach((old) => { old.dropped = false; }); conversation.markDropped(plan.dropped.flatMap((old) => old.elements), false); }
            promptBox.value = text; attachments?.restore(turn.images); fileAttach.restore(turn.files); videoAttach?.restore(turn.videos ?? []);
        };
        try {
            const { maxLength, chunkSize, maxNewTokens: explicit, options } = selected();
            const before = model.currentSession?.();
            const session = await model.getSession(maxLength, chunkSize, options);   // (rebuilds the graphs when the options changed since the last turn)
            refreshSpec();
            if (await prepareSpecIfWanted(controller.signal) === "cancelled") return;   // (a changed session needs its verify graphs again; Stop cancels and turns the option off)
            loadedKey = selectionKey();
            if (before && session !== before) { resetResults(); reuseFlags.reset = true; }   // another session: the numbers of the old one do not stay
            showSession(`session: ${session.label}`);
            let addedCamera = null;   // "send the current camera view with every message": once (a regenerated / edited message brings its own frame back), and not kept when the message is not sent
            if (cameraUi?.auto && cameraUi.active && !attachments.items.some((image) => image.camera)) { const count = attachments.items.length; await cameraUi.attachCurrent(); if (attachments.items.length > count) addedCamera = attachments.items.at(-1); }
            const dropCamera = () => { const index = addedCamera ? attachments.items.indexOf(addedCamera) : -1; if (index >= 0) attachments.remove(index); };
            const message = { text, files: fileAttach.files.slice(), images: attachments ? attachments.items.slice() : [], videos: videoAttach ? videoAttach.items.slice() : [] };
            if (message.videos.length) {   // the frames a video may have: the room that is left after the history that stays and this message without its video, shared by the videos
                const capacity0 = capacityOf(session), base = fitHistory(capacity0, { ...message, videos: [] }, explicit), room = Math.max(0, capacity0 - base.reserve - base.own);
                for (const video of message.videos) videoAttach.describe(video, Math.floor(room / message.videos.length));
                if (message.videos.some((video) => !video.plan.fits || video.plan.count < 1)) {
                    const text0 = noRoomText({ maxLength: session.maxLength, needed: message.videos[0].perGroup });
                    conversation.addNotice(text0, { warn: true, detail: `${room} prompt tokens are left for the video at max length ${session.maxLength}; one pair of frames needs about ${message.videos[0].perGroup}.` }); setHint(text0, true); dropCamera(); return;
                }
            }
            plan = planHistory(session, message, explicit);
            if (!plan.ok) {
                const fileTokens = message.files.reduce((n, f) => n + f.tokens, 0), overflow = plan.overflow, action = fileTokens && overflow > 0 ? { label: "Use the first part of the file", run: () => { if (fileAttach.fitTo(overflow)) { setHint(baseHint()); send(); } else setHint("The file is too long to cut it to fit. Start a new chat or load with a longer max length.", true); } } : null;
                conversation.addNotice(plan.message, { warn: true, detail: plan.detail, action }); setHint(plan.message, true, plan.detail); plan = null; dropCamera(); return;
            }
            setHint(baseHint());
            if (plan.dropped.length) {   // the oldest turns leave the prompt for good (they stay on the screen, dimmed)
                for (const old of plan.dropped) old.dropped = true;
                conversation.markDropped(plan.dropped.flatMap((old) => old.elements));
                notice = conversation.addNotice(`Older messages were dropped to fit the context length (${session.maxLength} tokens).`, { after: plan.dropped[plan.dropped.length - 1].elements.at(-1), detail: `Dropped ${plural(plan.dropped.length, "oldest turn", "oldest turns")} to fit max length ${session.maxLength}.` });
                log("history_trimmed", `Dropped ${plan.dropped.length} oldest turn(s) to fit max length ${session.maxLength}`, { dropped_turns: plan.dropped.length, kept_turns: plan.kept.length, max_length: session.maxLength });
            }
            turn = { id: ++turnCounter, text, files: fileAttach.take(), images: attachments ? attachments.take() : [], videos: videoAttach ? videoAttach.take() : [], assistant: undefined, dropped: false, elements: [] };
            turn.elements.push(conversation.addUser({ text, images: turn.images, files: turn.files, videos: turn.videos }));
            if (plan.room) turn.elements.push(conversation.addNotice(`Only ${plan.room} tokens are left for the answer: it may be cut. A longer max length is applied at Load.`, { after: turn.elements[0], detail: `Max length ${session.maxLength}; ${plan.room} KV cache rows are left after the prompt.` }));
            promptBox.value = ""; scheduleContext();
            bubble = conversation.addAssistant(); turn.elements.push(bubble.element); turn.bubble = bubble;
            bubble.setProgress({ label: "Getting ready…", fraction: null }); activeBubble = bubble;
            turns.push(turn);
            for (const video of turn.videos) {   // decode the frames of the new videos (the older ones of the history keep theirs): "Reading the video · frame 5 of 12"
                if (video.frames) continue;
                try { await videoAttach.sample(video, { signal: controller.signal, onProgress: (done, total) => bubble.setProgress({ label: `Reading the video · frame ${done} of ${total}`, fraction: done / total }) }); }
                catch (error) {
                    if (!controller.signal.aborted) throw error;
                    undo(); setHint("Stopped before the first token: the message is back in the box.", true); return;
                }
            }
            if (turn.videos.length) bubble.setProgress({ label: "Getting ready…", fraction: null });
            const maxNewTokens = explicit > 0 ? explicit : autoMaxNewTokens(capacityOf(session), plan.used);   // automatic: every row that is left (the end-of-turn token still ends the answer)
            startLive(plan.used, capacityOf(session), session.maxLength);
            setPending("metric-ttft"); setPending("metric-tps");   // the numbers of the last turn are gone: the new ones come with the first tokens
            const omit = cameraOmissions(plan.kept, turn, keepFrames());
            for (const old of omit) conversation.markCameraLeftOut(old.elements[0]);   // their thumbnails turn into a muted "camera view left out"
            const sources = [...plan.kept, turn].flatMap((item) => imagesOf(item, omit).map((image) => ({ source: image.bitmap, name: image.name, detail: image.detail, history: item !== turn })));   // the pictures of the history are encoded again with the prompt
            const videoSources = [...plan.kept, turn].flatMap((item) => (item.videos ?? []).map((video) => ({ frames: video.frames, runtime: video.plan.runtime, grid: video.grid, detail: video.detail, name: video.name, history: item !== turn })));   // the videos of the history are encoded again with the prompt, like pictures
            const result = await model.generate(session, text, maxNewTokens, { turns: [...plan.kept.map((item) => runtimeTurn(item, true, omit)), runtimeTurn(turn, false, omit)], images: sources, videos: videoSources, reuse: byId("reuseToggle").checked, speculative: specOption(), textRender: omit.size > 0, system,
                sampling: greedyBox.checked ? { temperature: 0 } : undefined, autoMax: explicit <= 0,
                onFirstToken: ({ prefillMs }) => { live.ttftMs = prefillMs; setMetric("metric-ttft", (prefillMs / 1000).toFixed(2), "s", "", { live: true }); },
                onText: (answer, count) => { if (answer) bubble.setProgress(null); bubble.view.set(answer); noteTokens(count); }, onPrefill: (n, m) => onProgress({ stage: "prefill", loaded: n, total: m }), signal: controller.signal });
            bubble.view.flush(); stopLive();
            if (result.stopped && !result.generated) { undo(); setHint("Stopped before the first token: the message is back in the box.", true); return; }
            turn.assistant = result.text; turn.stopped = result.stopped;
            if (result.reusedTokens !== undefined) {   // what is new this turn: your message + picture / video tokens + the chat format markers (the rest of the prompt came from the memory)
                const yours = countText(userText(turn)).tokens, imageTokens = turn.images.reduce((n, image) => n + image.tokens, 0), videoTokens = turn.videos.reduce((n, video) => n + countText(video.prompt).tokens, 0);
                result.split = reuseSplit({ promptTokens: result.promptTokens, reusedTokens: result.reusedTokens, userTokens: yours, imageTokens, videoTokens });
                const previous = turns[turns.indexOf(turn) - 1];
                result.reuseReason = reuseReason({ turn: turns.length, reuseOn: reuseToggle.checked, supported: reuseAvailability({ kvStyle: kvStyleSelect.value, slidingCache: packagePeek?.plan?.profile?.sliding_cache }).available, fresh: result.split.fresh, yourTokens: yours + imageTokens + videoTokens,
                    trimmed: plan.dropped.length > 0, cameraLeftOut: omit.size > 0, edited: reuseFlags.edited, reset: reuseFlags.reset, stopped: !!previous?.stopped });
            }
            reuseFlags.reset = reuseFlags.edited = false;
            for (const old of plan.dropped) releaseTurnMedia(old);   // the dropped turns are never sent again
            const full = showRunResult(result, session);
            bubble.setNote(full ? CACHE_CUT_NOTE : null, "cut");   // the answer ran into the end of the cache: say so at the end of the message
            bubble.setMeta(turnMeta(result, full), result.stopped ? "stopped" : full ? "full" : "");
        } catch (error) {
            log("fatal", "Generation failed: " + error); setStatus("FAILED: " + error); offerSmaller(error, +maxLengthSelect.value);
            const failed = turn !== null; undo();
            const { summary, detail } = plainError(error, { phase: "answer", memory: looksLikeMemoryError(error) });
            conversation.addNotice(`${summary}${failed ? " Your message is back in the box." : ""}`, { warn: true, detail });
        } finally { videoAttach?.refresh(); for (const id of ["metric-ttft", "metric-tps"]) if (byId(id).closest(".stat")?.dataset.pending) setMetric(id, "–", "", ""); stopLive(); activeBubble = null; bubble?.setProgress(null); setBusy(false); controller = null; updateContext(); showCache(); conversation.scrollToEnd(); }
    };
    /** regenerate the last answer (newText null: the same message) or replace the last message by newText and answer that: the last turn leaves the screen and the history, its pictures / videos / files go back into the
     *  composer, and send() runs again. For a package model the engine then forgets the answered turn in its Conversation (pop) and prefills only what differs from the KV cache. */
    const send = async () => {   // one send at a time, from the first keystroke on (busy is set only after the live view stopped and the model loaded)
        if (busy || sending) return;
        sending = true;
        try { await sendNow(); } finally { sending = false; updateActions(); }
    };
    const takeBackLast = () => {   // the last answered turn leaves the screen and the history; its message, pictures, videos and files are back in the composer
        if (busy || sending) return null;
        if (promptBox.value.trim() || attachments?.items.length || fileAttach.files.length || videoAttach?.items.length) {   // the user's draft is not overwritten
            setHint("Finish or clear the message box first."); setTimeout(() => setHint(baseHint()), 4000);
            return null;
        }
        const last = turns.at(-1);
        if (!last || last.assistant === undefined) return null;
        turns.pop();
        for (const element of last.elements) element.remove();
        last.bubble?.view.dispose();
        promptBox.value = last.text; attachments?.restore(last.images); fileAttach.restore(last.files); videoAttach?.restore(last.videos ?? []);
        scheduleContext(); updateActions();
        return last;
    };
    const redoLast = async (newText = null) => {
        if (!takeBackLast()) return false;
        if (newText !== null) { promptBox.value = newText; reuseFlags.edited = true; }
        await send();
        return true;
    };
    // Regenerate under the last answer (next to Copy) and Edit next to the last message: icon buttons, off while an answer is written, hidden while the live view runs
    function updateActions() {
        for (const button of document.querySelectorAll(".conversation button.act")) button.remove();
        const last = turns.at(-1), live = !byId("livePanel").hidden;
        if (!last || last.assistant === undefined || live) return;
        const off = busy || generating || sending, regenerate = actionButton("refresh", "Regenerate", () => redoLast()), edit = actionButton("pencil", "Edit and resend", () => { if (takeBackLast()) { reuseFlags.edited = true; promptBox.focus(); } });
        regenerate.disabled = edit.disabled = off;
        last.bubble?.element.querySelector(".answer-bar")?.append(regenerate);
        last.elements[0]?.prepend(edit);
    }
    new MutationObserver(() => updateActions()).observe(byId("livePanel"), { attributes: true, attributeFilter: ["hidden"] });
    // the "Reuse earlier turns" switch (Advanced): applies from the next send; off and noted when the KV update never reuses (tensorScatter, window caches)
    // speculative decoding (experimental, Advanced): the control, what the loaded session can do, and the generate option
    const specParams = parseSpecParams((name) => query.get(name)), specSelect = byId("specSelect");
    chipGroup(specSelect, { variant: "segmented", label: "Speculative decoding" });
    specSelect.value = specParams.mode;
    let specState = { supported: false, reason: "" }, specWanted = specParams.mode;   // specWanted: what the user chose (the control shows Off while the session cannot do it)
    const refreshSpec = () => {   // after a load / reconfigure the session says; before the first load the package files and the KV style choose
        const loaded = model?.speculativeSupport?.() ?? null;
        const reason = loaded ? (loaded.supported ? "" : specReasonText(loaded.reason))
            : packageMode ? specPreloadReason({ architecture: packagePeek?.model?.architecture ?? "", hasVerifyGraphs: !!packagePeek?.plan?.speculative, kvStyle: byId("kvStyleSelect").value, windowed: packagePeek?.plan?.profile?.sliding_cache === "window" }) : "This model does not support it yet.";
        specState = { supported: !reason, reason };
        specSelect.disabled = !!reason; specSelect.value = reason ? "off" : specWanted; byId("specNote").hidden = !reason; byId("specNote").textContent = reason;
        specSelect.dispatchEvent(new Event("change"));   // the chips follow the disabled state and the value
    };
    // the set-up of the verify graphs: done as soon as the option is on and the model is loaded (not inside the first answer), as a row "Speculative decoding" of the load block; Send waits, Stop cancels and turns the option off
    let specPreparedFor = null, specSetup = null, specCancelled = false;
    const showSpecSetup = (result, options) => {
        byId("row-spec-setup").hidden = !result;
        if (result) { byId("sum-spec-setup").textContent = `${(result.buildMs / 1000).toFixed(1)} s`; byId("row-spec-setup").firstElementChild.dataset.tip = specSetupTip(result, options); }
    };
    async function prepareSpecIfWanted(signal) {
        const session = model?.currentSession?.();
        if (!model || !session || specOption() === false || specPreparedFor === session) return "ready";
        const row = progressUi.extra("Speculative decoding");
        const buildOptions = { grouped: specParams.grouped, lmHead: specParams.lmHead, concurrency: specParams.concurrency };   // the same options for the set-up and for generate: generate then reuses the prepared set
        const run = await runSpecPrep({ prepare: (options) => model.prepareSpeculative({ ...specPrepareOptions({ rows: specParams.rows, ...buildOptions }), ...options }), signal, onStep: (step) => row.update(step.loaded, step.total, step.caption, step.numbers) });
        if (run.status === "unavailable") { row.close(); return "unavailable"; }   // the runtime has no such call: the first answer builds the graphs (its bubble says so)
        if (run.status === "cancelled") {
            row.close(); specWanted = "off"; specSelect.value = "off"; specSelect.dispatchEvent(new Event("change"));
            specCancelled = true; setHint("Speculative decoding setup was cancelled; it is off.", true); setTimeout(() => setHint(baseHint()), 5000);
            return "cancelled";
        }
        specPreparedFor = session;
        if (run.result.cached) { row.close(); return "ready"; }   // built earlier in this session: nothing to show (the first set-up time stays in Details)
        specSetup = run.result;
        const shown = { ...buildOptions, lmHead: run.result.lmHead ?? buildOptions.lmHead };   // what the runtime did (the session option lmHead=input shares the table; the verify build option specLmHead is the Qwen3-like experiment)
        row.finish(specReadyText(run.result.buildMs)); showSpecSetup(run.result, shown);
        log("speculative_prepared", specPreparedLog(run.result, shown), { build_ms: Math.round(run.result.buildMs), graphs: run.result.graphs, grouped: buildOptions.grouped, lm_head: shown.lmHead, concurrency: buildOptions.concurrency });
        return "ready";
    }
    // switching the option on with a loaded model: prepare now, as a pseudo generation (the Send button becomes Stop and cancels; Enter waits)
    async function prepareSpecStopable() {   // the Send button is Stop while it runs
        generating = true; controller = new AbortController(); renderRunButton();
        try { return await prepareSpecIfWanted(controller.signal); }
        finally { generating = false; stopping = false; controller = null; renderRunButton(); }
    }
    async function prepareSpecStandalone() {
        if (busy || sending || !model || specOption() === false || specPreparedFor === model.currentSession?.()) return;
        setBusy(true);
        setHint("Finishing speculative decoding setup…");
        try { await prepareSpecStopable(); }
        catch (error) { log("fatal", "Speculative decoding setup failed: " + error); setHint(`Speculative decoding could not be prepared: ${error?.message ?? error}`, true); }
        finally { setBusy(false); controller = null; if (specCancelled) specCancelled = false; else setHint(baseHint()); setStatus("ready"); }
    }
    // the scripted turns of an A/B run (spec on / off, same prompt, temperature=0): one line with a fingerprint of the answer text (FNV-1a of the UTF-16 units), so the logs of two runs can be compared without copying the text
    const answerLine = (index, text) => { const t = String(text ?? ""); let h = 0x811c9dc5; for (let i = 0; i < t.length; i++) h = Math.imul(h ^ t.charCodeAt(i), 0x01000193) >>> 0; return `turn ${index} answer: ${t.length} characters · fingerprint ${h.toString(16).padStart(8, "0")} · starts: ${JSON.stringify(t.slice(0, 80))}`; };
    const specSuffix = (result) => (result?.spec?.active ? ` · ${specTurnText(result.spec)}` : "");   // the A/B line of a scripted turn gets the speculative numbers
    specMemoryOn = () => specOption() !== false;   // the memory hint of every max length includes the extra output table of speculative decoding only while it is on AND the session / package supports it
    const specOption = () => specOptionOf({ mode: specWanted, supported: specState.supported, rows: specParams.rows, ngram: specParams.ngram, rerun: specParams.rerun, grouped: specParams.grouped, lmHead: specParams.lmHead, concurrency: specParams.concurrency });
    byId("kvStyleSelect").addEventListener("change", () => refreshSpec()); specSelect.addEventListener("change", () => { const before = specWanted; if (!specSelect.disabled) specWanted = specSelect.value; syncUrl(); annotateLengths(); if (specWanted === "lookup" && before !== "lookup") prepareSpecStandalone(); });
    refreshSpec();
    const reuseToggle = byId("reuseToggle");
    reuseToggle.checked = reuseFromUrl;
    const showReuseAvailability = () => {
        const { available, note } = reuseAvailability({ kvStyle: byId("kvStyleSelect").value, slidingCache: packagePeek?.plan?.profile?.sliding_cache });
        byId("reuseNote").hidden = available; byId("reuseNote").textContent = note; byId("reuseLabel").classList.toggle("unavailable", !available); reuseToggle.disabled = !available;
    };
    byId("kvStyleSelect").addEventListener("change", showReuseAvailability); showReuseAvailability();
    runButton.onclick = () => { if (generating) { stopping = true; controller?.abort(); renderRunButton(); setStatus("stopping…"); } else send(); };
    promptBox.addEventListener("input", () => liveUi?.pause("typing"));   // writing a message pauses the live view
    promptBox.addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); if (!generating && !busy) send(); } });
    byId("newChatButton").onclick = () => {
        if (busy) return;
        for (const old of turns.splice(0)) { old.images.forEach((image) => image.bitmap.close?.()); (old.videos ?? []).forEach((video) => videoAttach?.release(video)); }
        conversation.clear(); model?.resetConversation?.(); updateActions(); resetResults(); setHint(baseHint()); updateContext();
    };
    byId("loadButton").onclick = loadModel;
    byId("clearCacheButton").onclick = async () => { await (packageMode ? clearPackageCache(packageEntry.url) : clearWeightCache()); log("cache_cleared", "Weight cache (OPFS) cleared"); setHint("Weight cache cleared: the files are downloaded again at the next Load.", true); setTimeout(() => setHint(baseHint()), 4000); };
    renderRunButton();
    // image=<url>: the picture goes into the composer (a package with an image tower)
    const imageLoaded = query.get("image") && attachments ? attachments.addUrl(new URL(query.get("image"), location.href), query.get("image").split("/").pop()).catch((error) => log("fatal", "Image failed: " + error)) : null;
    const followups = parseFollowups(query.get("followups"), query.get("turns"));   // the scripted follow-up messages of an autoRun (none by default)
    const videoLoaded = query.get("video") && videoAttach ? videoAttach.addUrl(new URL(query.get("video"), location.href).href).catch((error) => { log("fatal", "Video failed: " + error); setHint("The video could not be loaded: " + (error?.message ?? error), true); }) : (query.get("video") ? (setHint(rejection("video", { vision: !!attachments }), true), null) : null);   // video=<url>: the clip goes into the composer (a model that cannot read videos says so, like the Attach button)
    if (liveUi && parseLiveParams(query).camera === "live") { liveUi.show(true); liveUi.start(); }   // camera=live: the live view starts by itself (it loads the model first)
    if (autoRun) {   // autoRun=1: load the model and send the message in the box once (tab=vision&image=<url>&question=<text>[&detail=high]: one picture question; the picture from a URL: ../raw/vision-suite/ocr-small.png)
        await loadModel();
        if (model) {
            await imageLoaded; await videoLoaded;
            if (query.get("tab") === "vision" && !(attachments && attachments.items.length)) log("done", "tab=vision with autoRun needs image=<url>");
            else {
                await send();
                if (lastResult) log("turn_result", turnLine(1, 1 + followups.length, lastResult) + specSuffix(lastResult));
                if (lastResult) log("turn_answer", answerLine(1, turns.at(-1)?.assistant));
                for (const [i, message] of followups.entries()) {   // turns=<n>&followups=a|b: the next scripted messages, each after the previous answer; @regen = regenerate the last answer, @edit:<text> = replace the last message
                    if (turns.at(-1)?.assistant === undefined) { log("warning", "A scripted turn got no answer: the script stops here."); break; }
                    const action = followupAction(message), previous = turns.at(-1).assistant;
                    if (action.kind === "skip") { log("warning", `Scripted turn ${i + 2} ignored: "${message}" has no text.`); continue; }
                    lastResult = null;
                    if (action.kind === "send") { promptBox.value = action.text; await send(); }
                    else await redoLast(action.kind === "edit" ? action.text : null);
                    if (!lastResult) { log("warning", `Scripted turn ${i + 2} got no answer: the script stops here.`); break; }   // a failed send leaves the previous answer as the last turn: only a result counts
                    log("turn_result", turnLine(i + 2, 1 + followups.length, lastResult, action.kind) + specSuffix(lastResult));
                    log("turn_answer", answerLine(i + 2, turns.at(-1)?.assistant));
                    if (action.kind === "regen") log("turn_result", `turn ${i + 2}/${1 + followups.length} (regenerate): same as previous answer: ${turns.at(-1)?.assistant === previous ? "yes" : "no"}`);
                }
            }
        }
        log("done", "Done");
    }
}
run().catch((error) => { log("fatal", "Failed: " + String(error && error.stack ? error.stack : error).slice(0, 1500)); setStatus("FAILED: " + error); try { const { summary } = plainError(error, { phase: "load" }); const hint = document.getElementById("runHint"); hint.hidden = false; hint.textContent = summary; } catch { /* the page itself failed early */ } });
