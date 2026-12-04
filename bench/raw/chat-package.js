// The "package" engine of chat.html: runs a model package written by `m2w compile` (python/ in model2webnn) with the model2webnn runtime (../../lib/runtime, built by `npm run build:lib`),
// behind the same interface the page already uses for the hand-written Qwen3 graphs:  { getSession, currentSession, generate, sharedBuildMs, countPromptTokens, countTurns, multiTurn }
// (generate takes the whole conversation: options.turns, the pictures of all its turns in options.images, a signal to stop).
// What a package offers is fixed when it is compiled (max lengths, prefill chunks, graph variants = KV protocol x compute type x staging rows, blocks per graph): the page offers exactly that,
// and a change of any session option rebuilds the graphs of the loaded model (LLM.reconfigure) while the weights stay on the device.
import { loadModel, CachedSource, UrlSource, openPackage, buildPrompt, Conversation, withoutPixels, tokenizerFromTransformersJs, kvBytes, expectedMemory, formatBytes, lmHeadInputSupport } from "../../lib/runtime/index.js";

import { withTechnical, approxWords } from "./plain-text.js?v=8";
import { alignGroups, usesConversation } from "./turn-script.js?v=7";
import { specTurnText, parseLmHead, lmHeadSessionText } from "./spec-text.js?v=11";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
const packagesUrl = new URL("../packages/", import.meta.url);

/** [{ id, label, url, dev }] from packages/models.json (written by bench/tools/sync-packages.sh) */
export async function listPackages() {
    try {
        const response = await fetch(new URL("models.json", packagesUrl), { cache: "no-store" });
        if (!response.ok) return [];
        return (await response.json()).map((entry) => ({ ...entry, url: new URL(entry.url, packagesUrl).href }));
    } catch { return []; }
}
export const peekPackage = (url) => openPackage(url, true);
export const clearPackageCache = (url) => new CachedSource(new UrlSource(url)).clear();

const kvCacheMegabytes = (model, plan, maxLength) => kvBytes(model, plan, maxLength) / 2 ** 20;   // the runtime's formula (src/runtime/memory.ts): K + V, f16, double buffered, the layers that own a cache

/** Mark every max length option with the memory it is expected to need (data-memory: "~5.1 GB") and a tooltip with the breakdown. An estimate, not a measurement: the browser hides the real RAM. `vision`: the image tower is loaded. `speculative`: speculative decoding is on and supported (adds the extra copy of the output table its checking pass keeps). `lmHead`: the session option of the page (undefined = the runtime default, "input" for a package that has the input graphs, "constant" = the page was opened with lmHead=constant): a package that shares the output table between the decode step and the checking pass adds no copy. */
export function annotateMaxLengths(select, pkg, vision, speculative = false, lmHead = undefined) {
    for (const option of select.options) {
        const need = expectedMemory({ model: pkg.model, plan: pkg.plan, manifest: pkg.manifest, maxLength: +option.value, vision: !!vision && !!pkg.plan.vision, speculative: !!speculative, lmHead });
        const extra = need.speculativeBytes > 0, shared = need.tableShared;   // shared: the input form (the default), the table is counted once (in the weights), speculative decoding adds none
        option.dataset.memory = `~${formatBytes(need.totalBytes)}`;
        option.title = withTechnical(`A max length of ${need.maxLength} tokens (about ${approxWords(need.maxLength)} words) needs about ${formatBytes(need.totalBytes)} of memory in total${extra ? `, including ${formatBytes(need.speculativeBytes)} for speculative decoding (a second copy of the model's output table); the memory peaks higher for a moment while its graphs are prepared` : shared ? ", with no extra copy of the model's output table for speculative decoding: it shares the one the decode step uses (the default; lmHead=constant bakes a second copy)" : ""}. This is an estimate, not a measurement of your machine: pick what it can hold.`,
            `device weights ${formatBytes(need.weightBytes)} + KV cache ${formatBytes(need.kvBytes)} + fixed overhead ${formatBytes(need.overheadBytes)} (browser, graph compiler, activations)${extra ? ` + speculative decoding: extra copy of the output table ${formatBytes(need.speculativeBytes)} (the verify pass bakes its own lm_head table)` : shared ? " + speculative decoding: 0 for the output table (lmHead input, the default: one set of device tensors bound to the decode and the verify lm_head, counted in the weights)" : ""}; calibrated on measurements of one model, the browser hides the real RAM`);
    }
}

/** Fill and lock the option selects of the page from what the package contains. `initial`: the session options of the URL. Returns { lock } to call whenever the page re-enables its controls. */
export function setupPackageControls(pkg, c, initial = {}) {
    const { model, plan } = pkg;
    const variants = plan.variants, defaultVariant = variants.find((v) => v.id === plan.default_variant);
    const lengths = plan.max_lengths.slice().sort((a, b) => a - b);
    const chunksOf = (length) => Object.keys(plan.graphs[defaultVariant.id].prefill[String(length)] ?? {}).map(Number).sort((a, b) => a - b);
    const replace = (select, entries, keep) => { select.innerHTML = ""; for (const [value, text] of entries) select.add(new Option(text, value)); if (keep !== undefined && [...select.options].some((o) => o.value === String(keep))) select.value = keep; };
    replace(c.maxLengthSelect, lengths.map((l) => [l, `${l} tokens  (KV cache ${Math.round(kvCacheMegabytes(model, plan, l))} MB)`]));
    const fillChunks = () => replace(c.chunkSizeSelect, chunksOf(+c.maxLengthSelect.value).map((s) => [s, `${s} tokens`]), c.chunkSizeSelect.value);
    fillChunks();
    const singleType = new Set(model.layer_types).size === 1 || plan.block_group_controls === "per_block";   // hybrid models: groups take a mask / RoPE table per block
    const gemma = ["gemma4", "qwen35"].includes(plan.architecture_kind);   // Gemma 4, Qwen3.5: decode block groups of any K the package lists (cut per sequence of attention kinds), no prefill groups
    const groupsOf = (table) => Object.keys(table?.block_groups ?? {}).map(Number);
    const fillBlocks = () => {
        const length = c.maxLengthSelect.value, decode = groupsOf(plan.graphs[defaultVariant.id].decode[length]), biggest = decode.length ? Math.max(...decode) : 0;
        replace(c.blocksSelect, [[1, "1"], ...(gemma ? decode.sort((a, b) => a - b).map((n) => [n, String(n)]) : singleType && biggest > 1 ? [[biggest, String(biggest)]] : [])], c.blocksSelect.value);
        const prefill = Object.values(plan.graphs[defaultVariant.id].prefill[length] ?? {}).map(groupsOf).reduce((common, list, i) => (i === 0 ? list : common.filter((n) => list.includes(n))), []);
        replace(c.prefillBlocksSelect, gemma ? [["1", "1 (decode groups only)"]] : [["0", "same as decode"], ["1", "1 (single blocks)"], ...(singleType ? prefill.map((n) => [n, String(n)]) : [])], c.prefillBlocksSelect.value);
    };
    fillBlocks();
    // KV protocol x compute type x staging rows: only the combinations the package contains
    const kvLabels = { staged: "staged (staging buffer + flush)", onehot: "one-hot (whole cache every step)", tensorScatter: "tensorScatter (in-graph)", scatterND: "scatterND (in-graph)" };
    const kvStyles = [...new Set(variants.map((v) => v.kv_style))];
    replace(c.kvStyleSelect, kvStyles.map((k) => [k, kvLabels[k] ?? k]), initial.kvStyle ?? defaultVariant.kv_style);
    const fillVariantControls = () => {
        const kv = c.kvStyleSelect.value, ofKv = variants.filter((v) => v.kv_style === kv);
        replace(c.computeTypeSelect, [...new Set(ofKv.map((v) => v.compute_type))].map((t) => [t, t]), c.computeTypeSelect.value || initial.computeType || defaultVariant.compute_type);
        replace(c.stagingRowsSelect, kv === "staged" ? [...new Set(ofKv.map((v) => v.staging_rows))].map((r) => [r, String(r)]) : [["0", "-"]], c.stagingRowsSelect.value || initial.stagingRows || defaultVariant.staging_rows);
    };
    fillVariantControls();
    c.kvStyleSelect.addEventListener("change", fillVariantControls);   // registered before the page's own listeners: they see the refilled selects
    c.maxLengthSelect.addEventListener("change", () => { fillChunks(); fillBlocks(); });
    // not chosen in the URL: the recommended group sizes of the package (plan.recommended: the best known for the model family) and say so in the option text
    const recommended = plan.recommended ?? {};
    const mark = (select, value) => { for (const o of select.options) if (+o.value === +value && !o.text.includes("recommended")) o.text += " (recommended)"; };
    if (!initial.blocksPerGraph && recommended.blocks_per_graph > 1 && [...c.blocksSelect.options].some((o) => +o.value === recommended.blocks_per_graph)) c.blocksSelect.value = String(recommended.blocks_per_graph);
    if (!initial.prefillBlocksPerGraph && recommended.prefill_blocks_per_graph && [...c.prefillBlocksSelect.options].some((o) => +o.value === recommended.prefill_blocks_per_graph)) c.prefillBlocksSelect.value = String(recommended.prefill_blocks_per_graph);
    if (recommended.blocks_per_graph) mark(c.blocksSelect, recommended.blocks_per_graph);
    if (recommended.prefill_blocks_per_graph) mark(c.prefillBlocksSelect, recommended.prefill_blocks_per_graph);
    if (initial.blocksPerGraph) replace(c.blocksSelect, [...c.blocksSelect.options].map((o) => [o.value, o.text]), initial.blocksPerGraph);
    if (initial.prefillBlocksPerGraph) replace(c.prefillBlocksSelect, [...c.prefillBlocksSelect.options].map((o) => [o.value, o.text]), initial.prefillBlocksPerGraph);
    // no chunk size in the URL: the recommended set of prefill chunks (the runtime plans every prompt with them)
    const availableChunks = chunksOf(+c.maxLengthSelect.value), recommendedChunks = (recommended.prefill_chunks ?? []).filter((n) => availableChunks.includes(n));
    if (!initial.chunkGiven && !initial.chunkSizes?.length && recommendedChunks.length) c.chunkSizesInput.value = recommendedChunks.join(",");
    c.chunkSizesInput.placeholder = `optional, e.g. ${plan.prefill_chunks.join(",")}`;
    const lock = () => {
        const only = (select) => select.options.length < 2;
        c.kvStyleSelect.disabled = only(c.kvStyleSelect); c.computeTypeSelect.disabled = only(c.computeTypeSelect);
        c.stagingRowsSelect.disabled = c.kvStyleSelect.value !== "staged" || only(c.stagingRowsSelect);
        c.blocksSelect.disabled = only(c.blocksSelect); c.prefillBlocksSelect.disabled = only(c.prefillBlocksSelect);
        if (gemma && only(c.blocksSelect)) c.blocksSelect.title = "This package has no decode block groups: compile with --blocks-per-graph 1 3 (or m2w rebuild-graphs).";
        else if (!singleType && !gemma) c.blocksSelect.title = c.prefillBlocksSelect.title = "Blocks of one graph share a single mask and RoPE table: models with sliding + full attention layers run one block per graph.";
        c.stagingRowsSelect.title = c.kvStyleSelect.value === "staged" ? "" : "Only the staged KV protocol has a staging buffer.";
    };
    lock();
    return { lock };
}

/** the model of the page: tokenizer + (lazily, per max length / chunk / blocks-per-graph) a loaded LLM */
export async function loadPackageModel(ui, { url, deviceType, vision = null }) {   // vision: null (no image tower), true (the tower; a picture gets any preset of the package) or [[h, w], ...] (only these presets); the graphs of a preset are built on its first use
    const { byId, log, setStatus, setCell, setMetric, fillTimingTable, seconds, rounded } = ui, report = (p) => ui.progress?.(p);   // report: the runtime's progress events (counts, bytes) for the page's progress bars
    setStatus("opening the package");
    const pkg = await openPackage(url, true);
    setStatus("loading the tokenizer");
    const lib = await import(TRANSFORMERS_URL);
    const tokenizer = await tokenizerFromTransformersJs(lib, pkg);
    log("tokenizer_loaded", "Tokenizer loaded (transformers.js, from the package)");
    const format = pkg.chatFormat, stop = new Set(pkg.model.eos_token_ids);
    let llm = null, current = null, lmHeadIgnoredLogged = false;
    // KV cache reuse across turns (docs/models/kv-reuse.md): the conversation is kept as the ids that were really fed (Conversation), so that every turn's prompt starts with what the KV cache holds and the runtime prefills only the new part.
    // `groups` is aligned 1:1 with the Conversation's turns: the page-turn ids each of them holds (a turn that was rendered from text together with its history holds all of them). The page's history continues the Conversation only
    // when it is exactly the first groups; a regenerate / edit of the last message pops the groups after it; anything else (dropped turns, a new chat, camera frames left out) renders the history from text once.
    let conversation = null, convSystem = "", groups = [];
    const liteImages = new WeakMap(), liteVideos = new WeakMap();   // picture bitmap / frame list -> its prepared form without pixels (the key stays): the tower skips it while its tokens are in the KV cache
    const resetConversation = () => { llm?.resetCache?.(); conversation?.clear(); groups = []; };
    const model = pkg.model, cacheLayers = (model.kv_producer?.length ? model.kv_producer.filter((p) => p < 0).length : model.num_layers) - model.layer_types.filter((t) => t === "linear_attention").length;
    document.querySelectorAll(".layerCount").forEach((e) => (e.textContent = model.num_layers));
    document.querySelectorAll(".layerCountMinusOne").forEach((e) => (e.textContent = model.num_layers - 1));
    document.querySelectorAll(".cacheLayerCount").forEach((e) => (e.textContent = cacheLayers));
    document.querySelectorAll(".hiddenSize").forEach((e) => (e.textContent = model.hidden));
    document.querySelectorAll(".vocabSize").forEach((e) => (e.textContent = model.vocab_padded));

    /** the "Build (compile) graphs" table and the build time of every box of the pipeline, from the runtime's per-graph timings of the current session */
    function showBuildTimes(builds) {
        const table = byId("buildTable");
        for (let i = table.rows.length - 1; i >= 1; i--) table.deleteRow(i);
        document.querySelectorAll("#phase-prefill .time, #phase-decode .time").forEach((e) => (e.textContent = ""));
        const boxes = new Map();   // pipeline element id -> { ms, count }
        for (const { label, ms } of builds) {
            const row = table.insertRow(); row.insertCell().textContent = label; row.insertCell().textContent = Math.round(ms);
            const phase = label.startsWith("prefill") ? "prefill" : "decode";
            const id = label === "lm_head" ? "time-lm_head" : /flush/.test(label) ? "time-decode-kv_flush" : /\bhead\b/.test(label) ? `time-${phase}-head` : /\b(block|group)\b/.test(label) ? `time-${phase}-block` : /\btail\b/.test(label) ? `time-${phase}-tail` : null;
            if (!id) continue;
            const entry = boxes.get(id) ?? { ms: 0, count: 0 };
            entry.ms += ms; entry.count++; boxes.set(id, entry);
        }
        for (const [id, { ms, count }] of boxes) { const element = byId(id); if (element) element.textContent = ` built in ${ui.seconds(ms)}${count > 1 ? ` (${count} graphs)` : ""}`; }
    }

    // a session = max length + prefill chunk sizes + graph variant (KV protocol, staging rows, compute type) + blocks per graph; the first one loads the model (weights go to the device once),
    // every other one is LLM.reconfigure(): graphs are rebuilt, the weights stay.
    async function getSession(maxLength, chunkSize, options) {
        const blocksPerGraph = options.blocksPerGraph || 1, chunkSizes = options.chunkSizes?.length ? options.chunkSizes : [chunkSize];
        const prefillGroups = Object.keys(pkg.plan.graphs[pkg.plan.default_variant].prefill[String(maxLength)]?.[String(chunkSizes[0])]?.block_groups ?? {}).map(Number);
        const prefillBlocksPerGraph = options.prefillBlocksPerGraph || (blocksPerGraph === 1 || prefillGroups.includes(blocksPerGraph) ? blocksPerGraph : 1);
        const kvStyle = options.kvStyle, computeType = options.computeType, stagingRows = kvStyle === "staged" ? options.stagingRows : undefined;
        const kvInPlace = new URLSearchParams(location.search).get("kvInPlace") === "1";   // scatterND / tensorScatter write the cache into the same tensor that is the input (page option, fixed at load)
        // lmHead (URL only, fixed at load): not given = the runtime default (Gemma 4 / Qwen3.5 packages with lm_head_input graphs: the output table is uploaded once and shared by the decode and the verify lm_head; anything else bakes the table into the graphs);
        // lmHead=constant opts out; lmHead=input is the default, said explicitly (a package without the graphs: ignored with a note)
        const lmParam = parseLmHead((name) => new URLSearchParams(location.search).get(name), lmHeadInputSupport(pkg.plan).decode), lmHead = lmParam.option;
        if (lmParam.note && !lmHeadIgnoredLogged) { lmHeadIgnoredLogged = true; log("lm_head_input_ignored", lmParam.note); }
        const key = [maxLength, chunkSizes.join("+"), blocksPerGraph, prefillBlocksPerGraph, kvStyle, stagingRows, computeType, kvInPlace, lmHead].join("|");
        if (current && current.key === key) return current;
        const session = { maxLength, chunkSizes, blocksPerGraph, prefillBlocksPerGraph, kvStyle, computeType, kvInPlace, ...(lmHead ? { lmHead } : {}), ...(stagingRows ? { stagingRows } : {}), onProgress: (p) => {
            report(p);
            setStatus(p.stage === "download" ? `downloading weights ${Math.round(p.loaded / 2 ** 20)} / ${Math.round(p.total / 2 ** 20)} MB` : `${p.stage}${p.message ? ": " + p.message : ""}`);
        } };
        const reused = !!llm;
        report({ stage: "begin", fresh: !llm });   // a load (download + upload) or a reconfigure (graphs only)
        current = null;   // a failed load / reconfigure (out of memory) leaves no usable session: the next call builds again
        if (llm) { await llm.reconfigure(session); conversation?.clear(); groups = []; }   // other graphs: the cache starts empty
        else {
            const query = new URLSearchParams(location.search);   // ?parallelDownloads=4&downloadSegments=4: see download.html for good values
            llm = await loadModel(url, { device: deviceType, parallelDownloads: +query.get("parallelDownloads") || undefined, downloadSegments: +query.get("downloadSegments") || undefined,
                ...(vision && pkg.plan.vision ? { vision: vision === true ? true : { grids: vision } } : {}), ...session });
            if (llm.vision) {
                llm.vision.progress = (p) => { report({ ...p, vision: true }); setStatus(p.message ?? p.stage); };   // "build vision 24x16 head": the graphs of a preset are built on its first use
                log("vision_ready", `Image tower ready: weights ${pkg.plan.vision.weights} loaded in ${seconds(llm.vision.weightsMs)}; presets a picture may get: ${llm.vision.grids.map((g) => g.join("x")).join(", ")} (graphs are built on first use)`, { grids: llm.vision.grids, weights: pkg.plan.vision.weights, weights_ms: Math.round(llm.vision.weightsMs) });
            }
        }
        const variant = llm.variant, sizes = llm.chunkSizes.join("+");
        byId("pastLengthLabel").textContent = String(maxLength - 1); byId("chunkSizeLabel").textContent = sizes;
        showBuildTimes(llm.stats.graphBuilds);
        const kvText = variant.kv_style === "staged" ? `kv staged (${variant.staging_rows} rows)` : `kv ${variant.kv_style}`;
        const loadMs = llm.stats.loadMs, weightsMs = llm.stats.weightsMs, buildMs = llm.stats.buildMs;
        current = { key, maxLength, chunkSize: llm.chunkSize, chunkSizes: llm.chunkSizes, blocksPerGraph, prefillBlocksPerGraph, buildMs, weightsMs, loadMs, variant,
            label: `${pkg.model.architecture}: max length ${maxLength}, chunk ${sizes}, ${kvText}, ${variant.compute_type}, blocks/graph ${blocksPerGraph}${prefillBlocksPerGraph !== 1 ? `/${prefillBlocksPerGraph}` : ""}` };
        if (!reused) setCell("sum-load", seconds(weightsMs), "download (or OPFS cache) + upload of the weights to the device");
        const lmStats = llm.stats, lmText = lmStats.lmHead ? lmHeadSessionText(lmStats, seconds) : "";   // Gemma 4 / Qwen3.5 only: the other runtimes do not report it
        log("session_ready", `Session ready: ${current.label}; ${reused ? "reconfigure" : "load"} ${seconds(reused ? buildMs : loadMs)} (weights ${seconds(weightsMs)}, graph build ${seconds(buildMs)})${lmText}`,
            { max_length: maxLength, prefill_chunk_sizes: llm.chunkSizes, blocks_per_graph: blocksPerGraph, prefill_blocks_per_graph: prefillBlocksPerGraph, variant: variant.id, build_ms: Math.round(buildMs),
              weights_ms: Math.round(weightsMs), load_ms: Math.round(loadMs), reconfigured: reused, package: url,
              ...(lmStats.lmHead ? { lm_head: lmStats.lmHead, ...(lmStats.lmHeadNote ? { lm_head_note: lmStats.lmHeadNote } : {}), ...(lmStats.lmHeadUploadMs !== undefined ? { lm_head_upload_ms: Math.round(lmStats.lmHeadUploadMs) } : {}) } : {}) });
        return current;
    }

    // sampling: the package recommends parameters (plan.recommended.sampling: the model card's); ?temperature=0 = greedy (reproducible), ?temperature=0.7&topK=20&topP=0.8&presencePenalty=1.5 override
    const samplingFromUrl = () => {
        const query = new URLSearchParams(location.search), out = {};
        for (const [name, key] of [["temperature", "temperature"], ["topK", "topK"], ["topP", "topP"], ["presencePenalty", "presencePenalty"]]) if (query.get(name) !== null) out[key] = +query.get(name);
        return out;
    };
    const imagePrompt = pkg.model.vision?.image_prompt ?? "";
    /** the prompt of a conversation: the turns so far, the last one without an answer (turns: [{ user, assistant?, images: count }]) */
    const promptOf = (turns, system) => (format ? buildPrompt(format, turns, system, new Date(), imagePrompt) : turns[turns.length - 1].user);

    /** options: { turns: [{ user, assistant?, images }] (the whole conversation, the last turn is answered; default: just userText), images: [{ source (ImageBitmap / canvas / img), name, detail }] (in the order of the turns' pictures),
     *  system, sampling, onText(text) (the answer so far), signal (AbortSignal: stop) } -> a summary of the generation (stopped: the signal ended it) */
    async function generate(session, userText, maxNewTokens, options = {}) {
        // options.quiet (the live camera mode asks for a caption every frame): no page side effects, no log lines; the numbers are in the returned summary only
        const quiet = !!options.quiet, off = () => {}, log = quiet ? off : ui.log, setStatus = quiet ? off : ui.setStatus, setCell = quiet ? off : ui.setCell, setMetric = quiet ? off : ui.setMetric, fillTimingTable = quiet ? off : ui.fillTimingTable, byId = quiet ? () => ({}) : ui.byId;
        const sources = options.images ?? [], turns = options.turns ?? [{ user: userText, images: sources.length }], showText = options.onText ?? (() => {});
        // KV reuse (Conversation): is the page's history exactly the answered turns the Conversation holds (whole groups)? Not with reuse off (then the official template is rendered: the same prompt as the A/B partner), not when the page left
        // camera frames out of the history (the ids would still hold their pads), not for the live view.
        const useConversation = usesConversation({ hasFormat: !!format, quiet, reuse: options.reuse, textRender: options.textRender, turns });
        let continued = false;
        if (useConversation) {
            const system = options.system ?? "";
            if (!conversation || convSystem !== system) { conversation = new Conversation(format, tokenizer, { system: options.system, imagePrompt }); convSystem = system; groups = []; }
            const history = turns.slice(0, -1).map((turn) => turn.id);
            const aligned = alignGroups(groups, history);
            if (aligned.continued) { while (groups.length > aligned.keep) { conversation.pop(); groups.pop(); } continued = true; }   // regenerate / edit the last message: the answered turns after the history are forgotten
            else { conversation.clear(); groups = []; }   // not at a boundary of the Conversation: the history is rendered from text once (and the bookkeeping starts over)
        }
        // pictures and videos of the whole conversation, in the order of the turns' pictures / videos; `history: true` marks those of earlier turns: when the Conversation continues, their pixels are not needed (the tower skips them while their tokens are in the cache)
        const prepareMedia = async (lite) => {
            const media = { images: [], imageInfos: [], videos: [], videoInfos: [], videoTexts: [], lite: false }, patch = pkg.model.vision?.patch_size;
            for (const { source, name = "", detail = "auto", grid, history = false } of sources) {   // grid: an explicit preset (the live mode locks one, so that it never changes between frames)
                if (!llm.vision) throw new Error("the image tower is not loaded (this package has none, or the page was opened with vision=0)");
                let prepared = lite && history ? liteImages.get(source) : undefined, preprocessMs = 0, buildMs = 0;
                if (prepared) media.lite = true;
                else {
                    const started = performance.now(); prepared = llm.prepareImage(source, grid, detail);
                    preprocessMs = performance.now() - started; buildMs = await llm.vision.ensure(prepared.grid);   // the first use of a preset builds its three graphs (about two seconds): not part of the vision encode
                    if (source && typeof source === "object") liteImages.set(source, withoutPixels(prepared));
                    log("image_prepared", `Image ${prepared.width}x${prepared.height} (detail ${detail}) -> grid ${prepared.grid.join("x")} (${prepared.grid[1] * patch}x${prepared.grid[0] * patch} px, ${prepared.tokens} image tokens), preprocessed in ${Math.round(preprocessMs)} ms${buildMs ? `, graphs of the grid built in ${seconds(buildMs)}` : ""}`,
                        { width: prepared.width, height: prepared.height, detail, grid: prepared.grid, image_tokens: prepared.tokens, preprocess_ms: Math.round(preprocessMs), build_ms: Math.round(buildMs) });
                }
                media.images.push(prepared);
                media.imageInfos.push({ name, detail, grid: prepared.grid, pixels: `${prepared.grid[1] * patch}x${prepared.grid[0] * patch}`, width: prepared.width, height: prepared.height, tokens: prepared.tokens, preprocessMs, buildMs });
            }
            // videos: [{ frames (canvases), runtime: { fps, frameIndices }, grid, detail, name, history }]; the prompt text of each comes from the runtime (llm.videoPrompt)
            for (const { frames, runtime, grid, detail = "auto", name = "", history = false } of options.videos ?? []) {
                if (!llm.vision || !llm.prepareVideo) throw new Error("this model cannot read videos (no image tower, or not a Qwen3.5 package)");
                let prepared = lite && history ? liteVideos.get(frames) : undefined, preprocessMs = 0, buildMs = 0;
                if (prepared) media.lite = true;
                else {
                    const started = performance.now(); prepared = llm.prepareVideo(frames, { fps: runtime.fps, frameIndices: runtime.frameIndices, grid, detail });
                    preprocessMs = performance.now() - started; buildMs = await llm.vision.ensure(prepared.grid);
                    if (frames && typeof frames === "object") liteVideos.set(frames, withoutPixels(prepared));
                    log("video_prepared", `Video ${frames.length} frames (detail ${detail}) -> ${prepared.groups.length} temporal groups on grid ${prepared.grid.join("x")} (${prepared.tokens} video tokens), preprocessed in ${Math.round(preprocessMs)} ms${buildMs ? `, graphs of the grid built in ${seconds(buildMs)}` : ""}`,
                        { frames: frames.length, detail, grid: prepared.grid, groups: prepared.groups.length, video_tokens: prepared.tokens, preprocess_ms: Math.round(preprocessMs), build_ms: Math.round(buildMs) });
                }
                media.videos.push(prepared); media.videoTexts.push(llm.videoPrompt(prepared));
                media.videoInfos.push({ name, detail, grid: prepared.grid, frames: frames.length, groups: prepared.groups.length, tokens: prepared.tokens, preprocessMs, buildMs });
            }
            return media;
        };
        let media = await prepareMedia(continued), images, imageInfos, videos, videoInfos;
        ({ images, imageInfos, videos, videoInfos } = media);
        let nextVideo = 0;
        const promptTurns = videos.length ? turns.map((turn) => (turn.videos ? { ...turn, videos: Array.from({ length: Array.isArray(turn.videos) ? turn.videos.length : turn.videos }, () => media.videoTexts[nextVideo++]) } : turn)) : turns;
        // the prompt: from the Conversation (the ids that were fed) when the page's history continues it, else rendered from the turns' text (the first turn, after dropped turns, a new chat, reuse off, the live view)
        let ids;
        if (continued) { const last = promptTurns[promptTurns.length - 1]; ids = conversation.prompt(last.user, { images: last.images ?? 0, videos: Array.isArray(last.videos) ? last.videos : undefined }); }
        else ids = tokenizer.encode(promptOf(promptTurns, options.system));
        const total = ids.length + images.reduce((n, image) => n + image.tokens - 1, 0);   // the pad token of every image becomes `tokens` tokens
        if (total >= session.maxLength - 1) throw new Error(`prompt has ${total} tokens but max length is ${session.maxLength}`);
        showText("");
        const plan = llm.planFor(total), chunks = plan.length;
        log("generation_started", `Generation started: max length ${session.maxLength}, ${total} prompt tokens in ${chunks} chunk(s) (${plan.join("+")}), up to ${maxNewTokens} new tokens`, { max_length: session.maxLength, prompt_tokens: total, prefill_chunks: chunks, prefill_plan: plan, variant: session.variant.id, image_tokens: total - ids.length + images.length, turns: turns.length, images: images.length });
        setStatus("prefill");
        const start = performance.now(), generated = [];
        let endedBy = null;
        for (let attempt = 0; ; attempt++) {
            try {
                for await (const token of llm.generate(ids, { maxNewTokens, images, videos, ...(quiet || options.reuse === false ? { reuse: false } : {}), ...(options.speculative ? { speculative: options.speculative } : {}), signal: options.signal, onProgress: quiet ? undefined : report, ...samplingFromUrl(), ...(options.sampling ?? {}) })) {
                    if (stop.has(token)) { endedBy = token; break; }
                    generated.push(token);
                    if (generated.length === 1) options.onFirstToken?.({ prefillMs: llm.stats.prefillMs, visionMs: llm.stats.visionMs ?? 0 });   // the runtime has set the prefill time (vision encode included) before it yields the first token
                    showText(tokenizer.decode(generated), generated.length);   // the count feeds the live numbers of the page
                    setStatus(`decode step ${generated.length}${options.autoMax ? "" : `/${maxNewTokens}`}`);
                }
                break;
            } catch (error) {   // a picture of the history went in without pixels but its tokens are not in the cache any more: once more with every pixel
                if (attempt === 0 && media.lite && !generated.length && /has no pixel data/.test(String(error?.message))) {
                    log("warning", "A picture or video of the history was no longer in the model's memory: it is encoded again.");
                    media = await prepareMedia(false); ({ images, imageInfos, videos, videoInfos } = media); continue;
                }
                throw error;
            }
        }
        const stopped = !!options.signal?.aborted, answer = tokenizer.decode(generated);
        if (useConversation && (!stopped || generated.length)) {   // a stopped answer counts with the tokens that were generated; one stopped before its first token is undone by the page
            conversation.commit(ids, endedBy === null ? generated : [...generated, endedBy]);
            groups.push(continued ? [turns[turns.length - 1].id] : turns.map((turn) => turn.id));   // one Conversation turn: this page turn, or (rendered from text) the whole history with it
        }
        const summary = { text: answer, promptTokens: total, imageTokens: llm.stats.imageTokens ?? 0, videoTokens: llm.stats.videoTokens ?? 0, reusedTokens: llm.stats.reusedTokens ?? 0, cachedTokens: llm.stats.cachedTokens ?? 0, prefillTokens: llm.stats.prefillTokens ?? total, reuse: !(quiet || options.reuse === false), continued, spec: llm.stats.specActive === undefined ? undefined : { active: llm.stats.specActive, note: llm.stats.specNote, rows: llm.stats.specRows, rounds: llm.stats.specRounds, drafted: llm.stats.specDrafted, accepted: llm.stats.specAccepted, plainSteps: llm.stats.specPlainSteps, tokensPerRound: llm.stats.tokensPerRound, reruns: llm.stats.specReruns, rerun: llm.stats.specRerun, rerunDispatches: llm.stats.specRerunDispatches }, generated: generated.length, stopped, capacity: session.maxLength - 1, images: imageInfos, videos: videoInfos };
        if (stopped && !generated.length) {   // stopped during the prefill: no tokens, nothing to report but the prompt
            log("generation_stopped", `Generation stopped during the prefill after ${seconds(performance.now() - start)}`, { max_length: session.maxLength, prompt_tokens: total });
            setStatus("ready");
            return { ...summary, imageTokens: 0, prefillMs: 0, visionMs: 0, buildMs: 0, preprocessMs: 0, tpotMs: 0, tps: 0, inferenceMs: performance.now() - start, grid: null, pixels: "", detail: "" };
        }
        const inferenceMs = performance.now() - start, s = llm.stats, steps = s.steps;
        const prefillPlan = s.prefillPlan?.length ? s.prefillPlan : plan, reusedNow = s.reusedTokens ?? 0, prefilledNow = s.prefillTokens ?? total, reuseText = reusedNow > 0 ? `, reused ${reusedNow} of ${total} prompt tokens (prefilled ${prefilledNow})` : options.reuse === false ? ", cache reuse off" : "";
        // per TOKEN: with speculative decoding a pass (a verify round) yields several tokens (steps[i].tokens), so the per-pass numbers are divided by the tokens, as the plain steps (1 token) always were
        const tokensOfSteps = steps.reduce((sum, step) => sum + (step.tokens ?? 1), 0);
        const avg = (key) => (tokensOfSteps ? steps.reduce((sum, step) => sum + step[key], 0) / tokensOfSteps : 0);
        const tpot = summary.spec?.active ? s.tpotMs : avg("totalMs"), tps = tpot ? 1000 / tpot : 0, prefillMs = s.prefillMs;
        const dispatches = 1 + Math.ceil((pkg.model.num_layers - 1) / session.blocksPerGraph) + 2, kv = session.variant.kv_style === "staged" ? `KV staged ${session.variant.staging_rows}` : `KV ${session.variant.kv_style}`;
        setCell("sum-build", seconds(session.buildMs), "graph build of this session (all graphs of the package variant)");
        setCell("sum-prefill", seconds(prefillMs), `${total} prompt tokens${reusedNow > 0 ? `, ${reusedNow} reused, ${prefilledNow} prefilled in` : " in"} ${prefillPlan.length} chunk(s): ${prefillPlan.join("+")}${images.length || videos.length ? `; image tower ${seconds(llm.stats.visionMs ?? 0)}${llm.stats.visionBuildMs ? ` + graph build ${seconds(llm.stats.visionBuildMs)}` : ""} (inside)` : ""}`);
        setCell("sum-decode", `${rounded(tpot)} ms/token`, `${rounded(tps)} tokens/s over ${steps.length} decode steps`);
        setCell("sum-inference", seconds(inferenceMs));
        setMetric("metric-ttft", (prefillMs / 1000).toFixed(2), "s", `${total} prompt tokens · ${prefillPlan.length} chunk${prefillPlan.length > 1 ? "s" : ""}`);
        setMetric("metric-tpot", rounded(tpot), "ms/token", summary.spec?.active ? `${steps.length} passes for ${tokensOfSteps} tokens · ${dispatches} dispatches per pass` : `${steps.length} decode steps · ${dispatches} dispatches per step`);
        setMetric("metric-tps", rounded(tps), "tokens/s", `${kv} · blocks/graph ${session.blocksPerGraph} · ${s.flushes} flushes`);
        byId("summaryLine").textContent = `max length ${session.maxLength} · prompt ${total} tokens · ${generated.length} generated · total inference ${seconds(inferenceMs)}${stopped ? " · stopped" : ""}`;
        const perToken = summary.spec?.active ? " With speculative decoding on, this is the average per token (one pass produces several)." : "", withSpecTip = (rows) => rows.map(([name, value, tip, kind]) => [name, value, tip + perToken, kind]);
        fillTimingTable(withSpecTip([
            ["Host: inputs", rounded(avg("hostMs")), "JavaScript work before the dispatches: writing the step inputs (embedding row, RoPE tables, masks, selectors)", "host"],
            ["Enqueue", rounded(avg("enqueueMs")), `${dispatches} dispatches queued per step (a flush of the staging buffer counts here when due)`, "enqueue"],
            ["Device wait", rounded(avg("waitMs")), "read logits: time until the device finished the whole chain", "device"],
            ["Host: sampling", rounded(avg("samplingMs")), `${pkg.plan.recommended?.sampling ? "temperature / top-k / top-p sampling" : "argmax"} over ${pkg.model.vocab} logits`, "sample"],
            ["Total = TPOT", rounded(tpot), "time per generated token", "total"],
        ]));
        const first = s.stepMs.slice(0, 4).map(rounded).join(", ");
        log("generation_finished", `Generated ${generated.length} tokens: TTFT ${seconds(prefillMs)}, TPOT ${rounded(tpot)} ms/token (${rounded(tps)} tokens/s)${reuseText}${summary.spec?.active ? `, ${specTurnText(summary.spec)}` : ""}; first decode steps ms: ${first}${stopped ? " (stopped)" : ""}`,
            { ...(images.length ? { image_tokens: llm.stats.imageTokens, vision_ms: Math.round(llm.stats.visionMs ?? 0), vision_build_ms: Math.round(llm.stats.visionBuildMs ?? 0), grid: imageInfos[0].grid, detail: imageInfos[0].detail, preprocess_ms: Math.round(imageInfos[0].preprocessMs) } : {}), max_length: session.maxLength, prefill_chunk_size: session.chunkSize, prefill_plan: prefillPlan, variant: session.variant.id, prompt_tokens: total, reused_tokens: reusedNow, prefilled_tokens: prefilledNow, cache_reuse: options.reuse !== false, prefill_chunks: prefillPlan.length, ttft_ms: Math.round(prefillMs), tpot_ms: rounded(tpot),
              tokens_per_second: rounded(tps), decode_steps: steps.length, inference_ms: Math.round(inferenceMs), generated_token_ids: generated, text: answer, kv_flushes: s.flushes, package: url, ...(stopped ? { stopped: true } : {}) });
        setStatus("ready");
        return { ...summary, prefillMs, visionMs: llm.stats.visionMs ?? 0, buildMs: imageInfos.reduce((n, i) => n + i.buildMs, 0), preprocessMs: imageInfos.reduce((n, i) => n + i.preprocessMs, 0),
            tpotMs: tpot, tps, inferenceMs, grid: imageInfos[0]?.grid ?? null, pixels: imageInfos[0]?.pixels ?? "", detail: imageInfos[0]?.detail ?? "" };
    }

    return {
        getSession, currentSession: () => current, generate, sharedBuildMs: 0, pkg,
        /** build the verify graphs of speculative decoding now (llm.prepareSpeculative({ rows, onProgress, signal }) -> { buildMs, graphs }); null when the runtime has no such call (then the first generation builds them). `window.__m2wSpecPrepare` replaces it with ?dev=1 (the page smoke) */
        prepareSpeculative: async (options = {}) => {
            const hook = new URLSearchParams(location.search).get("dev") === "1" ? window.__m2wSpecPrepare : null;
            if (typeof hook === "function") return hook(options);
            if (typeof llm?.prepareSpeculative !== "function" || llm.prepareSpeculative.length >= 2) return null;   // (the older private method of the same name takes two arguments)
            return llm.prepareSpeculative({ rows: options.rows, grouped: options.grouped, lmHead: options.lmHead, concurrency: options.concurrency, onProgress: options.onProgress, signal: options.signal });
        },
        /** can the loaded session run speculative decoding? { supported, rows, reason? } (null before the first load) */
        speculativeSupport: () => llm?.speculativeSupport?.() ?? null,
        /** a new chat, or anything that makes the cache useless: forget the conversation and the KV cache */
        resetConversation,
        /** the image tower of the loaded model (null before the first load or without one): grids, chooseGrid(w, h, detail), ensure(grid) builds the graphs of a preset ahead of its first use */
        get vision() { return llm?.vision ?? null; },
        countPromptTokens: (text) => tokenizer.encode(promptOf([{ user: text }])).length,
        /** tokens of a conversation as the model reads it (a picture counts as its one pad token: the page adds the image tokens); the page keeps the history only when the package has a chat format */
        countTurns: (turns, system) => tokenizer.encode(promptOf(turns, system)).length,
        multiTurn: !!format,
    };
}
