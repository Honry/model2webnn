// The speculative decoding option of the chat page (prompt lookup; docs/models/speculative-decoding.md): the pure parts, unit-tested (no DOM).
//
//   parseSpecParams(get)          the URL: spec=lookup|off (default off), specRows=4|8 (default 8), specNgram=1..8 (optional), specRerun=linear|full (Qwen3.5 only, optional: not given = the runtime's default, linear) -> { mode, rows, ngram, rerun }
//   specOptionOf({ mode, supported, rows, ngram, rerun })   the `speculative` option for generate(): { method: 'lookup', rows, ngram?, rerun? } only when the control says Prompt lookup AND the session supports it, else false
//   specReasonText(reason)        the runtime's reason why it cannot run, in plain words (the control is greyed out with it)
//   specPreloadReason({ architecture, hasVerifyGraphs, kvStyle, windowed })   the same decision before the model is loaded, from the package files
//   specRates(spec) / specLine(spec) / specTip(spec) / specTurnText(spec)   the numbers of a generation that used it: tokens per round, draft hit rate, share of plain steps (+ Qwen3.5: the rounds that needed a second pass, specReruns(spec);
//                                 with the re-run over the linear layers only (spec.rerun === "linear") the text says "(linear layers only)")
//   specStateText(spec, mode)     "on" / "off" / "not used (<why>)" for the Details row
//   specPrepStep(event)           a runtime progress event { stage: "speculative", loaded, total } -> { loaded, total, numbers: { main, of }, caption }   specReadyText(ms)   specSetupTip(result)   specPreparedLog(result)
//   runSpecPrep({ prepare, signal, onStep })   run the set-up with progress; -> { status: "ready" | "cancelled" | "unavailable", result? }   (result.cached: the graphs existed already, nothing was built)
//   parseLmHead(get, supported)   the page option lmHead=constant|input (URL only; not given = the runtime default, which is input for a Gemma 4 / Qwen3.5 package with the input graphs: the output table is one set of device tensors shared by the decode
//                                 and the verify lm_head; constant opts out = the table baked into every lm_head graph) -> { asked, optOut, usable, option, mode, note }; `supported`: the package has the input graphs.
//                                 option = what to pass to the runtime (undefined: nothing, the runtime decides), mode = what the session is expected to run (for the memory hint)
//   lmHeadSessionText(stats, seconds)   the part of the "Session ready" line that says how the runtime got the table (stats.lmHead / lmHeadNote / lmHeadUploadMs of the loaded model)
export const SPEC_TIP = [
    "Guesses the next few words by copying from your prompt and the answer so far, and checks them all at once. Faster when the answer repeats text (code edits, rewrites, answers from a document); no change otherwise. Same answer as without it. Turning it off keeps the set-up for this session, so switching it on again is instant.",
    "Technical: Prompt-lookup speculative decoding: draft = continuation of the last matching 3-gram, verified in one multi-row pass; exact for greedy and for sampling. Qwen3.5: its linear-attention state cannot be rolled back, so a round that keeps only part of the draft runs its pass a second time with just the kept rows (counted as second passes).",
].join("\n");

export function parseSpecParams(get) {
    const mode = ["lookup", "on", "1", "true"].includes(String(get("spec") ?? "").toLowerCase()) ? "lookup" : "off";
    const rows = [4, 8].includes(Number(get("specRows"))) ? Number(get("specRows")) : 8;
    const n = Number(get("specNgram")), ngram = Number.isInteger(n) && n >= 1 && n <= 8 ? n : undefined;
    const wantedRerun = String(get("specRerun") ?? "").toLowerCase(), rerun = wantedRerun === "linear" || wantedRerun === "full" ? wantedRerun : undefined;   // Qwen3.5: what a round that kept only part of its guesses runs again; the other families ignore it
    // experiment options of the verify graphs (URL only): specGrouped=0|1 (absent: the runtime decides, today 0), specLmHead=input|constant (default constant), specConcurrency=<n> (default 1, dev only: no gain on this NPU)
    const rawGrouped = String(get("specGrouped") ?? "").toLowerCase(), grouped = ["1", "true", "on", "yes"].includes(rawGrouped) ? true : ["0", "false", "off", "no"].includes(rawGrouped) ? false : undefined, lmHead = String(get("specLmHead") ?? "").toLowerCase() === "input" ? "input" : "constant";
    const c = Number(get("specConcurrency")), concurrency = Number.isInteger(c) && c >= 1 && c <= 16 ? c : 1;
    return { mode, rows, ngram, rerun, grouped, lmHead, concurrency };
}

export const specOptionOf = ({ mode = "off", supported = false, rows = 8, ngram, rerun, grouped, lmHead, concurrency } = {}) => (mode === "lookup" && supported
    ? { method: "lookup", rows, ...(ngram ? { ngram } : {}), ...(rerun ? { rerun } : {}), ...(grouped === undefined ? {} : { grouped }), ...(lmHead ? { lmHead } : {}), ...(concurrency ? { buildConcurrency: concurrency } : {}) } : false);
/** the options of llm.prepareSpeculative: the SAME build options as the generate option, so that generate reuses the prepared set */
export const specPrepareOptions = ({ rows = 8, grouped, lmHead, concurrency } = {}) => ({ rows, ...(grouped === undefined ? {} : { grouped }), ...(lmHead ? { lmHead } : {}), ...(concurrency ? { concurrency } : {}) });
export const specBuildOptionsText = ({ grouped, lmHead, concurrency } = {}) => [grouped === undefined ? "" : `grouped=${grouped ? 1 : 0}`, lmHead ? `lmHead=${lmHead}` : "", concurrency ? `concurrency=${concurrency}` : ""].filter(Boolean).join(", ");

export function specReasonText(reason) {
    const text = String(reason ?? "");
    if (/^(This (model|package)|Needs the|Not available)/.test(text)) return text;   // already in plain words (the page's own pre-load decision)
    if (/no verify graphs|has no verify graphs|without verify/i.test(text)) return "This package was built without it.";
    if (/staged KV/i.test(text)) return "Needs the staged KV update.";
    if (/sliding window/i.test(text)) return "Not available with window caches.";
    return "This model does not support it yet.";
}

export function specPreloadReason({ architecture = "", hasVerifyGraphs = false, kvStyle = "staged", windowed = false } = {}) {
    if (!hasVerifyGraphs) return "This package was built without it.";
    if (windowed) return "Not available with window caches.";
    if (kvStyle !== "staged") return "Needs the staged KV update.";
    return "";
}

const percent = (x) => Math.round(x * 100);
export function specRates(spec) {
    if (!spec?.active) return null;
    const passes = (spec.rounds ?? 0) + (spec.plainSteps ?? 0);
    return { tokensPerRound: spec.tokensPerRound ?? 0, hit: spec.drafted > 0 ? spec.accepted / spec.drafted : null, plain: passes > 0 ? spec.plainSteps / passes : null };
}
/** Qwen3.5 only (the runtime counts it; absent for the other families): the verify rounds that kept fewer rows than they fed and therefore ran their pass a second time -> { count, rounds } or null;
 *  `linear: true` when the second pass ran over the linear-attention layers only (spec.rerun === "linear"), `dispatches` = the graph dispatches the second passes took (when the runtime counts them) */
export function specReruns(spec) {
    if (!spec?.active || !Number.isInteger(spec.reruns)) return null;
    return { count: spec.reruns, rounds: spec.rounds ?? 0, ...(spec.rerun === "linear" ? { linear: true } : {}), ...(Number.isInteger(spec.rerunDispatches) ? { dispatches: spec.rerunDispatches } : {}) };
}
const LINEAR_ONLY = "(linear layers only)";
const rerunsText = (r) => `${r.count} ${r.count === 1 ? "round needed" : "rounds needed"} a second pass${r.linear ? ` ${LINEAR_ONLY}` : ""}`;
/** the Details row: "9 of 20 rounds", and "(linear layers only)" when the second passes skipped the other layers */
export const specRerunCell = (r) => `${r.count} of ${r.rounds} rounds${r.linear ? ` ${LINEAR_ONLY}` : ""}`;
export function specLine(spec) {
    const r = specRates(spec), again = specReruns(spec);
    if (!r) return "";
    return [`tokens per round ${r.tokensPerRound.toFixed(1)}`, r.hit === null ? "" : `draft hit rate ${percent(r.hit)} %`, r.plain === null ? "" : `${percent(r.plain)} % plain steps`, again ? rerunsText(again) : ""].filter(Boolean).join(" · ");
}
export const specTip = (spec) => {
    const r = specRates(spec), again = specReruns(spec);
    if (!r) return "";
    return `Speculative decoding: on average ${r.tokensPerRound.toFixed(1)} tokens came out of every pass of the model (a plain step gives 1)${r.hit === null ? "" : `; ${percent(r.hit)} % of the guessed words were right`}${r.plain === null ? "" : `; ${percent(r.plain)} % of the passes had no guess`}${again ? `; ${again.count} of ${again.rounds} rounds needed a second pass because only some guesses were right` : ""}.\nTechnical: tokens per round = decode tokens / (verify rounds + plain steps); hit rate = accepted / drafted draft tokens${again ? `; second passes = verify rounds that kept fewer rows than they fed (the linear-attention state cannot be rolled back, the pass runs again with only the kept rows${again.linear ? ", and only through the linear-attention layers: the other layers keep what the first pass computed" : ""}${again.dispatches === undefined ? "" : `; ${again.dispatches} graph dispatches in all`})` : ""}.`;
};
export function specTurnText(spec) {
    const r = specRates(spec);
    const again = specReruns(spec);
    return r ? `spec: ${r.tokensPerRound.toFixed(1)} tokens/round${r.hit === null ? "" : `, ${percent(r.hit)} % hit`}${again ? `, ${again.count} second ${again.count === 1 ? "pass" : "passes"}${again.linear ? ` ${LINEAR_ONLY}` : ""}` : ""}` : "";
}
export function specStateText(spec, mode = "off") {
    if (spec?.active) return "on";
    if (spec && mode === "lookup") return `not used (${specReasonText(spec.note)})`;
    return "off";
}

/** the set-up of the verify graphs (llm.prepareSpeculative): one row of the load-progress block, "k of n" and the plain caption */
export function specPrepStep(event = {}) {
    const total = Math.max(0, Number(event.total) || 0), loaded = Math.max(0, Math.min(Number(event.loaded) || 0, total || Infinity)), k = total ? Math.min(loaded + 1, total) : 0;
    return { loaded, total, numbers: total ? { main: String(k), of: String(total) } : { text: "…" }, caption: total ? `Preparing speculative decoding · building graph ${k} of ${total}` : "Preparing speculative decoding…" };
}
const seconds1 = (ms) => `${(ms / 1000).toFixed(1)} s`;
export const specReadyText = (ms) => `Speculative decoding ready · ${seconds1(ms)}`;
export const specSetupTip = (result, options) => { options = options && { ...options, grouped: options.grouped ?? result?.grouped, lmHead: options.lmHead ?? result?.lmHead }; return `The graphs that check the guesses were built once for this session. Switching speculative decoding off and on again does not build them again.
Technical: ${(result?.graphs ?? []).map((g) => `${g.name} ${seconds1(g.ms)}`).join(", ") || "no per-graph timings"}; total ${seconds1(result?.buildMs ?? 0)}${options && specBuildOptionsText(options) ? `; ${specBuildOptionsText(options)}` : ""}`; };
export const specPreparedLog = (result, options) => {
    options = options && { ...options, grouped: options.grouped ?? result?.grouped, lmHead: options.lmHead ?? result?.lmHead };   // an option the URL did not set shows what the runtime chose
    const graphs = (result?.graphs ?? []).map((g) => `${g.name} ${Math.round(g.ms)} ms`).join(", "), build = options ? specBuildOptionsText(options) : "", parts = [graphs, build].filter(Boolean);
    return `Speculative decoding prepared in ${seconds1(result?.buildMs ?? 0)}${parts.length ? ` (${parts.join("; ")})` : ""}`;
};

export async function runSpecPrep({ prepare, signal, onStep = () => {} } = {}) {
    if (typeof prepare !== "function") return { status: "unavailable" };
    try {
        const result = await prepare({ signal, onProgress: (event) => onStep(specPrepStep(event)) });
        if (result == null || result.supported === false) return { status: "unavailable", reason: result?.reason };   // the runtime cannot (or has no such call): nothing was built
        return { status: "ready", result };
    } catch (error) {
        if (signal?.aborted || error?.name === "AbortError") return { status: "cancelled" };
        throw error;
    }
}

// ---- the session option lmHead (URL only: ?lmHead=constant opts out of the default input form; ?lmHead=input is the default, accepted)
export const LMHEAD_IGNORED = "lmHead=input ignored: this package has no lm_head_input graphs (Gemma 4 / Qwen3.5 packages built with a current m2w have them); the output table stays baked into the graphs";
export function parseLmHead(get, supported = false) {
    const value = String(get("lmHead") ?? "").toLowerCase(), asked = value === "input", optOut = value === "constant", usable = asked && !!supported;
    return { asked, optOut, usable, option: optOut ? "constant" : usable ? "input" : undefined, mode: !optOut && supported ? "input" : "constant", note: asked && !usable ? LMHEAD_IGNORED : "" };
}
export function lmHeadSessionText(stats, seconds = (ms) => `${(ms / 1000).toFixed(1)} s`) {
    if (stats?.lmHead === "input") return `; output table as device tensors shared by the lm_head graphs (uploaded once, ${seconds(stats.lmHeadUploadMs ?? 0)})`;
    return `; output table baked into the lm_head graphs${stats?.lmHeadNote ? ` (input form not used: ${stats.lmHeadNote})` : ""}`;
}
