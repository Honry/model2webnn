// The speculative decoding option of the chat page (prompt lookup; docs/models/speculative-decoding.md): the pure parts, unit-tested (no DOM).
//
//   parseSpecParams(get)          the URL: spec=lookup|off (default off), specRows=4|8 (default 8), specNgram=1..8 (optional) -> { mode, rows, ngram }
//   specOptionOf({ mode, supported, rows, ngram })   the `speculative` option for generate(): { method: 'lookup', rows, ngram? } only when the control says Prompt lookup AND the session supports it, else false
//   specReasonText(reason)        the runtime's reason why it cannot run, in plain words (the control is greyed out with it)
//   specPreloadReason({ architecture, hasVerifyGraphs, kvStyle, windowed })   the same decision before the model is loaded, from the package files
//   specRates(spec) / specLine(spec) / specTip(spec) / specTurnText(spec)   the numbers of a generation that used it: tokens per round, draft hit rate, share of plain steps
//   specStateText(spec, mode)     "on" / "off" / "not used (<why>)" for the Details row
export const SPEC_TIP = [
    "Guesses the next few words by copying from your prompt and the answer so far, and checks them all at once. Faster when the answer repeats text (code edits, rewrites, answers from a document); no change otherwise. Same answer as without it.",
    "Technical: Prompt-lookup speculative decoding: draft = continuation of the last matching 3-gram, verified in one multi-row pass; exact for greedy and for sampling.",
].join("\n");

export function parseSpecParams(get) {
    const mode = ["lookup", "on", "1", "true"].includes(String(get("spec") ?? "").toLowerCase()) ? "lookup" : "off";
    const rows = [4, 8].includes(Number(get("specRows"))) ? Number(get("specRows")) : 8;
    const n = Number(get("specNgram")), ngram = Number.isInteger(n) && n >= 1 && n <= 8 ? n : undefined;
    return { mode, rows, ngram };
}

export const specOptionOf = ({ mode = "off", supported = false, rows = 8, ngram } = {}) => (mode === "lookup" && supported ? { method: "lookup", rows, ...(ngram ? { ngram } : {}) } : false);

export function specReasonText(reason) {
    const text = String(reason ?? "");
    if (/^(This (model|package)|Needs the|Not available)/.test(text)) return text;   // already in plain words (the page's own pre-load decision)
    if (/no verify graphs|has no verify graphs|without verify/i.test(text)) return "This package was built without it.";
    if (/staged KV/i.test(text)) return "Needs the staged KV update.";
    if (/sliding window/i.test(text)) return "Not available with window caches.";
    return "This model does not support it yet.";
}

export function specPreloadReason({ architecture = "", hasVerifyGraphs = false, kvStyle = "staged", windowed = false } = {}) {
    if (/gemma|qwen3_?5/i.test(architecture)) return "This model does not support it yet.";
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
export function specLine(spec) {
    const r = specRates(spec);
    if (!r) return "";
    return [`tokens per round ${r.tokensPerRound.toFixed(1)}`, r.hit === null ? "" : `draft hit rate ${percent(r.hit)} %`, r.plain === null ? "" : `${percent(r.plain)} % plain steps`].filter(Boolean).join(" · ");
}
export const specTip = (spec) => {
    const r = specRates(spec);
    if (!r) return "";
    return `Speculative decoding: on average ${r.tokensPerRound.toFixed(1)} tokens came out of every pass of the model (a plain step gives 1)${r.hit === null ? "" : `; ${percent(r.hit)} % of the guessed words were right`}${r.plain === null ? "" : `; ${percent(r.plain)} % of the passes had no guess`}.\nTechnical: tokens per round = decode tokens / (verify rounds + plain steps); hit rate = accepted / drafted draft tokens.`;
};
export function specTurnText(spec) {
    const r = specRates(spec);
    return r ? `spec: ${r.tokensPerRound.toFixed(1)} tokens/round${r.hit === null ? "" : `, ${percent(r.hit)} % hit`}` : "";
}
export function specStateText(spec, mode = "off") {
    if (spec?.active) return "on";
    if (spec && mode === "lookup") return `not used (${specReasonText(spec.note)})`;
    return "off";
}
