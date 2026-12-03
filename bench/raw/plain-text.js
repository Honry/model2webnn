// The words of the chat page (no DOM, so it is unit-tested). The reader is assumed to know the basics of LLMs (tokens, context length, TTFT, prompt, KV cache), so those terms stay; what is hidden from the default view
// are implementation internals (staging buffer, block groups, dispatches, graph builds, chunks): they live in the second line of a tooltip ("Technical: ..."), the Details popover, Settings and Under the hood.
//
//   plainStatus(raw)        the status pill: the runtime / page status ("decode step 5/200", "building graph: ...") in plain words
//   plainError(error)       { summary, detail }: one plain sentence for the user, the raw message for the Details disclosure / the log
//   withTechnical(plain, technical)   a tooltip: the plain sentence, then "Technical: ..." on the second line
//   approxWords(tokens)     a token is about three quarters of a word

/** the tooltip of a number: what it means, then the exact term */
export const withTechnical = (plain, technical = "") => (technical ? `${plain}\nTechnical: ${technical}` : plain);

/** about how many words a number of tokens is (rounded to 10 above 100) */
export function approxWords(tokens) {
    const words = Math.round(tokens * 0.75);
    return words > 100 ? Math.round(words / 10) * 10 : words;
}

/** the status pill. `raw` is what the loaders and the generator report; the state of the pill (idle / busy / ready / error) is still decided from the raw text by the page */
export function plainStatus(raw) {
    const text = String(raw ?? "").trim();
    if (!text) return "";
    if (/^FAILED/.test(text)) return "Something went wrong";
    if (text === "ready") return "Ready";
    if (text === "live") return "Live";
    if (text === "Not loaded") return "Not loaded";
    if (/^stopping/i.test(text)) return "Stopping…";
    if (/^decode step/.test(text)) return "Generating…";
    if (/^prefill/.test(text)) return "Reading the prompt…";
    if (/^profiling/.test(text)) return "Measuring…";
    let match = /^downloading weights (\d+) \/ (\d+) MB/.exec(text);
    if (match) return +match[2] > 0 ? `Downloading the model… ${Math.min(100, Math.round((100 * +match[1]) / +match[2]))}%` : "Downloading the model…";
    match = /^loading weights: layer (\d+)\/(\d+)/.exec(text);
    if (match) return `Uploading weights… ${Math.round((100 * (+match[1] - 1)) / +match[2])}%`;
    if (/vision|picture|image/i.test(text)) return "Preparing the picture…";
    if (/^(opening|loading the tokenizer|loading tokenizer)/.test(text)) return "Getting ready…";
    if (/^(building|build|state)/.test(text)) return "Compiling the model…";
    if (/^(loading|weights|embedding|package|download|upload)/.test(text)) return "Loading the model…";
    return text;   // an unknown status is shown as it is rather than hidden
}

/**
 * An error as the user sees it: { summary, detail }. Our own checks (message too long, max length too small, no image tower) have a plain sentence; every other error is shown as the browser / runtime
 * reported it, because a guessed cause (memory, network, build) is often wrong: "Loading failed: <the message>". `phase`: "load" or "answer". `memory` is accepted for the callers and not used.
 */
export function plainError(error, { phase = "answer" } = {}) {
    const detail = String(error && error.message ? error.message : error ?? "").replace(/^((Error|FAILED):\s*)+/, "").trim();
    let summary;
    if (/prompt has \d+ tokens but max length/i.test(detail)) summary = "This message is too long for the context length. Shorten it, or load with a longer max length.";
    else if (/max length \d+ is too small for prefill chunk/i.test(detail)) summary = "This max length is too small for the selected prefill chunk. Choose a larger max length or a smaller chunk.";
    else if (/image tower is not loaded/i.test(detail)) summary = "This model cannot read pictures.";
    else {
        const lead = phase === "load" ? "Loading failed" : "The answer failed";
        summary = detail ? `${lead}: ${detail.length > 400 ? `${detail.slice(0, 400)}…` : detail}` : `${lead}.`;
    }
    return { summary, detail };
}

/** the device a package was built for, in plain words ("webnn-ov-npu" -> "the NPU") */
export function deviceWords(target) {
    const text = String(target ?? "");
    return /npu/i.test(text) ? "the NPU" : /gpu/i.test(text) ? "the GPU" : /cpu/i.test(text) ? "the CPU" : text || "this device";
}

/** the "Model files" block of the Session panel for a package: what it was built for and with, what the settings are, and the technical terms for the tooltip ("m2w 0.0.1" -> "version 0.0.1") */
export function packageInfoText({ compiler = "", target = "" } = {}) {
    const version = String(compiler).replace(/^\s*m2w\s*/i, "").trim();
    return {
        first: `Built for ${deviceWords(target)} with the m2w compiler${version ? ` (version ${version})` : ""}.`,
        second: "The settings you can change here (max length, prefill chunks, KV update, ...) are the ones this model was built with.",
        tip: withTechnical("The model was compiled ahead of time for this device; the compiler wrote its graphs for the sizes the settings offer.", `target ${target || "unknown"}, compiler ${compiler || "unknown"}`),
    };
}
