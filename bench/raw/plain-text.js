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

// Words that only a memory problem produces. The wider MEMORY list also matches a graph that failed to build or a device that was lost: that can be memory, but it can be a build failure as well, so the text must not claim it.
const DEFINITE_MEMORY = /out of memory|not enough memory|insufficient memory|alloc|too (big|large)|tensor size|buffer size|RangeError/i;
const MEMORY = /out of memory|not enough memory|memory|alloc|exceeds?|too (big|large)|tensor size|maximum|buffer size|device (was )?lost|compile|compilation|failed to build|build failed|RangeError/i;

/**
 * An error as the user sees it: a plain sentence and the raw text for the details. `phase`: "load" or "answer" (what was going on); `memory`: the page's own judgement of a memory problem
 * (looksLikeMemoryError of the runtime) when it has one, else the same pattern is used here.
 */
export function plainError(error, { phase = "answer", memory } = {}) {
    const detail = String(error && error.message ? error.message : error ?? "").replace(/^((Error|FAILED):\s*)+/, "").trim();
    let summary;
    if (/prompt has \d+ tokens but max length/i.test(detail)) summary = "This message is too long for the context length. Shorten it, or load with a longer max length.";
    else if (/max length \d+ is too small for prefill chunk/i.test(detail)) summary = "This max length is too small for the selected prefill chunk. Choose a larger max length or a smaller chunk.";
    else if (/image tower is not loaded/i.test(detail)) summary = "This model cannot read pictures.";
    else if (/failed to fetch|HTTP \d{3}|NetworkError|incomplete download/i.test(detail)) summary = "The model files could not be downloaded. Check the connection and try again.";
    else if (/navigator\.ml|WebNN|createContext|MLContext/i.test(detail) && !MEMORY.test(detail.replace(/WebNN/g, ""))) summary = "This browser or device cannot run the model (WebNN is needed).";
    else if (DEFINITE_MEMORY.test(detail)) summary = phase === "load" ? "The model needs more memory than this device could give. Choose a shorter max length and load again." : "The device ran out of memory. Start a new chat or load with a shorter max length.";
    else if (memory ?? MEMORY.test(detail)) summary = phase === "load" ? "The model could not be loaded on this device. It may be too little memory, or a graph the device could not build. A shorter max length may help; the details have the exact error." : "The device could not run this step. Start a new chat, or load with a shorter max length; the details have the exact error.";
    else summary = phase === "load" ? "The model could not be loaded. Try again." : "The answer could not be written. Try again.";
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
