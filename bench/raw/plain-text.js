// The words of the chat page for people who do not know how a language model runs (no DOM, so it is unit-tested). The default view says what something means for the user; the exact technical terms and
// numbers stay one step away: the second line of a tooltip ("Technical: ..."), the Details popover, the Advanced settings and Under the hood.
//
//   plainStatus(raw)        the status pill: the runtime / page status ("decode step 5/200", "building graph: ...") in plain words
//   plainError(error)       { summary, detail }: one plain sentence for the user, the raw message for the Details disclosure / the log
//   withTechnical(plain, technical)   a tooltip: the plain sentence, then "Technical: ..." on the second line
//   approxWords(tokens)     a token is a word or a piece of a word: about three quarters of a word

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
    if (text === "Not loaded") return "Not loaded";
    if (/^stopping/i.test(text)) return "Stopping…";
    if (/^decode step/.test(text)) return "Writing the answer…";
    if (/^prefill/.test(text)) return "Reading your message…";
    if (/^profiling/.test(text)) return "Measuring…";
    let match = /^downloading weights (\d+) \/ (\d+) MB/.exec(text);
    if (match) return +match[2] > 0 ? `Downloading the model… ${Math.min(100, Math.round((100 * +match[1]) / +match[2]))}%` : "Downloading the model…";
    match = /^loading weights: layer (\d+)\/(\d+)/.exec(text);
    if (match) return `Loading the model… ${Math.round((100 * (+match[1] - 1)) / +match[2])}%`;
    if (/vision|picture|image/i.test(text)) return "Preparing the picture…";
    if (/^(opening|loading the tokenizer|loading tokenizer)/.test(text)) return "Getting ready…";
    if (/^(loading|building|weights|build|state|embedding|package|download|upload)/.test(text)) return "Preparing the model…";
    return text;   // an unknown status is shown as it is rather than hidden
}

const MEMORY = /out of memory|not enough memory|memory|alloc|exceeds?|too (big|large)|tensor size|maximum|buffer size|device (was )?lost|compile|compilation|failed to build|build failed|RangeError/i;

/**
 * An error as the user sees it: a plain sentence and the raw text for the details. `phase`: "load" or "answer" (what was going on); `memory`: the page's own judgement of a memory problem
 * (looksLikeMemoryError of the runtime) when it has one, else the same pattern is used here.
 */
export function plainError(error, { phase = "answer", memory } = {}) {
    const detail = String(error && error.message ? error.message : error ?? "").replace(/^((Error|FAILED):\s*)+/, "").trim();
    let summary;
    if (/prompt has \d+ tokens but max length/i.test(detail)) summary = "This message is too long for the chat memory. Shorten it, or choose a longer memory (applied when the model is loaded).";
    else if (/image tower is not loaded/i.test(detail)) summary = "This model cannot read pictures.";
    else if (/failed to fetch|HTTP \d{3}|NetworkError|incomplete download/i.test(detail)) summary = "The model files could not be downloaded. Check the connection and try again.";
    else if (/navigator\.ml|WebNN|createContext|MLContext/i.test(detail) && !MEMORY.test(detail.replace(/WebNN/g, ""))) summary = "This browser or device cannot run the model (WebNN is needed).";
    else if (memory ?? MEMORY.test(detail)) summary = phase === "load" ? "The model needs more memory than this device could give. Choose a smaller chat memory and load again." : "The device ran out of memory. Start a new chat or choose a smaller chat memory.";
    else summary = phase === "load" ? "The model could not be loaded. Try again." : "The answer could not be written. Try again.";
    return { summary, detail };
}
