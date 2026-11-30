// The capacity / context arithmetic of the chat page in one place (no DOM): how many KV rows a session of a max length has, how much of it a prompt and a streamed answer use, the room kept free for the answer
// when the history is trimmed, the automatic length of an answer, and the speed so far of a running answer.
//
// capacity = the KV rows of a session: (max length - 1), or the whole max length for a protocol that attends over the updated cache (the hand-written path with attendInCache)
export const cacheCapacity = (maxLength, attendInCache = false) => (attendInCache ? maxLength : maxLength - 1);
/** The room kept free for the answer when the history is trimmed: min(512, a quarter of the cache). */
export const answerReserve = (capacity) => Math.min(512, Math.floor(capacity / 4));
/** The reserve of the page: an explicit maxNewTokens (URL) is reserved as it is, else answerReserve. */
export const reserveRows = (capacity, explicit = 0) => (explicit > 0 ? explicit : answerReserve(capacity));
/** The automatic length of an answer: every row that is left after the prompt (at least one). */
export const autoMaxNewTokens = (capacity, promptTokens) => Math.max(1, capacity - promptTokens);
/** The rows a turn uses (prompt + generated so far), clamped to the capacity, and whether the cache is full. */
export const rowsUsed = (promptTokens, generated, capacity) => { const total = promptTokens + generated; return { used: Math.min(total, capacity), full: total >= capacity }; };
/** The numbers the page SHOWS for a number of cache rows: the denominator is the max length itself (`limit`), the numerator the rows used, never more than the real capacity (so a full cache reads
 *  max length - 1 / max length). Every displayed "n / m" goes through here; the rules (trimming, reserve, levels, FULL) keep working on the real rows. */
export const shownRows = (used, capacity, limit = capacity) => ({ used: used == null ? null : Math.min(used, capacity), limit });
/** the context meter in parts (the page draws the value big and the rest small): { label: "Context", value: "53 / 1024", unit: "tokens" } */
export const contextParts = (used, capacity, limit = capacity) => { const shown = shownRows(used, capacity, limit); return { label: "Context", value: `${shown.used ?? "–"} / ${shown.limit}`, unit: "tokens" }; };
/** the same as one line: "Context 53 / 1024 tokens" */
export const contextText = (used, capacity, limit = capacity) => { const parts = contextParts(used, capacity, limit); return `${parts.label} ${parts.value} ${parts.unit}`; };
export const cacheText = (used, capacity, full, limit = capacity) => { const shown = shownRows(used, capacity, limit); return `${shown.used} / ${shown.limit}${full ? " · FULL" : ""}`; };
/** Why a full cache reads max length - 1 / max length (the tooltip); empty when the protocol uses the whole max length as rows. */
export const lastPositionHint = (capacity, limit) => (limit > capacity ? "The last position lives in the staging buffer: the cache holds max length - 1 rows plus the token being computed." : "");
/** How full the cache is, as a share of its capacity: from CONTEXT_WARN_SHARE the level is "warn" (amber), from CONTEXT_FULL_SHARE "full" (red). The thresholds live here, in one place. */
export const CONTEXT_WARN_SHARE = 0.8;
export const CONTEXT_FULL_SHARE = 0.95;
export function contextLevel(used, capacity) {
    if (!(capacity > 0) || used == null) return "ok";
    const share = used / capacity;
    return share >= CONTEXT_FULL_SHARE ? "full" : share >= CONTEXT_WARN_SHARE ? "warn" : "ok";
}
/** The meter while composing: what the NEXT prompt will hold. `total` = history + draft (+ image tokens) as they stand, `kept` = the same after the oldest turns that do not fit were dropped, `own` = the draft alone,
 *  `reserve` = the rows kept free for the answer. used is what is actually sent, clamped to the capacity; `overflow` = the tokens trimming removes; `tooLong` = even the newest message alone leaves no room for an answer
 *  (the same rule the page uses to refuse sending). */
export function contextPreview({ total, kept, own, capacity, reserve }) {
    const tooLong = own + Math.min(reserve, 16) > capacity;
    const used = Math.min(kept, capacity), overflow = Math.max(0, total - kept);
    return { used, overflow, tooLong, level: tooLong ? "full" : contextLevel(used, capacity) };
}
/** The small note next to the meter: null, or { text, level } (amber: older turns will be dropped, red: the message does not fit at all). */
export const contextNote = (preview) => (preview.tooLong ? { text: "Message too long for this context length", level: "full" } : preview.overflow > 0 ? { text: `Older messages will be dropped (${preview.overflow} tokens)`, level: "warn" } : null);
/** What the colours of the context numbers mean (the tooltip). */
export const CONTEXT_FULL_HINT = "When it is full, older messages are dropped before the next one is sent, and an answer is cut. A longer max length is applied at Load.";
/** The lines in a message: dimmed while the answer streams towards the end of the cache, red when it was cut. */
export const CACHE_ALMOST_FULL_NOTE = "Context almost full: the answer may be cut";
export const CACHE_CUT_NOTE = "Context is full: start a new chat or load with a longer max length.";

/** The speed of a running answer from the time since its first token: null until there are two tokens. */
export function liveSpeed(generated, elapsedMs) {
    if (generated < 2 || !(elapsedMs > 0)) return null;
    const tpotMs = elapsedMs / (generated - 1);
    return { tpotMs, tps: 1000 / tpotMs };
}
