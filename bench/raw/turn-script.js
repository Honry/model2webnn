// The pure parts of the multi-turn test automation and of the cache-reuse wording of chat.html (no DOM, so they are unit-tested).
//
//   alignGroups(groups, history)       which turns of the Conversation the page's history continues (see chat-package.js)
//   parseFollowups(followups, turns)   the scripted user messages that follow the first answer: `followups` is the URL text (messages separated by "|"), `turns` the total number of answers wanted (first one included);
//                                      -> string[] : the given messages, cut to turns - 1, padded with DEFAULT_FOLLOWUPS up to turns - 1 (turns alone gives defaults; followups alone gives turns = 1 + their count)
//   reuseSplit({ promptTokens, reusedTokens, userTokens, imageTokens, videoTokens })   { reused, fresh, yours, images, videos, format }: what is new this turn = your message + picture / video tokens + the chat format markers
//   reuseSummary(split)  "98 reused · 18 new"     reuseDetail(split)  "3 yours + 15 format"     reuseTipText(split)  the two-line tooltip     firstPromptText(split)  "116 (chat format 29 + your message 87)"
//   reuseReason({ turn, reuseOn, supported, fresh, yourTokens, trimmed, edited, reset, stopped })   the reason a reuse is low, only when the page knows it ("" otherwise)
//   reuseAvailability({ kvStyle, slidingCache })   { available, note }: tensorScatter and window caches never reuse the KV cache
//   reuseTip()                          the tooltip that says it in plain words
//   followupAction(message)             "@regen" -> { kind: "regen" }, "@edit:<text>" -> { kind: "edit", text }, anything else { kind: "send", text }: regenerate the last answer / replace the last message and answer it
//   turnLine(index, total, result, kind)   one plain line per scripted turn for the result block of the page (to paste into a log); kind regen / edit is named in it
/** which page turns the Conversation of the engine can continue: `groups` = the page-turn ids each of its turns holds (a turn rendered from text together with its history holds all of them), `history` = the ids of the turns before the new one.
 *  -> { continued, keep }: continued when the history is exactly the first `keep` groups (the others are popped: regenerate / edit of the last message), else false (the history is rendered from text again) */
export function alignGroups(groups, history) {
    let keep = 0, length = 0;
    while (keep < groups.length && length < history.length && groups[keep].every((id, i) => id === history[length + i])) { length += groups[keep].length; keep++; }
    return length === history.length ? { continued: true, keep } : { continued: false, keep: 0 };
}

/** may the prompt come from the Conversation (the ids that were fed)? Not without a chat format, not for the live view (quiet), not with reuse off (the official template is rendered, the same prompt as the A/B partner), not when the page left camera
 *  frames out of the history (`textRender`: the ids would still hold their pads), not when a turn has no id */
export const usesConversation = ({ hasFormat = true, quiet = false, reuse = true, textRender = false, turns = [] } = {}) => hasFormat && !quiet && reuse !== false && !textRender && turns.every((turn) => turn.id !== undefined);

export const DEFAULT_FOLLOWUPS = ["Make it shorter.", "Now say it in French.", "Explain it to a ten-year-old.", "Give it a title.", "Summarize our conversation in one sentence."];

export function parseFollowups(followups, turns) {
    const given = String(followups ?? "").split("|").map((message) => message.trim()).filter(Boolean);
    const wanted = Number.isFinite(+turns) && +turns >= 1 ? Math.floor(+turns) : given.length ? 1 + given.length : 1;
    const count = wanted - 1, out = given.slice(0, count);
    for (let i = out.length; i < count; i++) out.push(DEFAULT_FOLLOWUPS[i % DEFAULT_FOLLOWUPS.length]);
    return out;
}

const number = (n) => Math.round(n).toLocaleString("en");
export const reuseText = ({ reusedTokens = 0, promptTokens = 0 } = {}) => (reusedTokens > 0 ? `reused ${number(reusedTokens)} of ${number(promptTokens)} tokens` : "");   // the technical form (logs)

export function reuseSplit({ promptTokens = 0, reusedTokens = 0, userTokens = 0, imageTokens = 0, videoTokens = 0 } = {}) {
    const fresh = Math.max(0, promptTokens - reusedTokens);
    const yours = Math.min(userTokens, fresh), images = Math.min(imageTokens, fresh - yours), videos = Math.min(videoTokens, fresh - yours - images);
    return { reused: reusedTokens, fresh, yours, images, videos, format: fresh - yours - images - videos };
}
const parts = (split, unit = "marker") => [`your message (${number(split.yours)})`, split.images ? `picture tokens (${number(split.images)})` : "", split.videos ? `video tokens (${number(split.videos)})` : "", `chat format ${unit}s (${number(split.format)})`].filter(Boolean);
export const reuseSummary = (split, reason = "") => (split.reused > 0 ? `${number(split.reused)} reused · ${number(split.fresh)} new${reason ? ` (${reason})` : ""}` : "");
export const reuseDetail = (split) => [`${number(split.yours)} yours`, split.images ? `${number(split.images)} picture` : "", split.videos ? `${number(split.videos)} video` : "", `${number(split.format)} format`].filter(Boolean).join(" + ");
export const reuseTipText = (split) => `Everything from earlier turns (${number(split.reused)} tokens) was already in the model's memory; only the ${number(split.fresh)} new tokens were processed: ${parts(split).join(" + ")}.\nTechnical: KV cache reuse: prefilled ${number(split.fresh)} tokens from position ${number(split.reused)}; the markers are the end-of-turn token, role headers and the generation prompt of the chat template.`;
export const firstPromptText = (split, promptTokens) => `${number(promptTokens)} (${[`chat format ${number(split.format)}`, split.images ? `pictures ${number(split.images)}` : "", split.videos ? `video ${number(split.videos)}` : "", `your message ${number(split.yours)}`].filter(Boolean).join(" + ")})`;
/** a reuse that is lower than the template glue explains, from turn 2 on, with the reuse switch on and a KV update that can reuse: say why when the page knows */
export function reuseReason({ turn = 1, reuseOn = true, supported = true, fresh = 0, yourTokens = 0, trimmed = false, cameraLeftOut = false, edited = false, reset = false, stopped = false } = {}) {
    if (turn < 2 || !reuseOn || !supported || fresh <= yourTokens + 40) return "";
    return trimmed ? "history was trimmed" : cameraLeftOut ? "earlier camera view left out" : edited ? "the message was edited" : reset ? "memory was reset (settings changed)" : stopped ? "answer was stopped early" : "";
}
export const reuseAvailability = ({ kvStyle = "", slidingCache = "" } = {}) => (kvStyle === "tensorScatter" || slidingCache === "window" ? { available: false, note: "Not available with this KV update" } : { available: true, note: "" });
export const reuseTip = () => "Earlier turns are already in the model's memory, so only the new part is processed.\nTechnical: KV cache reuse: the longest common prefix of the prompt and the cached ids is kept, the rest is prefilled.";

export function followupAction(message) {
    const text = String(message ?? "").trim();
    if (/^@regen(erate)?$/i.test(text)) return { kind: "regen", text: "" };
    const edit = /^@edit:(.*)$/is.exec(text);
    if (edit) return edit[1].trim() ? { kind: "edit", text: edit[1].trim() } : { kind: "skip", text: "" };   // "@edit:" without a text is ignored, never sent as it is
    return { kind: "send", text };
}
const KIND_LABEL = { regen: " (regenerate)", edit: " (edit last message)" };
export function turnLine(index, total, { prefillMs = 0, tps = 0, promptTokens = 0, generated = 0, reusedTokens = 0, prefillTokens = 0, reuse = true } = {}, kind = "send") {
    const reused = reuse ? `reused ${reusedTokens}, new ${prefillTokens || promptTokens}` : "reuse off";
    return `turn ${index}/${total}${KIND_LABEL[kind] ?? ""}: TTFT ${(prefillMs / 1000).toFixed(2)} s · ${tps.toFixed(1)} tokens/s · prompt ${promptTokens} (${reused}) + output ${generated}`;
}
