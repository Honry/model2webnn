// The pure parts of the multi-turn test automation and of the cache-reuse wording of chat.html (no DOM, so they are unit-tested).
//
//   parseFollowups(followups, turns)   the scripted user messages that follow the first answer: `followups` is the URL text (messages separated by "|"), `turns` the total number of answers wanted (first one included);
//                                      -> string[] : the given messages, cut to turns - 1, padded with DEFAULT_FOLLOWUPS up to turns - 1 (turns alone gives defaults; followups alone gives turns = 1 + their count)
//   reuseText({ reusedTokens, promptTokens })   "reused 1,180 of 1,203 tokens" for the line under an answer, "" when nothing was reused
//   reuseAvailability({ kvStyle, slidingCache })   { available, note }: tensorScatter and window caches never reuse the KV cache
//   reuseTip()                          the tooltip that says it in plain words
//   followupAction(message)             "@regen" -> { kind: "regen" }, "@edit:<text>" -> { kind: "edit", text }, anything else { kind: "send", text }: regenerate the last answer / replace the last message and answer it
//   turnLine(index, total, result, kind)   one plain line per scripted turn for the result block of the page (to paste into a log); kind regen / edit is named in it
export const DEFAULT_FOLLOWUPS = ["Make it shorter.", "Now say it in French.", "Explain it to a ten-year-old.", "Give it a title.", "Summarize our conversation in one sentence."];

export function parseFollowups(followups, turns) {
    const given = String(followups ?? "").split("|").map((message) => message.trim()).filter(Boolean);
    const wanted = Number.isFinite(+turns) && +turns >= 1 ? Math.floor(+turns) : given.length ? 1 + given.length : 1;
    const count = wanted - 1, out = given.slice(0, count);
    for (let i = out.length; i < count; i++) out.push(DEFAULT_FOLLOWUPS[i % DEFAULT_FOLLOWUPS.length]);
    return out;
}

const number = (n) => Math.round(n).toLocaleString("en");
export const reuseText = ({ reusedTokens = 0, promptTokens = 0 } = {}) => (reusedTokens > 0 ? `reused ${number(reusedTokens)} of ${number(promptTokens)} tokens` : "");
export const reuseAvailability = ({ kvStyle = "", slidingCache = "" } = {}) => (kvStyle === "tensorScatter" || slidingCache === "window" ? { available: false, note: "Not available with this KV update" } : { available: true, note: "" });
export const reuseTip = () => "Earlier turns are already in the model's memory, so only the new part is processed.\nTechnical: KV cache reuse: the longest common prefix of the prompt and the cached ids is kept, the rest is prefilled.";

export function followupAction(message) {
    const text = String(message ?? "").trim();
    if (/^@regen(erate)?$/i.test(text)) return { kind: "regen", text: "" };
    const edit = /^@edit:(.*)$/is.exec(text);
    if (edit && edit[1].trim()) return { kind: "edit", text: edit[1].trim() };
    return { kind: "send", text };
}
const KIND_LABEL = { regen: " (regenerate)", edit: " (edit last message)" };
export function turnLine(index, total, { prefillMs = 0, tps = 0, promptTokens = 0, generated = 0, reusedTokens = 0, prefillTokens = 0, reuse = true } = {}, kind = "send") {
    const reused = reuse ? `reused ${reusedTokens}, prefilled ${prefillTokens || promptTokens}` : "reuse off";
    return `turn ${index}/${total}${KIND_LABEL[kind] ?? ""}: TTFT ${(prefillMs / 1000).toFixed(2)} s · ${tps.toFixed(1)} tokens/s · prompt ${promptTokens} (${reused}) + output ${generated}`;
}
