// How the chat page samples a video (no DOM, so it is unit-tested): which times of the clip become frames, how many frames the context can afford, and the plain words of the chip.
// The page decodes the frames itself (a <video> element seeking to each time, drawn on a canvas); the runtime pairs them into temporal groups (llm.prepareVideo) and the prompt carries every group's time.
//
//   SAMPLE_FPS                             the choices of the Advanced setting: 0.5, 1 (default), 2 frames per second of the clip
//   framesFor(tokenBudget, perGroup, temporal)   the most frames whose prompt fits (a multiple of the temporal patch size; the runtime's videoFramesFor with the group cost given)
//   planSampling({ duration, fps, maxFrames })  -> { times, count, total, sampled, fits, runtime: { fps, frameIndices } }
//        fixed rate from t = 0 (one frame every 1/fps seconds) when that fits `maxFrames`; else `maxFrames` frames spread uniformly over the WHOLE clip (the centres of equal parts)
//        runtime: what to give llm.prepareVideo: the sampling rate and no indices for a fixed rate, else fps 1 and the sample times in seconds as indices
//   videoSummary(plan, tokens)             "12 s · 12 frames · ≈ 700 tokens"  /  "30 s · sampled 8 of 30 frames · ≈ 520 tokens"
//   formatDuration(seconds)                "12 s", "1 min 5 s", "2 min"
//   noRoomText(...)                        the plain notice when not even one pair of frames fits the context
export const SAMPLE_FPS = [0.5, 1, 2];
export const MAX_DECODE_FRAMES = 128;   // a safety cap whatever the context allows (decoding is by seeking: about 0.1 s per frame)
export const MAX_VIDEO_BYTES = 1024 * 1024 * 1024;   // the file stays on disk (the browser streams it); this only refuses absurd files

export function formatDuration(seconds) {
    const s = Math.max(0, Math.round(seconds));
    if (s < 60) return `${s} s`;
    const m = Math.floor(s / 60), r = s % 60;
    return r ? `${m} min ${r} s` : `${m} min`;
}

export const framesFor = (tokenBudget, perGroup, temporal = 2) => (perGroup > 0 ? Math.max(0, Math.floor(tokenBudget / perGroup)) * temporal : 0);

const round3 = (x) => Math.round(x * 1000) / 1000;
export function planSampling({ duration, fps = 1, maxFrames = MAX_DECODE_FRAMES, temporal = 2 }) {
    const last = Math.max(0, duration - 0.05);   // a seek to the very end shows no frame in some browsers
    const wanted = Math.max(Math.min(2, temporal), Math.round(duration * fps));   // frames at the chosen rate (at least one group)
    const cap = Math.min(maxFrames, MAX_DECODE_FRAMES);
    if (cap < 1) return { times: [], count: 0, total: wanted, sampled: false, fits: false, runtime: { fps, frameIndices: undefined } };
    if (wanted <= cap) {
        const times = Array.from({ length: wanted }, (_, i) => round3(Math.min(i / fps, last)));
        return { times, count: wanted, total: wanted, sampled: false, fits: true, runtime: { fps, frameIndices: undefined } };
    }
    const count = cap;
    const times = Array.from({ length: count }, (_, i) => round3(Math.min(((i + 0.5) * duration) / count, last)));
    return { times, count, total: wanted, sampled: true, fits: true, runtime: { fps: 1, frameIndices: times } };
}

export function videoSummary(plan, tokens, duration) {
    const frames = plan.sampled ? `sampled ${plan.count} of ${plan.total} frames` : `${plan.count} ${plan.count === 1 ? "frame" : "frames"}`;
    return [formatDuration(duration), frames, tokens ? `≈ ${tokens.toLocaleString("en")} tokens` : ""].filter(Boolean).join(" · ");
}

export function noRoomText({ maxLength, needed = 0 } = {}) {
    return `Not sent: there is no room for this video in the context (${maxLength} tokens)${needed ? `: even a short clip needs about ${needed} tokens` : ""}. Load with a longer max length, use a lower image detail, or ask without the video.`;
}
