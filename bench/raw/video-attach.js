// Videos in the composer (Qwen3.5 with an image tower). A video file becomes a chip: a poster from its first moments, the name and one summary line ("12 s · 12 frames · ≈ 700 tokens"). The page does not decode the
// video when it is attached: the chip only knows its length and what sampling it would get now (frames per second, Detail, the room the context has). At send the frames are decoded in the page (a <video> element
// seeks to every sample time, the frame is drawn on a canvas of exactly the grid's pixels) and the runtime pairs them into temporal groups (llm.prepareVideo). No library.
//
//   const videos = createVideoAttach({ byId, host })
//     host = { spec (model.json `vision`), presets ([[h, w], ...]), detail() -> "low" | "auto" | "high", fps() -> frames per second of the clip, budget() -> prompt tokens a video may use now (an estimate before the first load),
//              log(event, message, fields), notify(text, warn), onChange() }
//   videos.items            the entries { name, size, duration, width, height, poster (canvas), plan, grid, tokens, groups, prompt, frames (canvases once decoded) }
//   videos.addFile(file) / addUrl(url, name)     videos.remove(i) / take() / restore(list) / clear() / release(entry)     videos.refresh()   describe again (Detail, fps or the context changed)
//   videos.describe(entry, tokenBudget?)    plan the sampling for this budget (the send uses the exact room that is left)
//   await videos.sample(entry, { signal, onProgress(done, total) })     decode the frames of entry.plan into entry.frames
import { chooseGrid, videoBudget, videoPromptText, videoTimestamps } from "../../lib/runtime/index.js";
import { icon, videoThumb } from "./chat-ui.js?v=23";
import { planSampling, videoSummary, framesFor, formatDuration, MAX_VIDEO_BYTES } from "./video-plan.js?v=1";

const el = (tag, className, text) => { const node = document.createElement(tag); if (className) node.className = className; if (text !== undefined) node.textContent = text; return node; };
export const MAX_VIDEOS = 2;   // per message
const withTimeout = (promise, ms, what) => Promise.race([promise, new Promise((_, reject) => setTimeout(() => reject(new Error(`${what} took too long`)), ms))]);
const once = (target, ok, bad = "error") => new Promise((resolve, reject) => { const done = (event) => { target.removeEventListener(ok, done); target.removeEventListener(bad, fail); resolve(event); }, fail = () => { target.removeEventListener(ok, done); target.removeEventListener(bad, fail); reject(new Error("the browser could not read this video")); }; target.addEventListener(ok, done); target.addEventListener(bad, fail); });

/** show the frame at time t: resolves when the browser has it (an unchanged time shows the current frame) */
async function seek(video, t) {
    if (Math.abs(video.currentTime - t) < 1e-3 && video.readyState >= 2) return;
    const seeked = once(video, "seeked");
    video.currentTime = t;
    await withTimeout(seeked, 10000, "seeking in the video");
}
const posterOf = (video, height = 112) => {
    const canvas = document.createElement("canvas"), scale = height / (video.videoHeight || height);
    canvas.height = height; canvas.width = Math.max(1, Math.round((video.videoWidth || height) * scale));
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas;
};
/** a <video> with its first frame ready; a recording without a length (MediaRecorder) learns it by a seek to the end */
async function openVideo(url) {
    const video = document.createElement("video");
    video.muted = true; video.playsInline = true; video.preload = "auto"; video.src = url;
    await withTimeout(once(video, "loadeddata"), 20000, "opening the video");
    if (!Number.isFinite(video.duration)) {
        const known = once(video, "durationchange"); video.currentTime = 1e7;
        await withTimeout(known, 10000, "reading the length of the video");
        await seek(video, 0);
    }
    if (!(video.duration > 0) || !video.videoWidth) throw new Error("no picture in this file");
    return video;
}

export function createVideoAttach({ byId, host }) {
    const chips = byId("composerVideos"), spec = host.spec, temporal = spec.temporal_patch_size ?? 2;
    let items = [];

    // ---- what the video would cost now
    const layout = { image_token_id: spec.image_token_id, merge_size: spec.merge_size, video_prompt: spec.video_prompt };
    const promptOf = (plan, grid) => {
        const indices = plan.runtime.frameIndices ?? Array.from({ length: plan.count }, (_, i) => i);
        return videoPromptText(layout, videoTimestamps(indices, plan.runtime.fps, temporal), grid);
    };
    function describe(entry, tokenBudget = host.budget()) {
        const detail = host.detail(), fps = host.fps(), grid = chooseGrid(host.presets, entry.width, entry.height, spec.patch_size, detail);
        const perGroup = videoBudget(temporal, grid, spec).promptTokens, plan = planSampling({ duration: entry.duration, fps, maxFrames: framesFor(tokenBudget, perGroup, temporal), temporal });
        const budget = plan.count ? videoBudget(plan.count, grid, spec) : { groups: 0, tokensPerGroup: 0, promptTokens: 0 };
        Object.assign(entry, { detail, fps, grid, perGroup, plan, groups: budget.groups, tokens: budget.promptTokens, tokensPerGroup: budget.tokensPerGroup, prompt: plan.count ? promptOf(plan, grid) : "" });
        entry.summary = plan.fits ? videoSummary(plan, entry.tokens, entry.duration) : `${formatDuration(entry.duration)} · no room in the context`;
        return entry;
    }

    // ---- chips
    function render() {
        chips.replaceChildren(...items.map((entry, index) => {
            const chip = el("div", "chip vchip"), text = el("span", "chip-text"), remove = el("button", "chip-x");
            text.append(el("b", "", entry.name), el("small", "", entry.summary));
            chip.title = `${entry.name}\nTechnical: ${entry.plan.count} frames at ${entry.plan.sampled ? "uniform times over the clip" : `${entry.fps} per second`}, ${entry.groups} temporal groups, detail ${entry.detail}, grid ${entry.grid.join("x")} = ${entry.tokensPerGroup} vision tokens per group (+ about 12 text tokens each)`;
            const same = ["low", "auto", "high"].every((level) => chooseGrid(host.presets, entry.width, entry.height, spec.patch_size, level).join() === entry.grid.join());
            if (same) chip.title += "\nDetail changes nothing for this clip: it is small, so every level lands on the same preset.";   // a picture is never upscaled far (chooseGrid), whatever the level
            remove.type = "button"; remove.title = "Remove this video"; remove.setAttribute("aria-label", "Remove this video"); remove.append(icon("close"));
            remove.onclick = () => { api.remove(index); };
            chip.append(videoThumb(entry.poster, 40), text, remove);
            return chip;
        }));
        chips.hidden = !items.length;
        host.onChange?.();
    }

    const refused = (name, size) => {   // checked BEFORE a blob URL is made, so a refusal leaves nothing to revoke
        if (items.length >= MAX_VIDEOS) { host.notify(`At most ${MAX_VIDEOS} videos per message.`, true); return true; }
        if (size > MAX_VIDEO_BYTES) { host.notify(`${name} is too large to attach.`, true); return true; }
        return false;
    };
    async function add(source, name, size) {
        if (refused(name, size)) { if (source.startsWith("blob:")) URL.revokeObjectURL(source); return; }
        let video;
        try { video = await openVideo(source); }
        catch (error) {
            host.log?.("attachment_failed", `Video could not be opened: ${error?.message ?? error}`, { kind: "video", size });
            if (source.startsWith("blob:")) URL.revokeObjectURL(source);
            return host.notify(`${name} could not be read as a video. The browser may not support its format (MP4 and WebM usually work).`, true);
        }
        await seek(video, Math.min(0.5, video.duration / 4)).catch(() => {});
        const entry = { kind: "video", name, size, url: source, video, duration: video.duration, width: video.videoWidth, height: video.videoHeight, poster: posterOf(video), frames: null };
        describe(entry); items.push(entry);
        host.log?.("attachment_added", `Attached a video: ${formatDuration(entry.duration)}, ${entry.width}x${entry.height}, ${entry.plan.count} frames planned, ${entry.tokens} tokens`, { kind: "video", size, duration_s: Math.round(entry.duration * 10) / 10, frames: entry.plan.count, tokens: entry.tokens });
        render();
    }

    /** decode the frames of entry.plan: seek to every time, draw on a canvas of exactly the grid's pixels (what the runtime resizes to anyway) */
    async function sample(entry, { signal, onProgress } = {}) {
        const { video, plan, grid } = entry, w = grid[1] * spec.patch_size, h = grid[0] * spec.patch_size, frames = [];
        for (const [i, t] of plan.times.entries()) {
            if (signal?.aborted) throw new DOMException("stopped", "AbortError");
            await seek(video, t);
            const canvas = document.createElement("canvas"), context = canvas.getContext("2d");
            canvas.width = w; canvas.height = h; context.imageSmoothingQuality = "high"; context.drawImage(video, 0, 0, w, h);
            frames.push(canvas); onProgress?.(i + 1, plan.times.length);
        }
        entry.frames = frames;
        return frames;
    }

    const release = (entry) => { if (entry.url?.startsWith("blob:")) URL.revokeObjectURL(entry.url); entry.video?.removeAttribute("src"); entry.video?.load?.(); entry.frames = null; };
    const api = {
        get items() { return items; },
        addFile: async (file) => { if (!refused(file.name, file.size)) await add(URL.createObjectURL(file), file.name, file.size); },
        async addUrl(url, name) {   // the test parameter video=<url>: fetched as a blob so that seeking works on any server
            if (refused(name ?? "video", 0)) return;
            const response = await fetch(url);
            if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
            const blob = await response.blob();
            await add(URL.createObjectURL(blob), name ?? decodeURIComponent(String(url).split("/").pop().split("?")[0]) ?? "video", blob.size);
        },
        remove(index) { const [gone] = items.splice(index, 1); if (gone) release(gone); render(); },
        /** hand the videos over to a sent message (the decoded frames now belong to it) */
        take() { const taken = items; items = []; render(); return taken; },
        /** a send that did not produce an answer: the videos are back in the composer, decoded again next time */
        restore(list) { for (const entry of list) entry.frames = null; items = [...list, ...items]; render(); },
        clear() { for (const entry of items.splice(0)) release(entry); render(); },
        release,
        refresh() { for (const entry of items) describe(entry); render(); },
        describe, sample,
    };
    render();
    return api;
}
