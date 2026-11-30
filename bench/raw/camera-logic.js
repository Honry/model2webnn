// The rules of the camera features of the chat page as pure functions (no DOM, unit-tested): plain-language camera errors, the scene-change check, the live settings (speed levels, interval, answer length) and their URL
// parameters, which camera frames stay in the history of the conversation, and the pill numbers.
//
//   cameraErrorText(error, { secure })       a plain sentence for a getUserMedia failure
//   toGray(rgba) / meanAbsDiff(a, b) / sceneChanged(a, b, threshold)    the scene check on a 32x32 grayscale downscale
//   LIVE_SPEEDS / LIVE_LENGTHS / LIVE_INTERVALS / DEFAULT_LIVE_QUESTION / parseLiveParams(searchParams)
//   cameraOmissions(history, message, keep)  the turns whose camera frames are left out of the next prompt (only the newest `keep` frames stay)
//   LEFT_OUT_NOTE                            the line that replaces a left-out frame in the history text
//   framesPerMinute(times, now)              frames processed in the last minute
export const SCENE_SIZE = 32;
export const SCENE_CHANGE_THRESHOLD = 4;   // mean absolute difference (of 255) of the 32x32 grayscale pictures below which the scene counts as unchanged
export const LEFT_OUT_NOTE = "(earlier camera view left out)";
export const DEFAULT_LIVE_QUESTION = "Describe what you see in one short sentence.";
export const LIVE_SPEEDS = { fast: { detail: "low", length: "short" }, balanced: { detail: "auto", length: "normal" }, detailed: { detail: "high", length: "long" } };
export const LIVE_LENGTHS = { short: 24, normal: 48, long: 96 };   // max new tokens of a caption
export const LIVE_INTERVALS = [0, 1000, 2000, 5000];   // ms between two captions (0: as fast as possible)
export const MAX_CAMERA_FRAMES_KEPT = 3;

/** a plain sentence for a camera failure (an Error / DOMException from getUserMedia / enumerateDevices) */
export function cameraErrorText(error, { secure = true } = {}) {
    const name = String(error?.name ?? ""), message = String(error?.message ?? error ?? "");
    if (!secure) return "The camera needs a secure page (https or localhost).";
    if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") return "Camera access was blocked. Allow it in the browser's address bar and try again.";
    if (name === "NotFoundError" || name === "DevicesNotFoundError" || name === "OverconstrainedError") return "No camera was found. Connect one and try again.";
    if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") return "The camera is busy in another app. Close that app and try again.";
    if (/secure|https/i.test(message)) return "The camera needs a secure page (https or localhost).";
    return "The camera could not be started. Try again.";
}

/** the luma of every pixel of RGBA data (0..255) */
export function toGray(rgba) {
    const out = new Uint8Array(rgba.length / 4);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j++) out[j] = (rgba[i] * 77 + rgba[i + 1] * 150 + rgba[i + 2] * 29) >> 8;
    return out;
}
export function meanAbsDiff(a, b) {
    if (!a || !b || a.length !== b.length || !a.length) return Infinity;
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
    return sum / a.length;
}
export const sceneChanged = (previous, current, threshold = SCENE_CHANGE_THRESHOLD) => meanAbsDiff(previous, current) >= threshold;

/** the live settings from the URL (camera=1|live, liveQuestion, liveSpeed, liveInterval, liveLength, liveSkip) with defaults; a speed level sets the length too unless liveLength is given */
export function parseLiveParams(params) {
    const get = (name) => params.get(name);
    const speed = get("liveSpeed") in LIVE_SPEEDS ? get("liveSpeed") : "balanced";
    const length = get("liveLength") in LIVE_LENGTHS ? get("liveLength") : LIVE_SPEEDS[speed].length;
    const interval = LIVE_INTERVALS.includes(+get("liveInterval")) && get("liveInterval") !== null && get("liveInterval") !== "" ? +get("liveInterval") : 0;
    const camera = get("camera");
    return { camera: camera === "live" ? "live" : camera === "1" ? "on" : "off", question: (get("liveQuestion") ?? "").trim() || DEFAULT_LIVE_QUESTION, speed, length, interval, skip: get("liveSkip") !== "0" };
}

/**
 * Which turns lose their camera frames in the next prompt: only the newest `keep` camera frames stay as pictures. `history`: the turns before the new message, oldest first, each { images: [{ camera? }] };
 * `message`: the new message (its camera frames count first). Returns a Set of the history turns whose camera frames are left out (a turn is judged as a whole: its frames stay or go together).
 */
export function cameraOmissions(history, message, keep) {
    const omitted = new Set(), cameraOf = (turn) => (turn.images ?? []).filter((image) => image.camera).length;
    let budget = Math.max(0, keep) - cameraOf(message);
    for (let i = history.length - 1; i >= 0; i--) {
        const n = cameraOf(history[i]);
        if (!n) continue;
        if (n <= budget) budget -= n; else { omitted.add(history[i]); budget = 0; }
    }
    return omitted;
}

export function framesPerMinute(times, now) {
    const recent = times.filter((t) => now - t <= 60000);
    if (recent.length < 2) return recent.length;
    const span = Math.max(now - recent[0], 1000);
    return Math.round((recent.length * 60000) / span * 10) / 10;
}
