// The control loop of the LIVE camera mode as a pure module (no DOM, no model: everything is injected, so it is unit-tested with fakes).
// One inference runs at a time and the NEWEST frame wins: frames are captured only when the loop is ready for one, so the frames that arrived while the model was busy are dropped (counted), never queued.
// An unchanged scene can be skipped (counted), the next iteration waits for max(interval - elapsed, 0), and pausing / stopping / a hidden tab / typing aborts the running generation through the AbortController.
//
//   const loop = createLiveLoop({ capture, ask, now, sleep, onEvent, intervalMs, skipUnchanged, changed, maxRunMs, frameCounter })
//     capture()                       -> { image, gray, index? }   the newest frame (gray: the 32x32 grayscale for the scene check; index: the camera's frame number, for the drop count)
//     ask(frame, signal, onText)      -> a result object (anything; it is passed to the "caption" event)   runs ONE generation, onText(text) streams the caption; it must stop when `signal` aborts
//     changed(previousGray, gray)     -> true when the scene changed (camera-logic.js sceneChanged)
//     sleep(ms, signal)               -> a promise that resolves after ms (or at once when the signal aborts)       now() -> ms
//     frameCounter()                  -> the number of frames the camera has delivered so far (optional; frame.index is its value when the frame was taken). Frames that arrive during a generation, except the newest, count as dropped
//   loop.start() / pause(reason) / resume() / stop()     loop.state: "idle" | "running" | "paused" | "stopped"     loop.stats: { processed, dropped, skipped, lastLatencyMs }
//   loop.setInterval(ms) / setSkipUnchanged(on)     take effect at the next iteration       loop.invalidate()  the next frame runs even if the scene is unchanged (after a change of the instruction / speed / length)       loop.idle()  a promise that resolves when no generation is running
//   events: { type: "state", state, reason } | { type: "frame", frame } | { type: "text", text } | { type: "caption", result, latencyMs, text, frame } | { type: "skipped", stats } | { type: "dropped", count }
//           | { type: "aborted", text } | { type: "error", error } | { type: "autopause" }
export const SKIP_POLL_MS = 250;   // how long to wait before looking at the camera again when the scene is unchanged and the interval is 0 (as fast as possible)
export const MAX_RUN_MS = 10 * 60 * 1000;   // the safeguard: a live run pauses by itself after this much running time

export function createLiveLoop({ capture, ask, now = () => performance.now(), sleep, onEvent = () => {}, intervalMs = 0, skipUnchanged = true, changed = () => true, maxRunMs = MAX_RUN_MS, frameCounter = null, createController = () => new AbortController() }) {
    let state = "idle", interval = intervalMs, skip = skipUnchanged, controller = null, running = null, ranMs = 0, runStart = 0, lastGray = null, forceNext = false;
    const stats = { processed: 0, dropped: 0, skipped: 0, lastLatencyMs: 0 };
    const emit = (event) => { try { onEvent(event); } catch { /* a listener must not stop the loop */ } };
    const setState = (next, reason = "") => { state = next; emit({ type: "state", state, reason }); };
    const alive = () => state === "running";

    async function iteration() {
        const started = now();
        const frame = await capture();
        if (!alive()) return;
        emit({ type: "frame", frame });
        const index = frame.index ?? null;   // the camera's frame number of this frame (the frames that arrive while it is processed are dropped, see below)
        if (skip && lastGray && !forceNext && !changed(lastGray, frame.gray)) {   // the first frame always runs: lastGray is empty until a frame was processed
            stats.skipped++; emit({ type: "skipped", stats: { ...stats } });
            await sleep(interval > 0 ? Math.max(interval - (now() - started), 0) : SKIP_POLL_MS, controller.signal);
            return;
        }
        lastGray = frame.gray; forceNext = false;   // a change of the settings made before this frame is served by it; one made while it runs applies to the next
        controller.signal.throwIfAborted?.();
        let text = "";
        const signal = controller.signal;
        try {
            const result = await ask(frame, signal, (t) => { text = t; if (alive()) emit({ type: "text", text }); });
            if (signal.aborted || !alive()) { emit({ type: "aborted", text }); return; }
            stats.processed++; stats.lastLatencyMs = now() - started;
            // the camera kept delivering frames while the model was busy: only the newest is looked at next, the ones in between are dropped (never queued)
            if (frameCounter && index != null) { const during = frameCounter() - index; if (during > 1) { stats.dropped += during - 1; emit({ type: "dropped", count: stats.dropped }); } }
            emit({ type: "caption", result, latencyMs: stats.lastLatencyMs, text: result?.text ?? text, frame });
        } catch (error) {
            if (signal.aborted || !alive()) { emit({ type: "aborted", text }); return; }
            emit({ type: "error", error });
            pause("error");
            return;
        }
        const wait = Math.max(interval - (now() - started), 0);
        if (wait > 0 && alive()) await sleep(wait, signal);
    }

    async function run() {
        runStart = now();
        while (alive()) {
            if (now() - runStart + ranMs >= maxRunMs) { emit({ type: "autopause" }); pause("limit"); break; }
            try { await iteration(); } catch (error) { if (alive()) { emit({ type: "error", error }); pause("error"); } }
        }
        ranMs += now() - runStart;
    }

    function pause(reason = "paused") {
        if (state !== "running") return running ?? Promise.resolve();
        setState("paused", reason);
        controller?.abort();
        return running ?? Promise.resolve();
    }
    const api = {
        start() { return api.resume(true); },
        resume(fresh = false) {
            if (state === "running") return running;
            if (fresh) { ranMs = 0; lastGray = null; stats.processed = stats.dropped = stats.skipped = 0; stats.lastLatencyMs = 0; }
            controller = createController(); setState("running", fresh ? "start" : "resume");
            const previous = running;
            running = (async () => { await previous; await run(); })().finally(() => { if (running === current) running = null; });
            const current = running;
            return running;
        },
        pause,
        stop() { const done = pause("stop"); state = "stopped"; emit({ type: "state", state, reason: "stop" }); return done; },
        setInterval(ms) { interval = Math.max(0, +ms || 0); },
        setSkipUnchanged(on) { skip = !!on; },
        /** the last processed frame no longer counts (the instruction, the speed or the length changed): the next frame runs even when the scene is unchanged */
        invalidate() { forceNext = true; lastGray = null; },
        idle() { return running ?? Promise.resolve(); },
        get state() { return state; },
        get stats() { return { ...stats }; },
        get interval() { return interval; },
    };
    return api;
}
