// The LIVE camera mode of the chat page: a panel above the composer with the latest caption (streaming), per-frame stat pills, a caption history, Start / Pause / Stop, the speed level, the interval,
// the answer length, the scene-change skip and the instruction. One loop (live-loop.js): the newest frame wins, one generation at a time, no conversation history, the captions are NOT added to the chat unless
// the user clicks "add to chat". The grid of the pictures is locked at Start (from the camera's aspect ratio and the speed level) and its vision graphs are built ahead (pre-warmed).
//
//   const live = createLiveUi({ byId, camera, attachments, host, params, log })
//     host.ensureLoaded() -> Promise<boolean>   load the model if needed       host.isBusy() -> boolean   a load / a chat message is running
//     host.lock(width, height, detail) -> { grid, tokens }     choose the preset       host.prepare(grid) -> Promise   build its graphs      host.ask({ frame, grid, detail, maxNewTokens, instruction, signal, onText }) -> Promise<summary>
//     host.setStatus(raw)   host.addNote(text, time)   host.notify(text, warn)
//   live.running / live.open / live.pause(reason) / live.stopAndWait(reason) / live.start() / live.stop() / live.show(on)
import { createLiveLoop } from "./live-loop.js?v=3";
import { LIVE_SPEEDS, LIVE_LENGTHS, LIVE_INTERVALS, DEFAULT_LIVE_QUESTION, SCENE_SIZE, sceneChanged, toGray, framesPerMinute } from "./camera-logic.js?v=1";
import { chipGroup } from "./chips.js?v=8";
import { withTechnical, plainError } from "./plain-text.js?v=5";
import { perfLevel, perfLegend } from "./perf-levels.js?v=1";

const el = (tag, className, text) => { const node = document.createElement(tag); if (className) node.className = className; if (text !== undefined) node.textContent = text; return node; };
const ms = (value) => `${Math.round(value)} ms`;
const svgIcon = (name) => { const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), use = document.createElementNS("http://www.w3.org/2000/svg", "use"); svg.setAttribute("class", "ic"); use.setAttribute("href", `#i-${name}`); svg.append(use); return svg; };
const clock = () => new Date().toLocaleTimeString([], { hour12: false });
const INTERVAL_LABELS = { 0: "As fast as possible", 1000: "1 s", 2000: "2 s", 5000: "5 s" };
const HISTORY_MAX = 50;

export function createLiveUi({ byId, camera, attachments, host, params, log = () => {} }) {
    const panel = byId("livePanel"), caption = byId("liveCaption"), pauseButton = byId("livePause"), liveToggle = byId("camLive"), prep = byId("livePrep"), questionBox = byId("liveQuestion"), historyList = byId("liveHistory");
    const speedSelect = byId("liveSpeedSelect"), intervalSelect = byId("liveIntervalSelect"), lengthSelect = byId("liveLengthSelect"), skipBox = byId("liveSkip");
    const pill = (id) => byId(id).querySelector(".v");
    let loop = null, locked = null, shown = false, preparing = false, startingToken = 0, startToken = 0, history = [], times = [], gotFrames = 0, frameLoop = false, lastBitmap = null;
    const grayCanvas = Object.assign(document.createElement("canvas"), { width: SCENE_SIZE, height: SCENE_SIZE }), grayContext = grayCanvas.getContext("2d", { willReadFrequently: true });

    // ---- the controls: speed levels, interval, length (chips over hidden selects), skip, instruction
    for (const [value, text] of [["fast", "Fast"], ["balanced", "Balanced"], ["detailed", "Detailed"]]) speedSelect.add(new Option(text, value));
    for (const value of LIVE_INTERVALS) intervalSelect.add(new Option(INTERVAL_LABELS[value], String(value)));
    for (const [value, text] of [["short", "Short"], ["normal", "Normal"], ["long", "Long"]]) lengthSelect.add(new Option(text, value));
    speedSelect.value = params.speed; lengthSelect.value = params.length; intervalSelect.value = String(params.interval); skipBox.checked = params.skip;
    questionBox.value = params.question === DEFAULT_LIVE_QUESTION ? "" : params.question; questionBox.placeholder = DEFAULT_LIVE_QUESTION;
    const settings = () => ({ speed: speedSelect.value, ...LIVE_SPEEDS[speedSelect.value], lengthName: lengthSelect.value, maxNewTokens: LIVE_LENGTHS[lengthSelect.value], interval: +intervalSelect.value, skip: skipBox.checked, instruction: questionBox.value.trim() || DEFAULT_LIVE_QUESTION });
    const speedTips = () => {   // the real image tokens of the camera's picture shape at each level (the same rule as the runtime)
        const w = camera.video.videoWidth || 1280, h = camera.video.videoHeight || 720;
        for (const option of speedSelect.options) {
            const level = LIVE_SPEEDS[option.value], info = host.lock(w, h, level.detail), words = { fast: "Fastest: smallest picture, short captions.", balanced: "A good middle: matched picture size, normal captions.", detailed: "Slowest: largest picture and longer captions, for small text and details." }[option.value];
            option.dataset.tip = withTechnical(`${words} Detail ${level.detail}: ${info.tokens} image tokens per frame for your camera's shape, up to ${LIVE_LENGTHS[level.length]} tokens per caption.`, `grid ${info.grid[0]}x${info.grid[1]} of 16x16 px patches, merged 2x2; the graphs of the grid are built when you press Start (a few seconds).`);
        }
        for (const option of lengthSelect.options) option.dataset.tip = `A caption is at most ${LIVE_LENGTHS[option.value]} tokens.`;
        for (const option of intervalSelect.options) option.dataset.tip = +option.value === 0 ? "A new caption starts as soon as the last one is done." : `At most one caption every ${INTERVAL_LABELS[option.value]}.`;
    };
    chipGroup(speedSelect, { variant: "segmented", label: "Speed", format: (o) => ({ main: o.textContent, tip: o.dataset.tip }) });
    chipGroup(intervalSelect, { variant: "segmented", label: "Interval", format: (o) => ({ main: o.textContent, tip: o.dataset.tip }) });
    chipGroup(lengthSelect, { variant: "segmented", label: "Caption length", format: (o) => ({ main: o.textContent, tip: o.dataset.tip }) });

    // ---- the captions
    const setCaption = (text, kind = "") => { caption.textContent = text; caption.dataset.kind = kind; };
    function renderHistory() {
        historyList.replaceChildren();
        for (const item of history) {
            const row = el("li"), add = el("button", "iconbtn"); add.type = "button"; add.setAttribute("aria-label", "Add to chat"); add.dataset.tip = "Add to chat as a note"; add.append(svgIcon("plus"));
            add.onclick = () => host.addNote(item.text, item.time);
            row.append(el("time", "", item.time), el("span", "", item.text), add); historyList.append(row);
        }
        byId("liveHistoryCount").textContent = history.length ? `(${history.length})` : "";
    }
    // the latency pill: pending while the frame is read, the time so far at the first token, the whole time (capture to last token) at the end
    const latencyPill = () => byId("lv-latency");
    function clearLatency() { const p = latencyPill(); pill("lv-latency").textContent = "–"; delete p.dataset.level; delete p.dataset.pending; p.classList.remove("gauge"); }
    function pendingLatency() { const p = latencyPill(); pill("lv-latency").innerHTML = '<span class="n">…</span>'; p.dataset.pending = "1"; delete p.dataset.level; p.classList.remove("gauge"); }
    function showLatency(ms) {
        const p = latencyPill(), level = perfLevel("latency", ms);
        pill("lv-latency").innerHTML = `<span class="n">${(ms / 1000).toFixed(2)} s</span>`; delete p.dataset.pending;
        if (level) { p.dataset.level = level; p.classList.add("gauge"); }
    }
    function updatePills(result, latencyMs) {
        const now = performance.now();
        if (result) times.push(now);
        times = times.filter((t) => now - t <= 60000);
        const stats = loop.stats;
        if (result) showLatency(latencyMs); else clearLatency();
        if (result) byId("lv-latency").dataset.tip = `${perfLegend("latency")}\n` + withTechnical("Time from capturing the frame to the last token of its caption.", `capture + preprocess ${ms((result.captureMs ?? 0) + (result.preprocessMs ?? 0))} · vision encode ${ms(result.visionMs ?? 0)} · TTFT ${ms(result.prefillMs ?? 0)} (includes the encode) · ${Math.round((result.tps ?? 0) * 10) / 10} tokens/s · ${result.generated} tokens`);
        pill("lv-fpm").textContent = String(framesPerMinute(times, now));
        pill("lv-dropped").textContent = String(stats.dropped); pill("lv-skipped").textContent = String(stats.skipped);
    }

    // ---- the camera as a frame source for the loop
    function startFrameCounter() {   // the number of frames the camera delivered, for the drop count
        const video = camera.video;
        if (frameLoop || !video.requestVideoFrameCallback) return;
        frameLoop = true;
        const tick = () => { gotFrames++; if (camera.active && frameLoop) video.requestVideoFrameCallback(tick); else frameLoop = false; };
        video.requestVideoFrameCallback(tick);
    }
    async function capture() {
        const video = camera.video, started = performance.now();
        if (!camera.active || video.readyState < 2 || !video.videoWidth) throw new Error("camera frame not ready");
        const index = gotFrames || null;
        grayContext.drawImage(video, 0, 0, SCENE_SIZE, SCENE_SIZE);
        const gray = toGray(grayContext.getImageData(0, 0, SCENE_SIZE, SCENE_SIZE).data);
        lastBitmap?.close?.();
        const image = lastBitmap = await createImageBitmap(video);
        return { image, gray, index, captureMs: performance.now() - started, startedAt: started };
    }
    const sleep = (wait, signal) => new Promise((resolve) => { if (signal?.aborted) return resolve(); const timer = setTimeout(resolve, wait); signal?.addEventListener("abort", () => { clearTimeout(timer); resolve(); }, { once: true }); });

    async function ask(frame, signal, onText) {
        pendingLatency();
        let first = false;
        const seen = (text) => { if (!first && text) { first = true; showLatency(performance.now() - frame.startedAt); } onText(text); };   // the first token: the time so far
        const s = settings();
        let result;
        try { result = await host.ask({ frame, grid: locked.grid, detail: s.detail, maxNewTokens: s.maxNewTokens, instruction: s.instruction, signal, onText: seen }); }
        catch (error) { clearLatency(); throw error; }   // no pill stays "pending"
        if (!first) clearLatency();
        return { ...result, captureMs: frame.captureMs };
    }
    // the only button of the live panel besides the history: pause while it runs, resume while it is paused (the Live switch starts and stops)
    function renderPause(running) {
        pauseButton.dataset.state = running ? "running" : "paused"; pauseButton.classList.toggle("go", !running);
        pauseButton.setAttribute("aria-label", running ? "Pause" : "Resume"); pauseButton.dataset.tip = running ? "Pause" : "Resume";
        pauseButton.firstElementChild.firstElementChild.setAttribute("href", running ? "#i-pause" : "#i-play");
    }
    function onEvent(event) {
        if (event.type === "state") {
            const running = event.state === "running";
            renderPause(running);
            host.setStatus(running ? "live" : "ready");
            if (event.state === "paused") {
                const why = { typing: "Paused while you type. Press the play button to continue.", hidden: "Paused because the tab was hidden. Press the play button to continue.", limit: "Paused to save power. Press the play button to continue.", "sending a message": "Paused while you send a message. Press the play button to continue.", settings: "" }[event.reason];
                if (why) setCaption(why, "note");
                if (event.reason === "limit") host.notify("Live view paused to save power.", false);
            }
        } else if (event.type === "text") setCaption(event.text, "streaming");
        else if (event.type === "caption") {
            const text = (event.text ?? "").trim();
            setCaption(text || "(no caption)", "");
            if (text) { history.unshift({ time: clock(), text }); history = history.slice(0, HISTORY_MAX); renderHistory(); }
            updatePills(event.result, event.latencyMs);
        } else if (event.type === "skipped") { setCaption(`Scene unchanged: ${event.stats.skipped} frame${event.stats.skipped === 1 ? "" : "s"} skipped`, "note"); pill("lv-skipped").textContent = String(event.stats.skipped); }
        else if (event.type === "dropped") pill("lv-dropped").textContent = String(event.count);
        else if (event.type === "aborted") { if (event.text) setCaption(`${event.text} …`, "note"); }
        else if (event.type === "error") { const { summary, detail } = plainError(event.error, { phase: "answer" }); setCaption(summary, "error"); log("warning", `live view: ${detail}`); }
    }

    async function lock() {
        const s = settings(), video = camera.video;
        locked = host.lock(video.videoWidth, video.videoHeight, s.detail);
        preparing = true; prep.hidden = false; setCaption("Preparing live view…", "note");
        try { await host.prepare(locked.grid); } finally { preparing = false; prep.hidden = true; }
    }
    const api = {
        get running() { return loop?.state === "running"; },
        get paused() { return loop?.state === "paused"; },
        get open() { return shown; },
        get loop() { return loop; },
        show(on) {
            shown = !!on; panel.hidden = !shown; liveToggle.checked = shown;
            if (shown) { speedTips(); } else { startToken++; api.stop(); }   // closing cancels a start that is still waiting for the camera / the model
        },
        async start() {
            if (host.isBusy()) { host.notify("Wait for the current message to finish, then start the live view.", true); return; }
            const underWay = startingToken !== 0 && startingToken === startToken && shown;   // a start that is still valid is waiting for the camera / the model: this click adds nothing
            if (underWay || (preparing && startingToken === 0)) return;
            const token = ++startToken, stale = () => token !== startToken || !shown;   // show(false) (or a newer start) during a start makes it stale: it ends at its next step
            startingToken = token;
            try { await api.startNow(stale); } finally { if (startingToken === token) startingToken = 0; }
        },
        async startNow(stale) {
            if (!shown) api.show(true);
            if (!camera.active) await camera.start();
            if (!camera.active || stale()) return;
            if (!(await host.ensureLoaded()) || stale()) return;
            if (!camera.active) return;
            startFrameCounter();
            try { await lock(); } catch (error) { setCaption(plainError(error, { phase: "answer" }).summary, "error"); log("warning", `live view: ${error?.message ?? error}`); return; }
            if (!camera.active || stale()) return;
            const s = settings();
            loop = createLiveLoop({ capture, ask, now: () => performance.now(), sleep, onEvent, intervalMs: s.interval, skipUnchanged: s.skip, changed: sceneChanged, frameCounter: camera.video.requestVideoFrameCallback ? () => gotFrames : null });
            times = []; updatePills(null, 0);
            loop.start();
        },
        pause(reason = "paused") { return loop?.state === "running" ? loop.pause(reason) : Promise.resolve(); },
        async resume() { if (loop?.state === "paused") { if (!camera.active) await camera.start(); if (!camera.active) return; try { await lock(); } catch { return; } loop.resume(); } },
        async stop() { if (loop && loop.state !== "stopped" && loop.state !== "idle") await loop.stop(); setCaption("", ""); lastBitmap?.close?.(); lastBitmap = null; frameLoop = false; host.setStatus("ready"); renderPause(true); loop = null; },
        /** pause and wait until the running generation has really finished (the runtime must not be asked twice) */
        async stopAndWait(reason) { if (loop?.state === "running") await loop.pause(reason); await loop?.idle(); },
    };
    // settings that change the picture or the answer restart the loop with a new locked grid; the interval and the skip apply at once
    const restart = async () => { speedTips(); if (loop?.state === "running") { await loop.pause("settings"); await api.resume(); } };
    // a change of the speed, the length, the instruction or the skip switch makes the next frame run even when the scene did not change
    speedSelect.addEventListener("change", () => { lengthSelect.value = LIVE_SPEEDS[speedSelect.value].length; loop?.invalidate(); restart(); });
    lengthSelect.addEventListener("change", () => loop?.invalidate());   // the length is read for every frame
    questionBox.addEventListener("input", () => loop?.invalidate());
    intervalSelect.addEventListener("change", () => loop?.setInterval(+intervalSelect.value));
    skipBox.addEventListener("change", () => { loop?.setSkipUnchanged(skipBox.checked); loop?.invalidate(); });
    byId("liveReset").onclick = () => { questionBox.value = ""; questionBox.focus(); loop?.invalidate(); };
    liveToggle.onchange = () => { if (liveToggle.checked) { api.show(true); api.start(); } else api.show(false); };   // the Live switch: on = show the panel and start, off = stop and hide
    const historyButton = byId("liveHistoryButton"), historyBox = byId("liveHistoryBox");
    historyButton.onclick = () => { historyBox.hidden = !historyBox.hidden; historyButton.setAttribute("aria-expanded", String(!historyBox.hidden)); };
    pauseButton.onclick = () => { if (loop?.state === "running") api.pause("paused"); else if (loop?.state === "paused") api.resume(); else api.start(); };
    document.addEventListener("visibilitychange", () => { if (document.hidden) api.pause("hidden"); });
    return api;
}
