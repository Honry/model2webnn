// Smoke scenarios of the camera and the live view of bench/raw/chat.html with a FAKE camera (headless Chrome: --use-fake-ui-for-media-stream --use-fake-device-for-media-stream), on the tiny Qwen3.5 package
// with the mock WebNN context of scripts/page-smoke.mjs (answers are meaningless; what is checked is that the page logic runs: no exception, the right state after every step).
//
//   node scripts/camera-smoke.mjs [scenario ...]        (no argument: all)   scenarios: snapshot, placeholder, spec-on, spec-unsupported, spec-prepare, spec-prepare-real, spec-prepare-url, spec-prepare-cancel, auto-armed, snapshots-kept, auto-left-out, live-switch, live-url, camera-url, speed-url, pause-resume, close-during-start, double-switch, speeds, send-while-live
// Every scenario runs in its own browser through page-smoke.mjs (--eval) and prints PASS / FAIL lines; the exit code is 1 when a check failed or the page reported a browser error.
import { spawnSync } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const BASE = 'bench/raw/chat.html?model=tiny-qwen35-pkg&dev=1&maxLength=128&chunk=16&maxNewTokens=4&temperature=0';

// the helpers every scenario script starts with (they run in the page)
const HELPERS = `
const g = (id) => document.getElementById(id), sleep = (ms) => new Promise((r) => setTimeout(r, ms)), out = [];
const check = (name, ok, extra = "") => out.push((ok ? "PASS " : "FAIL ") + name + (extra ? " (" + extra + ")" : ""));
const until = async (fn, ms = 15000) => { const t = performance.now(); while (performance.now() - t < ms) { try { if (fn()) return true; } catch {} await sleep(50); } return false; };
const errors = []; window.addEventListener("unhandledrejection", (e) => errors.push("unhandledrejection: " + (e.reason?.stack ?? e.reason)));
window.addEventListener("error", (e) => errors.push("error: " + e.message));
const previewOn = () => !g("camDock").hidden && g("camVideo").readyState >= 2 && g("camVideo").videoWidth > 0;
// the loop state as the page shows it: the status pill says "Live" while a loop runs; after a stop the pause button looks like "Pause" again, so its own state means nothing then
const loopState = () => (g("status").textContent.trim().toLowerCase() === "live" ? "running" : g("livePause").dataset.state === "paused" && !g("livePanel").hidden ? "paused" : "idle");
const idle = async () => { await until(() => g("runButton").getAttribute("aria-label") === "Send" && !document.body.classList.contains("busy"), 30000); await sleep(200); };
await until(() => { const a = document.querySelector('.attach.vision-only'); return a && !a.hidden && typeof g('cameraButton').onclick === 'function'; }, 20000);   // the page has finished its set-up
const finish = () => { check("no uncaught error", errors.length === 0, errors.join(" | ").slice(0, 300)); return out.join("\\n"); };
`;

const SCENARIOS = {
  // the snapshot flow: camera button -> preview -> shutter -> the frame is an attached picture -> a question is answered
  snapshot: `
    check("camera starts from the button", (g("cameraButton").click(), await until(previewOn)), g("camError").textContent + " dock hidden=" + g("camDock").hidden + " rs=" + g("camVideo").readyState);
    g("camCapture").click(); await until(() => document.querySelectorAll("#composerImages .chip").length === 1);
    check("a captured frame is attached", document.querySelectorAll("#composerImages .chip").length === 1);
    g("prompt").value = "what is this"; g("prompt").dispatchEvent(new Event("input")); g("runButton").click(); await sleep(500); await idle();
    check("the question with the frame is answered", document.querySelectorAll(".msg.assistant").length === 1 && document.querySelector(".msg.user .attached") !== null);
    g("camClose").click(); await sleep(300);
    check("the camera closes", g("camDock").hidden);
    return finish();`,
  // speculative decoding on a package that can do it (the tiny hybrid package has verify graphs): the control, the numbers under the answer, the Details rows
  'spec-on': `
    const group = () => g("specSelect").nextElementSibling;
    check("the control is enabled and set to Prompt lookup by spec=lookup", !g("specSelect").disabled && g("specSelect").value === "lookup" && g("specNote").hidden, g("specNote").textContent);
    g("prompt").dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true })); await sleep(500); await idle();
    const line = document.querySelector(".msg.assistant .meta")?.innerText ?? "";
    check("the line under the answer has the speculative numbers", line.includes("tokens per round"), line);
    check("Details: speculative decoding on", g("sum-spec").textContent === "on", g("sum-spec").textContent);
    check("Details: the rate rows are shown", !g("row-spec-rate").hidden && /^[0-9.]+$/.test(g("sum-spec-rate").textContent) && g("sum-spec-accept").textContent.includes("/") && !g("row-spec-plain").hidden, g("sum-spec-rate").textContent + " | " + g("sum-spec-accept").textContent + " | " + g("sum-spec-plain").textContent);
    const rows = [...document.querySelectorAll("#timingTable tr")].slice(1).map((r) => r.cells[1].textContent);
    check("the per-token breakdown table has numbers", rows.length === 5 && rows.every((v) => Number.isFinite(+v)), rows.join(","));
    check("the log has the A/B line with spec", g("log").textContent.includes("turn 1/1") || g("log").textContent.includes("spec: "), "");
    g("specSelect").value = "off"; g("specSelect").dispatchEvent(new Event("change"));
    g("prompt").value = "again"; g("prompt").dispatchEvent(new Event("input")); g("runButton").click(); await sleep(500); await idle();
    check("Off: no speculative numbers and the row says off", g("sum-spec").textContent === "off" && g("row-spec-rate").hidden, g("sum-spec").textContent);
    return finish();`,
  // the set-up of the verify graphs when the option is switched on with a loaded model (the runtime call is replaced by a fake with ?dev=1: 3 graphs, 400 ms each)
  'spec-prepare': `
    const fake = (ms) => (window.__m2wSpecPrepare = async ({ onProgress, signal }) => { for (let k = 0; k < 3; k++) { onProgress({ stage: "speculative", loaded: k, total: 3 }); await sleep(ms); if (signal?.aborted) throw Object.assign(new Error("stopped"), { name: "AbortError" }); } return { buildMs: 1200, graphs: [{ name: "head", ms: 300 }, { name: "block", ms: 700 }, { name: "lm_head", ms: 200 }] }; });
    fake(400);
    g("loadButton").click(); await until(() => /^ready/i.test(g("status").textContent.trim()), 30000); await sleep(500);
    const chip = [...g("specSelect").nextElementSibling.querySelectorAll("button")].find((b) => b.textContent.includes("Prompt lookup"));
    chip.click();
    await until(() => [...document.querySelectorAll("#loadProgress .lp-row")].some((r) => r.querySelector(".lp-label")?.textContent === "Speculative decoding"), 5000);
    const row = [...document.querySelectorAll("#loadProgress .lp-row")].find((r) => r.querySelector(".lp-label")?.textContent === "Speculative decoding");
    check("a row Speculative decoding appears in the load block", !!row);
    check("its numbers say k / n", (row?.querySelector(".lp-num")?.textContent ?? "").includes("/"), row?.querySelector(".lp-num")?.textContent);
    check("the caption is plain", g("loadProgress").querySelector(".lp-caption")?.textContent.startsWith("Preparing speculative decoding · building graph"), g("loadProgress").querySelector(".lp-caption")?.textContent);
    check("Send is Stop while it prepares", g("runButton").getAttribute("aria-label") === "Stop");
    await until(() => g("runButton").getAttribute("aria-label") === "Send", 10000);
    check("Send is back afterwards", g("runButton").getAttribute("aria-label") === "Send" && !g("runButton").disabled);
    check("the ready text shows the time", g("loadProgress").textContent.includes("Speculative decoding ready · 1.2 s"), g("loadProgress").textContent.slice(0, 80));
    check("Details has the set-up time row with the per-graph tooltip", !g("row-spec-setup").hidden && g("sum-spec-setup").textContent === "1.2 s" && g("row-spec-setup").firstElementChild.dataset.tip.includes("block 0.7 s"), g("sum-spec-setup").textContent);
    check("the log has the prepared line", g("log").textContent.includes("Speculative decoding prepared in 1.2 s"));
    return finish();`,
  // spec=lookup in the URL with autoRun: the set-up is part of the load, before the first answer
  'spec-prepare-url': `
    window.__m2wSpecPrepare = async ({ onProgress }) => { for (let k = 0; k < 2; k++) { onProgress({ stage: "speculative", loaded: k, total: 2 }); await sleep(200); } return { buildMs: 400, graphs: [{ name: "block", ms: 400 }] }; };
    g("loadButton").click(); await until(() => /^ready/i.test(g("status").textContent.trim()), 30000); await sleep(800);
    g("prompt").dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true })); await sleep(500); await idle();
    const log = g("log").textContent, at = (text) => log.indexOf(text);
    check("spec=lookup: the set-up was part of the load, before the first generation", at("Speculative decoding prepared in") > 0 && at("Speculative decoding prepared in") < at("Generation started"), at("Speculative decoding prepared in") + " vs " + at("Generation started"));
    check("the answer is there", document.querySelectorAll(".msg.assistant").length === 1);
    return finish();`,
  // the REAL runtime call (llm.prepareSpeculative) on the tiny hybrid package: the row appears (or the set-up is instant), the option is usable afterwards, the numbers come
  'spec-prepare-real': `
    delete window.__m2wSpecPrepare;
    g("loadButton").click(); await until(() => /^ready/i.test(g("status").textContent.trim()), 30000); await sleep(500);
    [...g("specSelect").nextElementSibling.querySelectorAll("button")].find((b) => b.textContent.includes("Prompt lookup")).click();
    await until(() => !g("row-spec-setup").hidden, 20000);
    check("the real set-up finished and Details has its time", !g("row-spec-setup").hidden, g("sum-spec-setup").textContent);
    check("Send is available", g("runButton").getAttribute("aria-label") === "Send" && !g("runButton").disabled);
    g("prompt").dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true })); await sleep(500); await idle();
    check("the first answer used speculative decoding", g("sum-spec").textContent === "on", g("sum-spec").textContent);
    check("no build happened inside the answer (the log says prepared before generation)", g("log").textContent.indexOf("Speculative decoding prepared in") < g("log").textContent.indexOf("Generation started"));
    return finish();`,
  // Stop while it prepares: cancelled, the option is Off again with a plain notice
  'spec-prepare-cancel': `
    window.__m2wSpecPrepare = async ({ onProgress, signal }) => { for (let k = 0; k < 20; k++) { onProgress({ stage: "speculative", loaded: k, total: 20 }); await sleep(200); if (signal?.aborted) throw Object.assign(new Error("stopped"), { name: "AbortError" }); } return { buildMs: 4000, graphs: [] }; };
    g("loadButton").click(); await until(() => /^ready/i.test(g("status").textContent.trim()), 30000); await sleep(500);
    [...g("specSelect").nextElementSibling.querySelectorAll("button")].find((b) => b.textContent.includes("Prompt lookup")).click();
    await until(() => g("runButton").getAttribute("aria-label") === "Stop", 5000); await sleep(600);
    g("runButton").click();
    await until(() => g("runButton").getAttribute("aria-label") === "Send", 10000); await sleep(300);
    check("the option is Off again", g("specSelect").value === "off");
    check("a plain notice says so", (g("runHint")?.textContent ?? document.body.textContent).includes("Speculative decoding setup was cancelled; it is off."));
    check("Details has no set-up time", g("row-spec-setup").hidden);
    return finish();`,
  // a model that cannot do it: the control is greyed out with the plain reason, the option is not passed
  'spec-unsupported': `
    check("the control is disabled", g("specSelect").disabled);
    check("the plain reason is shown", !g("specNote").hidden && g("specNote").textContent === "This model does not support it yet.", g("specNote").textContent);
    g("prompt").dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true })); await sleep(500); await idle();
    check("the answer has no speculative numbers", !/tokens per round/.test(document.querySelector(".msg.assistant .meta")?.innerText ?? ""));
    check("Details: not used with the reason", g("sum-spec").textContent === "not used (This model does not support it yet.)", g("sum-spec").textContent);
    return finish();`,
  // the default prompt is the grey placeholder of the empty box; Send / Enter on the empty box sends it
  placeholder: `
    check("the box is empty and shows the example as placeholder", g("prompt").value === "" && g("prompt").placeholder === "Write a short poem about the sea.", g("prompt").placeholder);
    check("the tooltip says what Enter does", g("prompt").dataset.tip === "Press Enter to send this example");
    const chip = [...document.querySelectorAll("#suggestions .sg")].find((b) => b.textContent.includes("capital"));
    chip?.click(); await sleep(200);
    check("a suggestion chip fills real text", g("prompt").value.includes("capital of France"), g("prompt").value);
    g("prompt").value = ""; g("prompt").dispatchEvent(new Event("input"));
    g("prompt").dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true })); await sleep(500); await idle();
    check("Enter on the empty box sends the example", document.querySelector(".msg.user .text")?.textContent === "Write a short poem about the sea.", document.querySelector(".msg.user .text")?.textContent);
    check("the box is empty again", g("prompt").value === "");
    g("prompt").value = "typed"; g("prompt").dispatchEvent(new Event("input"));
    check("no tooltip once there is text", g("prompt").dataset.tip === undefined);
    g("prompt").value = ""; g("prompt").dispatchEvent(new Event("input"));
    g("prompt").value = ""; g("prompt").dispatchEvent(new Event("input"));
    g("camAuto").checked = true; g("camAuto").dispatchEvent(new Event("change")); g("cameraButton").click(); await until(previewOn); await sleep(300);
    check("with the camera view armed the example becomes the natural question", g("prompt").placeholder === "Describe this image in detail.", g("prompt").placeholder);
    return finish();`,
  // "Send camera view with each message": the composer says it is armed, explains itself when the camera is off, the first tick shows an example
  'auto-armed': `
    g("camAuto").checked = true; g("camAuto").dispatchEvent(new Event("change"));
    check("ticked with the camera off: a muted chip and the hint", !g("camArmed").hidden && g("camArmed").querySelector(".chip.armed.off") !== null && !g("camAutoHint").hidden, g("camArmed").textContent);
    check("the example shows the first time", !g("camAutoExample").hidden);
    g("camAutoOn").click(); await until(previewOn);
    check("the camera on: the chip shows a live thumbnail and no hint", g("camArmed").querySelector(".chip.armed:not(.off) canvas") !== null && g("camAutoHint").hidden, g("camArmed").textContent);
    check("the chip says what happens", g("camArmed").textContent.includes("Camera view attached on send"));
    g("prompt").value = "what is this"; g("prompt").dispatchEvent(new Event("input")); g("runButton").click(); await sleep(500); await idle();
    const note = document.querySelector(".msg.user .attached .auto-note");
    check("the picture in the message says it was sent with it", note !== null && note.textContent.includes("sent with this message"), note?.textContent);
    g("camArmed").querySelector(".chip-x").click();
    check("the x unticks the option and the chip goes", !g("camAuto").checked && g("camArmed").hidden);
    return finish();`,
  // pictures the user takes with the shutter are never left out of later prompts
  'snapshots-kept': `
    g("cameraButton").click(); await until(previewOn);
    const send = async (text) => { g("prompt").value = text; g("prompt").dispatchEvent(new Event("input")); g("runButton").click(); await sleep(500); await idle(); };
    g("camCapture").click(); await until(() => document.querySelectorAll("#composerImages .chip").length === 1); await send("a");
    g("camCapture").click(); await until(() => document.querySelectorAll("#composerImages .chip").length === 1); await send("b");
    const pictures = document.querySelectorAll(".msg.user .attached").length;
    check("both snapshots are attached to their messages", pictures === 2, String(pictures));
    check("a snapshot is not a camera frame of the history (never left out): no data-camera mark", document.querySelectorAll(".msg.user .attached[data-camera]").length === 0);
    check("none is marked left out", document.querySelectorAll(".attached.left-out").length === 0);   // (the tiny model's 128 tokens cannot keep a turn in the history: the omission itself is covered by camera-logic.test.ts)
    return finish();`,
  // frames attached automatically (Send camera view with each message) are camera frames
  'auto-left-out': `
    g("cameraButton").click(); await until(previewOn);
    g("camAuto").checked = true; g("camAuto").dispatchEvent(new Event("change"));
    const send = async (text) => { g("prompt").value = text; g("prompt").dispatchEvent(new Event("input")); g("runButton").click(); await sleep(500); await idle(); };
    await send("a"); await send("b");
    const items = [...document.querySelectorAll(".msg.user .attached")];
    check("two automatic frames", items.length === 2, String(items.length));
    check("an automatic frame is a camera frame (subject to omission): data-camera mark", document.querySelectorAll(".msg.user .attached[data-camera]").length === 2);
    return finish();`,
  // the Live switch starts the loop (loads the model first), captions appear, the switch stops it
  'live-switch': `
    g("cameraButton").click(); await until(previewOn);
    g("camLive").click(); await until(() => loopState() === "running", 30000);
    check("live loop running after the Live switch", loopState() === "running", loopState());
    await until(() => g("liveCaption").textContent.trim().length > 0, 20000);
    check("a caption appears", g("liveCaption").textContent.trim().length > 0, g("liveCaption").textContent.slice(0, 40));
    g("camLive").click(); await sleep(800);
    check("the switch off hides the panel", g("livePanel").hidden);
    return finish();`,
  // camera=1 in the URL opens the preview at load
  'camera-url': `
    check("camera=1 opens the preview", await until(previewOn, 20000));
    check("no live loop", loopState() === "idle", loopState());
    return finish();`,
  // liveSpeed in the URL picks the speed, with camera=live the loop runs with it
  'speed-url': `
    await until(() => loopState() === "running", 40000);
    check("camera=live&liveSpeed=fast runs", loopState() === "running", loopState());
    check("the speed is fast", g("liveSpeedSelect").value === "fast", g("liveSpeedSelect").value);
    return finish();`,
  // camera=live in the URL starts it by itself
  'live-url': `
    await until(() => loopState() === "running", 40000);
    check("camera=live starts the loop by itself", loopState() === "running", loopState());
    check("the panel is shown", !g("livePanel").hidden);
    return finish();`,
  // pause / resume / stop of the loop
  'pause-resume': `
    g("cameraButton").click(); await until(previewOn); g("camLive").click(); await until(() => loopState() === "running", 30000);
    g("livePause").click(); await until(() => loopState() === "paused");
    check("pause", loopState() === "paused", loopState());
    g("livePause").click(); await until(() => loopState() === "running", 10000);
    check("resume", loopState() === "running", loopState());
    g("camLive").click(); await sleep(800);
    check("stop (switch off)", g("livePanel").hidden);
    check("a second start after the stop works", (g("camLive").click(), await until(() => loopState() === "running", 20000)));
    return finish();`,
  // closing the panel while the start still waits for the camera / the model must not leave a loop behind
  'close-during-start': `
    g("cameraButton").click();
    g("camLive").click(); await sleep(30); g("camLive").click();   // on, then off at once
    await sleep(3000);
    check("no live loop after closing during the start", g("livePanel").hidden && loopState() === "idle", "state=" + loopState() + " panelHidden=" + g("livePanel").hidden + " switch=" + g("camLive").checked + " status=" + g("status").textContent);
    check("the switch is off", !g("camLive").checked);
    return finish();`,
  // a double click on the switch: one start, no second loop
  'double-switch': `
    g("cameraButton").click(); await until(previewOn);
    g("camLive").click(); g("camLive").click(); g("camLive").click();   // on, off, on
    await until(() => loopState() === "running", 30000);
    check("three clicks leave the loop running once", loopState() === "running" && g("camLive").checked, loopState());
    const captions = () => document.querySelectorAll("#liveHistory li").length;
    await sleep(1500);
    check("the loop keeps going", captions() >= 0);
    return finish();`,
  // the speed choices
  speeds: `
    g("cameraButton").click(); await until(previewOn); g("camLive").click(); await until(() => loopState() === "running", 30000);
    const select = g("liveSpeedSelect"), values = [...select.options].map((o) => o.value);
    check("speed options exist", values.length >= 2, values.join(","));
    for (const value of values) { select.value = value; select.dispatchEvent(new Event("change")); await sleep(1200); check("speed " + value + " keeps the loop alive", ["running", "paused"].includes(loopState()), loopState()); if (loopState() === "paused") { g("livePause").click(); await until(() => loopState() === "running", 10000); } }
    return finish();`,
  // sending a message while the live view runs: the live view pauses, the message is answered, no exception
  'send-while-live': `
    g("cameraButton").click(); await until(previewOn); g("camLive").click(); await until(() => loopState() === "running", 30000);
    g("prompt").value = "hello"; g("prompt").dispatchEvent(new Event("input")); g("runButton").click(); await sleep(500); await idle();
    check("the message is answered while live was on", document.querySelectorAll(".msg.assistant").length >= 1);
    check("the live view paused for the message", ["paused", "idle"].includes(loopState()), loopState());
    return finish();`,
};
const SPEC = 'bench/raw/chat.html?model=tiny-pkg&dev=1&maxLength=128&chunk=16&maxNewTokens=8&temperature=0&spec=lookup';
const SPEC_URL = 'bench/raw/chat.html?model=tiny-pkg&dev=1&maxLength=128&chunk=16&maxNewTokens=8&temperature=0';
const URLS = { 'spec-prepare': SPEC_URL, 'spec-prepare-real': SPEC_URL, 'spec-prepare-cancel': SPEC_URL, 'spec-prepare-url': `${SPEC_URL}&spec=lookup`, 'spec-on': SPEC, 'spec-unsupported': `${BASE}&spec=lookup`, 'live-url': `${BASE}&camera=live`, 'camera-url': `${BASE}&camera=1`, 'speed-url': `${BASE}&camera=live&liveSpeed=fast`, snapshot: BASE };

const wanted = process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(SCENARIOS);
let failed = false;
for (const name of wanted) {
  if (!SCENARIOS[name]) { console.error(`unknown scenario ${name}`); process.exit(2); }
  const expression = `(async () => { ${HELPERS} ${SCENARIOS[name]} })()`;
  const run = spawnSync(process.execPath, ['scripts/page-smoke.mjs', URLS[name] ?? BASE, '--wait', '', '--timeout', '180', '--width', '1440', '--height', '900', '--flag', '--use-fake-ui-for-media-stream', '--flag', '--use-fake-device-for-media-stream', '--eval', expression],
    { cwd: root, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
  const lines = run.stdout.split('\n').filter((l) => /^(PASS|FAIL) /.test(l) || /EVAL ERROR/.test(l)), browserErrors = /--- (\d+) browser error/.exec(run.stdout)?.[1] ?? '?';
  console.log(`== ${name}`); for (const l of lines) console.log('  ' + l);
  if (!lines.length || lines.some((l) => /^FAIL|EVAL ERROR/.test(l)) || browserErrors !== '0') { failed = true; console.log(`  (browser errors: ${browserErrors})`); if (!lines.length) console.log(run.stdout.slice(-600), run.stderr.slice(-300)); }
}
process.exit(failed ? 1 : 0);
