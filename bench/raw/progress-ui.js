// Progress of loading a model, drawn from the runtime's progress events ({ stage, message, loaded, total, fromCache }, see Progress in src/runtime/package.ts):
// one compact row per step (Model files -> Compile -> Upload -> Image tower): a status icon (check = done, spinner = running, dot = waiting, accent check = the files are already on this device), the label, a slim bar and the
// numbers on the right ("1280 / 2595 MB", "6 / 17"); under the rows ONE caption line in plain words for what runs now ("Compiling the model for the NPU · step 6 of 17") and, when the browser refused to keep the files,
// one amber note. When everything is done it collapses into one green check and "Model loaded" (the word "Ready" is the status pill's) and one slim line along the top bar.
// The steps overlap (the weights keep downloading while the model is compiled), so every step has its own bar. The same rows are drawn into every root element (the session card, the empty chat).
//
//   const progress = createLoadProgress({ roots: [element, ...], topBar: element, device: "NPU" })     device: named in the "Compiling the model for the NPU" caption (optional)
//   progress.begin(fresh)   fresh: the first load (download + upload); false: a reconfigure (only the model is compiled again)
//   progress.event(p)       a runtime event       progress.fail(message)       progress.done()      progress.hide()
//   describeDownload(p, speed) -> { frac, state: "waiting" | "running" | "done" | "cached", numbers, caption }   (pure, tested)
const el = (tag, className, text) => { const node = document.createElement(tag); if (className) node.className = className; if (text !== undefined) node.textContent = text; return node; };
const svgIcon = (name) => { const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), use = document.createElementNS("http://www.w3.org/2000/svg", "use"); svg.setAttribute("class", "ic"); use.setAttribute("href", `#i-${name}`); svg.append(use); return svg; };
export const mb = (bytes) => (bytes / 2 ** 20 >= 100 ? (bytes / 2 ** 20).toFixed(0) : (bytes / 2 ** 20).toFixed(1));

/** the download row from a "download" event: the numbers of the row, the state and the plain caption. cached: ALL files were found on this device (a part is "part already on this device") */
export function describeDownload({ loaded = 0, total = 0, fromCache = 0 } = {}, speed = 0) {
    if (!total) return { frac: 0, state: "waiting", numbers: { text: "–" }, caption: "Checking the model files…" };
    const frac = Math.min(1, loaded / total);
    if (fromCache >= total) return { frac: 1, state: "cached", numbers: { text: "on this device" }, caption: "Already on this device — nothing to download", detail: `${mb(total)} MB` };
    if (frac >= 1) return { frac, state: "done", numbers: { main: mb(total), unit: "MB" }, caption: `Model downloaded · ${mb(total)} MB` };
    const rate = speed >= 0.5 ? ` · ${speed.toFixed(speed >= 10 ? 0 : 1)} MB/s` : "", part = fromCache > 0 ? " · part already on this device" : "";
    return { frac, state: "running", numbers: { main: mb(loaded), of: mb(total), unit: "MB" }, caption: `Downloading the model · ${Math.round(frac * 100)}%${rate}${part}` };
}

const STEPS = [
    { key: "download", label: "Model files", weight: 0.4 },
    { key: "build", label: "Compile", weight: 0.3 },
    { key: "upload", label: "Upload", weight: 0.3 },
];
/** what a step means for a user with basic LLM knowledge, then the exact term on the second line */
const STEP_TIPS = {
    download: "Fetching the model's weight files, from the network or from the local cache of this browser.\nTechnical: the weight shards of the package (cached in the Origin Private File System).",
    build: "Compiling the model for your device. It takes seconds to tens of seconds and depends on the max length and the prefill chunks.\nTechnical: a WebNN graph build per BLOCK / group / prefill chunk; the compiled graphs are kept for the session.",
    upload: "Copying the weights into the device's memory.\nTechnical: the weights become device tensors (MLTensor), layer by layer.",
    vision: "Loading and compiling the part of the model that reads pictures.\nTechnical: the vision tower weights, and its graphs per grid preset (a preset is also built on first use).",
};

export function createLoadProgress({ roots, topBar, device = "" }) {
    let steps = [], caption = "", doneText = "Model loaded", cacheNote = "", mode = "idle", fresh = true, downloadStart = 0, downloadBase = 0, hideTimer = null;   // mode: idle | running | error | done
    const views = roots.map((root) => { root.replaceChildren(); const list = el("div", "lp-steps"), text = el("div", "lp-caption"), note = el("div", "lp-note"); root.append(list, text, note); return { root, list, text, note }; });
    const fill = (value) => `${Math.round(Math.max(0, Math.min(1, value)) * 100)}%`;
    const overall = () => {
        const used = steps.filter((s) => s.weight);
        const total = used.reduce((n, s) => n + s.weight, 0) || 1;
        return used.reduce((n, s) => n + s.weight * s.frac, 0) / total;
    };
    const numbersNode = (n = {}) => {
        const node = el("span", "lp-num");
        if (n.text) { node.textContent = n.text; return node; }
        node.append(el("b", "", n.main ?? ""));
        if (n.of !== undefined) node.append(el("span", "of", ` / ${n.of}`));
        if (n.unit) node.append(el("span", "unit", ` ${n.unit}`));
        return node;
    };
    const iconNode = (state) => {
        const node = el("span", "lp-ic");
        if (state === "done") node.append(svgIcon("check"));
        else if (state === "cached") node.append(svgIcon("check-circle"));
        else if (state === "running") node.append(svgIcon("loader"));
        else if (state === "error") node.append(svgIcon("alert"));
        else node.append(el("i", "dot"));
        return node;
    };
    function render() {
        const active = steps.find((s) => s.frac < 1 && !s.kept);
        for (const { root, list, text, note } of views) {
            root.hidden = mode === "idle";
            root.dataset.state = mode;
            note.hidden = !cacheNote || mode === "idle";
            if (!note.hidden) { note.replaceChildren(svgIcon("alert"), el("span", "long", "Could not save the files on this device (storage full?)"), el("span", "short", "Not saved (storage full?)")); note.dataset.tip = cacheNote; }   // the tooltip has the whole sentence
            if (mode === "done") { const row = el("div", "lp-done"); row.append(svgIcon("check"), doneText); list.replaceChildren(row); text.textContent = ""; continue; }   // one green check and one message
            list.replaceChildren(...steps.map((step) => {
                const state = mode === "error" && step === active ? "error" : step.cached ? "cached" : step.frac >= 1 ? "done" : step.frac > 0 || step === active ? "running" : "waiting";
                const node = el("div", "lp-row"), bar = el("span", "lp-bar"), inner = el("i");
                node.dataset.step = step.key; node.dataset.state = state; node.classList.toggle("kept", !!step.kept);
                inner.style.width = step.indeterminate && step.frac < 1 ? "100%" : fill(step.frac); inner.classList.toggle("pulse", !!step.indeterminate && step.frac < 1);
                const tip = [STEP_TIPS[step.key], step.detail].filter(Boolean).join("\n");
                if (tip) node.dataset.tip = tip;
                bar.append(inner);
                node.append(iconNode(state), el("span", "lp-label", step.label), bar, numbersNode(step.kept ? { text: "kept" } : step.frac >= 1 && step.total && !step.cached ? { main: String(step.total), of: String(step.total) } : step.numbers));
                return node;
            }));
            const [main, ...rest] = caption.split(" · ");   // the part after the first " · " repeats the numbers of the row for a step count: it is the first to go in a narrow card
            text.replaceChildren(main); text.dataset.tip = caption;
            if (rest.length) text.append(el("span", /^(step|layer) \d+ of \d+$/.test(rest.join(" · ")) ? "cap-detail dup" : "cap-detail", ` · ${rest.join(" · ")}`));
        }
        if (topBar) {
            topBar.hidden = mode === "idle";
            topBar.dataset.state = mode;
            topBar.firstElementChild.style.width = mode === "done" ? "100%" : fill(overall());
        }
    }
    const step = (key) => steps.find((s) => s.key === key);
    const ensure = (key, label, weight = 0) => step(key) ?? (steps.push({ key, label, weight, frac: 0, numbers: { text: "–" } }), step(key));   // an extra step after the three
    const api = {
        begin(isFresh = true) {
            clearTimeout(hideTimer); fresh = isFresh; mode = "running"; caption = "Starting…"; cacheNote = ""; downloadStart = 0; doneText = "Model loaded";
            steps = STEPS.map((s) => ({ ...s, frac: 0, numbers: { text: "–" }, kept: !isFresh && s.key !== "build" }));
            for (const s of steps) if (s.kept) s.frac = 1;
            render();
        },
        event(p) {
            if (p.stage === "cache") { cacheNote = "Could not keep the model files on this device (storage full?): they are downloaded again next time."; render(); return; }   // only the amber note: never a restart of the rows
            if (p.stage === "build" && /^build vision/.test(p.message ?? "")) return;   // the graphs of a picture grid are built on first use (or ahead, by the live view): not a load step
            if (mode === "done" && p.stage === "vision") { mode = "running"; clearTimeout(hideTimer); }   // the image tower loads after the language model said "ready": its step comes back
            else if (mode !== "running") api.begin(true);
            const downloadStep = step("download"), build = step("build"), upload = step("upload");
            const laterStarted = build.frac > 0 || upload.frac > 0, forDevice = device ? ` for the ${device}` : "";
            switch (p.stage) {
                case "package": caption = "Getting ready…"; break;
                case "download": {
                    const now = performance.now();
                    if (!downloadStart && p.loaded > (p.fromCache ?? 0)) { downloadStart = now; downloadBase = p.loaded; }
                    const speed = downloadStart && now - downloadStart > 500 ? (p.loaded - downloadBase) / 2 ** 20 / ((now - downloadStart) / 1000) : 0;
                    const d = describeDownload(p, speed);
                    Object.assign(downloadStep, { frac: d.frac, indeterminate: false, numbers: d.numbers, cached: d.state === "cached", detail: d.detail });
                    if (!laterStarted || d.state === "running") caption = d.caption;   // the download's own line until the model is being compiled; then the newest step speaks (the row keeps the download's numbers)
                    break;
                }
                case "embedding": caption = "Loading the model…"; break;
                case "build":
                    // p.loaded = graphs finished: the one in progress counts half; the step is full only at "state" / "ready"
                    if (p.total) { build.frac = Math.min((p.loaded + 0.5) / p.total, 0.98); build.indeterminate = false; build.total = p.total; build.numbers = { main: String(Math.min(p.loaded + 1, p.total)), of: String(p.total) }; caption = `Compiling the model${forDevice} · step ${Math.min(p.loaded + 1, p.total)} of ${p.total}`; }
                    else { build.indeterminate = true; build.numbers = { text: "…" }; caption = `Compiling the model${forDevice}…`; }
                    break;
                case "weights":
                    upload.frac = p.total ? (p.loaded + 1) / p.total : 0; upload.total = p.total; upload.numbers = { main: String(p.loaded + 1), of: String(p.total) };
                    caption = `Uploading the weights · layer ${p.loaded + 1} of ${p.total}`;
                    break;
                case "vision": {
                    const tower = ensure("vision", "Image tower", 0.1);
                    tower.frac = p.total ? (p.loaded + 1) / p.total : 0; tower.total = p.total; tower.numbers = { main: String(p.loaded + 1), of: String(p.total) }; caption = "Loading the part that reads pictures…";
                    break;
                }
                case "state": build.frac = 1; upload.frac = 1; caption = "Reserving memory for the chat…"; break;
                case "ready": api.done(); return;
                default: break;
            }
            render();
        },
        /** files of the hand-written path (counts, no bytes) */
        files(done, total) { if (mode !== "running") api.begin(true); const s = step("download"); s.frac = total ? done / total : 0; s.numbers = { main: String(done), of: String(total), unit: "files" }; caption = `Model files · ${done} of ${total}`; render(); },
        fail(message) {
            if (mode !== "running") return;   // only a load in progress fails here (a status "FAILED" of an answer a few seconds after the load must not mark its finished bars); an answer that fails is reported in the chat
            clearTimeout(hideTimer); mode = "error"; caption = message; render();
        },
        done() {
            for (const s of steps) { s.frac = 1; s.indeterminate = false; }
            mode = "done"; caption = "Model loaded"; render();
            clearTimeout(hideTimer); hideTimer = setTimeout(() => api.hide(), cacheNote ? 15000 : 3500);   // the warning about the cache stays longer
        },
        hide() { mode = "idle"; render(); },
        /** a step of its own after the load (the speculative decoding set-up): one row with its bar, "k of n" and a caption; update(loaded, total, caption, numbers) / finish(readyText) / close().
         *  Used while the page is idle it shows the block by itself and ends with the ready text (a few seconds); used during a load it is one more row of the load. */
        extra(label) {
            clearTimeout(hideTimer);
            const joined = mode === "running";
            if (!joined) { mode = "running"; steps = []; caption = "Starting…"; cacheNote = ""; }
            const row = ensure(`extra-${label}`, label, 0); row.frac = 0; row.numbers = { text: "…" };
            render();
            return {
                update(loaded, total, text, numbers) { row.frac = total ? Math.min(1, loaded / total) : 0; row.indeterminate = !total; row.numbers = numbers ?? { text: "…" }; caption = text; render(); },
                finish(readyText) {
                    row.frac = 1; row.indeterminate = false;
                    if (joined) { caption = readyText; render(); return; }
                    mode = "done"; doneText = readyText; caption = readyText; render();
                    clearTimeout(hideTimer); hideTimer = setTimeout(() => api.hide(), 5000);
                },
                close() { steps = steps.filter((s) => s !== row); if (!joined) api.hide(); else render(); },
            };
        },
    };
    return api;
}
