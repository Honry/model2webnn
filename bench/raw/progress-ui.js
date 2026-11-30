// Progress of loading a model, drawn from the runtime's progress events ({ stage, message, loaded, total, fromCache }, see Progress in src/runtime/package.ts):
// a stepper Download -> Compile -> Upload -> (Image tower) with one slim bar per step; when everything is done it collapses into one green check and "Model loaded" (the word "Ready" is the status pill's), a caption with the numbers, and one slim line along the top bar.
// The steps overlap (the weights keep downloading while the graphs are built), so every step has its own bar. The same stepper is drawn into every root element (the session card, the empty chat).
//
//   const progress = createLoadProgress({ roots: [element, ...], topBar: element })
//   progress.begin(fresh)   fresh: the first load (download + upload); false: a reconfigure (only the graphs are rebuilt)
//   progress.event(p)       a runtime event       progress.fail(message)       progress.done()      progress.hide()
const el = (tag, className, text) => { const node = document.createElement(tag); if (className) node.className = className; if (text !== undefined) node.textContent = text; return node; };
const checkIcon = () => { const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), use = document.createElementNS("http://www.w3.org/2000/svg", "use"); svg.setAttribute("class", "ic"); use.setAttribute("href", "#i-check"); svg.append(use); return svg; };
const mb = (bytes) => (bytes / 2 ** 20 >= 100 ? (bytes / 2 ** 20).toFixed(0) : (bytes / 2 ** 20).toFixed(1));

const STEPS = [
    { key: "download", label: "Download", weight: 0.4 },
    { key: "build", label: "Compile", weight: 0.3 },
    { key: "upload", label: "Upload", weight: 0.3 },
];
/** what a step means for a user with basic LLM knowledge, then the exact term on the second line */
const STEP_TIPS = {
    download: "Fetching the model's weight files, from the network or from the local cache of this browser.\nTechnical: the weight shards of the package (cached in the Origin Private File System).",
    build: "Compiling the model's graphs for your device. It takes seconds to tens of seconds and depends on the max length and the prefill chunks.\nTechnical: a WebNN graph build per BLOCK / group / prefill chunk; the compiled graphs are kept for the session.",
    upload: "Copying the weights into the device's memory.\nTechnical: the weights become device tensors (MLTensor), layer by layer.",
    vision: "Loading and compiling the part of the model that reads pictures.\nTechnical: the vision tower weights, and its graphs per grid preset (a preset is also built on first use).",
};

export function createLoadProgress({ roots, topBar }) {
    let steps = [], dlText = "", actText = "", mode = "idle", fresh = true, downloadStart = 0, downloadBase = 0, hideTimer = null;   // mode: idle | running | error | done
    const views = roots.map((root) => { root.replaceChildren(); const list = el("div", "lp-steps"), text = el("div", "lp-caption"); root.append(list, text); return { root, list, text }; });
    const fill = (value) => `${Math.round(Math.max(0, Math.min(1, value)) * 100)}%`;
    const overall = () => {
        const used = steps.filter((s) => s.weight);
        const total = used.reduce((n, s) => n + s.weight, 0) || 1;
        return used.reduce((n, s) => n + s.weight * s.frac, 0) / total;
    };
    function render() {
        const active = steps.find((s) => s.frac < 1 && !s.kept);
        for (const { root, list, text } of views) {
            root.hidden = mode === "idle";
            root.dataset.state = mode;
            if (mode === "done") { const row = el("div", "lp-done"); row.append(checkIcon(), "Model loaded"); list.replaceChildren(row); text.textContent = ""; continue; }   // one green check and one message
            list.replaceChildren(...steps.map((step) => {
                const node = el("div", "lp-step"), bar = el("div", "lp-bar"), inner = el("i");
                node.dataset.step = step.key; node.classList.toggle("on", step === active && mode === "running"); node.classList.toggle("done", step.frac >= 1); node.classList.toggle("kept", !!step.kept);
                inner.style.width = step.indeterminate && step.frac < 1 ? "100%" : fill(step.frac); inner.classList.toggle("pulse", !!step.indeterminate && step.frac < 1);
                if (STEP_TIPS[step.key]) node.dataset.tip = STEP_TIPS[step.key];
                bar.append(inner); node.append(el("span", "lp-label", step.label), bar);
                return node;
            }));
            text.textContent = [dlText, actText].filter(Boolean).join("\n");   // the download keeps its own line while the graphs are built
        }
        if (topBar) {
            topBar.hidden = mode === "idle";
            topBar.dataset.state = mode;
            topBar.firstElementChild.style.width = mode === "done" ? "100%" : fill(overall());
        }
    }
    const step = (key) => steps.find((s) => s.key === key);
    const ensure = (key, label, weight = 0) => step(key) ?? (steps.push({ key, label, weight, frac: 0 }), step(key));   // an extra step after the three
    const api = {
        begin(isFresh = true) {
            clearTimeout(hideTimer); fresh = isFresh; mode = "running"; dlText = ""; actText = "Starting…"; downloadStart = 0;
            steps = STEPS.map((s) => ({ ...s, frac: 0, kept: !isFresh && s.key !== "build" }));
            for (const s of steps) if (s.kept) s.frac = 1;
            render();
        },
        event(p) {
            if (p.stage === "build" && /^build vision/.test(p.message ?? "")) return;   // the graphs of a picture grid are built on first use (or ahead, by the live view): not a load step
            if (mode === "done" && p.stage === "vision") { mode = "running"; clearTimeout(hideTimer); }   // the image tower loads after the language model said "ready": its step comes back
            else if (mode !== "running") api.begin(true);
            const downloadStep = step("download"), build = step("build"), upload = step("upload");
            switch (p.stage) {
                case "package": actText = "Getting ready…"; break;
                case "download": {
                    const now = performance.now();
                    if (!downloadStart && p.loaded > (p.fromCache ?? 0)) { downloadStart = now; downloadBase = p.loaded; }
                    downloadStep.frac = p.total ? p.loaded / p.total : 0; downloadStep.indeterminate = false;
                    const cached = p.fromCache && p.fromCache >= p.loaded * 0.98;
                    const speed = downloadStart && now - downloadStart > 500 ? (p.loaded - downloadBase) / 2 ** 20 / ((now - downloadStart) / 1000) : 0;
                    dlText = downloadStep.frac >= 1 && !cached ? `Model downloaded · ${mb(p.total)} MB` : cached ? `Model files found on this device · ${mb(p.loaded)} of ${mb(p.total)} MB, no download needed`
                        : `Downloading the model · ${mb(p.loaded)} of ${mb(p.total)} MB (${Math.round(downloadStep.frac * 100)}%)${speed >= 0.5 ? ` · ${speed.toFixed(speed >= 10 ? 0 : 1)} MB/s` : ""}${p.fromCache ? " · part already on this device" : ""}`;
                    break;
                }
                case "embedding": actText = "Loading the model…"; break;
                case "build":
                    if (/^build vision/.test(p.message ?? "")) break;   // the first use of a picture grid is shown with the message, not here
                    // p.loaded = graphs finished: the one in progress counts half; the step is full only at "state" / "ready"
                    if (p.total) { build.frac = Math.min((p.loaded + 0.5) / p.total, 0.98); build.indeterminate = false; actText = `Compiling graph ${Math.min(p.loaded + 1, p.total)} of ${p.total}`; }
                    else { build.indeterminate = true; actText = "Compiling the model…"; }
                    break;
                case "weights":
                    upload.frac = p.total ? (p.loaded + 1) / p.total : 0; actText = `Uploading weights · layer ${p.loaded + 1} of ${p.total}`;
                    break;
                case "vision": {
                    const tower = ensure("vision", "Image tower", 0.1);
                    tower.frac = p.total ? (p.loaded + 1) / p.total : 0; actText = "Loading the image tower…";
                    break;
                }
                case "state": build.frac = 1; upload.frac = 1; actText = "Reserving memory for the chat…"; break;
                case "ready": api.done(); return;
                default: break;
            }
            render();
        },
        /** files of the hand-written path (counts, no bytes) */
        files(done, total) { if (mode !== "running") api.begin(true); step("download").frac = total ? done / total : 0; dlText = `Model files ${done} of ${total}`; render(); },
        fail(message) {
            if (mode === "idle") return;   // only a load that is showing fails here; an answer that fails is reported in the chat
            clearTimeout(hideTimer); mode = "error"; dlText = ""; actText = message; render();
        },
        done() {
            for (const s of steps) { s.frac = 1; s.indeterminate = false; }
            mode = "done"; dlText = ""; actText = "Model loaded"; render();
            clearTimeout(hideTimer); hideTimer = setTimeout(() => api.hide(), 3500);
        },
        hide() { mode = "idle"; render(); },
    };
    return api;
}
