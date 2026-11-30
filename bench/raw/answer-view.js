// The answer box of the chat page: shows the generated text as formatted Markdown (markdown.js) with a copy icon (it copies the Markdown source). A developer option shows the RAW text instead of the rendering:
// the URL parameter raw=1 or setRawOutput(true) (the "Show raw output" switch in Under the hood). The raw text is the source of truth: it is what the log POST and the copy button use; the HTML is only a view of it. While tokens stream in, set(text) re-renders at most every `interval` ms
// (the last text is always rendered by the timer), flush() renders at once (end of a generation). The box keeps following the bottom while the user has not scrolled up.
// The view of an element is also available as element.answerView (the smoke test uses it). The raw option is shared by every view of the page (a conversation has one box per answer).
import { markdownToHtml } from "./markdown.js?v=1";

const views = new Set();
let rawOutput = false;
try { rawOutput = new URLSearchParams(location.search).get("raw") === "1"; } catch { /* no location (a test) */ }
/** the developer option: every answer as plain preformatted text (true) or rendered Markdown (false, the default) */
export function setRawOutput(on) { rawOutput = !!on; for (const view of views) view.show(rawOutput ? "raw" : "markdown"); }
export const rawOutputOn = () => rawOutput;

/** an icon-only button: a small icon from the sprite of chat.html, the accessible name and a short tooltip */
function iconOnly(button, iconName, name) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    svg.setAttribute("class", "ic"); use.setAttribute("href", `#i-${iconName}`); svg.append(use);
    button.replaceChildren(svg); button.setAttribute("aria-label", name); button.dataset.tip = name;
}
const copyIcon = (button, name = "Copy") => { iconOnly(button, "copy", name); button.classList.remove("done"); };
/** copy `text`; the icon turns into a check mark for a moment (a cross when the browser refuses) */
async function copyText(text, button, name) {
    let ok = true;
    try { await navigator.clipboard.writeText(text); } catch { ok = false; }
    iconOnly(button, ok ? "check" : "close", ok ? "Copied" : "Could not copy"); button.classList.add("done");
    setTimeout(() => copyIcon(button, name), 1500);
}

/** a Copy button on every code block of the rendered answer (DOM only: the renderer's HTML stays button-free) */
function addCodeCopy(box) {
    for (const pre of box.querySelectorAll("pre.md-code")) {
        const button = document.createElement("button"), code = pre.textContent;
        button.type = "button"; button.className = "code-copy"; copyIcon(button, "Copy this code");
        button.onclick = async () => { await copyText(code, button, "Copy this code"); };
        pre.append(button);
    }
}

export function answerView(box, { interval = 100, barParent = null } = {}) {   // barParent: put the bar there instead of in front of the box (a conversation message keeps it in its toolbar)
    if (box.answerView) return box.answerView;
    let raw = "", mode = rawOutput ? "raw" : "markdown", timer = null, lastRender = -Infinity;
    const compact = box.dataset.compactBar !== undefined;   // a conversation bubble: the bar is small and sits above the text
    const bar = document.createElement("div");
    bar.className = "answer-bar";
    bar.innerHTML = '<button type="button" class="copy"></button>';
    copyIcon(bar.querySelector(".copy"), "Copy");
    if (barParent) barParent.append(bar); else box.parentNode.insertBefore(bar, box);
    box.classList.add("answer-box");

    function render() {
        clearTimeout(timer); timer = null; lastRender = performance.now();
        const follow = box.scrollHeight - box.scrollTop - box.clientHeight < 40;   // at the bottom (or not scrollable): keep following the new text
        box.classList.toggle("md", mode === "markdown");
        if (mode === "markdown") { box.innerHTML = markdownToHtml(raw); addCodeCopy(box); } else box.textContent = raw;
        if (follow) box.scrollTop = box.scrollHeight;
    }
    const view = {
        /** the text so far (call as often as tokens arrive) */
        set(text) {
            raw = String(text ?? "");
            if (!raw || timer) { if (!raw) render(); return; }
            const wait = interval - (performance.now() - lastRender);
            if (wait <= 0) render(); else timer = setTimeout(render, wait);
        },
        /** render the current text now (the end of a generation) */
        flush() { render(); },
        get text() { return raw; },
        get mode() { return mode; },
        show(next) { mode = next; render(); },
        /** the box leaves the page (a cleared conversation) */
        dispose() { clearTimeout(timer); timer = null; views.delete(view); },
    };
    bar.querySelector(".copy").onclick = (event) => copyText(raw, event.currentTarget, "Copy");   // the Markdown source of the answer
    box.answerView = view; views.add(view);
    if (compact) bar.classList.add("compact");
    render();
    return view;
}
