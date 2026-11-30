// The answer box of the chat page: shows the generated text as formatted Markdown (markdown.js) or as the RAW text, with a "Markdown | Raw" toggle and a "Copy raw" button.
// The raw text is the source of truth: it is what the log POST and the copy button use; the HTML is only a view of it. While tokens stream in, set(text) re-renders at most every `interval` ms
// (the last text is always rendered by the timer), flush() renders at once (end of a generation). The box keeps following the bottom while the user has not scrolled up.
// The view of an element is also available as element.answerView (the smoke test uses it). The Markdown | Raw choice is shared by every view of the page (a conversation has one box per answer).
import { markdownToHtml } from "./markdown.js?v=1";

const MODE_KEY = "m2w.answerMode";
const views = new Set();
const readMode = () => { try { return localStorage.getItem(MODE_KEY) === "raw" ? "raw" : "markdown"; } catch { return "markdown"; } };

/** a button label with a small icon from the sprite of chat.html (the text is the accessible name) */
function labelled(button, text, iconName = "copy") {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    svg.setAttribute("class", "ic"); use.setAttribute("href", `#i-${iconName}`); svg.append(use);
    button.replaceChildren(svg, text);
}

/** a Copy button on every code block of the rendered answer (DOM only: the renderer's HTML stays button-free) */
function addCodeCopy(box) {
    for (const pre of box.querySelectorAll("pre.md-code")) {
        const button = document.createElement("button"), code = pre.textContent;
        button.type = "button"; button.className = "code-copy"; labelled(button, "Copy"); button.title = "Copy this code";
        button.onclick = async () => { try { await navigator.clipboard.writeText(code); labelled(button, "Copied", "check"); } catch { labelled(button, "Could not copy", "close"); } setTimeout(() => labelled(button, "Copy"), 1200); };
        pre.append(button);
    }
}

export function answerView(box, { interval = 100, barParent = null } = {}) {   // barParent: put the bar there instead of in front of the box (a conversation message keeps it in its toolbar)
    if (box.answerView) return box.answerView;
    let raw = "", mode = readMode(), timer = null, lastRender = -Infinity;
    const compact = box.dataset.compactBar !== undefined;   // a conversation bubble: the bar is small and sits above the text
    const bar = document.createElement("div");
    bar.className = "answer-bar";
    bar.innerHTML = '<span class="seg"><button type="button" data-mode="markdown" title="Render the answer as Markdown">Markdown</button><button type="button" data-mode="raw" title="Show the answer exactly as generated">Raw</button></span><button type="button" class="copy" title="Copy the raw text (Markdown source) of the answer"></button>';
    labelled(bar.querySelector(".copy"), "Copy");
    if (barParent) barParent.append(bar); else box.parentNode.insertBefore(bar, box);
    box.classList.add("answer-box");

    function render() {
        clearTimeout(timer); timer = null; lastRender = performance.now();
        const follow = box.scrollHeight - box.scrollTop - box.clientHeight < 40;   // at the bottom (or not scrollable): keep following the new text
        box.classList.toggle("md", mode === "markdown");
        if (mode === "markdown") { box.innerHTML = markdownToHtml(raw); addCodeCopy(box); } else box.textContent = raw;
        for (const button of bar.querySelectorAll("[data-mode]")) button.classList.toggle("on", button.dataset.mode === mode);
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
        setMode(next) {
            mode = next === "raw" ? "raw" : "markdown"; try { localStorage.setItem(MODE_KEY, mode); } catch { /* private mode */ }
            for (const other of views) other.show(mode);
        },
        show(next) { mode = next; render(); },
        /** the box leaves the page (a cleared conversation) */
        dispose() { clearTimeout(timer); timer = null; views.delete(view); },
    };
    for (const button of bar.querySelectorAll("[data-mode]")) button.onclick = () => view.setMode(button.dataset.mode);
    bar.querySelector(".copy").onclick = async (event) => {
        const button = event.currentTarget;
        try { await navigator.clipboard.writeText(raw); labelled(button, "Copied", "check"); } catch { labelled(button, "Could not copy", "close"); }
        setTimeout(() => labelled(button, "Copy"), 1200);
    };
    box.answerView = view; views.add(view);
    if (compact) bar.classList.add("compact");
    render();
    return view;
}
