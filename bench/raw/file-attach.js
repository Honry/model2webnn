// Files in the composer, for every model. The model has no file input: a text file is read as UTF-8 and goes into the message as a fenced block with its name; a PDF becomes pictures of its pages (models with an
// image tower) or its extracted text; pictures go to the picture attachments. One Attach button (file picker with an accept list), drop and paste. File chips show the size and the token count; the page decides
// (with the context length) whether the message fits. pdf.js is NOT part of the repo: it is loaded from a CDN module the first time a PDF is attached.
//
//   const files = createFileAttach({ byId, host })
//     host = { vision, videos (the video attachments or null: a model that reads videos), attachments (the picture attachments or null), countText(text) -> { tokens, approx }, contextLimit() -> tokens, log(event, message, fields), notify(text, warn), onChange() }
//   files.files        the text entries of the message so far: { name, size, text, tokens, approx, note? }      files.take()   hand them to a sent message (the chips go)      files.restore(list)   back into the composer
//   files.refreshTokens()   count again (the tokenizer is there after the first load)       files.fitTo(overflowTokens)   cut the largest file by that many tokens (the message did not fit)      files.handle(fileList)
import { fileKind, looksBinary, fenceBlock, acceptList, truncateToTokens, parsePageRange, rejection, problemText, formatSize, MAX_TEXT_BYTES, MAX_PDF_PAGES } from "./file-kinds.js?v=2";

const PDFJS_URL = "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.min.mjs", PDFJS_WORKER = "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.worker.min.mjs";
let pdfjs = null;
const loadPdfjs = () => (pdfjs ??= import(PDFJS_URL).then((lib) => { lib.GlobalWorkerOptions.workerSrc = PDFJS_WORKER; return lib; }));   // on demand, like the tokenizer: no bundling, no dependency

const el = (tag, className, text) => { const node = document.createElement(tag); if (className) node.className = className; if (text !== undefined) node.textContent = text; return node; };
const icon = (name) => { const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), use = document.createElementNS("http://www.w3.org/2000/svg", "use"); svg.setAttribute("class", "ic"); use.setAttribute("href", `#i-${name}`); svg.append(use); return svg; };
const number = (n) => n.toLocaleString("en");
const RENDER_LONG_SIDE = 1280;   // a PDF page is rendered so that its long side has this many pixels (the grid of the picture is chosen from that)

export function createFileAttach({ byId, host }) {
    const chips = byId("composerFiles"), input = byId("imageInput"), button = byId("attachButton"), composer = byId("composer"), picker = byId("pdfPicker");
    let files = [], pdf = null;
    input.accept = acceptList({ vision: host.vision, video: !!host.videos });

    // ---- chips
    const original = (f) => f.original ?? f.tokens;
    function render() {
        chips.replaceChildren(...files.map((file, index) => {
            const chip = el("div", "chip file"), text = el("span", "chip-text"), remove = el("button", "chip-x");
            const detail = file.note ? `first ${number(file.tokens)} of ${number(original(file))} tokens` : `${file.approx ? "~" : ""}${number(file.tokens)} tokens`;
            text.append(el("b", "", file.name), el("small", "", `${formatSize(file.size)} · ${detail}`));
            chip.title = file.note ? `${file.name}: ${file.note}` : file.name;
            remove.type = "button"; remove.title = "Remove this file"; remove.setAttribute("aria-label", "Remove this file"); remove.append(icon("close"));
            remove.onclick = () => { files.splice(index, 1); render(); };
            chip.append(icon("lines"), text, remove);
            return chip;
        }));
        chips.hidden = !files.length;
        host.onChange?.();
    }
    const measure = (file) => { const { tokens, approx } = host.countText(fenceBlock(file.name, file.text)); file.tokens = tokens; file.approx = approx; };
    const addEntry = (entry) => { measure(entry); files.push(entry); host.log?.("attachment_added", `Attached ${entry.kind}: ${entry.size} bytes, ${entry.tokens} tokens`, { kind: entry.kind, size: entry.size, tokens: entry.tokens, approx: entry.approx }); render(); };

    // ---- text files
    async function addText(file) {
        if (file.size > MAX_TEXT_BYTES) return host.notify(problemText("too-large", { name: file.name, size: file.size }), true);
        let bytes;
        try { bytes = new Uint8Array(await file.arrayBuffer()); } catch { return host.notify(problemText("unreadable", { name: file.name }), true); }
        if (looksBinary(bytes)) return host.notify(problemText("binary", { name: file.name }), true);
        const text = new TextDecoder("utf-8").decode(bytes);
        if (!text.trim()) return host.notify(problemText("empty", { name: file.name }), true);
        addEntry({ name: file.name, size: file.size, text, kind: "text" });
    }

    // ---- PDF: a small page picker (first page / first 3 / custom range, at most ten pages), the token cost, pictures or text
    const pickerEls = () => ({ name: byId("pdfName"), info: byId("pdfInfo"), presets: byId("pdfPagePresets"), range: byId("pdfRange"), text: byId("pdfAsText"), textLabel: byId("pdfTextLabel"), cost: byId("pdfCost"), add: byId("pdfAdd") });
    async function pageInfo(n) {   // size and text of a page (cached)
        const state = pdf, cached = state.pages.get(n); if (cached) return cached;
        const page = await state.doc.getPage(n), view = page.getViewport({ scale: 1 }), scale = RENDER_LONG_SIDE / Math.max(view.width, view.height), content = await page.getTextContent();
        let text = ""; for (const item of content.items) text += item.str + (item.hasEOL ? "\n" : " ");
        const info = { page, scale, width: Math.round(view.width * scale), height: Math.round(view.height * scale), text: text.replace(/[ \t]+\n/g, "\n").trim() };
        state.pages.set(n, info); return info;
    }
    const selectedPages = () => parsePageRange(pickerEls().range.value, pdf.total, MAX_PDF_PAGES);
    const label = (pages) => (pages.length === 1 ? `page ${pages[0]}` : `pages ${pages[0]}–${pages[pages.length - 1]}`);
    async function refreshPicker() {
        if (!pdf) return;   // the picker was cancelled
        const state = pdf, e = pickerEls(), pages = selectedPages(), token = ++state.refreshToken;
        e.add.disabled = !pages;
        if (!pages) { e.cost.textContent = `Enter pages from 1 to ${pdf.total}, for example 2-4 (at most ${MAX_PDF_PAGES}).`; return; }
        const infos = []; for (const n of pages) infos.push(await pageInfo(n));
        if (pdf !== state || token !== state.refreshToken) return;
        const limit = host.contextLimit?.() ?? 0, share = (tokens) => (limit ? ` · ${Math.round((100 * tokens) / limit)}% of the context` : "");
        if (e.text.checked) {
            const text = infos.map((i, k) => `--- page ${pages[k]} ---\n${i.text}`).join("\n\n"), { tokens, approx } = host.countText(text);
            e.cost.textContent = infos.every((i) => !i.text) ? "These pages have no text layer." : `Text of ${label(pages)}: ${approx ? "~" : ""}${number(tokens)} tokens${share(tokens)}.`;
            state.cost = { tokens };
        } else {
            const per = infos.map((i) => host.attachments.estimate(i.width, i.height).tokens), total = per.reduce((a, b) => a + b, 0);
            e.cost.textContent = `${pages.length} ${pages.length === 1 ? "page" : "pages"} as pictures: ${per.length === 1 || new Set(per).size === 1 ? `${per.length} × ${per[0]}` : per.join(" + ")} = ${number(total)} image tokens${share(total)}.`;
            state.cost = { tokens: total };
        }
    }
    function closePicker() { picker.hidden = true; pdf?.doc?.destroy?.(); pdf = null; }   // the document and its worker are released
    async function openPdf(file) {
        const e = pickerEls();
        picker.hidden = false; e.name.textContent = file.name; e.info.textContent = "Opening…"; e.cost.textContent = ""; e.add.disabled = true;
        let doc;
        try { const lib = await loadPdfjs(); doc = await lib.getDocument({ data: new Uint8Array(await file.arrayBuffer()) }).promise; }
        catch (error) { closePicker(); host.log?.("attachment_failed", `PDF could not be opened: ${error?.message ?? error}`, { kind: "pdf", size: file.size }); return host.notify(problemText("pdf-unreadable", { name: file.name }), true); }
        if (!doc.numPages) { closePicker(); return host.notify(problemText("pdf-empty", { name: file.name }), true); }
        pdf = { file, doc, total: doc.numPages, pages: new Map(), refreshToken: 0, cost: null };
        const first = await pageInfo(1), hasText = first.text.length > 20;
        e.info.textContent = `${doc.numPages} ${doc.numPages === 1 ? "page" : "pages"} · ${formatSize(file.size)}`;
        e.range.value = "1";
        e.textLabel.hidden = !host.vision || !hasText;   // a model without an image tower reads the text only; a PDF without text layer only as pictures
        e.text.checked = !host.vision;
        if (!host.vision && !hasText) { closePicker(); return host.notify(`${file.name} has no text layer and this model cannot read pictures.`, true); }
        // the presets (first page / first 3) and the custom field
        e.presets.replaceChildren(...[["First page", "1"], ["First 3", doc.numPages >= 3 ? "1-3" : `1-${doc.numPages}`]].map(([text, value]) => {
            const b = el("button", "cg-item", text); b.type = "button"; b.onclick = () => { e.range.value = value; refreshPicker(); markPresets(); }; b.dataset.value = value; return b;
        }));
        markPresets(); await refreshPicker();
    }
    function markPresets() { const e = pickerEls(); for (const b of e.presets.children) b.classList.toggle("on", b.dataset.value === e.range.value.trim()); }
    async function addPdfPages() {
        if (!pdf) return;
        const state = pdf, e = pickerEls(), pages = selectedPages(), file = state.file;
        if (!pages) return;
        e.add.disabled = true;
        try {
            if (e.text.checked) {
                const infos = []; for (const n of pages) infos.push(await pageInfo(n));
                const text = infos.map((i, k) => `--- page ${pages[k]} ---\n${i.text}`).join("\n\n");
                if (!text.replace(/--- page \d+ ---/g, "").trim()) { host.notify(`${file.name} has no text layer on ${label(pages)}.`, true); return; }
                addEntry({ name: `${file.name} (${label(pages)})`, size: file.size, text, kind: "pdf-text" });
            } else {
                for (const n of pages) {
                    const info = await pageInfo(n), viewport = info.page.getViewport({ scale: info.scale }), canvas = document.createElement("canvas");
                    canvas.width = Math.round(viewport.width); canvas.height = Math.round(viewport.height);
                    await info.page.render({ canvasContext: canvas.getContext("2d"), viewport, background: "white" }).promise;
                    if (pdf !== state) return;   // cancelled meanwhile
                    host.attachments.add(await createImageBitmap(canvas), `${file.name} p. ${n}`, { pdf: true });
                }
                host.log?.("attachment_added", `Attached PDF pages as pictures: ${pages.length} pages`, { kind: "pdf-images", size: file.size, pages: pages.length, tokens: state.cost?.tokens });
            }
            closePicker();
        } catch (error) { if (pdf !== state) return; host.log?.("attachment_failed", `PDF pages could not be added: ${error?.message ?? error}`, { kind: "pdf", size: file.size }); host.notify(problemText("unreadable", { name: file.name }), true); }
        finally { e.add.disabled = false; }
    }

    // ---- what to do with each file of a drop / paste / the file picker
    async function handle(list) {
        for (const file of [...list]) {
            const kind = fileKind(file.name, file.type), refusal = rejection(kind, { vision: host.vision, video: !!host.videos });
            if (refusal) { host.log?.("attachment_rejected", `Rejected ${kind} file`, { kind, size: file.size }); host.notify(refusal, true); continue; }
            if (kind === "image") { await host.attachments.addFile(file); host.log?.("attachment_added", "Attached a picture", { kind: "image", size: file.size }); }
            else if (kind === "video") { await host.videos.addFile(file); }
            else if (kind === "text") await addText(file);
            else if (kind === "pdf") await openPdf(file);
        }
    }

    button.onclick = () => input.click();
    input.onchange = async () => { await handle(input.files); input.value = ""; };
    composer.addEventListener("dragover", (event) => { event.preventDefault(); composer.classList.add("over"); });
    composer.addEventListener("dragleave", (event) => { if (!composer.contains(event.relatedTarget)) composer.classList.remove("over"); });
    composer.addEventListener("drop", async (event) => { event.preventDefault(); composer.classList.remove("over"); await handle(event.dataTransfer.files); });
    document.addEventListener("paste", async (event) => { const list = [...(event.clipboardData?.files ?? [])]; if (list.length) await handle(list); });
    byId("pdfCancel").onclick = closePicker;
    byId("pdfAdd").onclick = addPdfPages;
    byId("pdfRange").oninput = () => { markPresets(); refreshPicker(); };
    byId("pdfAsText").onchange = refreshPicker;

    const api = {
        get files() { return files; },
        take() { const taken = files; files = []; render(); return taken; },
        restore(list) { files = [...list, ...files]; render(); },
        clear() { files = []; render(); },
        refreshTokens() { for (const file of files) measure(file); render(); },
        /** the message is `overflow` tokens too long: cut the largest file by that much (plus a small margin); false when that leaves nothing */
        fitTo(overflow) {
            const file = files.filter((f) => f.text !== undefined).sort((a, b) => b.tokens - a.tokens)[0];
            if (!file) return false;
            const noteCost = host.countText("(truncated to the first 99999 of 99999 tokens)").tokens, target = file.tokens - overflow - 8 - noteCost;   // the note that says it was cut costs tokens too
            if (target < 16) return false;
            const count = (text) => host.countText(fenceBlock(file.name, text)).tokens, was = original(file), cut = truncateToTokens(file.text, target, count);
            file.original = was; file.text = cut.text; file.tokens = cut.tokens; file.note = `truncated to the first ${cut.tokens} of ${was} tokens`;
            host.log?.("attachment_truncated", `Cut a file to ${cut.tokens} of ${was} tokens`, { kind: file.kind, tokens: cut.tokens, was });
            render(); return true;
        },
        handle,
    };
    render();
    return api;
}
