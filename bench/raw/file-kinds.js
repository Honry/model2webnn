// What the composer does with an attached file (no DOM, so it is unit-tested): which kind a file is, whether it is text the page can read, how a text file goes into the message (a fenced block with its name),
// how it is cut to what fits, which PDF pages are asked for, and the plain-language reasons for a refusal. The model has no file input: files are converted on the host (text) or rendered to pictures (PDF pages).
//
//   fileKind(name, mime)               "image" | "pdf" | "text" | "video" | "audio" | "unknown"
//   looksBinary(bytes)                 true for data that is not text (a NUL byte, or many control characters)
//   fenceBlock(name, content)          "File: notes.md" + a fenced block (the fence is longer than any run of backticks in the content)
//   composeUserText(text, files)       the typed text, then one block per file ({ name, text, note? })
//   truncateToTokens(text, max, count) the longest start of the text with count(start) <= max: { text, tokens, truncated }
//   parsePageRange(spec, total, max)   "1-3, 5" -> [1, 2, 3, 5] (at most `max` pages, inside 1..total) or null
//   rejection(kind, { vision, video })  the plain message for a kind the model cannot read, or null
//   problemText(problem, details)      the plain message for too large / unreadable / binary / empty PDF
//   formatSize(bytes)                  "12 KB"
export const MAX_TEXT_BYTES = 2 * 1024 * 1024;   // a text file may be this large
export const MAX_PDF_PAGES = 10;                 // pages of a PDF that can be attached at once

export const TEXT_EXTENSIONS = ["txt", "md", "markdown", "csv", "tsv", "json", "jsonl", "xml", "html", "htm", "css", "scss", "js", "mjs", "cjs", "jsx", "ts", "tsx", "py", "rb", "go", "rs", "c", "h", "cc", "cpp", "hpp", "cs", "java", "kt", "swift", "php", "sh", "bash", "ps1", "bat", "sql", "yaml", "yml", "toml", "ini", "cfg", "conf", "log", "tex", "rst", "svg", "vue", "lua", "r", "pl", "scala", "dart", "diff", "patch", "env", "gitignore"];
const TEXT_MIME = /^text\/|^application\/(json|xml|javascript|x-javascript|typescript|x-sh|x-yaml|yaml|toml|x-httpd-php|sql|x-ndjson)$|\+(json|xml)$/;
const IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "gif", "webp", "bmp", "avif"], VIDEO_EXTENSIONS = ["mp4", "mov", "webm", "mkv", "avi", "m4v"], AUDIO_EXTENSIONS = ["mp3", "wav", "ogg", "m4a", "flac", "aac", "opus"];
const extensionOf = (name) => { const base = String(name ?? "").split(/[\\/]/).pop(), dot = base.lastIndexOf("."); return dot >= 0 ? base.slice(dot + 1).toLowerCase() : base.toLowerCase(); };

/** the file input's accept list: text and PDF always, pictures only when the model can read them, videos only when it can read those (Qwen3.5 with an image tower) */
export const acceptList = ({ vision, video = false }) => [...(vision ? ["image/*"] : []), ...(video ? ["video/*", ".mp4", ".webm", ".mov", ".m4v"] : []), ".pdf", ...TEXT_EXTENSIONS.map((e) => `.${e}`)].join(",");

export function fileKind(name, mime = "") {
    const ext = extensionOf(name), type = String(mime ?? "").toLowerCase();
    if (type.startsWith("image/") && type !== "image/svg+xml" || IMAGE_EXTENSIONS.includes(ext)) return "image";
    if (type === "application/pdf" || ext === "pdf") return "pdf";
    if (type.startsWith("video/") || VIDEO_EXTENSIONS.includes(ext)) return "video";
    if (type.startsWith("audio/") || AUDIO_EXTENSIONS.includes(ext)) return "audio";
    if (TEXT_EXTENSIONS.includes(ext) || TEXT_MIME.test(type)) return "text";
    return "unknown";
}

/** data that is not text: a NUL byte, or more than 30% control characters in the first 4 KB (a UTF-8 text with accents is fine) */
export function looksBinary(bytes) {
    const n = Math.min(bytes.length, 4096);
    if (!n) return false;
    let control = 0;
    for (let i = 0; i < n; i++) {
        const b = bytes[i];
        if (b === 0) return true;
        if (b < 9 || (b > 13 && b < 32)) control++;
    }
    return control / n > 0.3;
}

const FENCE_LANGUAGES = { js: "js", mjs: "js", cjs: "js", jsx: "jsx", ts: "ts", tsx: "tsx", py: "python", rb: "ruby", go: "go", rs: "rust", c: "c", h: "c", cc: "cpp", cpp: "cpp", hpp: "cpp", cs: "csharp", java: "java", kt: "kotlin", swift: "swift", php: "php", sh: "bash", bash: "bash", ps1: "powershell", sql: "sql", yaml: "yaml", yml: "yaml", toml: "toml", json: "json", jsonl: "json", xml: "xml", html: "html", htm: "html", css: "css", md: "markdown", markdown: "markdown", csv: "csv", tsv: "tsv" };
export function fenceBlock(name, content) {
    let longest = 0;
    for (const run of String(content).match(/`+/g) ?? []) longest = Math.max(longest, run.length);
    const fence = "`".repeat(Math.max(3, longest + 1)), language = FENCE_LANGUAGES[extensionOf(name)] ?? "";
    return `File: ${name}\n${fence}${language}\n${String(content).replace(/\n$/, "")}\n${fence}`;
}

/** the user's message as the model reads it: the typed text, then one fenced block per file (a truncated file says so in its block) */
export function composeUserText(text, files = []) {
    const blocks = files.filter((f) => f.text !== undefined).map((f) => fenceBlock(f.name, f.text) + (f.note ? `\n(${f.note})` : ""));
    return [text, ...blocks].filter((part) => part !== undefined && part !== "").join("\n\n");
}

/** the longest start of `text` whose token count is at most `max` (binary search on the length; count(text) is the tokenizer) */
export function truncateToTokens(text, max, count) {
    const whole = count(text);
    if (whole <= max) return { text, tokens: whole, truncated: false };
    if (max <= 0) return { text: "", tokens: 0, truncated: true };
    let low = 0, high = text.length, best = 0;
    while (low <= high) {
        const mid = (low + high) >> 1;
        if (count(text.slice(0, mid)) <= max) { best = mid; low = mid + 1; } else high = mid - 1;
    }
    let cut = text.slice(0, best);
    const lastBreak = Math.max(cut.lastIndexOf("\n"), cut.lastIndexOf(" "));
    if (lastBreak > best * 0.9) cut = cut.slice(0, lastBreak);   // do not end in the middle of a word when that costs little
    return { text: cut, tokens: count(cut), truncated: true };
}

/** "1-3, 5" -> [1, 2, 3, 5] inside 1..total, at most `max` pages (the first ones); null for an empty or unreadable spec */
export function parsePageRange(spec, total, max = MAX_PDF_PAGES) {
    const pages = [];
    for (const part of String(spec ?? "").split(/[,;\s]+/).filter(Boolean)) {
        const m = /^(\d+)(?:-(\d+))?$/.exec(part);
        if (!m) return null;
        const a = +m[1], b = m[2] === undefined ? a : +m[2];
        if (a < 1 || b < a) return null;
        for (let p = a; p <= Math.min(b, total); p++) if (!pages.includes(p)) pages.push(p);
    }
    return pages.length ? pages.slice(0, max) : null;
}

export function rejection(kind, { vision = false, video = false } = {}) {
    if (kind === "video") return video ? null : "This model cannot read videos yet — Qwen3.5 can.";
    if (kind === "audio") return "This model cannot read audio.";
    if (kind === "image" && !vision) return "This model cannot read pictures. Pick a model with the image tag.";
    if (kind === "unknown") return "This kind of file is not supported. Text files, PDFs and (for some models) pictures work.";
    return null;
}

export function problemText(problem, { name = "this file", size = 0 } = {}) {
    switch (problem) {
        case "too-large": return `${name} is too large (${formatSize(size)}). A text file can be up to ${formatSize(MAX_TEXT_BYTES)}.`;
        case "binary": return `${name} looks like a binary file, not text, so it cannot be read.`;
        case "unreadable": return `${name} could not be read.`;
        case "empty": return `${name} is empty.`;
        case "pdf-empty": return `${name} has no pages.`;
        case "pdf-unreadable": return `${name} could not be opened as a PDF.`;
        default: return `${name} could not be attached.`;
    }
}

export function formatSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}
