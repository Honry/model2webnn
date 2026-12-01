// Chip groups for the <select> elements of chat.html. The page's scripts keep reading select.value, listening to "change" and filling the options (chat-package.js refills them whenever the max length
// changes); the select stays in the DOM, hidden, as the source of truth. chipGroup() draws a group of buttons next to it and keeps both in sync in BOTH directions: a click sets the value and fires "change",
// a script that sets .value, adds / replaces options or toggles .disabled is seen (value setter + MutationObserver).
//
//   chipGroup(select, { variant: "chips" | "segmented" | "rows", format(option) -> { main, sub?, tags?, title?, tip? } | null, label, multi })   a disabled <option> is drawn dimmed and ignores clicks
//     chips: wrapping buttons   segmented: one joined control   rows: a vertical list (the model list), optgroups become small headings
//     multi: { input }  several chips can be selected (the options are the sizes on offer, at least one stays selected): the selection is the comma list in the hidden `input`, the largest selected size is the select's value
//            (chunk-select.js has the rules); returns { render, selection() }
const el = (tag, className, text) => { const node = document.createElement(tag); if (className) node.className = className; if (text !== undefined) node.textContent = text; return node; };
import { currentSelection, toggleSize, sizesText } from "./chunk-select.js?v=1";
const valueSetter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value");
const inputValueSetter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");

/** the capability tags of a model: an icon (from the sprite of chat.html) and the words of its tooltip */
const TAG_ICONS = { text: ["lines", "Text"], image: ["image", "Understands pictures"], camera: ["camera", "Camera input (snapshot and live view)"], "built-in": ["box", "Built-in graphs: every option is available"] };

/** a default text for an option: the part before " (" is the label, the rest (and "(recommended)") is explanation */
export const defaultFormat = (option) => {
    if (option.value === "" && !option.textContent.trim()) return null;
    const text = option.textContent.trim(), [main, ...rest] = text.split(/\s+\(/);
    const star = /recommended/.test(text);
    return { main: main.replace(/\s+tokens$/, ""), tags: star ? ["recommended"] : [], title: rest.length ? text : "" };
};

export function chipGroup(select, { variant = "chips", format = defaultFormat, label = "", multi = null } = {}) {
    const group = el("div", `cg cg-${variant}${multi ? " cg-multi" : ""}`);
    group.setAttribute("role", multi ? "group" : "radiogroup"); if (label) group.setAttribute("aria-label", label);
    const available = () => [...select.options].filter((option) => !option.disabled).map((option) => +option.value);
    const selection = () => (multi ? currentSelection(multi.input.value, available(), select.value) : []);
    select.after(group);
    let pending = false;
    const render = () => {
        pending = false;
        group.replaceChildren();
        let heading = null;
        const chosen = selection();
        if (multi && chosen.length && select.value !== String(Math.max(...chosen))) valueSetter.set.call(select, String(Math.max(...chosen)));   // the single chunk size follows the selection (no event)
        for (const option of select.options) {
            const parent = option.parentElement;
            if (variant === "rows" && parent.tagName === "OPTGROUP" && parent !== heading) { heading = parent; group.append(el("div", "cg-heading", parent.label)); }
            const shown = format(option);
            if (!shown) continue;
            const button = el("button", "cg-item"); button.type = "button"; button.setAttribute("role", multi ? "checkbox" : "radio");
            const on = multi ? chosen.includes(+option.value) : option.value === select.value;
            button.classList.toggle("on", on); button.setAttribute("aria-checked", String(on));
            if (variant === "rows") button.append(el("span", "cg-dot"));
            const text = el("span", "cg-text"); text.append(el("span", "cg-main", shown.main));
            if (shown.sub) text.append(el("span", "cg-sub", shown.sub));
            button.append(text);
            for (const tag of shown.tags ?? []) {
                const chip = el("span", `cg-tag${tag === "recommended" ? " star" : ""}`), icon = TAG_ICONS[tag];
                if (icon) {   // a capability tag is an icon only; its words are the tooltip
                    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), use = document.createElementNS("http://www.w3.org/2000/svg", "use"); svg.setAttribute("class", "ic"); use.setAttribute("href", `#i-${icon[0]}`); svg.append(use);
                    chip.classList.add("icon"); chip.append(svg); chip.dataset.tip = icon[1]; chip.setAttribute("role", "img"); chip.setAttribute("aria-label", icon[1]);
                } else chip.append(tag === "recommended" ? "★" : tag);
                button.append(chip);
            }
            if (shown.title) button.title = shown.title;
            if (shown.tip) button.dataset.tip = shown.tip;   // the shared tooltip of the page (data-tip: several lines, the technical one last)
            button.disabled = select.disabled;
            if (option.disabled) { button.classList.add("dim"); button.setAttribute("aria-disabled", "true"); }   // dimmed (it keeps its tooltip, a click does nothing)
            button.onclick = multi ? () => {
                if (select.disabled || option.disabled) return;
                const next = toggleSize(chosen, +option.value, available());
                if (next === chosen || next.length === chosen.length && next.every((size, i) => size === chosen[i])) return;   // the last chip cannot be switched off
                inputValueSetter.set.call(multi.input, sizesText(next)); valueSetter.set.call(select, String(Math.max(...next)));
                multi.input.dispatchEvent(new Event("change", { bubbles: true })); render();
            } : () => { if (select.disabled || option.disabled || select.value === option.value) return; valueSetter.set.call(select, option.value); select.dispatchEvent(new Event("change", { bubbles: true })); render(); };
            group.append(button);
        }
        group.classList.toggle("disabled", select.disabled);
        if (select.dataset.tip) group.dataset.tip = select.dataset.tip; else delete group.dataset.tip;   // a tip on the select is the tip of its group
    };
    const schedule = () => { if (!pending) { pending = true; queueMicrotask(render); } };
    new MutationObserver(schedule).observe(select, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ["disabled", "label", "data-memory", "title", "data-tip"] });
    Object.defineProperty(select, "value", { configurable: true, get() { return valueSetter.get.call(this); }, set(next) { valueSetter.set.call(this, next); schedule(); } });
    select.addEventListener("change", schedule);
    if (multi) Object.defineProperty(multi.input, "value", { configurable: true, get() { return inputValueSetter.get.call(this); }, set(next) { inputValueSetter.set.call(this, next); schedule(); } });   // a script that sets the list is seen
    render();
    return { render, selection };
}

// formats of the selects of the page
export const formats = {
    /** "1024 tokens  (KV cache 64 MB)" -> 1024 and the memory this length is expected to need (data-memory, else the KV size) */
    maxLength: (option) => { const m = /^(\d+)\s*tokens\s*\(KV cache (\d+) MB\)/.exec(option.textContent.trim()); return m ? { main: m[1], sub: option.dataset.memory || `${m[2]} MB`, title: option.title || option.textContent.trim() } : defaultFormat(option); },
    /** "qwen: Qwen3.5-4B · text + image" -> a name and its tags */
    model: (option) => {   // "Qwen3.5-4B · text · image · camera": the name, then capability tags (icons); anything else after them (a package id of an experiment) is only in the tooltip
        const [name, ...parts] = option.textContent.trim().split(/\s+·\s+/), tags = parts.filter((part) => part in TAG_ICONS), extra = parts.filter((part) => !(part in TAG_ICONS));
        if (option.value === "js") return { main: "Qwen3-4B", tags: ["built-in", "text"], tip: "The hand-written Qwen3-4B graphs (dev baseline, only with dev=1)" };
        return { main: name, tags, tip: [name, ...extra].join("\n") };
    },
};
