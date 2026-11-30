// A row of pills on ONE line of fixed height: the pills that do not fit are hidden by priority and counted in a "+N" pill (pill-fit.js decides, this file measures and applies). The row never wraps and never
// scrolls; it re-lays out when it is resized, when a pill changes (text, level, hidden) and when the fonts or the theme change.
//
//   const pills = createPillRow(row, { more, trailing, onOverflow })
//     row:       the container (display: flex, no wrap); its pills are the elements with data-priority="N" (0 = never hidden, 1 = most important); a pill with data-level warn / full counts as 0
//     more:      the "+N" element (hidden while everything fits; its tooltip lists the hidden pills)
//     trailing:  an element at the end of the row that is always there (the Details button): its width is kept free
//     onOverflow(hiddenElements)   called after every layout (the Details popover shows the hidden numbers)
//   pills.layout()   lay out now (also done by itself)
import { fitPills, priorityFrom } from "./pill-fit.js?v=2";

export function createPillRow(row, { more = null, trailing = null, onOverflow = () => {}, gap = 6 } = {}) {
    let frame = 0;
    const watch = { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ["hidden", "data-level", "data-pending"] };
    const observer = new MutationObserver(() => schedule());
    const priorityOf = (el) => (el.matches("[data-level=warn], [data-level=full], .full") ? 0 : priorityFrom(el.dataset.priority));   // data-priority="0" is never hidden
    const label = (el) => el.textContent.replace(/\s+/g, " ").trim();
    function layout() {
        frame = 0; observer.disconnect();   // the layout changes the row itself ("+N", the pill-off class): do not watch it meanwhile
        const all = [...row.querySelectorAll("[data-priority]")];
        for (const el of all) el.classList.remove("pill-off");   // measure everything in its natural size first
        if (more) more.hidden = true;
        const items = all.filter((el) => el.getBoundingClientRect().width > 0).map((el, index) => ({ id: String(index), el, width: el.getBoundingClientRect().width, priority: priorityOf(el) }));
        const available = row.clientWidth - (trailing && !trailing.hidden ? trailing.getBoundingClientRect().width + gap : 0);
        if (more) { more.hidden = false; more.textContent = "+99"; }   // measure the "+N" pill with two digits at most
        const overflowWidth = more ? more.getBoundingClientRect().width : 0;
        if (more) more.hidden = true;
        const { overflow } = fitPills(items, available, { gap, overflowWidth });
        const hidden = items.filter((item) => overflow.includes(item.id)).map((item) => item.el);
        for (const el of hidden) el.classList.add("pill-off");
        if (more) {
            more.hidden = !hidden.length;
            if (hidden.length) { more.textContent = `+${hidden.length}`; more.dataset.tip = `More numbers:\n${hidden.map(label).join("\n")}`; }
        }
        onOverflow(hidden);
        observer.observe(row, watch);
    }
    const schedule = () => { if (!frame) frame = requestAnimationFrame(layout); };
    new ResizeObserver(schedule).observe(row);
    observer.observe(row, watch);
    new MutationObserver(schedule).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    document.fonts?.ready.then(schedule);
    schedule();
    return { layout, schedule };
}
