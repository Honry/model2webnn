// Which pills of the stat row fit on ONE line (no DOM, so it is unit-tested): every pill has a width and a priority (0 = never hidden, 1 = most important, then 2, 3 ...). When they do not all fit, the pills of the
// highest priority numbers are hidden first and collected into one "+N" overflow pill (its width is reserved). Priority is strict: a pill is shown only if every pill of a better priority is shown (so a narrow
// low-priority pill never appears while a wider important one is hidden); the pills with priority 0 (the warnings) always stay, even when that is wider than the row.
//
//   fitPills(items, available, { gap, overflowWidth }) -> { visible: [ids in the original order], overflow: [ids in the original order] }
//     items: [{ id, width, priority }]       available: the width of the line (px)       gap: space between pills       overflowWidth: the width of the "+N" pill
/** the priority of a pill from its data-priority text: 0 is a real priority (never hidden), a missing or unreadable one is 9 (the least important) */
export function priorityFrom(raw) {
    const n = raw === undefined || raw === null || String(raw).trim() === "" ? NaN : Number(raw);
    return Number.isFinite(n) ? n : 9;
}

export function fitPills(items, available, { gap = 6, overflowWidth = 44 } = {}) {
    const total = (list) => list.reduce((sum, item, k) => sum + item.width + (k ? gap : 0), 0);
    if (total(items) <= available) return { visible: items.map((item) => item.id), overflow: [] };
    const keep = new Set(items.filter((item) => item.priority === 0).map((item) => item.id));
    let used = keep.size ? total(items.filter((item) => keep.has(item.id))) : 0;
    used += (used ? gap : 0) + overflowWidth;   // the "+N" pill is there as soon as something is hidden
    const order = items.map((item, index) => ({ ...item, index })).filter((item) => item.priority !== 0).sort((a, b) => a.priority - b.priority || a.index - b.index);
    for (const item of order) {
        if (used + gap + item.width > available) break;
        keep.add(item.id); used += gap + item.width;
    }
    return { visible: items.filter((item) => keep.has(item.id)).map((item) => item.id), overflow: items.filter((item) => !keep.has(item.id)).map((item) => item.id) };
}
