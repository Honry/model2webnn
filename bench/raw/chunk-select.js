// The "Prefill chunks" control of the chat page as pure logic (no DOM, unit-tested): the sizes a package offers for the selected max length are chips, one or several can be selected (at least one stays),
// the selection is kept in the hidden #chunkSizesInput as a comma list and the largest selected size is the hidden #chunkSizeSelect value. The runtime plans every prompt with the selected set (the cheapest mix).
//
//   parseSizes("64, 256")                       -> [64, 256]
//   currentSelection(text, available, single)   the sizes of the text that the package has; none left -> [single] (the single chunk size), else the smallest available
//   toggleSize(selection, size, available)      the selection after a click: a size is added or removed, the last one cannot be removed
//   sizesText([256, 64])                        "64,256" (sorted, the value of the hidden input)
//   sameSet(a, b)  /  chunksSummary(selection, defaults)    "" when it is the default, else "chunks 64+256"
//   ignoredSizes(asked, available)              the sizes a URL asked for that the package has no graphs for
export const parseSizes = (text) => [...new Set(String(text ?? "").split(/[\s,]+/).map(Number).filter((size) => size > 0))].sort((a, b) => a - b);
export const sizesText = (selection) => [...selection].sort((a, b) => a - b).join(",");
export function currentSelection(text, available, single) {
    const have = parseSizes(text).filter((size) => available.includes(size));
    if (have.length) return have;
    if (available.includes(+single)) return [+single];
    return available.length ? [Math.min(...available)] : [];
}
export function toggleSize(selection, size, available) {
    if (!available.includes(size)) return selection;
    if (selection.includes(size)) return selection.length > 1 ? selection.filter((s) => s !== size) : selection;   // at least one stays
    return [...selection, size].sort((a, b) => a - b);
}
export const sameSet = (a, b) => a.length === b.length && [...a].sort((x, y) => x - y).every((size, i) => size === [...b].sort((x, y) => x - y)[i]);
export const chunksSummary = (selection, defaults) => (selection.length && !sameSet(selection, defaults) ? `chunks ${[...selection].sort((a, b) => a - b).join("+")}` : "");
export const ignoredSizes = (asked, available) => [...new Set(asked.filter((size) => size > 0 && !available.includes(size)))].sort((a, b) => a - b);
