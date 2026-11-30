// The words for the image Detail control (Low / Auto / High): what a level means for the picture and what it costs, with the REAL numbers of the loaded package (no DOM, so it is unit-tested).
// The numbers come from the same rule the runtime uses to give a picture its grid (chooseGrid in src/runtime/protocol.ts: the patch budget of a level, the closest preset of the package, tokens = patches / merge^2);
// the page passes that function in, so the hints can never disagree with what is actually built.
//
//   detailHints({ presets, patch, merge, budgets, choose, picture })  -> { group, options: { low, auto, high }, tokens }
//        presets: [[rows, cols], ...] the grids the package has    budgets: { low, auto, high } patches (DETAIL_PATCHES)    choose(presets, width, height, patch, level) -> [rows, cols]
//        picture: { width, height } of the attached picture, or null (then the typical ranges are shown)    tokens: { low, auto, high } for that picture (null without a picture)
//   detailLabel(level) / detailChipText(image)    "High" / "High · 252 tokens" for the chip of an attached picture
export const DETAIL_LEVELS = ["low", "auto", "high"];
const LABEL = { low: "Low", auto: "Auto", high: "High" };
const MEANING = {
    low: "Smallest size and fastest: fine for objects, colors and scenes, bad for small text.",
    auto: "Balanced: the picture is resized to a size that matches its shape.",
    high: "Largest size: slower (more image tokens to encode and read) and it uses more of the context. Use it for screenshots, documents and small text.",
};
export const detailLabel = (level) => LABEL[level] ?? String(level);
export const detailChipText = (image) => `${detailLabel(image.detail)} · ${image.tokens} tokens`;

const patchesOf = (grid) => grid[0] * grid[1];

export function detailHints({ presets, patch, merge, budgets, choose, picture = null }) {
    const tokensOf = (grid) => patchesOf(grid) / (merge * merge);
    const technical = (grid) => `Technical: grid of ${patch}x${patch} px patches${grid ? ` (${grid[0]}x${grid[1]})` : ""}, merged ${merge}x${merge} into tokens; a new grid is compiled on first use (a few seconds).`;
    const options = {}, tokens = picture ? {} : null, grids = {};
    for (const level of DETAIL_LEVELS) {
        if (picture) {
            const grid = choose(presets, picture.width, picture.height, patch, level);
            grids[level] = grid; tokens[level] = tokensOf(grid);
            const below = DETAIL_LEVELS[DETAIL_LEVELS.indexOf(level) - 1], same = below && tokens[below] === tokens[level];   // a small picture is not upscaled: a higher level can give the same grid
            options[level] = `${LABEL[level]} for this picture: ${grid[0]}x${grid[1]} patches = ${tokens[level]} image tokens (${grid[1] * patch}x${grid[0] * patch} px). ${same ? `The picture is small: no more tokens than ${LABEL[below]}. ` : ""}${MEANING[level]}\n${technical(grid)}`;
        } else {
            const fit = presets.filter((grid) => patchesOf(grid) <= budgets[level]), biggest = (fit.length ? fit : [presets.slice().sort((a, b) => patchesOf(a) - patchesOf(b))[0]]).reduce((a, b) => (patchesOf(b) > patchesOf(a) ? b : a));
            options[level] = `${LABEL[level]}: up to ${tokensOf(biggest)} image tokens (a smaller picture gets fewer). ${MEANING[level]}\n${technical(null)}`;
        }
    }
    const summary = picture ? `This picture: ${DETAIL_LEVELS.map((level) => `${LABEL[level]} ${tokens[level]}`).join(" · ")} tokens.`
        : `Typical: ${DETAIL_LEVELS.map((level) => `${LABEL[level]} up to ${/up to (\d+)/.exec(options[level])[1]}`).join(" · ")} tokens.`;
    const group = `Detail: how many image tokens the picture is turned into, i.e. the resolution of what the model sees. Higher reads small text better, but is slower and uses more of the context.\n${summary}\n${technical(null)}`;
    return { group, options, tokens };
}
