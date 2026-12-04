// The lm_head table as a graph INPUT instead of constants: a SPIKE with random weights (timing + equality of numbers), nothing of the runtime. The graphs come from python/tools/lm_head_mode_bench_graphs.py
// (bench/packages/lmhead-mode-bench/, manifest lmheadmode.json): per model the lm_head of 1 row (the decode graph) and of 8 rows (the verify graph of speculative decoding), each in two forms:
//   constant  the output table (int8 weight + f16 scale per row; the real parts split of Gemma 4 / Qwen3.5) is baked into the graph: today's decode lm_head and today's SECOND copy in the verify lm_head
//   input     the same table blocks (same names, same split) are graph inputs: ONE set of device tensors can be bound to the 1-row AND the 8-row graph (one copy instead of two, nothing for the compiler to embed)
// Questions: Q1 is the input form as fast as the constant one (1 row, 8 rows, parts split)? Q2 build time constant vs input. Q3 do the logits equal? Q4 can ONE set of tensors be bound to both graphs in the same page,
// and do both read the same data?
// What it does, per model (ONE model at a time: graphs and tables are big; everything is destroyed before the next model, the output says so):
//   1. generates the table in memory (deterministic; int8 weights from a random pool, a different f16 scale per table row so that no two rows tie) and writes it ONCE into device tensors (the shared set)
//   2. builds the input graphs (1 and 8 rows); then, one rows value at a time: builds the constant graph, CHECKs the logits of the base rows (input vs constant: cosine, max|d|, argmax per row; the 8-row graphs also against
//      the 1-row graphs, and the 8-row input graph against the 1-row input graph = same tensors, both graphs read the same data), times constant and input interleaved (median / best ms per dispatch of a chain of N
//      dispatches, one readback at the end; the single dispatch with the readback of ALL logits; the host argmax of every row), destroys the constant graph
//   3. the SHARED checks on the one tensor set: the 1-row and the 8-row graph alternate in one chain (time per pair against the two graphs alone), the logits afterwards are unchanged, the scale of table part 0 is
//      rewritten ONCE and both graphs see the new data (and only the rows of that part change), and restored
//   4. SAVING (one table copy, MiB), VERDICT: GO when the input form builds, every CHECK passes, the shared checks pass and the input form is not slower than the constant one by more than 5 % (median chained, 1 row and 8 rows)
// A graph that does not build is reported as BUILD FAILED <message> and the rest goes on.
// PARTS variants (Qwen3-like: Qwen3, Aion; the manifest models `<package>@parts<n>`, e.g. models=qwen3-4b-pkg-i8@parts4,aion-2.3b-i8@parts4): the question is whether splitting the ONE table block (150k to 200k rows, a 1.5 GB
//   dequantized intermediate) into n row blocks, each its own dequantize + gemm as Gemma 4 / Qwen3.5 do, makes the input form as fast as the constant form. Three forms per rows value: `base` = today's single-part constant
//   graph (the baseline of the verdict), `constant` = the parts graph with the table baked, `input` = the parts graph with the table blocks as inputs. The table is generated ONCE as the single table (the base graph's tensors) and the parts
//   are row blocks cut out of it (no extra copy), so every form holds the same numbers: CHECK lines input vs base (equal logits to today's graph) and parts constant vs base; the R line gives input / base (the verdict) and
//   input / parts constant; GO = the same rule against the single-part constant baseline (builds, equal, shared tensors, input <= slow x base for 1 and 8 rows). `pconst=0` skips the parts constant graph (less memory, no parts-constant column).
// URL: lmheadmode.html?dir=../packages/lmhead-mode-bench/&device=npu&models=qwen3-4b-pkg-i8
//   dir      the directory with lmheadmode.json + graphs/ (default ../packages/lmhead-mode-bench/)
//   device   npu | gpu | cpu (default npu)
//   models   comma list of the model (package) names of the manifest, or all (default: every model whose name does not start with tiny and is not a @parts variant; the tiny golden packages are the smoke test: models=tiny-package, models=tiny-package@parts2)
//   rows     row counts to measure (default 1,8: the manifest has these; the shared checks need both)
//   chain    dispatches per timed chain (default 8)      rounds  timed rounds per graph, interleaved (default 9)
//   check    1 (default) | 0: the equality checks      shared  1 (default) | 0: the shared-tensor checks
//   slow     the allowed ratio input / constant (default 1.05; for the parts variants: input / the single-part constant)
//   pconst   1 (default) | 0: parts variants only, whether the parts graph with the table baked is also built and timed
import { loadGraph } from "../../lib/runtime/index.js";

const query = new URLSearchParams(location.search);
const param = (name, fallback) => query.get(name) ?? fallback;
const list = (name, fallback) => { const v = param(name, fallback); return v === "none" || v === "" ? [] : v.split(",").map(Number); };
const dir = new URL(param("dir", "../packages/lmhead-mode-bench/"), location.href).href, deviceType = param("device", "npu");
const modelsParam = param("models", ""), rowsWanted = list("rows", "1,8").sort((a, b) => a - b);
const chain = +param("chain", 8), rounds = +param("rounds", 9), slowLimit = +param("slow", 1.05), check = param("check", "1") === "1", sharedCheck = param("shared", "1") === "1", partsConstant = param("pconst", "1") === "1";
const byId = (id) => document.getElementById(id);
const start = performance.now();
const log = (message) => { byId("out").textContent += `[${((performance.now() - start) / 1000).toFixed(1).padStart(6)} s] ${message}\n`; console.log(message); fetch("/log", { method: "POST", body: JSON.stringify({ experiment: "lmheadmode", message }) }).catch(() => {}); };
const count = (shape) => shape.reduce((a, b) => a * b, 1);
const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
const fmt = (x, d = 2) => (x === undefined || x === null || Number.isNaN(x) ? "n/a" : x.toFixed(d));
const mib = (bytes) => (bytes / 2 ** 20).toFixed(1);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const GOOD = 0.999;   // cosine of a row of the input form against the constant form below which the check says MISMATCH (the same weights, the same graph: only the compiler's treatment of the table may differ)
const NEAR_TIE = 0.02;   // a different argmax counts as a near tie when the reference logit of the chosen index is this close to the reference maximum

// ---- deterministic data
let state = 0x9e3779b9;
const rand = () => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return (state >>> 0) / 4294967296; };
const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
const gaussHalf = (n, scale) => { const a = new Float16Array(n); for (let i = 0; i < n; i++) a[i] = gauss() * scale; return a; };
let poolSeed = 12345;
const pool = new Uint8Array(8 << 20);
for (let i = 0; i < pool.length; i++) { poolSeed ^= poolSeed << 13; poolSeed ^= poolSeed >>> 17; poolSeed ^= poolSeed << 5; pool[i] = poolSeed & 255; }
/** n bytes from the random pool, starting at `offset` (a different offset per table part) */
function randomBytes(n, offset) {
    const out = new Uint8Array(n);
    for (let o = 0, p = offset % pool.length; o < n;) { const len = Math.min(pool.length - p, n - o); out.set(pool.subarray(p, p + len), o); o += len; p = 0; }
    return out;
}
/** the table of a model, in the tensors of the manifest: { data: name -> Uint8Array view (the bytes of the external constant / the device tensor), scale: name -> Float16Array } */
function makeTable(m) {
    if (!m.base_table) return makeTensors(m.table.tensors);
    // parts variant: the SINGLE table (today's single-part tensors) is generated and the parts are row blocks cut out of it (views, no copy), so the baseline graph and the parts graphs hold the same numbers
    const full = makeTensors(m.base_table.tensors), data = { ...full.data }, scale = { ...full.scale };
    for (const t of m.table.tensors) {
        const source = m.base_table.tensors.find((b) => b.kind === t.kind), rowBytes = count(t.shape.slice(1)), first = t.row_start, n = t.shape[0];
        if (t.kind === "scale") { scale[t.name] = full.scale[source.name].subarray(first, first + n); data[t.name] = new Uint8Array(scale[t.name].buffer, scale[t.name].byteOffset, scale[t.name].byteLength); }
        else data[t.name] = full.data[source.name].subarray(first * rowBytes, (first + n) * rowBytes);
    }
    return { data, scale };
}
function makeTensors(tensors) {
    const data = {}, scale = {};
    for (const t of tensors) {
        const n = count(t.shape);
        if (t.kind === "weight") data[t.name] = randomBytes(n, t.part * 1000003);
        else if (t.kind === "scale") {   // 0.001 .. 0.004, a different value per table row (0 / NaN would make the device slower)
            const f = new Float16Array(n);
            for (let i = 0; i < n; i++) f[i] = 0.001 + 0.003 * ((Math.imul(t.row_start + i + 1, 2654435761) >>> 0) / 4294967296);
            scale[t.name] = f; data[t.name] = new Uint8Array(f.buffer);
        } else data[t.name] = new Uint8Array(n).fill(128);   // the zero point of a uint8 table
    }
    return { data, scale };
}

const cosine = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / Math.sqrt(x * y); };
const maxDiff = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const finite = (a) => { for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i])) return false; return true; };
const argmax = (a, from, to) => { let best = from, bestValue = -Infinity; for (let i = from; i < to; i++) if (a[i] > bestValue) { bestValue = a[i]; best = i; } return best - from; };
/** row `got` against row `ref` (Float16Array rows of V logits): cosine, max|d|, argmax (same | near tie | DIFFERENT) */
function compare(ref, got) {
    const a = argmax(ref, 0, ref.length), b = argmax(got, 0, got.length), cos = cosine(ref, got), maxd = maxDiff(ref, got), fin = finite(got);
    const same = a === b, nearTie = !same && ref[b] >= ref[a] - NEAR_TIE;
    return { cos, maxd, same, nearTie, finite: fin, ok: fin && cos >= GOOD && (same || nearTie), text: `cos ${cos.toFixed(5)} max|d| ${maxd.toFixed(4)} argmax ${same ? "same" : nearTie ? "near tie" : "DIFFERENT"}${fin ? "" : " NOT FINITE"}` };
}
const destroyAll = (items) => items.forEach((t) => t?.destroy?.());

// ---- one graph of a model
async function buildForm(ctx, m, mode, rows, host) {
    const entry = m.graphs[`C${rows}/${mode}`], label = `${m.package} C=${rows} ${mode === "base" ? "single-part constant" : m.base_table && mode === "constant" ? "parts constant" : m.base_table ? "parts input" : mode}`;
    const doc = await (await fetch(new URL(entry.file, dir))).json();
    const t0 = performance.now();
    let graph;
    try {
        const builder = new MLGraphBuilder(ctx);
        const { outputs } = loadGraph(builder, doc, mode !== "input" ? (c) => { const d = host.data[c.external]; if (!d) throw new Error(`no table data for the external '${c.external}'`); return d; } : undefined);
        graph = await builder.build(outputs);
    } catch (error) { log(`${label}: BUILD FAILED ${error?.message || error}`); return null; }
    const buildMs = performance.now() - t0;
    log(`${label}: built in ${(buildMs / 1000).toFixed(1)} s (${doc.nodes.length} nodes, ${doc.constants.filter((c) => c.external).length} baked table constants, ${doc.inputs.filter((i) => i.role === "weight").length} table inputs)`);
    const logits = await ctx.createTensor({ dataType: "float16", shape: [1, rows, m.vocab], readable: true });
    return { mode, rows, graph, logits, sink: new Float16Array(rows * m.vocab), buildMs, label };
}

async function runModel(ctx, name, m, summary) {
    const E = m.hidden, V = m.vocab, tableBytes = m.table.bytes, rowsList = rowsWanted.filter((r) => m.graphs[`C${r}/constant`] && m.graphs[`C${r}/input`]);
    const v = { builds: true, checks: true, shared: true, speed: true, notes: [] }, stats = {}, sharedStats = {};
    const fail = (key, note) => { v[key] = false; v.notes.push(note); };
    summary[name] = { stats, shared: sharedStats, tableMiB: +mib(tableBytes), verdict: null };
    log(`MODEL ${name}: ${m.builder}, hidden ${E}, vocab ${V}, ${m.lm_head_format}, compute ${m.compute}, ${m.parts} table part(s) of ${m.block_rows} rows, ${m.table.tensors.length} table tensors, table ${mib(tableBytes)} MiB, softcap ${m.softcap || "none"}, rows ${rowsList.join(",")}${m.base_table ? ` | PARTS variant of ${m.source_package}: the table split into ${m.parts} row blocks (rows per part ${(m.block_rows_list || []).join("/")}); baseline = the single-part constant graph of today (1 table block of ${V} rows, ${m.base_table.tensors.length} tensors)` : ""}`);
    // 1. the table, in memory and ONCE in device tensors (the shared set)
    const host = makeTable(m), device = {}, inputs = {}, hidden = {}, hiddenAll = gaussHalf(Math.max(8, ...rowsList) * E, 0.5);
    const constRef = {}, inputRef = {}, baseRef = {};
    const all = [];   // everything that must be destroyed before the next model
    const readLogits = async (f) => { await ctx.readTensor(f.logits, f.sink); return f.sink; };
    const dispatchForm = (f) => ctx.dispatch(f.graph, f.mode === "input" ? { final_hidden_states: hidden[f.rows], ...device } : { final_hidden_states: hidden[f.rows] }, { logits: f.logits });
    const logitsOf = async (f, data) => { ctx.writeTensor(hidden[f.rows], data); dispatchForm(f); return readLogits(f); };
    const rowData = (first, n) => hiddenAll.slice(first * E, (first + n) * E);
    try {
        const t0 = performance.now();
        for (const t of m.table.tensors) { device[t.name] = await ctx.createTensor({ dataType: t.dtype, shape: t.shape, writable: true }); all.push(device[t.name]); ctx.writeTensor(device[t.name], host.data[t.name]); }
        log(`${name}: the table written ONCE into ${m.table.tensors.length} device tensors (${mib(tableBytes)} MiB, ${((performance.now() - t0) / 1000).toFixed(1)} s); host copy ${mib(tableBytes)} MiB for the constant graphs`);
    } catch (error) { log(`${name}: TABLE TENSORS FAILED ${error?.message || error}`); fail("builds", "the table tensors could not be created"); }
    if (v.builds) {
        for (const rows of rowsList) { hidden[rows] = await ctx.createTensor({ dataType: "float16", shape: [1, rows, E], writable: true }); all.push(hidden[rows]); }
        // 2. the input graphs (nothing baked: cheap), then the constant graphs one at a time
        for (const rows of rowsList) {
            inputs[rows] = await buildForm(ctx, m, "input", rows, host);
            if (inputs[rows]) all.push(inputs[rows].graph, inputs[rows].logits); else fail("builds", `the input graph of ${rows} rows does not build`);
        }
        for (const rows of rowsList) {
            try { await rowsStep(rows); } catch (error) { log(`${name} C=${rows}: RUN FAILED ${error?.message || error}`); fail("builds", `C=${rows} failed to run: ${error?.message || error}`); }
        }
        if (sharedCheck && inputs[1] && rowsList.length > 1 && inputs[Math.max(...rowsList)]) {
            try { await sharedStep(); } catch (error) { log(`${name}: SHARED RUN FAILED ${error?.message || error}`); fail("shared", `the shared run failed: ${error?.message || error}`); }
        } else if (sharedCheck) { log(`${name}: shared checks skipped (they need the input graphs of 1 and ${rowsList.length > 1 ? Math.max(...rowsList) : "more"} rows)`); fail("shared", "shared checks could not run"); }
    }
    async function rowsStep(rows) {
        const input = inputs[rows], cons = m.base_table && !partsConstant ? null : await buildForm(ctx, m, "constant", rows, host);
        if (cons) all.push(cons.graph, cons.logits);
        const base = m.graphs[`C${rows}/base`] ? await buildForm(ctx, m, "base", rows, host) : null;   // parts variants: the single-part constant graph of today
        if (base) all.push(base.graph, base.logits);
        else if (m.graphs[`C${rows}/base`]) log(`${name} C=${rows}: the single-part constant baseline did not build, the ratio is taken against the parts constant graph`);
        if (input && cons && check) {
            const rowsReport = [], errors = [];
            if (rows === 1) {   // the reference: the logits of every base row from both forms
                constRef[1] = []; inputRef[1] = [];
                for (let i = 0; i < 8; i++) { constRef[1].push((await logitsOf(cons, rowData(i, 1))).slice()); inputRef[1].push((await logitsOf(input, rowData(i, 1))).slice()); }
                let worst = 1;
                for (let i = 0; i < 8; i++) { const c = compare(constRef[1][i], inputRef[1][i]); worst = Math.min(worst, c.cos); if (!c.ok) errors.push(i); rowsReport.push(`row ${i} ${c.text}`); }
                log(`CHECK ${name} C=1 input vs constant, base rows 0..7: ${errors.length ? "MISMATCH" : "OK"} (worst cosine ${worst.toFixed(5)}) | ${rowsReport.join(" | ")}`);
            } else {
                const got = { constant: (await logitsOf(cons, rowData(0, rows))).slice(), input: (await logitsOf(input, rowData(0, rows))).slice() }, row = (a, i) => a.subarray(i * V, (i + 1) * V);
                let worst = 1;
                for (let i = 0; i < rows; i++) { const c = compare(row(got.constant, i), row(got.input, i)); worst = Math.min(worst, c.cos); if (!c.ok) errors.push(i); rowsReport.push(`row ${i} ${c.text}`); }
                log(`CHECK ${name} C=${rows} input vs constant, rows 0..${rows - 1}: ${errors.length ? "MISMATCH" : "OK"} (worst cosine ${worst.toFixed(5)}) | ${rowsReport.join(" | ")}`);
                if (constRef[1]) {   // info: the constant graph of 8 rows against the constant graph of 1 row (the same table, two compiles)
                    const info = []; let w = 1;
                    for (let i = 0; i < rows && i < 8; i++) { const c = compare(constRef[1][i], row(got.constant, i)); w = Math.min(w, c.cos); info.push(`row ${i} ${c.text}`); }
                    log(`CHECK ${name} C=${rows} constant vs C=1 constant (info, the baseline itself): worst cosine ${w.toFixed(5)} | ${info.join(" | ")}`);
                }
                if (inputRef[1]) {   // the SHARED tensors: the 8-row graph reads the table the 1-row graph read (one set of device tensors bound to both)
                    const sh = []; let w = 1, bad = 0;
                    for (let i = 0; i < rows && i < 8; i++) { const c = compare(inputRef[1][i], row(got.input, i)); w = Math.min(w, c.cos); if (!c.ok) bad++; sh.push(`row ${i} ${c.text}`); }
                    log(`CHECK ${name} shared tensors, C=${rows} input graph vs C=1 input graph on the SAME device tensors: ${bad ? "MISMATCH" : "OK"} (worst cosine ${w.toFixed(5)}) | ${sh.join(" | ")}`);
                    if (bad) fail("shared", `the ${rows}-row input graph disagrees with the 1-row input graph on the same tensors`);
                }
                inputRef[rows] = got.input;
            }
            if (errors.length) fail("checks", `C=${rows}: the logits of the input form differ from the constant form (rows ${errors.join(",")})`);
        }
        if (input && base && check) {   // parts variants: the logits of the parts input form (and of the parts constant form) against the single-part constant graph of today
            const errors = [], rowsReport = [], infoReport = [];
            let worst = 1, infoWorst = 1;
            if (rows === 1) {
                baseRef[1] = []; inputRef[1] = inputRef[1] ?? [];
                for (let i = 0; i < 8; i++) {
                    baseRef[1].push((await logitsOf(base, rowData(i, 1))).slice());
                    if (!inputRef[1][i]) inputRef[1][i] = (await logitsOf(input, rowData(i, 1))).slice();
                    const c = compare(baseRef[1][i], inputRef[1][i]); worst = Math.min(worst, c.cos); if (!c.ok) errors.push(i); rowsReport.push(`row ${i} ${c.text}`);
                    if (constRef[1]?.[i]) { const d = compare(baseRef[1][i], constRef[1][i]); infoWorst = Math.min(infoWorst, d.cos); infoReport.push(`row ${i} ${d.text}`); }
                }
                log(`CHECK ${name} C=1 parts input vs single-part constant (the graph of today), base rows 0..7: ${errors.length ? "MISMATCH" : "OK"} (worst cosine ${worst.toFixed(5)}) | ${rowsReport.join(" | ")}`);
            } else {
                const got = (await logitsOf(base, rowData(0, rows))).slice();
                if (!inputRef[rows]) inputRef[rows] = (await logitsOf(input, rowData(0, rows))).slice();
                const row = (a, i) => a.subarray(i * V, (i + 1) * V);
                for (let i = 0; i < rows; i++) { const c = compare(row(got, i), row(inputRef[rows], i)); worst = Math.min(worst, c.cos); if (!c.ok) errors.push(i); rowsReport.push(`row ${i} ${c.text}`); }
                log(`CHECK ${name} C=${rows} parts input vs single-part constant (the graph of today), rows 0..${rows - 1}: ${errors.length ? "MISMATCH" : "OK"} (worst cosine ${worst.toFixed(5)}) | ${rowsReport.join(" | ")}`);
            }
            if (infoReport.length) log(`CHECK ${name} C=${rows} parts constant vs single-part constant (info, the split itself): worst cosine ${infoWorst.toFixed(5)} | ${infoReport.join(" | ")}`);
            if (errors.length) fail("checks", `C=${rows}: the logits of the parts input form differ from the single-part constant graph (rows ${errors.join(",")})`);
        }
        // timing: the baseline (parts variants), constant and input interleaved, the order rotates
        const forms = [base, cons, input].filter(Boolean);
        if (forms.length) {
            ctx.writeTensor(hidden[rows], rowData(0, rows));
            const runChain = async (f, n) => { const s0 = performance.now(); for (let i = 0; i < n; i++) dispatchForm(f); await ctx.readTensor(f.logits, f.sink); return performance.now() - s0; };
            for (const f of forms) { await runChain(f, 2); if (!finite(f.sink)) { log(`${f.label}: logits NOT FINITE`); fail("checks", `${f.label}: logits not finite`); } }
            const times = Object.fromEntries(forms.map((f) => [f.mode, { chained: [], single: [], argmax: [] }]));
            for (let round = 0; round < rounds; round++) {
                for (const f of forms.map((_, i) => forms[(i + round) % forms.length])) {
                    const t = times[f.mode];
                    t.chained.push((await runChain(f, chain)) / chain);
                    const s0 = performance.now(); dispatchForm(f); await ctx.readTensor(f.logits, f.sink); const s1 = performance.now();   // one dispatch + the readback of ALL rows, then the argmax of every row
                    let sum = 0; for (let r = 0; r < rows; r++) sum += argmax(f.sink, r * V, (r + 1) * V);
                    t.single.push(s1 - s0); t.argmax.push(performance.now() - s1 + (sum < 0 ? 1 : 0));
                }
            }
            stats[rows] = {};
            for (const f of forms) {
                const t = times[f.mode], s = { build: f.buildMs, chained: median(t.chained), best: Math.min(...t.chained), single: median(t.single), argmax: median(t.argmax) };
                s.total = s.single + s.argmax; stats[rows][f.mode] = s;
                log(`RESULT ${name} C=${String(rows).padStart(2)} ${f.mode.padEnd(8)} | build ${(f.buildMs / 1000).toFixed(1)} s | chained median ${fmt(s.chained, 3)} ms best ${fmt(s.best, 3)} ms per dispatch | dispatch + readback of ${rows} x ${V} logits ${fmt(s.single)} ms | host argmax of ${rows} row(s) ${fmt(s.argmax)} ms | single + argmax ${fmt(s.total)} ms | runs ${t.chained.map((x) => x.toFixed(2)).join(" ")}`);
            }
            const c = stats[rows].base || stats[rows].constant, i = stats[rows].input, pc = stats[rows].constant;   // c: the baseline (the single-part constant graph of a parts variant, else the constant graph)
            if (c && i) {
                const ratio = i.chained / c.chained, ratioBest = i.best / c.best, ratioTotal = i.total / c.total;
                if (stats[rows].base) {
                    stats[rows].ratioParts = pc ? i.chained / pc.chained : NaN; stats[rows].partsConstant = pc ? pc.chained / c.chained : NaN;
                    log(`R ${name} C=${rows}: parts input / single-part constant chained median x${fmt(ratio, 3)} (best x${fmt(ratioBest, 3)}) | single + argmax x${fmt(ratioTotal, 3)} | build single-part constant ${fmt(c.build / 1000, 1)} s, parts input ${fmt(i.build / 1000, 1)} s (x${fmt(i.build / c.build, 2)}) | parts input / parts constant x${fmt(stats[rows].ratioParts, 3)}${pc ? ` (best x${fmt(i.best / pc.best, 3)}, build constant ${fmt(pc.build / 1000, 1)} s)` : ""} | parts constant / single-part constant x${fmt(stats[rows].partsConstant, 3)}`);
                } else log(`R ${name} C=${rows}: input / constant chained median x${fmt(ratio, 3)} (best x${fmt(ratioBest, 3)}) | single + argmax x${fmt(ratioTotal, 3)} | build constant ${fmt(c.build / 1000, 1)} s, input ${fmt(i.build / 1000, 1)} s (x${fmt(i.build / c.build, 2)})`);
                stats[rows].ratio = ratio;
                if (!(ratio <= slowLimit)) fail("speed", `C=${rows}: the ${stats[rows].base ? `parts input form is x${fmt(ratio, 3)} of the single-part constant graph` : `input form is x${fmt(ratio, 3)} of the constant form`} (limit ${slowLimit})`);
            } else if (i && !c) log(`R ${name} C=${rows}: the constant graph did not build, only the input form was measured (no baseline)`);
        }
        for (const f of [cons, base]) if (f) { f.graph.destroy?.(); f.logits.destroy?.(); }   // the constant graphs hold a copy of the table: gone before the next one is built
    }
    async function sharedStep() {
        const big = Math.max(...rowsList), one = inputs[1], many = inputs[big], gather = async (f, n) => { ctx.writeTensor(hidden[f.rows], rowData(0, n)); dispatchForm(f); return (await readLogits(f)).slice(); };
        // a. the two graphs alternate in one chain on the same tensors
        ctx.writeTensor(hidden[1], rowData(0, 1)); ctx.writeTensor(hidden[big], rowData(0, big));
        const pairs = [], pair = async (n) => { const s0 = performance.now(); for (let i = 0; i < n; i++) { dispatchForm(one); dispatchForm(many); } await ctx.readTensor(one.logits, one.sink); await ctx.readTensor(many.logits, many.sink); return performance.now() - s0; };
        await pair(2);
        for (let round = 0; round < rounds; round++) pairs.push((await pair(chain)) / chain);
        const alone = (stats[1]?.input?.chained ?? NaN) + (stats[big]?.input?.chained ?? NaN);
        sharedStats.pair = median(pairs); sharedStats.alone = alone;
        log(`RESULT ${name} shared chain: C=1 and C=${big} alternate on the SAME table tensors | median ${fmt(sharedStats.pair, 3)} ms per pair (best ${fmt(Math.min(...pairs), 3)}) | the two graphs alone: ${fmt(alone, 3)} ms (x${fmt(sharedStats.pair / alone, 3)}) | runs ${pairs.map((x) => x.toFixed(2)).join(" ")}`);
        // b. nothing was disturbed by the alternation: the same logits as before
        const again1 = await gather(one, 1), againN = await gather(many, big), reports = [];
        const before1 = inputRef[1]?.[0], beforeN = inputRef[big];
        if (before1 && beforeN) {
            const c1 = compare(before1, again1); let w = c1.cos, bad = c1.ok ? 0 : 1;
            for (let i = 0; i < big; i++) { const c = compare(beforeN.subarray(i * V, (i + 1) * V), againN.subarray(i * V, (i + 1) * V)); w = Math.min(w, c.cos); if (!c.ok) bad++; }
            reports.push(`after the alternating chain both graphs give the same logits as before: ${bad ? "MISMATCH" : "OK"} (worst cosine ${w.toFixed(5)})`);
            if (bad) fail("shared", "the alternating chain changed the logits");
        } else reports.push("no earlier logits to compare (check=0?)");
        // c. the table is rewritten ONCE (the scale of part 0 doubled): both graphs must see the new data, and only the rows of part 0 change
        const scaleName = m.table.tensors.find((t) => t.kind === "scale" && t.part === 0).name, doubled = new Float16Array(host.scale[scaleName].length);
        for (let i = 0; i < doubled.length; i++) doubled[i] = host.scale[scaleName][i] * 2;
        ctx.writeTensor(device[scaleName], doubled);
        const new1 = await gather(one, 1), newN = await gather(many, big);
        const block = m.block_rows, agree = compare(new1, newN.subarray(0, V));
        const slice = (a, from, to) => a.subarray(from, to);
        const changedPart = maxDiff(slice(again1, 0, block), slice(new1, 0, block)), restPart = block < V ? maxDiff(slice(again1, block, V), slice(new1, block, V)) : 0;
        const sawChange = changedPart > 1e-2, restSame = restPart <= 1e-3;
        reports.push(`scale of part 0 rewritten once: the 1-row graph changed that part by max|d| ${changedPart.toFixed(3)}${sawChange ? "" : " (NOT CHANGED)"}, the other parts by ${restPart.toFixed(4)}${restSame ? "" : " (CHANGED)"}; the ${big}-row graph row 0 against the 1-row graph on the new data: ${agree.text}`);
        if (!sawChange || !restSame || !agree.ok) fail("shared", "after rewriting the shared table the two graphs do not read the same new data");
        ctx.writeTensor(device[scaleName], host.scale[scaleName]);   // restore
        const back1 = await gather(one, 1);
        const restored = before1 ? compare(before1, back1) : null;
        if (restored) { reports.push(`restored: ${restored.ok ? "OK" : "MISMATCH"} (${restored.text})`); if (!restored.ok) fail("shared", "the restored table does not give the old logits"); }
        log(`CHECK ${name} shared tensors, ONE set of ${m.table.tensors.length} device tensors bound to C=1 and C=${big}: ${v.shared ? "OK" : "MISMATCH"} | ${reports.join(" | ")}`);
    }
    // 4. the saving and the verdict
    log(`SAVING ${name}: the table is ${mib(tableBytes)} MiB; today it is baked into the decode lm_head AND into the verify lm_head (2 x ${mib(tableBytes)} MiB, a private copy in each graph); as inputs ONE shared set of device tensors (${mib(tableBytes)} MiB) and nothing baked: estimated saving ${mib(tableBytes)} MiB (one table copy)`);
    const reasons = [...v.notes];
    const verdict = v.builds && v.checks && v.shared && v.speed ? "GO" : "NO-GO";
    const ratios = rowsList.map((r) => `C=${r} x${fmt(stats[r]?.ratio, 3)}`).join(", ");
    const partsRatios = m.base_table ? ` | parts input / parts constant: ${rowsList.map((r) => `C=${r} x${fmt(stats[r]?.ratioParts, 3)}`).join(", ")}` : "";
    log(`VERDICT ${name}: ${verdict} (${m.base_table ? "parts input / single-part constant" : "input / constant"} chained median: ${ratios}${partsRatios}; limit x${slowLimit}; builds ${v.builds ? "yes" : "NO"}, equal logits ${v.checks ? "yes" : "NO"}, shared tensors ${v.shared ? "yes" : "NO"}) ${reasons.length ? `| ${reasons.join("; ")}` : ""} | saving ${mib(tableBytes)} MiB`);
    summary[name].verdict = verdict; summary[name].flags = v;
    // 5. free everything before the next model
    destroyAll(all); all.length = 0;
    for (const key of Object.keys(host.data)) delete host.data[key];
    for (const key of Object.keys(device)) delete device[key];
    for (const key of Object.keys(inputs)) delete inputs[key];
    await sleep(300);
    log(`MEMORY ${name}: graphs, device tensors and the host copy of the table destroyed (${mib(tableBytes)} MiB each); next model starts from an empty device${performance.memory ? `; JS heap ${mib(performance.memory.usedJSHeapSize)} MiB` : ""}`);
    return verdict;
}

async function main() {
    const manifest = await (await fetch(new URL("lmheadmode.json", dir))).json();
    const names = Object.keys(manifest.models), wanted = modelsParam === "all" ? names : modelsParam ? modelsParam.split(",") : names.filter((n) => !n.startsWith("tiny") && !n.includes("@")).length ? names.filter((n) => !n.startsWith("tiny") && !n.includes("@")) : names;
    const ctx = await navigator.ml.createContext({ deviceType });
    log(`lm_head table as input vs constant: models ${wanted.join(", ")} | device ${deviceType}, rows ${rowsWanted.join(",")}, chain ${chain}, ${rounds} rounds, check ${check ? 1 : 0}, shared ${sharedCheck ? 1 : 0}, limit x${slowLimit} | one model at a time: everything is destroyed before the next one`);
    const summary = {};
    for (const name of wanted) {
        const m = manifest.models[name];
        if (!m) { log(`${name}: not in the manifest (${names.join(", ")})`); continue; }
        try { await runModel(ctx, name, m, summary); } catch (error) { log(`${name}: RUN FAILED ${error?.stack || error}`); summary[name] = { verdict: "NO-GO", error: String(error?.message || error) }; }
    }
    const verdicts = Object.entries(summary).map(([n, s]) => `${n} ${s.verdict}`);
    log(`VERDICT ALL: ${verdicts.length && Object.values(summary).every((s) => s.verdict === "GO") ? "GO" : "NO-GO"} (${verdicts.join(", ")}) | GO = the input form builds, equals the constant form, one tensor set serves both graphs, and it is not more than ${Math.round((slowLimit - 1) * 100)} % slower for 1 and 8 rows`);
    log(`SUMMARY ${JSON.stringify(summary)}`);
    log("DONE");
    byId("status").textContent = "done";
}
main().catch((e) => { log(`ERROR ${e?.stack || e}`); byId("status").textContent = "failed"; });
