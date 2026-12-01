// Speculative decoding, the question of the COST of verification: one block of Qwen3-4B (attention half of a layer + the feed-forward half of the one before) with C tokens in ONE dispatch, against the
// existing cache of L rows, and the lm_head for C rows. The graphs come from python/tools/spec_verify_bench_graphs.py (bench/packages/specverify-bench/):
//   verify   STAGED verify block: the main cache is read-only, the C rows go into the staging buffer, causal mask inside the staging rows. C = 1 is the decode block of the packages. A rejected suffix of a
//            draft costs nothing (its staging rows are masked, then overwritten).
//   prefill  the prefill block of the packages at chunk C (one-hot update of the WHOLE cache inside the graph): verification through the prefill graphs as they are.
//   lm       lm_head for C rows (the packages have C = 1; the prefill tail keeps the last row only): chained ms and, with the readback of all C rows of logits, the single-dispatch ms.
// URL: specverify.html?dir=../packages/specverify-bench/&device=npu&L=1024,4096&verify=1,16,32,64&prefill=16,32,64,128&lm=1,4,8,16,32,64&chain=24&rounds=7&sets=6
//      specverify.html?dir=../packages/specverify-bench/&device=npu&L=1024,4096&verify=1,2,4,8&prefill=none&lm=1,2   (tiny C: activation x activation matmul dims 2 / 4 / 8 may fail to build on the NPU)
//   sets: how many distinct weight + cache sets the dispatches rotate through (a decode step reads different weights and a different cache for every layer; one set repeated may be served from a cache of the chip)
//   check=1 (default): every verify graph with C > 1 is checked ON THE DEVICE against the decode graph (C = 1): row i of the verify output must equal the decode graph fed with row i, the staging rows of
//          the verify graph and a mask that hides the later rows (cosine; also tests the causal mask and the selectors of the compiled graph)
// Output: per L: the median / best ms per dispatch of a chain of every graph, the ratio to the decode block (C = 1), ms per token, and the estimate of a WHOLE pass = layers x block + lm_head(C rows, with the
// readback of the logits and the argmax of every row on the host), and its ratio to a decode step: r = verify(C) / decode(1), the number the speed-up tables of the design note take.
import { loadGraph } from "../../lib/runtime/index.js";

const query = new URLSearchParams(location.search);
const param = (name, fallback) => query.get(name) ?? fallback;
const list = (name, fallback) => { const v = param(name, fallback); return v === "none" || v === "" ? [] : v.split(",").map(Number); };
const dir = new URL(param("dir", "../packages/specverify-bench/"), location.href).href, deviceType = param("device", "npu");
const lengths = list("L", "1024,4096"), verifyRows = list("verify", "1,16,32,64"), prefillRows = list("prefill", "16,32,64,128"), lmRows = list("lm", "1,4,8,16,32,64");
const chain = +param("chain", 24), rounds = +param("rounds", 7), maxSets = +param("sets", 6), lmChain = +param("lmChain", 6), check = param("check", "1") === "1";
const byId = (id) => document.getElementById(id);
const start = performance.now();
const log = (message) => { byId("out").textContent += `[${((performance.now() - start) / 1000).toFixed(1).padStart(6)} s] ${message}\n`; console.log(message); fetch("/log", { method: "POST", body: JSON.stringify({ experiment: "specverify", message }) }).catch(() => {}); };
const count = (shape) => shape.reduce((a, b) => a * b, 1);
const bytesOf = { float32: 4, float16: 2, int32: 4, int8: 1, uint8: 1, int4: 0.5 };
const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
const fmt = (x, d = 2) => (x === undefined || Number.isNaN(x) ? "n/a" : x.toFixed(d));

// ---- deterministic data
let state = 0x9e3779b9;
const rand = () => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return (state >>> 0) / 4294967296; };
const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
const gaussHalf = (n, scale) => { const a = new Float16Array(n); for (let i = 0; i < n; i++) a[i] = gauss() * scale; return a; };
let weightSeed = 12345;
const weightPool = new Uint8Array(8 << 20);
for (let i = 0; i < weightPool.length; i++) { weightSeed ^= weightSeed << 13; weightSeed ^= weightSeed >>> 17; weightSeed ^= weightSeed << 5; weightPool[i] = weightSeed & 255; }
const randomBytes = (n) => { const out = new Uint8Array(n); for (let o = 0; o < n; o += weightPool.length) out.set(weightPool.subarray(0, Math.min(weightPool.length, n - o)), o); return out; };

const NEG = -30000;
const MAXROWS = 128;   // rows of the shared base data: row i of every graph is base row i

/** the inputs of ONE graph that are not weights / cache: g = { kind: "verify" | "prefill", C, P, filled, rows } (rows: which base rows the graph rows are, [0..C-1] normally, [i] for the check of row i) */
function ownData(spec, g, base) {
    const n = count(spec.shape), name = spec.name, { P, filled, rows, kind } = g, hd = base.hd, R = kind === "verify" ? spec.shape[2] : 0;
    const m = rows.length, f16 = (len) => new Float16Array(len);
    if (name === "residual" || name === "attention_output") { const width = spec.shape[2], out = f16(m * width), src = name === "residual" ? base.residual : base.attention; rows.forEach((row, r) => out.set(src.subarray(row * width, (row + 1) * width), r * width)); return out; }
    if (name === "rope_cos" || name === "rope_sin") {
        const out = f16(m * hd);
        rows.forEach((row, r) => { const pos = P + filled + row; for (let j = 0; j < hd / 2; j++) { const a = pos * Math.pow(10000, -2 * j / hd), v = name === "rope_cos" ? Math.cos(a) : Math.sin(a); out[r * hd + j] = v; out[r * hd + j + hd / 2] = v; } });
        return out;
    }
    if (name === "attention_mask") {   // [1,1,m,T]: the whole main cache + (verify: the staging rows 0 .. filled + row | prefill: the rows of the chunk up to this one)
        const T = spec.shape[3], out = f16(n).fill(NEG);
        rows.forEach((row, r) => { out.fill(0, r * T, r * T + P); out.fill(0, r * T + P, r * T + P + (kind === "verify" ? filled + row : row) + 1); });
        return out;
    }
    if (name === "staging_row_selector") { const out = f16(n); rows.forEach((row, r) => { out[(filled + row) * m + r] = 1; }); return out; }
    if (name === "staging_rows_to_keep") { const out = f16(n).fill(1); rows.forEach((row) => { out[filled + row] = 0; }); return out; }
    if (name === "row_selector") { const out = f16(n), startRow = P - g.C; rows.forEach((row, r) => { out[(startRow + row) * m + r] = 1; }); return out; }   // prefill: the chunk takes the last C cache rows
    if (name === "rows_to_keep") { const out = f16(n).fill(1); const startRow = P - g.C; rows.forEach((row) => { out[startRow + row] = 0; }); return out; }
    return gaussHalf(n, 0.5);   // staging_key / staging_value
}

function weightData(spec) {
    const n = count(spec.shape);
    if (spec.dataType === "int4") return randomBytes(Math.ceil(n / 2));
    if (spec.name.endsWith("_scale")) return new Float16Array(n).fill(0.004);
    if (spec.name.endsWith("_gamma")) return new Float16Array(n).fill(1);
    return gaussHalf(n, 0.05);
}

const cosine = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / Math.sqrt(x * y); };
const maxDiff = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const finite = (a) => { for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i])) return false; return true; };

async function readAll(ctx, tensor, shape) { const sink = new Float16Array(count(shape)); await ctx.readTensor(tensor, sink); return sink; }

// ---- lm_head for C rows
async function lmPhase(ctx, table) {
    const V = table.vocab, E = table.hidden, built = {};
    const provider = (c) => { const n = count(c.shape); if (c.external === "lm_head_weight") return randomBytes(n); return new Uint8Array(new Float16Array(n).fill(0.002).buffer); };   // scale 0 / NaN would make it 60x slower
    for (const C of lmRows) {
        const entry = table.lm[`C${C}`]; if (!entry) { log(`lm_head C=${C}: no graph file`); continue; }
        const doc = await (await fetch(new URL(entry.file, dir))).json(), t0 = performance.now();
        try {
            const builder = new MLGraphBuilder(ctx), { outputs } = loadGraph(builder, doc, provider);
            const graph = await builder.build(outputs);
            const hidden = await ctx.createTensor({ dataType: "float16", shape: [1, C, E], writable: true }); ctx.writeTensor(hidden, gaussHalf(C * E, 0.5));
            const logits = await ctx.createTensor({ dataType: "float16", shape: [1, C, V], readable: true });
            built[C] = { graph, hidden, logits, sink: new Float16Array(C * V), buildMs: performance.now() - t0 };
            log(`lm_head C=${C}: built in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
        } catch (error) { log(`lm_head C=${C}: BUILD FAILED ${error?.message || error}`); }
    }
    const active = Object.keys(built).map(Number);
    const times = Object.fromEntries(active.map((C) => [C, { chained: [], single: [], argmax: [] }]));
    const runChain = async (b, n) => { const s0 = performance.now(); for (let i = 0; i < n; i++) ctx.dispatch(b.graph, { final_hidden_states: b.hidden }, { logits: b.logits }); await ctx.readTensor(b.logits, b.sink); return performance.now() - s0; };   // the readback of the last one only
    for (const C of active) { await runChain(built[C], 2); const rows = built[C].sink; if (!finite(rows)) log(`lm_head C=${C}: logits NOT FINITE`); }
    for (let round = 0; round < rounds; round++) {
        const order = active.map((_, i) => active[(i + round) % active.length]);
        for (const C of order) {
            const b = built[C];
            // chained: n dispatches, one readback at the end (the readback of C rows is in the number: it is one of n)
            times[C].chained.push((await runChain(b, lmChain)) / lmChain);
            // single: one dispatch + the readback of ALL rows of logits, then the argmax of every row on the host (what a verify pass has to do after the graph)
            const s0 = performance.now(); ctx.dispatch(b.graph, { final_hidden_states: b.hidden }, { logits: b.logits }); await ctx.readTensor(b.logits, b.sink); const s1 = performance.now();
            let sum = 0; for (let r = 0; r < C; r++) { let best = 0, bestValue = -Infinity; for (let i = r * V; i < (r + 1) * V; i++) if (b.sink[i] > bestValue) { bestValue = b.sink[i]; best = i - r * V; } sum += best; }
            times[C].single.push(s1 - s0); times[C].argmax.push(performance.now() - s1 + (sum < 0 ? 1 : 0));
        }
    }
    const result = {};
    for (const C of active) {
        const chained = median(times[C].chained), single = median(times[C].single), argmax = median(times[C].argmax);
        result[C] = { chained, single, argmax, total: single + argmax };
        log(`RESULT lm_head C=${String(C).padStart(2)} build ${(built[C].buildMs / 1000).toFixed(1).padStart(5)} s | chained ${fmt(chained, 3)} ms | dispatch + readback of ${C} x ${V} logits ${fmt(single)} ms (best ${fmt(Math.min(...times[C].single))}) | host argmax of ${C} rows ${fmt(argmax)} ms | single + argmax ${fmt(single + argmax)} ms | runs ${times[C].chained.map((t) => t.toFixed(2)).join(" ")}`);
    }
    for (const C of active) { built[C].graph.destroy?.(); built[C].hidden.destroy?.(); built[C].logits.destroy?.(); }
    return result;
}

async function main() {
    const table = await (await fetch(new URL("specverify.json", dir))).json();
    const ctx = await navigator.ml.createContext({ deviceType });
    const { kv_heads: kvHeads, head_dim: hd, layers, hidden: E, heads } = table, AW = heads * hd;
    log(`${table.package}: ${layers} layers, ${heads} heads / ${kvHeads} KV heads x ${hd}, hidden ${E}, vocab ${table.vocab}, compute ${table.compute}, device ${deviceType}, chain ${chain}, ${rounds} rounds, L ${lengths.join(",")}, verify C ${verifyRows.join(",")}, prefill C ${prefillRows.join(",")}, lm C ${lmRows.join(",")}`);
    const base = { hd, residual: gaussHalf(MAXROWS * E, 0.5), attention: gaussHalf(MAXROWS * AW, 0.5) };
    const lm = lmRows.length ? await lmPhase(ctx, table) : {};
    const summary = { lm, blocks: {} };   // blocks[L][kind][C] = ms
    for (const L of lengths) {
        const P = L - 1, entries = [];
        for (const kind of ["verify", "prefill"]) for (const C of kind === "verify" ? verifyRows : prefillRows) { const e = table[kind][`C${C}_L${L}`]; if (e) entries.push({ kind, C, key: `${kind} C=${String(C).padStart(2)}`, entry: e }); else log(`L=${L}: no ${kind} graph for C=${C}`); }
        if (!entries.length) continue;
        // 1. build every graph (a graph that does not build is reported and left out)
        const runs = [];
        for (const e of entries) {
            e.doc = await (await fetch(new URL(e.entry.file, dir))).json();
            const t0 = performance.now();
            try {
                const builder = new MLGraphBuilder(ctx), { outputs } = loadGraph(builder, e.doc, () => { throw new Error("no external constants expected"); });
                e.graph = await builder.build(outputs); e.buildMs = performance.now() - t0; runs.push(e);
                log(`L=${L} ${e.key}: built in ${(e.buildMs / 1000).toFixed(1)} s (${e.doc.nodes.length} nodes)`);
            } catch (error) { log(`L=${L} ${e.key}: BUILD FAILED ${error?.message || error}`); }
        }
        if (!runs.length) continue;
        // 2. the shared weight / cache sets (the same shapes for every graph of this L)
        const first = runs[0].doc, shareable = (s) => s.role === "weight" || s.name.startsWith("past_");
        const setBytes = first.inputs.filter(shareable).reduce((sum, s) => sum + count(s.shape) * bytesOf[s.dataType], 0);
        const sets = Math.max(2, Math.min(maxSets, Math.floor(1.6e9 / setBytes)));
        const pastData = { past_key: gaussHalf(kvHeads * P * hd, 0.5), past_value: gaussHalf(kvHeads * P * hd, 0.4) }, weightCache = new Map();
        const shared = [];
        for (let s = 0; s < sets; s++) {
            const set = {};
            for (const spec of first.inputs.filter(shareable)) {
                const t = await ctx.createTensor({ dataType: spec.dataType, shape: spec.shape, writable: true });
                if (!weightCache.has(spec.name)) weightCache.set(spec.name, spec.name.startsWith("past_") ? pastData[spec.name] : weightData(spec));
                ctx.writeTensor(t, weightCache.get(spec.name)); set[spec.name] = t;
            }
            shared.push(set);
        }
        log(`L=${L}: ${sets} weight + cache sets of ${(setBytes / 2 ** 20).toFixed(0)} MiB rotating (${(first.inputs.filter((s) => s.name.startsWith("past_")).reduce((sum, s) => sum + count(s.shape) * 2, 0) / 2 ** 20).toFixed(0)} MiB of them KV cache)`);
        // 3. the tensors of every graph + the dispatch sets
        for (const e of runs) {
            const staging = e.doc.inputs.find((s) => s.name === "staging_key"), R = staging ? staging.shape[2] : 0;
            e.g = { kind: e.kind, C: e.C, P, filled: e.kind === "verify" ? Math.min(4, R - e.C) : 0, rows: Array.from({ length: e.C }, (_, i) => i) };
            e.own = {};
            for (const spec of e.doc.inputs) if (!shareable(spec)) { e.own[spec.name] = await ctx.createTensor({ dataType: spec.dataType, shape: spec.shape, writable: true }); ctx.writeTensor(e.own[spec.name], ownData(spec, e.g, base)); }
            e.inputSets = shared.map((set) => ({ ...e.own, ...set }));
            e.outputs = {};
            for (const o of e.doc.outputs) e.outputs[o.name] = await ctx.createTensor({ dataType: o.dataType, shape: o.shape, readable: true });
            const residual = e.doc.outputs.find((o) => o.name === "next_residual"), sink = new Float16Array(count(residual.shape));
            e.run = async (n) => { const s0 = performance.now(); for (let i = 0; i < n; i++) ctx.dispatch(e.graph, e.inputSets[i % sets], e.outputs); await ctx.readTensor(e.outputs.next_residual, sink); return performance.now() - s0; };
            await e.run(3);
            e.finite = finite(sink);
            if (!e.finite) log(`L=${L} ${e.key}: output NOT FINITE`);
        }
        // 4. correctness on the device: row i of a verify graph = the decode graph (C = 1) fed with row i, the staging rows of the verify graph and a mask that hides the later rows
        const decode = runs.find((e) => e.kind === "verify" && e.C === 1);
        if (check && decode) {
            for (const e of runs.filter((r) => r.kind === "verify" && r.C > 1)) {
                const R = e.doc.inputs.find((s) => s.name === "staging_key").shape[2], R1 = decode.doc.inputs.find((s) => s.name === "staging_key").shape[2];
                if (R !== R1) { log(`CHECK L=${L} ${e.key}: not checked (the staging buffer of the decode graph has ${R1} rows, this one ${R})`); continue; }
                const inputs = e.inputSets[0];
                ctx.dispatch(e.graph, inputs, e.outputs);
                const got = { residual: await readAll(ctx, e.outputs.next_residual, e.doc.outputs.find((o) => o.name === "next_residual").shape), attention: await readAll(ctx, e.outputs.next_attention_output, e.doc.outputs.find((o) => o.name === "next_attention_output").shape) };
                const stagingKey = await readAll(ctx, e.outputs.updated_key, e.doc.outputs.find((o) => o.name === "updated_key").shape), stagingValue = await readAll(ctx, e.outputs.updated_value, e.doc.outputs.find((o) => o.name === "updated_value").shape);
                const rowsToCheck = [...new Set([0, 1, Math.floor(e.C / 2), e.C - 1])].filter((i) => i < e.C), report = [];
                for (const i of rowsToCheck) {
                    const g = { ...decode.g, filled: e.g.filled, rows: [i] };
                    for (const spec of decode.doc.inputs) if (!shareable(spec)) {
                        const data = spec.name === "staging_key" ? stagingKey : spec.name === "staging_value" ? stagingValue : ownData(spec, g, base);
                        ctx.writeTensor(decode.own[spec.name], data);
                    }
                    ctx.dispatch(decode.graph, decode.inputSets[0], decode.outputs);
                    const want = { residual: await readAll(ctx, decode.outputs.next_residual, decode.doc.outputs.find((o) => o.name === "next_residual").shape), attention: await readAll(ctx, decode.outputs.next_attention_output, decode.doc.outputs.find((o) => o.name === "next_attention_output").shape) };
                    for (const part of ["residual", "attention"]) {
                        const width = want[part].length, row = got[part].subarray(i * width, (i + 1) * width);
                        report.push(`row ${i} ${part} cos ${cosine(want[part], row).toFixed(5)} max|d| ${maxDiff(want[part], row).toFixed(4)}`);
                    }
                }
                log(`CHECK L=${L} ${e.key} vs the decode graph (C=1), rows ${rowsToCheck.join(",")}: ${report.join(" | ")}`);
                for (const spec of decode.doc.inputs) if (!shareable(spec)) ctx.writeTensor(decode.own[spec.name], ownData(spec, decode.g, base));   // the decode graph is timed next: its own data again
            }
        }
        // 5. timing: interleaved rounds, the order rotates
        const times = Object.fromEntries(runs.map((e) => [e.key, []]));
        for (let round = 0; round < rounds; round++) {
            const order = runs.map((_, i) => runs[(i + round) % runs.length]);
            for (const e of order) times[e.key].push((await e.run(chain)) / chain);
        }
        const baseline = runs.find((e) => e.kind === "verify" && e.C === 1), baseMs = baseline ? median(times[baseline.key]) : undefined;
        const blocks = summary.blocks[L] = { verify: {}, prefill: {} };
        for (const e of runs) {
            const m = median(times[e.key]), best = Math.min(...times[e.key]);
            blocks[e.kind][e.C] = m;
            log(`RESULT L=${String(L).padStart(5)} block ${e.key} | median ${fmt(m, 3)} ms best ${fmt(best, 3)} ms per dispatch | x${baseMs ? fmt(m / baseMs) : "n/a"} of the decode block | ${fmt(m / e.C, 3)} ms per row | x${layers} layers: ${fmt(m * layers, 1)} ms${e.finite ? "" : " | NOT FINITE"} | runs ${times[e.key].map((t) => t.toFixed(2)).join(" ")}`);
        }
        for (const e of runs) { Object.values(e.own).forEach((t) => t.destroy?.()); Object.values(e.outputs).forEach((t) => t.destroy?.()); e.graph.destroy?.(); }
        for (const set of shared) Object.values(set).forEach((t) => t.destroy?.());
    }
    // 6. whole-pass estimates: layers x block + lm_head of C rows with the readback of the logits and the argmax of every row on the host
    const decodeLm = summary.lm[1] ? summary.lm[1].total : undefined;
    for (const L of lengths) {
        const blocks = summary.blocks[L]; if (!blocks || blocks.verify[1] === undefined) continue;
        const step = (blockMs, C) => (summary.lm[C] ? layers * blockMs + summary.lm[C].total : undefined);
        const decodeStep = decodeLm !== undefined ? layers * blocks.verify[1] + decodeLm : undefined;
        if (decodeStep === undefined) { log(`PASS L=${L}: no lm_head C=1 measured: block ratios only`); continue; }
        log(`PASS L=${L}: decode step estimate = ${layers} x ${fmt(blocks.verify[1], 3)} ms (block) + lm_head ${fmt(decodeLm)} ms (dispatch + readback + argmax) = ${fmt(decodeStep, 1)} ms (device only: no enqueue gaps, no host input writes)`);
        for (const kind of ["verify", "prefill"]) for (const C of Object.keys(blocks[kind]).map(Number).sort((a, b) => a - b)) {
            const total = step(blocks[kind][C], C);
            if (total === undefined || (kind === "verify" && C === 1)) continue;
            log(`PASS L=${String(L).padStart(5)} ${kind.padEnd(7)} C=${String(C).padStart(3)}: ${fmt(total, 1)} ms for ${C} tokens = r ${fmt(total / decodeStep)} x a decode step | ${fmt(total / C, 1)} ms per row (a decode step is ${fmt(decodeStep, 1)} ms per token)`);
        }
    }
    log(`SUMMARY ${JSON.stringify(summary)}`);
    log("DONE");
    byId("status").textContent = "done";
}
main().catch((e) => { log(`ERROR ${e?.stack || e}`); byId("status").textContent = "failed"; });
