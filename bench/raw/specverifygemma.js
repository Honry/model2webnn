// Speculative decoding, the question of the COST of verification on Gemma 4 E4B: is one pass of C rows (a draft) through the whole model cheap enough against a decode step (1 row)? A SPIKE with random
// weights (timing only), nothing of the runtime. The graphs come from python/tools/spec_verify_bench_graphs_gemma4.py (bench/packages/specverify-bench-gemma4/, manifest specverify-gemma4.json):
//   block/<kind>/C<C>/L<L>  BLOCK of each of the 4 kinds (sliding / full attention x K / V of its own / shared). C = 1: the staged DECODE block. C > 1: the STAGED VERIFY block: the main cache is read-only,
//                           the C rows go into the staging buffer, causal mask inside the staging rows; a layer that shares K / V reads the producer's main cache AND its staging buffer
//   head/C<C>/L<L>         HEAD (attention half of layer 0 + the per-layer-input prologue)       tail/C<C>   TAIL (all rows for C > 1)       lm/C<C>   lm_head of C rows (real parts split, softcap)
// What it does, per cache length L and row count C:
//   1. builds every graph (build ms; a graph that does not build is reported as BUILD FAILED with the exact message and left out, the others go on)
//   2. checks ON THE DEVICE that the verify graph equals the decode graph (C = 1) fed row by row: row i of the verify outputs vs the decode graph fed with row i, the staging rows of the verify graph and a mask that
//      hides the later rows (cosine; also the rows written to the staging buffer; lm_head: row i of C rows vs the one-row graph and the argmax)
//   3. measures a chain of dispatches of every graph (median / best ms per dispatch), the lm_head also with the readback of C x vocab logits and the host argmax of every row
//   4. measures the FIXED COST OF A DISPATCH: a chain of N dispatches of the same tiny graph (with 1 and with as many inputs as a block has), the slope of ms against N
//   5. estimates a WHOLE pass: head + the blocks (the number of every kind from the manifest: Gemma 4 E4B 19 sliding-own, 4 full-own, 15 sliding-shared, 3 full-shared) + tail + lm_head, and
//      r = estimated verify pass (C) / estimated decode step in two ways: pure device chain time, and with the host cost per dispatch x the number of dispatches (verify: HEAD + 41 blocks + TAIL + lm_head = 44;
//      decode: the shipped chain of block groups = 17 with blocks_per_graph 3; the decode chain of single blocks = 44 is printed too). GO if r (with the host cost) <= go (2.5), else NO-GO as single blocks.
// URL: specverifygemma.html?dir=../packages/specverify-bench-gemma4/&device=npu&L=1024,4096&verify=4,8
//   dir      the directory with specverify-gemma4.json + graphs/ (default ../packages/specverify-bench-gemma4/)
//   device   npu | gpu | cpu (default npu)
//   L        cache lengths (default 1024,4096: the graphs must have been generated for them)
//   verify   verify row counts C (default 4,8; C = 1, the decode graphs, is always measured)
//   lm       lm_head row counts (default 1 + the verify counts; every verify C needs its lm_head for the whole-pass estimate)
//   kinds    block kinds to measure: so,fo,ss,fs (sliding / full x own / shared) or the full names, default all four
//   parts    blocks,head,tail,lm (default all; the whole-pass estimate needs all of them)
//   chain    dispatches per timed chain (default 24)      rounds  timed rounds per graph, interleaved (default 7)       sets  distinct weight + cache sets the dispatches rotate through (default 6)
//   lmChain  chain length of the lm_head (default 6)      check   1 (default) | 0: the on-device check against the decode graph
//   hostN    chain lengths of the dispatch cost probe (default 1,8,64)     hostRounds  rounds of the probe (default 15)
//   go       the threshold of r (default 2.5)
import { loadGraph } from "../../lib/runtime/index.js";

const query = new URLSearchParams(location.search);
const param = (name, fallback) => query.get(name) ?? fallback;
const list = (name, fallback) => { const v = param(name, fallback); return v === "none" || v === "" ? [] : v.split(",").map(Number); };
const dir = new URL(param("dir", "../packages/specverify-bench-gemma4/"), location.href).href, deviceType = param("device", "npu");
const lengths = list("L", "1024,4096"), verifyRows = list("verify", "4,8").filter((c) => c > 1);
const lmRows = [...new Set([1, ...(query.has("lm") ? list("lm", "") : verifyRows)])].sort((a, b) => a - b);
const chain = +param("chain", 24), rounds = +param("rounds", 7), maxSets = +param("sets", 6), lmChain = +param("lmChain", 6), check = param("check", "1") === "1";
const hostN = list("hostN", "1,8,64"), hostRounds = +param("hostRounds", 15), goBelow = +param("go", 2.5);
const parts = new Set(param("parts", "blocks,head,tail,lm").split(","));
const CODES = { so: "sliding_attention_own", fo: "full_attention_own", ss: "sliding_attention_shared", fs: "full_attention_shared" }, CODE_OF = Object.fromEntries(Object.entries(CODES).map(([k, v]) => [v, k]));
const kindsWanted = param("kinds", "so,fo,ss,fs").split(",").map((k) => CODES[k] ?? k);
const byId = (id) => document.getElementById(id);
const start = performance.now();
const log = (message) => { byId("out").textContent += `[${((performance.now() - start) / 1000).toFixed(1).padStart(6)} s] ${message}\n`; console.log(message); fetch("/log", { method: "POST", body: JSON.stringify({ experiment: "specverifygemma", message }) }).catch(() => {}); };
const count = (shape) => shape.reduce((a, b) => a * b, 1);
const bytesOf = { float32: 4, float16: 2, int32: 4, int8: 1, uint8: 1, int4: 0.5 };
const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
const fmt = (x, d = 2) => (x === undefined || x === null || Number.isNaN(x) ? "n/a" : x.toFixed(d));
const GOOD = 0.998;   // cosine of a row of the verify graph against the decode graph below which the check says MISMATCH (float16 boundaries; the compute inside is float32 or float16)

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
const MAXROWS = 64;   // rows of the shared base data: row i of every graph is base row i
const pools = new Map();
const pool = (name, width) => { const key = `${name}:${width}`; if (!pools.has(key)) pools.set(key, gaussHalf(MAXROWS * width, 0.5)); return pools.get(key); };
const ROWWISE = new Set(["residual", "attention_output", "per_layer_input", "hidden_states", "ple_token", "final_hidden_states"]);   // [1, rows, width] inputs: row i is base row i

/** the inputs of ONE graph that are not weights / cache: g = { P, filled, rows } (rows: which base rows the graph rows are: [0 .. C-1] normally, [i] for the check of row i) */
function ownData(spec, g, staging) {
    const n = count(spec.shape), name = spec.name, { P, filled, rows } = g, m = rows.length, f16 = (len) => new Float16Array(len);
    if (ROWWISE.has(name)) { const width = spec.shape[2], out = f16(m * width), src = pool(name, width); rows.forEach((row, r) => out.set(src.subarray(row * width, (row + 1) * width), r * width)); return out; }
    if (name === "rope_cos" || name === "rope_sin") {
        const hd = spec.shape[3], out = f16(m * hd);
        rows.forEach((row, r) => { const pos = P + filled + row; for (let j = 0; j < hd / 2; j++) { const a = pos * Math.pow(10000, -2 * j / hd), v = name === "rope_cos" ? Math.cos(a) : Math.sin(a); out[r * hd + j] = v; out[r * hd + j + hd / 2] = v; } });
        return out;
    }
    if (name === "attention_mask") {   // [1,1,m,P+R]: the whole main cache + the staging rows 0 .. filled + row (the staging rows that were there and the rows of the draft up to this one)
        const T = spec.shape[3], out = f16(n).fill(NEG);
        rows.forEach((row, r) => { out.fill(0, r * T, r * T + P); out.fill(0, r * T + P, r * T + P + filled + row + 1); });
        return out;
    }
    if (name === "staging_row_selector") { const out = f16(n); rows.forEach((row, r) => { out[(filled + row) * m + r] = 1; }); return out; }   // [1,1,R,m]
    if (name === "staging_rows_to_keep") { const out = f16(n).fill(1); rows.forEach((row) => { out[filled + row] = 0; }); return out; }       // [1,1,R,1]
    if (name === "staging_key" || name === "staging_value") return staging(spec);
    return gaussHalf(n, 0.5);
}

function weightData(spec) {
    const n = count(spec.shape);
    if (spec.dataType === "int4") return randomBytes(Math.ceil(n / 2));
    if (spec.name.endsWith("_scale")) return new Float16Array(n).fill(0.004);
    if (spec.name.endsWith("_gamma") || spec.name === "layer_scalar") return new Float16Array(n).fill(1);
    return gaussHalf(n, 0.05);
}

const cosine = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / Math.sqrt(x * y); };
const maxDiff = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const finite = (a) => { for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i])) return false; return true; };
const argmax = (a, from, to) => { let best = from, bestValue = -Infinity; for (let i = from; i < to; i++) if (a[i] > bestValue) { bestValue = a[i]; best = i; } return best - from; };
const destroyAll = (tensors) => tensors.forEach((t) => t.destroy?.());

async function readAll(ctx, tensor, shape) { const sink = new Float16Array(count(shape)); await ctx.readTensor(tensor, sink); return sink; }

// ---- the cost of a dispatch: a chain of N dispatches of the SAME tiny graph (the device does nothing, so the time per dispatch is the fixed cost: enqueue, binding the inputs, the driver)
async function hostProbe(ctx, inputCounts) {
    const result = {};
    for (const k of inputCounts) {
        try {
            const builder = new MLGraphBuilder(ctx), descriptor = { dataType: "float16", shape: [1, 1, 64] };
            const xs = Array.from({ length: k }, (_, i) => builder.input(`x${i}`, descriptor));
            const y = k === 1 ? builder.add(xs[0], xs[0]) : xs.reduce((a, b) => builder.add(a, b));
            const graph = await builder.build({ y });
            const inputs = {}, tensors = [];
            for (let i = 0; i < k; i++) { const t = await ctx.createTensor({ dataType: "float16", shape: [1, 1, 64], writable: true }); ctx.writeTensor(t, gaussHalf(64, 0.5)); inputs[`x${i}`] = t; tensors.push(t); }
            const out = await ctx.createTensor({ dataType: "float16", shape: [1, 1, 64], readable: true }), sink = new Float16Array(64);
            const run = async (n) => { const s0 = performance.now(); for (let i = 0; i < n; i++) ctx.dispatch(graph, inputs, { y: out }); await ctx.readTensor(out, sink); return performance.now() - s0; };
            await run(30);
            const times = Object.fromEntries(hostN.map((n) => [n, []]));
            for (let round = 0; round < hostRounds; round++) for (const n of hostN) times[n].push(await run(n));
            const med = Object.fromEntries(hostN.map((n) => [n, median(times[n])])), lo = Math.min(...hostN), hi = Math.max(...hostN);
            const perDispatch = Math.max(0, hi > lo ? (med[hi] - med[lo]) / (hi - lo) : med[hi] / hi);
            result[k] = { perDispatch, med };
            log(`HOST tiny graph with ${k} input(s): ${hostN.map((n) => `chain of ${n}: ${fmt(med[n], 3)} ms`).join(" | ")} | fixed cost per dispatch ${fmt(perDispatch, 4)} ms (slope ${lo} .. ${hi})`);
            graph.destroy?.(); destroyAll(tensors); out.destroy?.();
        } catch (error) { log(`HOST probe with ${k} input(s): FAILED ${error?.message || error}`); }
    }
    return result;
}

// ---- tail + blocks + head: the groups of graphs that differ in C only (same weights and cache shapes) are timed together, interleaved
/** entries: [{ key, C, doc, ... }] of one group (the C = 1 decode graph and the verify graphs of one kind at one L); returns { C: median ms } */
async function runGroup(ctx, label, L, entries, summaryOut) {
    const P = L === undefined ? 0 : L - 1, runs = [];
    // 1. build every graph (a graph that does not build is reported and left out)
    for (const e of entries) {
        e.doc = await (await fetch(new URL(e.entry.file, dir))).json();
        const t0 = performance.now();
        try {
            const builder = new MLGraphBuilder(ctx), { outputs } = loadGraph(builder, e.doc, () => { throw new Error("no external constants expected"); });
            e.graph = await builder.build(outputs); e.buildMs = performance.now() - t0; runs.push(e);
            log(`${label} C=${e.C}: built in ${(e.buildMs / 1000).toFixed(1)} s (${e.doc.nodes.length} nodes)`);
        } catch (error) { log(`${label} C=${e.C}: BUILD FAILED ${error?.message || error}`); }
    }
    if (!runs.length) return {};
    // 2. the shared weight / cache sets (the same shapes for every graph of the group)
    const first = runs[0].doc, shareable = (s) => s.role === "weight" || s.name.startsWith("past_");
    const setBytes = first.inputs.filter(shareable).reduce((sum, s) => sum + count(s.shape) * bytesOf[s.dataType], 0);
    const sets = Math.max(2, Math.min(maxSets, Math.floor(1.6e9 / Math.max(1, setBytes)))), weightCache = new Map(), shared = [];
    for (let s = 0; s < sets; s++) {
        const set = {};
        for (const spec of first.inputs.filter(shareable)) {
            const t = await ctx.createTensor({ dataType: spec.dataType, shape: spec.shape, writable: true });
            if (!weightCache.has(spec.name)) weightCache.set(spec.name, spec.name.startsWith("past_") ? gaussHalf(count(spec.shape), 0.2) : weightData(spec));
            ctx.writeTensor(t, weightCache.get(spec.name)); set[spec.name] = t;
        }
        shared.push(set);
    }
    const kvBytes = first.inputs.filter((s) => s.name.startsWith("past_")).reduce((sum, s) => sum + count(s.shape) * 2, 0);
    log(`${label}: ${sets} weight + cache sets of ${(setBytes / 2 ** 20).toFixed(0)} MiB rotating (${(kvBytes / 2 ** 20).toFixed(0)} MiB of them KV cache)`);
    // the staging buffer content is the same for every graph of the group (a shared layer reads the producer's staging buffer after its update)
    const stagingCache = new Map(), staging = (spec) => { if (!stagingCache.has(spec.name)) stagingCache.set(spec.name, gaussHalf(count(spec.shape), 0.2)); return stagingCache.get(spec.name); };
    // 3. the tensors of every graph + the dispatch sets
    for (const e of runs.slice()) {
        try {
            const mask = e.doc.inputs.find((s) => s.name === "attention_mask"), stagingKey = e.doc.inputs.find((s) => s.name === "staging_key"), R = mask ? mask.shape[3] - P : 0;
            e.g = { P, filled: stagingKey ? Math.min(4, stagingKey.shape[2] - e.C) : 0, rows: Array.from({ length: e.C }, (_, i) => i) };
            e.own = {};
            for (const spec of e.doc.inputs) if (!shareable(spec)) { e.own[spec.name] = await ctx.createTensor({ dataType: spec.dataType, shape: spec.shape, writable: true }); ctx.writeTensor(e.own[spec.name], ownData(spec, e.g, staging)); }
            e.inputSets = shared.map((set) => ({ ...e.own, ...set }));
            e.outputs = {};
            for (const o of e.doc.outputs) e.outputs[o.name] = await ctx.createTensor({ dataType: o.dataType, shape: o.shape, readable: true });
            const head = e.doc.outputs[0], sink = new Float16Array(count(head.shape));
            e.run = async (n) => { const s0 = performance.now(); for (let i = 0; i < n; i++) ctx.dispatch(e.graph, e.inputSets[i % sets], e.outputs); await ctx.readTensor(e.outputs[head.name], sink); return performance.now() - s0; };
            await e.run(3);
            e.finite = finite(sink);
            if (!e.finite) log(`${label} C=${e.C}: output NOT FINITE`);
            e.R = R;
        } catch (error) { log(`${label} C=${e.C}: RUN FAILED ${error?.message || error}`); runs.splice(runs.indexOf(e), 1); e.graph.destroy?.(); }
    }
    // 4. correctness on the device: row i of a verify graph = the decode graph (C = 1) fed with row i, the staging rows of the verify graph and a mask that hides the later rows
    const decode = runs.find((e) => e.C === 1);
    if (check && decode) {
        for (const e of runs.filter((r) => r.C > 1)) {
            try {
                if (e.R !== decode.R) { log(`CHECK ${label} C=${e.C}: not checked (the staging buffer of the decode graph has ${decode.R} rows, this one ${e.R})`); continue; }
                ctx.dispatch(e.graph, e.inputSets[0], e.outputs);
                const got = {};
                for (const o of e.doc.outputs) got[o.name] = await readAll(ctx, e.outputs[o.name], o.shape);
                const kvOut = e.doc.outputs.filter((o) => o.name.startsWith("updated_")).map((o) => o.name), rowsToCheck = [...new Set([0, 1, Math.floor(e.C / 2), e.C - 1])].filter((i) => i < e.C);
                const kvShape = kvOut.length ? e.doc.outputs.find((o) => o.name === kvOut[0]).shape : null;   // [1, kvHeads, R, hd]
                const rowOfStaging = (data, row) => { const [, heads, rowsTotal, hd] = kvShape, out = new Float16Array(heads * hd); for (let h = 0; h < heads; h++) out.set(data.subarray((h * rowsTotal + row) * hd, (h * rowsTotal + row + 1) * hd), h * hd); return out; };
                const report = []; let worst = 1, worstDiff = 0;
                for (const i of rowsToCheck) {
                    const g = { ...decode.g, filled: e.g.filled, rows: [i] };
                    for (const spec of decode.doc.inputs) if (!shareable(spec)) {
                        const fromVerify = spec.name === "staging_key" && got.updated_key ? got.updated_key : spec.name === "staging_value" && got.updated_value ? got.updated_value : null;   // an own layer: the staging rows the verify graph wrote
                        ctx.writeTensor(decode.own[spec.name], fromVerify ?? ownData(spec, g, staging));
                    }
                    ctx.dispatch(decode.graph, decode.inputSets[0], decode.outputs);
                    const cos = {}, diff = {};
                    for (const o of decode.doc.outputs) {
                        const want = await readAll(ctx, decode.outputs[o.name], o.shape);
                        let a, b;
                        if (o.name.startsWith("updated_")) { a = rowOfStaging(want, e.g.filled + i); b = rowOfStaging(got[o.name], e.g.filled + i); }   // the row this step wrote into the staging buffer
                        else { const width = want.length; a = want; b = got[o.name].subarray(i * width, (i + 1) * width); }
                        const part = o.name.startsWith("ple_") ? "ple" : o.name.replace("next_", "").replace("updated_", "staging_");
                        const c = cosine(a, b), d = maxDiff(a, b);
                        cos[part] = Math.min(cos[part] ?? 1, c); diff[part] = Math.max(diff[part] ?? 0, d);
                        worst = Math.min(worst, c); worstDiff = Math.max(worstDiff, d);
                    }
                    report.push(`row ${i}: ${Object.keys(cos).map((p) => `${p} cos ${cos[p].toFixed(5)} max|d| ${diff[p].toFixed(4)}`).join(", ")}`);
                }
                log(`CHECK ${label} C=${e.C} vs the decode graph (C=1), rows ${rowsToCheck.join(",")}: ${worst >= GOOD && Number.isFinite(worst) ? "OK" : "MISMATCH"} (worst cosine ${worst.toFixed(5)}, max|d| ${worstDiff.toFixed(4)}) | ${report.join(" | ")}`);
            } catch (error) { log(`CHECK ${label} C=${e.C}: FAILED ${error?.message || error}`); }
        }
        for (const spec of decode.doc.inputs) if (!shareable(spec)) ctx.writeTensor(decode.own[spec.name], ownData(spec, decode.g, staging));   // the decode graph is timed next: its own data again
    }
    // 5. timing: interleaved rounds, the order rotates
    const times = Object.fromEntries(runs.map((e) => [e.C, []]));
    for (let round = 0; round < rounds; round++) {
        const order = runs.map((_, i) => runs[(i + round) % runs.length]);
        for (const e of order) times[e.C].push((await e.run(chain)) / chain);
    }
    const baseMs = decode ? median(times[1]) : undefined, result = {};
    for (const e of runs) {
        const m = median(times[e.C]), best = Math.min(...times[e.C]);
        result[e.C] = m;
        log(`RESULT ${label} C=${String(e.C).padStart(2)} | build ${(e.buildMs / 1000).toFixed(1)} s | median ${fmt(m, 3)} ms best ${fmt(best, 3)} ms per dispatch | x${baseMs ? fmt(m / baseMs) : "n/a"} of the decode graph | ${fmt(m / e.C, 3)} ms per row${e.finite ? "" : " | NOT FINITE"} | runs ${times[e.C].map((t) => t.toFixed(2)).join(" ")}`);
    }
    for (const e of runs) { destroyAll(Object.values(e.own)); destroyAll(Object.values(e.outputs)); e.graph.destroy?.(); }
    for (const set of shared) destroyAll(Object.values(set));
    summaryOut(result);
    return result;
}

// ---- lm_head for C rows (the table is built as constants, in the parts of the real package): one graph at a time (a copy of the table is 0.67 GB)
async function lmPhase(ctx, table) {
    const V = table.vocab, E = table.hidden, result = {}, reference = [];   // reference[i]: the logits of base row i from the one-row graph
    const provider = (c) => { const n = count(c.shape); if (c.external.startsWith("lm_head_weight")) return randomBytes(n); return new Uint8Array(new Float16Array(n).fill(0.002).buffer); };   // scale 0 / NaN would make it 60x slower
    const hiddenRows = pool("final_hidden_states", E);
    for (const C of lmRows) {
        const entry = table.graphs[`lm/C${C}`]; if (!entry) { log(`lm_head C=${C}: no graph file`); continue; }
        const doc = await (await fetch(new URL(entry.file, dir))).json(), t0 = performance.now();
        let b;
        try {
            const builder = new MLGraphBuilder(ctx), { outputs } = loadGraph(builder, doc, provider);
            const graph = await builder.build(outputs);
            const hidden = await ctx.createTensor({ dataType: "float16", shape: [1, C, E], writable: true }); ctx.writeTensor(hidden, hiddenRows.slice(0, C * E));
            const logits = await ctx.createTensor({ dataType: "float16", shape: [1, C, V], readable: true });
            b = { graph, hidden, logits, sink: new Float16Array(C * V), buildMs: performance.now() - t0 };
            log(`lm_head C=${C}: built in ${((performance.now() - t0) / 1000).toFixed(1)} s (${table.lm_head_parts} table parts)`);
        } catch (error) { log(`lm_head C=${C}: BUILD FAILED ${error?.message || error}`); continue; }
        try {
            const dispatchOnce = () => ctx.dispatch(b.graph, { final_hidden_states: b.hidden }, { logits: b.logits });
            const runChain = async (n) => { const s0 = performance.now(); for (let i = 0; i < n; i++) dispatchOnce(); await ctx.readTensor(b.logits, b.sink); return performance.now() - s0; };   // the readback of the last one only
            await runChain(2);
            if (!finite(b.sink)) log(`lm_head C=${C}: logits NOT FINITE`);
            if (C === 1 && check) {   // the one-row graph is the reference for the others: the logits of every base row
                for (let i = 0; i < Math.max(...lmRows); i++) { ctx.writeTensor(b.hidden, hiddenRows.slice(i * E, (i + 1) * E)); dispatchOnce(); await ctx.readTensor(b.logits, b.sink); reference.push(b.sink.slice(0, V)); }
                ctx.writeTensor(b.hidden, hiddenRows.slice(0, E));
            } else if (check && reference.length >= C) {
                dispatchOnce(); await ctx.readTensor(b.logits, b.sink);
                const rowsReport = []; let worst = 1, sameArgmax = true;
                for (let i = 0; i < C; i++) { const row = b.sink.subarray(i * V, (i + 1) * V), c = cosine(reference[i], row), same = argmax(reference[i], 0, V) === argmax(row, 0, V); worst = Math.min(worst, c); sameArgmax = sameArgmax && same; rowsReport.push(`row ${i} cos ${c.toFixed(5)} max|d| ${maxDiff(reference[i], row).toFixed(3)} argmax ${same ? "same" : "DIFFERENT"}`); }
                log(`CHECK lm_head C=${C} vs the one-row graph: ${worst >= GOOD && sameArgmax ? "OK" : "MISMATCH"} (worst cosine ${worst.toFixed(5)}) | ${rowsReport.join(" | ")}`);
            }
            const chained = [], single = [], argmaxMs = [];
            for (let round = 0; round < rounds; round++) {
                chained.push((await runChain(lmChain)) / lmChain);   // n dispatches, one readback at the end
                const s0 = performance.now(); dispatchOnce(); await ctx.readTensor(b.logits, b.sink); const s1 = performance.now();   // one dispatch + the readback of ALL rows, then the argmax of every row on the host
                let sum = 0; for (let r = 0; r < C; r++) sum += argmax(b.sink, r * V, (r + 1) * V);
                single.push(s1 - s0); argmaxMs.push(performance.now() - s1 + (sum < 0 ? 1 : 0));
            }
            const m = { chained: median(chained), single: median(single), argmax: median(argmaxMs) };
            m.total = m.single + m.argmax;
            result[C] = m;
            log(`RESULT lm_head C=${String(C).padStart(2)} | build ${(b.buildMs / 1000).toFixed(1)} s | chained ${fmt(m.chained, 3)} ms | dispatch + readback of ${C} x ${V} logits ${fmt(m.single)} ms (best ${fmt(Math.min(...single))}) | host argmax of ${C} rows ${fmt(m.argmax)} ms | single + argmax ${fmt(m.total)} ms | runs ${chained.map((t) => t.toFixed(2)).join(" ")}`);
        } catch (error) { log(`lm_head C=${C}: RUN FAILED ${error?.message || error}`); }
        b.graph.destroy?.(); b.hidden.destroy?.(); b.logits.destroy?.();
    }
    return result;
}

async function main() {
    const table = await (await fetch(new URL("specverify-gemma4.json", dir))).json();
    const ctx = await navigator.ml.createContext({ deviceType });
    const { layers, mix, dispatches } = table, allRows = [1, ...verifyRows];
    log(`${table.package}: ${layers} layers, hidden ${table.hidden}, vocab ${table.vocab}, staging ${table.staging_rows} rows, compute ${table.compute}, device ${deviceType}, chain ${chain}, ${rounds} rounds, L ${lengths.join(",")}, verify C ${verifyRows.join(",")}, lm C ${lmRows.join(",")}, kinds ${kindsWanted.map((k) => CODE_OF[k] ?? k).join(",")}, parts ${[...parts].join(",")}`);
    log(`mix: HEAD (${CODE_OF[mix.head]}) + blocks ${Object.entries(mix.blocks).map(([k, n]) => `${n} x ${CODE_OF[k]}`).join(" + ")} + TAIL + lm_head; dispatches: verify ${dispatches.verify}, decode ${dispatches.decode_grouped} (blocks_per_graph ${dispatches.blocks_per_graph}) | ${dispatches.decode_single_blocks} as single blocks`);
    const summary = { host: {}, lm: {}, tail: {}, head: {}, blocks: {} };
    // 1. the fixed cost of a dispatch
    const blockInputs = table.graphs[`block/sliding_attention_own/C1/L${lengths[0]}`]?.inputs.length ?? 30;
    const probe = await hostProbe(ctx, [...new Set([1, blockInputs])]);
    summary.host = Object.fromEntries(Object.entries(probe).map(([k, v]) => [k, v.perDispatch]));
    const hostMs = probe[blockInputs]?.perDispatch ?? probe[1]?.perDispatch;
    // 2. lm_head and tail (no cache length)
    if (parts.has("lm")) summary.lm = await lmPhase(ctx, table);
    if (parts.has("tail")) {
        const entries = allRows.map((C) => ({ C, key: `tail/C${C}`, entry: table.graphs[`tail/C${C}`] })).filter((e) => e.entry || log(`tail C=${e.C}: no graph file`));
        summary.tail = await runGroup(ctx, "tail", undefined, entries, () => {});
    }
    // 3. head and the four kinds of block, per L
    for (const L of lengths) {
        summary.head[L] = {}; summary.blocks[L] = {};
        const groups = [];
        if (parts.has("head")) groups.push({ label: `L=${String(L).padStart(5)} head ${CODE_OF[mix.head]}`, prefix: "head", store: (r) => { summary.head[L] = r; } });
        if (parts.has("blocks")) for (const kind of kindsWanted) groups.push({ label: `L=${String(L).padStart(5)} block ${CODE_OF[kind] ?? kind}`, prefix: `block/${kind}`, store: (r) => { summary.blocks[L][kind] = r; } });
        for (const group of groups) {
            const entries = allRows.map((C) => ({ C, key: `${group.prefix}/C${C}/L${L}`, entry: table.graphs[`${group.prefix}/C${C}/L${L}`] })).filter((e) => e.entry || log(`${group.label} C=${e.C}: no graph file (not generated for this L?)`));
            if (entries.length) await runGroup(ctx, group.label, L, entries, group.store);
        }
    }
    // 4. whole-pass estimates
    const KINDS = Object.keys(mix.blocks);
    const estimate = (L, C) => {
        const missing = []; let device = 0; const detail = [];
        const add = (label, n, ms) => { if (ms === undefined) { missing.push(label); return; } device += n * ms; detail.push(`${n} x ${label} ${fmt(ms, 2)}`); };
        add("head", 1, summary.head[L]?.[C]);
        for (const kind of KINDS) add(CODE_OF[kind], mix.blocks[kind], summary.blocks[L]?.[kind]?.[C]);
        add("tail", 1, summary.tail[C]);
        add("lm_head+readback+argmax", 1, summary.lm[C]?.total);
        return { device, detail, missing };
    };
    const hostText = hostMs === undefined ? "no host cost measured: device chain only" : `host cost ${fmt(hostMs, 4)} ms per dispatch`;
    log(`PASS model: ${layers} layers = HEAD + ${layers - 1} blocks + TAIL + lm_head; ${hostText}`);
    for (const L of lengths) {
        const decodeStep = estimate(L, 1);
        if (decodeStep.missing.length) { log(`PASS L=${L}: no decode step estimate (missing: ${decodeStep.missing.join(", ")})`); continue; }
        log(`PASS L=${String(L).padStart(5)} decode C=1: ${fmt(decodeStep.device, 1)} ms device chain (${decodeStep.detail.join(" + ")}); with ${dispatches.decode_grouped} dispatches x host cost: ${fmt(decodeStep.device + dispatches.decode_grouped * (hostMs ?? 0), 1)} ms`);
        for (const C of verifyRows) {
            const v = estimate(L, C);
            if (v.missing.length) { log(`PASS L=${String(L).padStart(5)} verify C=${C}: no estimate (missing: ${v.missing.join(", ")})`); continue; }
            const h = hostMs ?? 0, rDevice = v.device / decodeStep.device, verifyHost = v.device + dispatches.verify * h, decodeHost = decodeStep.device + dispatches.decode_grouped * h;
            const rHost = verifyHost / decodeHost, rSingle = verifyHost / (decodeStep.device + dispatches.decode_single_blocks * h);
            log(`PASS L=${String(L).padStart(5)} verify C=${C}: ${fmt(v.device, 1)} ms device chain (${v.detail.join(" + ")}) | with ${dispatches.verify} dispatches x host cost: ${fmt(verifyHost, 1)} ms`);
            log(`R L=${String(L).padStart(5)} C=${C}: r device chain ${fmt(rDevice)} | r with host cost ${fmt(rHost)} (decode ${dispatches.decode_grouped} dispatches) | r with host cost, decode as single blocks (${dispatches.decode_single_blocks} dispatches) ${fmt(rSingle)} | ${fmt(verifyHost / C, 1)} ms per row (a decode step is ${fmt(decodeHost, 1)} ms per token)`);
            log(`VERDICT L=${String(L).padStart(5)} C=${C}: r ${fmt(rHost)} (${hostMs === undefined ? "device chain only" : "with host cost"}) ${rHost <= goBelow ? `<= ${goBelow}: GO` : `> ${goBelow}: NO-GO as single blocks, try groups`}${rDevice <= goBelow ? "" : " (device chain alone is above the threshold too)"}`);
        }
    }
    log(`SUMMARY ${JSON.stringify(summary)}`);
    log("DONE");
    byId("status").textContent = "done";
}
main().catch((e) => { log(`ERROR ${e?.stack || e}`); byId("status").textContent = "failed"; });
