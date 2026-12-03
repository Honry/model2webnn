// Speculative decoding, the question of the COST (and the correctness) of verification on Qwen3.5-4B (24 Gated DeltaNet layers with a fixed-size conv + recurrent state, 8 full attention layers with a KV cache):
// is one pass of C rows (a draft) through the whole model cheap enough against a decode step (1 row), and can the pass be REPEATED with only the accepted rows (option (a) of the design note: the state before
// the pass is kept, a rejected round runs the pass again with the first k rows valid)? A SPIKE with random weights (timing + correctness against the decode graph), nothing of the runtime. The graphs come from
// python/tools/spec_verify_bench_graphs_qwen35.py (bench/packages/specverify-bench-qwen35/, manifest specverify-qwen35.json):
//   block/linear_attention/C<C>/<core>   BLOCK with a Gated DeltaNet attention half. C = 1: the decode block. C > 1: the VERIFY block: C rows through the recurrence in one dispatch, conv_state / recurrent_state in
//                                        and out; controls valid_mask [1,1,C,1] (1 = fed, 0 = no-op row) and conv_select [1,3,C+3,1] (one-hot: new conv state = rows k .. k+2 of [3 state rows | C rows]).
//                                        core "unrolled" = C decode steps inside the graph (M = 1 matmuls), "chunk" = the prefill sub-chunk core on 16 rows (padded in the graph)
//   block/full_attention/C<C>/L<L>       BLOCK with a full attention half: C > 1: the STAGED VERIFY block (main cache read-only, C rows into the staging buffer, causal mask inside it)
//   head/C<C>/<core>   HEAD (attention half of layer 0, a linear layer)    adv/C<C>/<core>  EXPERIMENT option (c): ONLY the new states of a linear layer (no feed-forward half, no output projection)
//   tail/C<C>   TAIL (all rows for C > 1)    lm/C<C>   lm_head of C rows (real parts split)    group/<kinds>/C<C>/L<L>[/<core>]   the same blocks in GROUPS of 4 (the decode chain of the package)
// What it does, per graph group (the C = 1 decode graph and the verify graphs of one kind, core and L):
//   1. builds every graph (a graph that does not build is reported as BUILD FAILED with the exact message and left out, the others go on)
//   2. checks ON THE DEVICE against the decode graph (C = 1) fed row by row with the state (conv, recurrent, staging) carried from step to step: row i of the verify outputs, the state after C rows; then the RE-RUN:
//      the verify graph with only the first k rows valid must give the state of k decode steps and the same first k rows (k = 1, C/2, C-1). A state is compared whole AND as the change it made (cosine of
//      state - state before), because a state that did not move at all would pass a whole-state cosine
//   3. measures a chain of dispatches of every graph (median / best ms per dispatch), the lm_head also with the readback of C x vocab logits and the host argmax of every row
//   4. measures the FIXED COST OF A DISPATCH (a chain of N dispatches of one tiny graph, with 1 / a block's / a group's number of inputs)
//   5. estimates a WHOLE pass (HEAD + 23 linear blocks + 8 full blocks + TAIL + lm_head, or with the groups of 4) and r = verify pass (C) / decode step: device chain, with the host cost, single blocks vs groups; the
//      price of a rejected round under option (a) (2 passes) and two cheaper re-runs (the linear blocks only, with the inputs the first pass kept; the state-advance graphs), the tokens per round that pay for it
// URL: specverifyqwen35.html?dir=../packages/specverify-bench-qwen35/&device=npu&L=1024,4096&verify=4,8
//   dir      the directory with specverify-qwen35.json + graphs/ (default ../packages/specverify-bench-qwen35/)       device   npu | gpu | cpu (default npu)
//   L        cache lengths (default 1024,4096: the graphs must have been generated for them)        verify  verify row counts C (default 4,8; C = 1, the decode graphs, is always measured; 16 if generated)
//   cores    recurrence cores of the linear verify blocks: unrolled,chunk (default both)        lm      lm_head row counts (default 1 + the verify counts)
//   parts    blocks,head,adv,tail,lm,groups (default all; the estimate needs blocks, head, tail, lm; the grouped estimate also groups; rerun (c) needs adv)
//   chain    dispatches per timed chain (default 24)    rounds  timed rounds per graph, interleaved (default 7)    sets  weight sets the dispatches rotate through (default 6)    setMB  cap of the bytes of the sets (default 1400)
//   lmChain  chain length of the lm_head (default 6)    check   1 (default) | 0: the on-device check against the decode graph    filled  staging rows already filled in the full attention checks (default 3)
//   hostN    chain lengths of the dispatch cost probe (default 1,8,64)    hostRounds  rounds of the probe (default 15)    go  the threshold of r (default 2.5)    accept  acceptance rates of the round table (default 0.85,0.5)
import { loadGraph } from "../../lib/runtime/index.js";

const query = new URLSearchParams(location.search);
const param = (name, fallback) => query.get(name) ?? fallback;
const list = (name, fallback) => { const v = param(name, fallback); return v === "none" || v === "" ? [] : v.split(",").map(Number); };
const dir = new URL(param("dir", "../packages/specverify-bench-qwen35/"), location.href).href, deviceType = param("device", "npu");
const lengths = list("L", "1024,4096"), verifyRows = list("verify", "4,8").filter((c) => c > 1), cores = param("cores", "unrolled,chunk").split(",").filter(Boolean);
const lmRows = [...new Set([1, ...(query.has("lm") ? list("lm", "") : verifyRows)])].sort((a, b) => a - b);
const chain = +param("chain", 24), rounds = +param("rounds", 7), maxSets = +param("sets", 6), setCap = +param("setMB", 1400) * 1e6, lmChain = +param("lmChain", 6), check = param("check", "1") === "1", filled = +param("filled", 3);
const hostN = list("hostN", "1,8,64"), hostRounds = +param("hostRounds", 15), goBelow = +param("go", 2.5), acceptRates = list("accept", "0.85,0.5");
const parts = new Set(param("parts", "blocks,head,adv,tail,lm,groups").split(","));
const byId = (id) => document.getElementById(id);
const start = performance.now();
const tally = { ok: 0, mismatch: 0, failed: 0, build: 0, runFailed: 0 };
const log = (message) => {
    if (message.startsWith("CHECK ")) { if (/: OK \(/.test(message)) tally.ok++; else if (/: MISMATCH \(/.test(message)) tally.mismatch++; else if (/FAILED/.test(message)) tally.failed++; }
    if (/BUILD FAILED/.test(message)) tally.build++;
    if (/RUN FAILED/.test(message)) tally.runFailed++;
    byId("out").textContent += `[${((performance.now() - start) / 1000).toFixed(1).padStart(6)} s] ${message}\n`; console.log(message); fetch("/log", { method: "POST", body: JSON.stringify({ experiment: "specverifyqwen35", message }) }).catch(() => {}); };
const count = (shape) => shape.reduce((a, b) => a * b, 1);
const bytesOf = { float32: 4, float16: 2, int32: 4, int8: 1, uint8: 1, int4: 0.5 };
const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
const fmt = (x, d = 2) => (x === undefined || x === null || Number.isNaN(x) ? "n/a" : x.toFixed(d));
const GOOD = 0.998;   // cosine of a row / a state of the verify graph against the decode graph below which the check says MISMATCH (float16 boundaries; the compute inside is float32 or float16)
const baseName = (name) => name.replace(/^b\d+_/, "");   // a block group prefixes the inputs / outputs of block j with b<j>_
const prefixOf = (name) => name.slice(0, name.length - baseName(name).length);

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
const ROWWISE = new Set(["residual", "attention_output", "hidden_states", "final_hidden_states"]);   // [1, rows, width] inputs: row i is base row i
const CARRIED = { new_conv_state: "conv_state", new_recurrent_state: "recurrent_state", updated_key: "staging_key", updated_value: "staging_value" };   // output -> the input it becomes in the next step
const STATE_INPUTS = new Set(Object.values(CARRIED));
const initialCache = new Map();
/** the state a pass starts from: the same bytes for every graph of a group (by input name) */
const initial = (spec) => {
    if (!initialCache.has(spec.name)) initialCache.set(spec.name, gaussHalf(count(spec.shape), baseName(spec.name) === "conv_state" ? 0.5 : baseName(spec.name) === "recurrent_state" ? 0.1 : 0.2));
    return initialCache.get(spec.name);
};

/** the inputs of ONE graph that are not weights / caches: g = { P, filled, rows, valid } (rows: which base rows the graph rows are: [0 .. C-1] normally, [i] for the check of step i; valid: the rows that are fed) */
function ownData(spec, g) {
    const n = count(spec.shape), name = baseName(spec.name), { P, filled: first, rows } = g, m = rows.length, f16 = (len) => new Float16Array(len), valid = g.valid ?? m;
    if (ROWWISE.has(name)) { const width = spec.shape[2], out = f16(m * width), src = pool(name, width); rows.forEach((row, r) => out.set(src.subarray(row * width, (row + 1) * width), r * width)); return out; }
    if (name === "rope_cos" || name === "rope_sin") {
        const hd = spec.shape[3], out = f16(m * hd);
        rows.forEach((row, r) => { const pos = P + first + row; for (let j = 0; j < hd / 2; j++) { const a = pos * Math.pow(10000, -2 * j / hd), v = name === "rope_cos" ? Math.cos(a) : Math.sin(a); out[r * hd + j] = v; out[r * hd + j + hd / 2] = v; } });
        return out;
    }
    if (name === "attention_mask") {   // [1,1,m,P+R]: the whole main cache + the staging rows 0 .. first + row (the staging rows that were there and the rows of the draft up to this one)
        const T = spec.shape[3], out = f16(n).fill(NEG);
        rows.forEach((row, r) => { out.fill(0, r * T, r * T + P); out.fill(0, r * T + P, r * T + P + first + row + 1); });
        return out;
    }
    if (name === "staging_row_selector") { const out = f16(n); rows.forEach((row, r) => { out[(first + row) * m + r] = 1; }); return out; }   // [1,1,R,m]
    if (name === "staging_rows_to_keep") { const out = f16(n).fill(1); rows.forEach((row) => { out[first + row] = 0; }); return out; }         // [1,1,R,1]
    if (name === "valid_mask") { const out = f16(n); for (let r = 0; r < valid; r++) out[r] = 1; return out; }                                   // [1,1,m,1]: the first `valid` rows are fed
    if (name === "conv_select") { const out = f16(n); for (let j = 0; j < 3; j++) out[j * (m + 3) + valid + j] = 1; return out; }                  // [1,3,m+3,1]: new conv state = rows valid .. valid + 2 of [3 state rows | m rows]
    if (STATE_INPUTS.has(name)) return initial(spec);
    return gaussHalf(n, 0.5);
}

function weightData(spec) {
    const n = count(spec.shape), name = baseName(spec.name);
    if (spec.dataType === "int4") return randomBytes(Math.ceil(n / 2));
    if (name.endsWith("_scale")) return new Float16Array(n).fill(0.004);
    if (name.endsWith("_gamma")) return new Float16Array(n).fill(1);
    if (name === "decay_rate") return new Float16Array(n).fill(0.5);   // exp(A_log) > 0: the decay g = -decay * softplus(..) stays <= 0
    return gaussHalf(n, 0.05);
}

const cosine = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / Math.sqrt(x * y); };
const maxDiff = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const minus = (a, b) => { const out = new Float32Array(a.length); for (let i = 0; i < a.length; i++) out[i] = a[i] - b[i]; return out; };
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

// ---- the check: the decode graph (C = 1) fed row by row, the state carried from step to step by the host
/** runs the decode graph `steps` times; returns { rows: [{ output name: data }], history: [Map(input name -> data) before step 0, after step 0, ...] } */
async function sequentialDecode(ctx, decode, steps, g) {
    const own = (spec) => !(spec.role === "weight" || baseName(spec.name).startsWith("past_"));
    let carry = new Map(decode.doc.inputs.filter((s) => STATE_INPUTS.has(baseName(s.name))).map((s) => [s.name, initial(s)]));
    const history = [carry], rows = [];
    for (let i = 0; i < steps; i++) {
        for (const spec of decode.doc.inputs.filter(own)) ctx.writeTensor(decode.own[spec.name], carry.get(spec.name) ?? ownData(spec, { ...g, rows: [i] }));
        ctx.dispatch(decode.graph, decode.inputSets[0], decode.outputs);
        const out = {};
        for (const o of decode.doc.outputs) out[o.name] = await readAll(ctx, decode.outputs[o.name], o.shape);
        rows.push(out);
        carry = new Map(carry);
        for (const o of decode.doc.outputs) { const input = CARRIED[baseName(o.name)]; if (input) carry.set(prefixOf(o.name) + input, out[o.name]); }
        history.push(carry);
    }
    return { rows, history };
}

/** compares one verify (or state-advance) run `got` with `valid` rows fed against the decode reference: rows < valid of the row-wise outputs, the states after `valid` rows (whole and as the change they made) */
function compareWithDecode(e, got, reference, valid) {
    const parts = {};
    const note = (part, c, d) => { const p = (parts[part] ??= { cos: 1, diff: 0 }); p.cos = Math.min(p.cos, c); p.diff = Math.max(p.diff, d); };
    for (const o of e.doc.outputs) {
        const base = baseName(o.name), input = CARRIED[base];
        if (input) {
            if (base.startsWith("updated_") && valid < e.C) continue;   // the staging rows of a pass with fewer valid rows are not committed
            const want = reference.history[valid].get(prefixOf(o.name) + input), before = reference.history[0].get(prefixOf(o.name) + input), data = got[o.name];
            note(base, cosine(want, data), maxDiff(want, data));
            note(`${base} (change)`, cosine(minus(want, before), minus(data, before)), 0);
        } else if (o.shape.length === 3 && o.shape[1] === e.C) {
            const width = o.shape[2];
            for (let i = 0; i < valid; i++) note(base, cosine(reference.rows[i][o.name], got[o.name].subarray(i * width, (i + 1) * width)), maxDiff(reference.rows[i][o.name], got[o.name].subarray(i * width, (i + 1) * width)));
        }
    }
    const names = Object.keys(parts), worst = Math.min(...names.map((n) => parts[n].cos)), worstDiff = Math.max(...names.map((n) => parts[n].diff));
    return { worst, worstDiff, text: names.map((n) => `${n} cos ${parts[n].cos.toFixed(5)}${parts[n].diff ? ` max|d| ${parts[n].diff.toFixed(4)}` : ""}`).join(", ") };
}

// ---- tail + blocks + head + groups: the graphs of a group that differ in C / core only (same weights and cache shapes) are timed together, interleaved
/** entries: [{ C, core, entry, series? }] of one group (the C = 1 decode graph and the verify graphs of one kind at one L); store({ series: { tag: { C: median ms } } }) series = "main" unless the entry says
 *  otherwise (head and state-advance graphs share a group), tag = core ("decode" for C = 1, "any" if no core) */
async function runGroup(ctx, label, L, entries, store) {
    const P = L === undefined ? 0 : L - 1, runs = [], tagOf = (e) => (e.C === 1 ? "decode" : e.core ?? "any"), nameOf = (e) => `${label}${e.series === "adv" ? " (state advance)" : ""} C=${e.C}${e.C > 1 && e.core ? ` ${e.core}` : ""}`;
    const shareable = (s) => s.role === "weight" || baseName(s.name).startsWith("past_");
    // 1. build every graph (a graph that does not build is reported and left out)
    for (const e of entries) {
        e.doc = await (await fetch(new URL(e.entry.file, dir))).json();
        const t0 = performance.now();
        try {
            const builder = new MLGraphBuilder(ctx), { outputs } = loadGraph(builder, e.doc, () => { throw new Error("no external constants expected"); });
            e.graph = await builder.build(outputs); e.buildMs = performance.now() - t0; runs.push(e);
            log(`${nameOf(e)}: built in ${(e.buildMs / 1000).toFixed(1)} s (${e.doc.nodes.length} nodes)`);
        } catch (error) { log(`${nameOf(e)}: BUILD FAILED ${error?.message || error}`); }
    }
    if (!runs.length) return {};
    // 2. the shared weight / cache sets: the union of the shareable inputs of the graphs of the group (a state-advance graph has fewer than the head)
    const specs = new Map();
    for (const e of runs) for (const s of e.doc.inputs.filter(shareable)) if (!specs.has(s.name)) specs.set(s.name, s);
    const setBytes = [...specs.values()].reduce((sum, s) => sum + count(s.shape) * bytesOf[s.dataType], 0);
    const sets = Math.max(2, Math.min(maxSets, Math.floor(setCap / Math.max(1, setBytes)))), weightCache = new Map(), shared = [];
    for (let s = 0; s < sets; s++) {
        const set = {};
        for (const spec of specs.values()) {
            const t = await ctx.createTensor({ dataType: spec.dataType, shape: spec.shape, writable: true });
            if (!weightCache.has(spec.name)) weightCache.set(spec.name, baseName(spec.name).startsWith("past_") ? gaussHalf(count(spec.shape), 0.2) : weightData(spec));
            ctx.writeTensor(t, weightCache.get(spec.name)); set[spec.name] = t;
        }
        shared.push(set);
    }
    log(`${label}: ${sets} weight + cache sets of ${(setBytes / 2 ** 20).toFixed(0)} MiB rotating`);
    // 3. the tensors of every graph + the dispatch sets
    const fill = (e, g) => { for (const spec of e.doc.inputs) if (!shareable(spec)) ctx.writeTensor(e.own[spec.name], ownData(spec, g)); };
    for (const e of runs.slice()) {
        try {
            const mask = e.doc.inputs.find((s) => s.name === "attention_mask"), stagingKey = e.doc.inputs.find((s) => baseName(s.name) === "staging_key");
            e.g = { P, filled: stagingKey ? Math.min(filled, stagingKey.shape[2] - e.C) : 0, rows: Array.from({ length: e.C }, (_, i) => i), valid: e.C };
            e.R = mask ? mask.shape[3] - P : 0;
            e.own = {};
            for (const spec of e.doc.inputs) if (!shareable(spec)) e.own[spec.name] = await ctx.createTensor({ dataType: spec.dataType, shape: spec.shape, writable: true });
            fill(e, e.g);
            e.inputSets = shared.map((set) => ({ ...e.own, ...Object.fromEntries(e.doc.inputs.filter(shareable).map((s) => [s.name, set[s.name]])) }));
            e.outputs = {};
            for (const o of e.doc.outputs) e.outputs[o.name] = await ctx.createTensor({ dataType: o.dataType, shape: o.shape, readable: true });
            const head = e.doc.outputs[0], sink = new Float16Array(count(head.shape));
            e.run = async (n) => { const s0 = performance.now(); for (let i = 0; i < n; i++) ctx.dispatch(e.graph, e.inputSets[i % sets], e.outputs); await ctx.readTensor(e.outputs[head.name], sink); return performance.now() - s0; };
            await e.run(3);
            e.finite = finite(sink);
            if (!e.finite) log(`${nameOf(e)}: output NOT FINITE`);
        } catch (error) { log(`${nameOf(e)}: RUN FAILED ${error?.message || error}`); runs.splice(runs.indexOf(e), 1); e.graph.destroy?.(); }
    }
    // 4. correctness on the device: the verify graph (all rows fed, and a RE-RUN with the first k rows fed) = the decode graph (C = 1) fed row by row, the state carried from step to step
    const decode = runs.find((e) => e.C === 1);
    if (check && decode) {
        const verifyRuns = runs.filter((r) => r.C > 1);
        try {
            const reference = verifyRuns.length ? await sequentialDecode(ctx, decode, Math.max(...verifyRuns.map((r) => r.C)), { P, filled, valid: 1 }) : null;
            for (const e of verifyRuns) {
                const kList = [...new Set([e.C, 1, Math.floor(e.C / 2), e.C - 1])].filter((k) => k >= 1 && k <= e.C).sort((a, b) => b - a);
                for (const k of kList) {
                    if (k < e.C && !e.doc.inputs.some((s) => baseName(s.name) === "valid_mask")) continue;   // a graph without the controls cannot be re-run with fewer rows (the full attention block: the staging rows are simply not committed)
                    try {
                        const g = { ...e.g, valid: k };
                        fill(e, g);
                        ctx.dispatch(e.graph, e.inputSets[0], e.outputs);
                        const got = {};
                        for (const o of e.doc.outputs) got[o.name] = await readAll(ctx, e.outputs[o.name], o.shape);
                        const r = compareWithDecode(e, got, reference, k), ok = r.worst >= GOOD && Number.isFinite(r.worst);
                        const kind = k === e.C ? `all ${e.C} rows fed vs ${e.C} decode steps` : `RE-RUN with ${k} of ${e.C} rows valid vs ${k} decode step${k > 1 ? "s" : ""}`;
                        log(`CHECK ${nameOf(e)} ${kind}: ${ok ? "OK" : "MISMATCH"} (worst cosine ${r.worst.toFixed(5)}, max|d| ${r.worstDiff.toFixed(4)}) | ${r.text}`);
                    } catch (error) { log(`CHECK ${nameOf(e)} ${k} valid rows: FAILED ${error?.message || error}`); }
                }
                fill(e, e.g);
            }
            // is the check discriminating? the state after k rows must differ from the state after C rows (else a re-run that ignored the mask would pass)
            if (reference) { const c = Math.max(...verifyRuns.map((r) => r.C)), k = Math.max(1, Math.floor(c / 2));
                for (const [name, before] of reference.history[0]) if (baseName(name) === "recurrent_state") { const x = cosine(minus(reference.history[k].get(name), before), minus(reference.history[c].get(name), before)); log(`CHECK ${label}: the recurrent state after ${k} decode steps vs after ${c}: cosine of the changes ${x.toFixed(4)} (${x < 0.99 ? "the states differ clearly: a re-run that ignored its mask would be caught" : "WEAK: the states barely differ, the re-run check proves little"})`); break; } }
        } catch (error) { log(`CHECK ${label}: FAILED ${error?.message || error}`); }
        fill(decode, decode.g);   // the decode graph is timed next: its own data again
    }
    // 5. timing: interleaved rounds, the order rotates
    const times = new Map(runs.map((e) => [e, []]));
    for (let round = 0; round < rounds; round++) {
        const order = runs.map((_, i) => runs[(i + round) % runs.length]);
        for (const e of order) times.get(e).push((await e.run(chain)) / chain);
    }
    const baseMs = decode ? median(times.get(decode)) : undefined, result = {};
    for (const e of runs) {
        const m = median(times.get(e)), best = Math.min(...times.get(e)), tag = tagOf(e);
        ((result[e.series ?? "main"] ??= {})[tag] ??= {})[e.C] = m;
        log(`RESULT ${nameOf(e)} | build ${(e.buildMs / 1000).toFixed(1)} s | median ${fmt(m, 3)} ms best ${fmt(best, 3)} ms per dispatch | x${baseMs ? fmt(m / baseMs) : "n/a"} of the decode graph | ${fmt(m / e.C, 3)} ms per row${e.finite ? "" : " | NOT FINITE"} | runs ${times.get(e).map((t) => t.toFixed(2)).join(" ")}`);
    }
    for (const e of runs) { destroyAll(Object.values(e.own)); destroyAll(Object.values(e.outputs)); e.graph.destroy?.(); }
    for (const set of shared) destroyAll(Object.values(set));
    store(result);
    return result;
}

// ---- lm_head for C rows (the table is built as constants, in the parts of the real package): one graph at a time (a copy of the table is 0.6 GB)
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

const MiB = 2 ** 20;
async function main() {
    const table = await (await fetch(new URL("specverify-qwen35.json", dir))).json();
    const ctx = await navigator.ml.createContext({ deviceType });
    const { layers, mix, dispatches, memory } = table, allRows = [1, ...verifyRows], G = table.graphs;
    const nLin = mix.blocks.linear_attention, nFull = mix.blocks.full_attention, nLinearLayers = memory.linear_attention_layers, groupCount = {};
    for (const g of table.groups) groupCount[g.key] = (groupCount[g.key] ?? 0) + 1;
    log(`${table.package}: ${layers} layers, hidden ${table.hidden}, vocab ${table.vocab}, staging ${table.staging_rows} rows, compute ${table.compute}, device ${deviceType}, chain ${chain}, ${rounds} rounds, L ${lengths.join(",")}, verify C ${verifyRows.join(",")}, cores ${cores.join(",")}, lm C ${lmRows.join(",")}, parts ${[...parts].join(",")}`);
    log(`mix: HEAD (${mix.head}) + ${nLin} linear blocks + ${nFull} full attention blocks + TAIL + lm_head; groups of ${dispatches.blocks_per_graph}: ${Object.entries(groupCount).map(([k, n]) => `${n} x ${k}`).join(" + ")}; dispatches: decode ${dispatches.decode_grouped} grouped | ${dispatches.decode_single} as single blocks; verify ${dispatches.verify_single} as single blocks | ${dispatches.verify_grouped} grouped; re-run of the linear layers only ${dispatches.rerun_linear_only}`);
    log(`MEM staging buffer of the ${memory.full_attention_layers} full attention layers: ${(memory.staging_bytes_all_full_layers / MiB).toFixed(1)} MiB per copy (${table.staging_rows} rows x ${memory.kv_row_bytes_per_layer} B x ${memory.full_attention_layers}; a pass writes the spare copy: x2); drafts of C <= ${table.staging_rows} rows fit, the main cache is read-only in a pass: ${Object.entries(memory.main_cache_bytes_all_full_layers).map(([L, b]) => `L=${L} ${(b / MiB).toFixed(0)} MiB`).join(", ")}`);
    log(`MEM linear layers: ${nLinearLayers} states of ${(memory.linear_state_bytes_per_layer / MiB).toFixed(2)} MiB (conv ${memory.conv_state_shape} + recurrent ${memory.recurrent_state_shape}) = ${(memory.linear_state_bytes_all_layers / MiB).toFixed(1)} MiB; the runtime already keeps a spare of each (a pass writes the spares, the commit swaps), option (a) keeps the state before the pass in the current tensors: no copy`);
    const summary = { host: {}, lm: {}, tail: {}, head: {}, adv: {}, lin: {}, full: {}, group: {} };
    /** the manifest entries of one family of graphs: C = 1 (the decode graph) and every verify C, per core unless `cored` is false; `decodeKey`: the key of the C = 1 graph ends in /decode */
    const entriesOf = (prefix, { suffix = "", cored = true, decodeKey = true, minC = 1, series } = {}) => {
        const out = [];
        for (const C of allRows.filter((c) => c >= minC)) for (const core of cored ? (C === 1 ? ["decode"] : cores) : [undefined]) {
            const key = `${prefix}/C${C}${suffix}${core && (core !== "decode" || decodeKey) ? `/${core}` : ""}`;
            if (G[key]) out.push({ C, core, key, entry: G[key], series }); else log(`${key}: no graph file (not generated?)`);
        }
        return out;
    };
    const flat = (r) => ({ ...r.main?.decode, ...r.main?.any });   // a group without cores: C = 1 under "decode", the others under "any"
    // 1. the fixed cost of a dispatch (a block, a group: their number of inputs)
    const blockInputs = G["block/linear_attention/C4/unrolled"]?.inputs.length ?? G["block/linear_attention/C1/decode"]?.inputs.length ?? 21;
    const groupKey = Object.keys(groupCount)[0], groupInputs = G[`group/${groupKey}/C1/L${lengths[0]}`]?.inputs.length ?? 0;
    const probe = await hostProbe(ctx, [...new Set([1, blockInputs, ...(parts.has("groups") && groupInputs ? [groupInputs] : [])])]);
    summary.host = Object.fromEntries(Object.entries(probe).map(([k, v]) => [k, v.perDispatch]));
    const hostBlock = probe[blockInputs]?.perDispatch ?? probe[1]?.perDispatch, hostGroup = probe[groupInputs]?.perDispatch ?? hostBlock;
    // 2. lm_head and tail (no cache length), the linear blocks, HEAD and the state-advance graphs (no cache length: no cache)
    if (parts.has("lm")) summary.lm = await lmPhase(ctx, table);
    if (parts.has("tail")) await runGroup(ctx, "tail", undefined, entriesOf("tail", { cored: false }), (r) => { summary.tail = flat(r); });
    if (parts.has("blocks")) await runGroup(ctx, "block linear", undefined, entriesOf("block/linear_attention"), (r) => { summary.lin = r.main ?? {}; });
    if (parts.has("head") || parts.has("adv")) {   // the head decode graph is the reference of the state-advance graphs too: one group
        const entries = [...entriesOf("head", { series: "head" }).filter((e) => parts.has("head") || e.C === 1), ...(parts.has("adv") ? entriesOf("adv", { series: "adv", minC: 2 }) : [])];
        await runGroup(ctx, "head linear", undefined, entries, (r) => { summary.head = r.head ?? {}; summary.adv = r.adv ?? {}; });
    }
    // 3. the full attention block (per L) and the groups (per L)
    for (const L of lengths) {
        if (parts.has("blocks")) await runGroup(ctx, `L=${String(L).padStart(5)} block full`, L, entriesOf("block/full_attention", { suffix: `/L${L}`, cored: false }), (r) => { summary.full[L] = flat(r); });
        if (parts.has("groups")) {
            summary.group[L] = {};
            for (const key of Object.keys(groupCount)) await runGroup(ctx, `L=${String(L).padStart(5)} group ${key}`, L, entriesOf(`group/${key}`, { suffix: `/L${L}`, decodeKey: false }), (r) => { summary.group[L][key] = r.main ?? {}; });
        }
    }
    // 4. whole-pass estimates
    const hostText = hostBlock === undefined ? "no host cost measured: device chain only" : `host cost ${fmt(hostBlock, 4)} ms per dispatch of a block${groupInputs ? `, ${fmt(hostGroup, 4)} ms of a group of ${dispatches.blocks_per_graph}` : ""}`;
    log(`PASS model: ${layers} layers = HEAD + ${layers - 1} blocks + TAIL + lm_head; ${hostText}`);
    const tagOf = (C, core) => (C === 1 ? "decode" : core);
    const estimate = (L, C, core, mode) => {
        const tag = tagOf(C, core), missing = []; let device = 0; const detail = [];
        const add = (label, n, ms) => { if (ms === undefined) { missing.push(label); return; } device += n * ms; detail.push(`${n} x ${label} ${fmt(ms, 2)}`); };
        add("head", 1, summary.head[tag]?.[C]);
        if (mode === "single") { add("linear", nLin, summary.lin[tag]?.[C]); add("full", nFull, summary.full[L]?.[C]); }
        else for (const key of Object.keys(groupCount)) add(`group ${key}`, groupCount[key], summary.group[L]?.[key]?.[tag]?.[C]);
        add("tail", 1, summary.tail[C]);
        add("lm_head+readback+argmax", 1, summary.lm[C]?.total);
        return { device, detail, missing, dispatches: mode === "single" ? dispatches.verify_single : dispatches.verify_grouped };
    };
    const withHost = (est, mode) => est.device + (mode === "single" ? est.dispatches * (hostBlock ?? 0) : 3 * (hostBlock ?? 0) + table.groups.length * (hostGroup ?? 0));
    // the round of speculative decoding: K = C - 1 draft tokens, per-token acceptance a: E[tokens] = (1 - a^C) / (1 - a); the pass is re-run unless the whole draft was accepted (probability a^K)
    const round = (a, C, rPass, rRerun) => { const K = C - 1, tokens = (1 - a ** (K + 1)) / (1 - a), cost = rPass + (1 - a ** K) * rRerun; return { tokens, cost, speedup: tokens / cost }; };
    const h = hostBlock ?? 0, results = [];
    for (const L of lengths) {
        const decodeSingle = estimate(L, 1, "decode", "single"), decodeGrouped = estimate(L, 1, "decode", "grouped");
        const decode = decodeGrouped.missing.length ? decodeSingle : decodeGrouped, decodeMode = decodeGrouped.missing.length ? "single" : "grouped";
        if (decode.missing.length) { log(`PASS L=${L}: no decode step estimate (missing: ${decode.missing.join(", ")})`); continue; }
        const decodeHost = withHost(decode, decodeMode), decodeHostSingle = decodeSingle.missing.length ? undefined : withHost(decodeSingle, "single");
        log(`PASS L=${String(L).padStart(5)} decode C=1: ${fmt(decode.device, 1)} ms device chain (${decodeMode}: ${decode.detail.join(" + ")}); with the dispatches x host cost: ${fmt(decodeHost, 1)} ms${decodeMode === "single" ? " (no group graphs measured: the decode step as single blocks)" : ""}${decodeHostSingle === undefined ? "" : ` | as single blocks ${fmt(decodeHostSingle, 1)} ms`}`);
        for (const C of verifyRows) for (const core of cores) {
            const single = estimate(L, C, core, "single");
            if (single.missing.length) { log(`PASS L=${String(L).padStart(5)} verify C=${C} ${core}: no estimate (missing: ${single.missing.join(", ")})`); continue; }
            const grouped = estimate(L, C, core, "grouped"), singleHost = withHost(single, "single"), groupedHost = grouped.missing.length ? undefined : withHost(grouped, "grouped");
            const rDevice = single.device / decode.device, rSingle = singleHost / decodeHost, rGrouped = groupedHost === undefined ? undefined : groupedHost / decodeHost;
            log(`PASS L=${String(L).padStart(5)} verify C=${C} ${core}: ${fmt(single.device, 1)} ms device chain (${single.detail.join(" + ")}) | with ${single.dispatches} dispatches x host cost: ${fmt(singleHost, 1)} ms${groupedHost === undefined ? "" : ` | grouped: ${fmt(grouped.device, 1)} ms device chain (${grouped.detail.join(" + ")}), with the host cost ${fmt(groupedHost, 1)} ms`}`);
            log(`R L=${String(L).padStart(5)} C=${C} ${core}: r device chain ${fmt(rDevice)} | r with host cost, single blocks (${single.dispatches} dispatches) ${fmt(rSingle)} (decode ${decodeMode}, ${decodeMode === "grouped" ? dispatches.decode_grouped : dispatches.decode_single} dispatches)${decodeHostSingle === undefined ? "" : ` | decode as single blocks ${fmt(singleHost / decodeHostSingle)}`} | grouped verify chain (${dispatches.verify_grouped} dispatches) ${fmt(rGrouped)} | ${fmt(singleHost / C, 1)} ms per row (a decode step is ${fmt(decodeHost, 1)} ms per token)`);
            const best = Math.min(rSingle, rGrouped ?? Infinity);
            log(`VERDICT L=${String(L).padStart(5)} C=${C} ${core}: r ${fmt(rSingle)} single blocks${rGrouped === undefined ? "" : `, ${fmt(rGrouped)} grouped`} (${hostBlock === undefined ? "device chain only" : "with host cost"}) ${best <= goBelow ? `<= ${goBelow}: GO${rSingle <= goBelow ? "" : " (grouped only)"}` : `> ${goBelow}: NO-GO`}${rDevice <= goBelow ? "" : " (device chain alone is above the threshold too)"}`);
            // a rejected round: (a) the pass again = 2 passes; (a') only the linear blocks again, with the inputs the first pass kept (HEAD + 23 linear blocks); (c) the state-advance graphs (24 dispatches)
            const rerunLinear = summary.head[tagOf(C, core)]?.[C] === undefined || summary.lin[tagOf(C, core)]?.[C] === undefined ? undefined : (summary.head[tagOf(C, core)][C] + nLin * summary.lin[tagOf(C, core)][C] + (1 + nLin) * h) / decodeHost;
            const rerunAdv = summary.adv[tagOf(C, core)]?.[C] === undefined ? undefined : (nLinearLayers * summary.adv[tagOf(C, core)][C] + nLinearLayers * h) / decodeHost;
            const rPass = singleHost / decodeHost, variants = [["(a) 2 passes", rPass], ["(a') linear blocks only", rerunLinear], ["(c) state advance", rerunAdv]];
            log(`RERUN L=${String(L).padStart(5)} C=${C} ${core}: pass ${fmt(rPass)} decode steps | a rejected round costs, in decode steps: ${variants.map(([n, r]) => `${n} ${r === undefined ? "n/a" : fmt(rPass + r)} (re-run ${r === undefined ? "n/a" : fmt(r)})`).join(" | ")}`);
            for (const a of acceptRates) {
                const parts2 = variants.map(([n, r]) => { if (r === undefined) return `${n} n/a`; const x = round(a, C, rPass, r); return `${n} cost ${fmt(x.cost)} -> ${fmt(x.speedup)}x`; });
                const x = round(a, C, rPass, rPass);
                log(`ROUND L=${String(L).padStart(5)} C=${C} ${core}: acceptance ${a} per draft token, ${C - 1} draft tokens: ${fmt(x.tokens)} tokens per round, a fully accepted draft ${fmt(a ** (C - 1) * 100, 0)} % of the rounds | cost per round in decode steps and speed-up: ${parts2.join(" | ")} | break-even: a round must yield more than its cost in tokens (worst round, (a): ${fmt(2 * rPass)}; no re-run: ${fmt(rPass)})`);
            }
            results.push({ L, C, core, rDevice, rSingle, rGrouped, rerunLinear, rerunAdv });
        }
    }
    for (const L of lengths) for (const C of verifyRows) {
        const mine = results.filter((r) => r.L === L && r.C === C).sort((x, y) => Math.min(x.rSingle, x.rGrouped ?? Infinity) - Math.min(y.rSingle, y.rGrouped ?? Infinity));
        if (mine.length) log(`BEST L=${String(L).padStart(5)} C=${C}: core ${mine[0].core}, r ${fmt(mine[0].rSingle)} single blocks${mine[0].rGrouped === undefined ? "" : `, ${fmt(mine[0].rGrouped)} grouped`}`);
    }
    log(`CHECKS ${tally.ok} OK, ${tally.mismatch} MISMATCH, ${tally.failed} check errors, ${tally.build} graphs that did not build, ${tally.runFailed} graphs that did not run${tally.mismatch + tally.failed + tally.build + tally.runFailed ? ": read those CHECK / BUILD / RUN lines before the timing" : ": every graph built and ran and every check passed"}`);
    log(`SUMMARY ${JSON.stringify(summary)}`);
    log("DONE");
    byId("status").textContent = "done";
}
main().catch((e) => { log(`ERROR ${e?.stack || e}`); byId("status").textContent = "failed"; });
