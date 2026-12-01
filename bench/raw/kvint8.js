// int8 KV cache vs float16 KV cache: ONE decode block graph of Qwen3-4B (attention half + feed-forward half, staged protocol: the main cache is read-only in a decode step) at cache length L, built with
//   f16        the float16 main cache of today
//   int8-tok   int8 main cache + a float16 scale per token and head [1,kvHeads,P,1] for K and V, dequantizeLinear (with a constant zero point) inside the graph
//   int8-tok-nozp  the same without a zero point operand (NOT in the default list: this Chromium requires the zeroPoint operand, "parameter 3 is not of type MLOperand"; only for browsers with the optional operand)
//   int8-chan  K: a scale per head and channel [1,kvHeads,1,128] (KIVI: K per channel), V per token
//   int8-head  K and V: one scale per head [1,kvHeads,1,1]
// Question: does dequantizing the cache inside the graph cost more than the halved bytes save, at each L? The graph files come from python/tools/kv_int8_bench_graphs.py (python/_out/kvint8-bench/).
// URL: kvint8.html?dir=../packages/kvint8-bench/&device=npu&L=1024,4096,16384&variants=f16,int8-tok,int8-tok-nozp,int8-chan,int8-head&chain=24&rounds=7&sets=8
//   sets: how many distinct cache tensor sets the dispatches rotate through (a decode step reads a DIFFERENT cache for every layer; sets=1 repeats the same one and may be served from a cache of the chip)
// Output: per variant and L the median / best ms per dispatch of a chain, the cosine of its outputs against the float16 graph on the dequantized cache (graph equivalence) and against the float16 graph on the
// original cache (what the quantization costs), the bytes read from the KV cache per dispatch, and at the end the per-row slope between the L values and the bandwidth it implies.
import { loadGraph } from "../../lib/runtime/index.js";

const query = new URLSearchParams(location.search);
const param = (name, fallback) => query.get(name) ?? fallback;
const dir = new URL(param("dir", "../packages/kvint8-bench/"), location.href).href, deviceType = param("device", "npu");
const lengths = param("L", "1024,4096,16384").split(",").map(Number), chain = +param("chain", 24), rounds = +param("rounds", 7), maxSets = +param("sets", 8);
const wanted = param("variants", "f16,int8-tok,int8-chan,int8-head").split(",");
const byId = (id) => document.getElementById(id);
const start = performance.now();
const log = (message) => { byId("out").textContent += `[${((performance.now() - start) / 1000).toFixed(1).padStart(6)} s] ${message}\n`; console.log(message); fetch("/log", { method: "POST", body: JSON.stringify({ experiment: "kvint8", message }) }).catch(() => {}); };
const count = (shape) => shape.reduce((a, b) => a * b, 1);
const bytesOf = { float32: 4, float16: 2, int32: 4, int8: 1, uint8: 1, int4: 0.5 };
const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];

// ---- deterministic data
let state = 0x9e3779b9;
const rand = () => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return (state >>> 0) / 4294967296; };
const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
const f16 = (array) => Float16Array.from(array);

/** K / V of one layer, [kvHeads][P][hd] as Float32: K has a few outlier channels and tokens of different size (the cases per-channel / per-token scales are for), V is plainer. */
function makeCache(kvHeads, P, hd) {
    const key = new Float32Array(kvHeads * P * hd), value = new Float32Array(kvHeads * P * hd);
    const channel = Float32Array.from({ length: kvHeads * hd }, (_, i) => (i % 32 === 5 || i % 64 === 41 ? 8 : 1) * (0.6 + 0.8 * rand()));
    for (let h = 0; h < kvHeads; h++) for (let t = 0; t < P; t++) {
        const tokenK = Math.exp(0.4 * gauss()), tokenV = Math.exp(0.3 * gauss());
        for (let c = 0; c < hd; c++) { const i = (h * P + t) * hd + c; key[i] = gauss() * channel[h * hd + c] * tokenK * 0.5; value[i] = gauss() * tokenV * 0.4; }
    }
    return { key, value };
}

/** quantize [kvHeads][P][hd] to int8 with the scale granularity `mode` (tok | chan | head); returns the int8 data, the float16 scales (their shape in the graph), the float16 dequantized values */
function quantize(x, mode, kvHeads, P, hd) {
    const scaleCount = mode === "tok" ? kvHeads * P : mode === "chan" ? kvHeads * hd : kvHeads, amax = new Float32Array(scaleCount);
    for (let h = 0; h < kvHeads; h++) for (let t = 0; t < P; t++) for (let c = 0; c < hd; c++) {
        const slot = mode === "tok" ? h * P + t : mode === "chan" ? h * hd + c : h, a = Math.abs(x[(h * P + t) * hd + c]);
        if (a > amax[slot]) amax[slot] = a;
    }
    const scale = new Float16Array(scaleCount);
    for (let i = 0; i < scaleCount; i++) scale[i] = Math.max(amax[i], 1e-4) / 127;
    const q = new Int8Array(x.length), dq = new Float16Array(x.length);
    for (let h = 0; h < kvHeads; h++) for (let t = 0; t < P; t++) for (let c = 0; c < hd; c++) {
        const i = (h * P + t) * hd + c, s = scale[mode === "tok" ? h * P + t : mode === "chan" ? h * hd + c : h];
        const v = Math.max(-127, Math.min(127, Math.round(x[i] / s)));
        q[i] = v; dq[i] = v * s;
    }
    return { q, scale, dq };
}

let weightSeed = 12345;
const weightPool = new Uint8Array(8 << 20);
for (let i = 0; i < weightPool.length; i++) { weightSeed ^= weightSeed << 13; weightSeed ^= weightSeed >>> 17; weightSeed ^= weightSeed << 5; weightPool[i] = weightSeed & 255; }
const randomBytes = (n) => { const out = new Uint8Array(n); for (let o = 0; o < n; o += weightPool.length) out.set(weightPool.subarray(0, Math.min(weightPool.length, n - o)), o); return out; };

/** the inputs that are not the cache: weights, activations, rope tables, mask, the staging buffer and its selectors (identical for every variant) */
function sharedData(doc, P, R, hd, kvHeads) {
    const data = {};
    for (const spec of doc.inputs) {
        const n = count(spec.shape), name = spec.name;
        if (name.startsWith("past_")) continue;
        if (spec.dataType === "int4") data[name] = randomBytes(Math.ceil(n / 2));
        else if (name.endsWith("_scale")) data[name] = new Float16Array(n).fill(0.004);
        else if (name.endsWith("_gamma")) data[name] = new Float16Array(n).fill(1);
        else if (name === "rope_cos" || name === "rope_sin") data[name] = f16(Array.from({ length: n }, (_, i) => { const angle = (P - 1) * Math.pow(10000, -2 * (i % (hd / 2)) / hd); return name === "rope_cos" ? Math.cos(angle) : Math.sin(angle); }));
        else if (name === "attention_mask") { const m = new Float16Array(n); for (let i = P + 4; i < n; i++) m[i] = -30000; data[name] = m; }   // the main cache and 4 staging rows are visible
        else if (name === "staging_row_selector") { const s = new Float16Array(n); s[3] = 1; data[name] = s; }
        else if (name === "staging_rows_to_keep") { const k = new Float16Array(n).fill(1); k[3] = 0; data[name] = k; }
        else data[name] = f16(Array.from({ length: n }, () => gauss() * 0.5));   // residual, attention_output, staging_key / value
    }
    return data;
}

const cosine = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / Math.sqrt(x * y); };
const maxDiff = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

async function main() {
    const table = await (await fetch(new URL("kvint8.json", dir))).json();
    const ctx = await navigator.ml.createContext({ deviceType });
    const { kv_heads: kvHeads, head_dim: hd, layers, staging_rows: R } = table;
    const variants = wanted.filter((v) => v in table.variants);
    log(`${table.package}: one decode block (${layers} layers), ${kvHeads} KV heads x ${hd}, staged, ${R} staging rows, compute ${table.compute}, device ${deviceType}, chain ${chain}, ${rounds} rounds, variants ${variants.join(", ")}`);
    const summary = {};   // variant -> L -> median ms
    for (const L of lengths) {
        const P = L - 1;
        const docs = {}, graphs = {}, buildMs = {};
        for (const name of variants) {
            docs[name] = await (await fetch(new URL(table.files[`${name}_L${L}`], dir))).json();
            const t0 = performance.now();
            try {
                const builder = new MLGraphBuilder(ctx);
                const { outputs } = loadGraph(builder, docs[name], () => { throw new Error("no external constants expected"); });
                graphs[name] = await builder.build(outputs);
                buildMs[name] = performance.now() - t0;
            } catch (error) { log(`L=${L} ${name}: BUILD FAILED ${error?.message || error}`); }
        }
        const active = variants.filter((v) => graphs[v]);
        if (!graphs.f16) { log(`L=${L}: no float16 graph: nothing to compare with`); continue; }
        // data
        const cache = makeCache(kvHeads, P, hd);
        const shared = sharedData(docs.f16, P, R, hd, kvHeads), tensors = {};
        for (const spec of docs.f16.inputs) if (!spec.name.startsWith("past_")) { tensors[spec.name] = await ctx.createTensor({ dataType: spec.dataType, shape: spec.shape, writable: true }); ctx.writeTensor(tensors[spec.name], shared[spec.name]); }
        const cacheTensor = async (spec, data) => { const t = await ctx.createTensor({ dataType: spec.dataType, shape: spec.shape, writable: true }); ctx.writeTensor(t, data); return t; };
        const bytesPerSet = (name) => docs[name].inputs.filter((s) => s.name.startsWith("past_")).reduce((sum, s) => sum + count(s.shape) * bytesOf[s.dataType], 0);
        const sets = Math.max(2, Math.min(maxSets, Math.floor(1.6e9 / active.reduce((sum, v) => sum + bytesPerSet(v), 0))));
        const cacheData = {};   // variant -> { past_key: data, ... } (the float16 graph gets the original cache here; the dequantized one is used for the comparison)
        const dequantized = {};
        for (const name of active) {
            const cfg = table.variants[name];
            if (name === "f16") { cacheData[name] = { past_key: f16(cache.key), past_value: f16(cache.value) }; continue; }
            const k = quantize(cache.key, cfg.k, kvHeads, P, hd), v = quantize(cache.value, cfg.v, kvHeads, P, hd);
            cacheData[name] = { past_key: k.q, past_value: v.q, past_key_scale: k.scale, past_value_scale: v.scale };
            dequantized[name] = { past_key: k.dq, past_value: v.dq };
        }
        // 1. numbers: every int8 graph against the float16 graph (a) on the original cache (b) on the dequantized cache of that variant
        const outputsOf = async (name, graph, data) => {
            const inputs = { ...tensors }, temp = [];
            for (const spec of docs[name].inputs) if (spec.name.startsWith("past_")) { const t = await cacheTensor(spec, data[spec.name]); inputs[spec.name] = t; temp.push(t); }
            const outputs = {};
            for (const o of docs[name].outputs) outputs[o.name] = await ctx.createTensor({ dataType: o.dataType, shape: o.shape, readable: true });
            ctx.dispatch(graph, inputs, outputs);
            const result = {};
            for (const o of docs[name].outputs) { const sink = new Float16Array(count(o.shape)); await ctx.readTensor(outputs[o.name], sink); result[o.name] = sink; outputs[o.name].destroy?.(); }
            temp.forEach((t) => t.destroy?.());
            return result;
        };
        const original = await outputsOf("f16", graphs.f16, cacheData.f16);
        const finite = (r) => Object.values(r).every((a) => a.every(Number.isFinite));
        log(`L=${L}: float16 reference outputs ${finite(original) ? "finite" : "NOT FINITE (the data is not usable)"}; next_attention_output[0..3] = ${Array.from(original.next_attention_output.slice(0, 4)).map((x) => x.toFixed(4)).join(" ")}`);
        for (const name of active) {
            if (name === "f16") continue;
            const got = await outputsOf(name, graphs[name], cacheData[name]);
            const same = await outputsOf("f16", graphs.f16, { past_key: dequantized[name].past_key, past_value: dequantized[name].past_value });
            const report = (a, b) => ["next_attention_output", "next_residual"].map((n) => `${n.replace("next_", "")} cos ${cosine(a[n], b[n]).toFixed(6)} max|d| ${maxDiff(a[n], b[n]).toFixed(4)}`).join(", ");
            log(`L=${L} ${name.padEnd(14)} vs f16 graph on the DEQUANTIZED cache (graph equivalence): ${report(got, same)}`);
            log(`L=${L} ${name.padEnd(14)} vs f16 graph on the ORIGINAL cache (the quantization error of this block): ${report(got, original)}`);
        }
        // 2. timing: every variant gets `sets` cache tensor sets; a chain rotates through them
        const runners = {};
        for (const name of active) {
            const setList = [];
            for (let s = 0; s < sets; s++) {
                const inputs = { ...tensors };
                for (const spec of docs[name].inputs) if (spec.name.startsWith("past_")) inputs[spec.name] = await cacheTensor(spec, cacheData[name][spec.name]);
                setList.push(inputs);
            }
            const outputs = {};
            for (const o of docs[name].outputs) outputs[o.name] = await ctx.createTensor({ dataType: o.dataType, shape: o.shape, readable: true });
            const first = docs[name].outputs.find((o) => o.name === "next_residual"), sink = new Float16Array(count(first.shape));
            const run = async (n) => { const s0 = performance.now(); for (let i = 0; i < n; i++) ctx.dispatch(graphs[name], setList[i % setList.length], outputs); await ctx.readTensor(outputs.next_residual, sink); return performance.now() - s0; };
            await run(4);
            runners[name] = { run, setList, outputs };
        }
        const times = Object.fromEntries(active.map((n) => [n, []]));
        for (let round = 0; round < rounds; round++) {
            const order = active.map((_, i) => active[(i + round) % active.length]);   // the order rotates: no variant is always first / last
            for (const name of order) times[name].push((await runners[name].run(chain)) / chain);
        }
        const base = median(times.f16);
        log(`L=${L}: ${sets} cache sets rotating; the KV cache bytes a dispatch reads: ` + active.map((n) => `${n} ${(bytesPerSet(n) / 2 ** 20).toFixed(1)} MiB`).join(", "));
        for (const name of active) {
            const m = median(times[name]), best = Math.min(...times[name]);
            (summary[name] ??= {})[L] = m;
            log(`RESULT L=${String(L).padStart(5)} ${name.padEnd(14)} build ${(buildMs[name] / 1000).toFixed(1).padStart(5)} s | median ${m.toFixed(3)} ms best ${best.toFixed(3)} ms per dispatch | ${(m / base * 100 - 100).toFixed(1).padStart(6)} % vs f16 | x${layers} layers: ${(((m - base) * layers)).toFixed(2).padStart(7)} ms per decode step | runs ${times[name].map((t) => t.toFixed(2)).join(" ")}`);
        }
        for (const name of active) { for (const set of runners[name].setList) for (const [k, t] of Object.entries(set)) if (k.startsWith("past_")) t.destroy?.(); Object.values(runners[name].outputs).forEach((t) => t.destroy?.()); graphs[name].destroy?.(); }
        Object.values(tensors).forEach((t) => t.destroy?.());
    }
    // 3. the slope between the shortest and the longest L: the cost of one more cache row per layer, and the bandwidth that would explain it
    if (lengths.length > 1 && summary.f16) {
        const [a, b] = [Math.min(...lengths), Math.max(...lengths)];
        for (const name of Object.keys(summary)) {
            if (summary[name][a] === undefined || summary[name][b] === undefined) continue;
            const perRowUs = (summary[name][b] - summary[name][a]) / (b - a) * 1000;   // microseconds per row per layer
            const rowBytes = name === "f16" ? 2 * kvHeads * hd * 2 : 2 * kvHeads * hd + 2 * kvHeads * 2;   // K + V bytes of a row (int8-tok: + a float16 scale per head for K and V)
            log(`SLOPE ${name.padEnd(14)} L ${a} -> ${b}: ${perRowUs.toFixed(3)} us per row per layer (x${layers} layers = ${(perRowUs * layers).toFixed(2)} us per row per decode step) | ${rowBytes} bytes per row per layer = ${(rowBytes / perRowUs / 1000).toFixed(2)} GB/s of cache read if it were bytes only`);
        }
    }
    log("DONE");
    byId("status").textContent = "done";
}
main().catch((e) => { log(`ERROR ${e?.stack || e}`); byId("status").textContent = "failed"; });
