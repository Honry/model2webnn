// How good a speed number is for reading an answer or a live caption interactively: a green / amber / red level with the thresholds in ONE place (no DOM, unit-tested). These are UX thresholds for interactive
// reading, not claims about any platform. The page colours the value by the level, draws a small gauge of the value against the thresholds and puts the legend in the tooltip.
//
//   perfLevel(metric, value)   "good" | "ok" | "slow" (null when value is not a number)     metric: "tps" (tokens/s), "ttft" (ms), "latency" (ms, a live frame: capture to the last token)
//   perfGauge(metric, value)   0..1: slow fills the first third, ok the second, good the last (a gauge of the value against the thresholds; fuller is better for every metric)
//   perfLegend(metric)         "Good: at least 15 tokens/s · ok: 6 to 15 · slow: below 6"
//   perfTrend(metric, previous, current)   "better" | "worse" | "same" (5% tolerance) | null
export const PERF_LEVELS = {
    tps: { higherIsBetter: true, good: 15, ok: 6, unit: "tokens/s" },   // good at 15 and above, ok from 6, slow below 6
    ttft: { higherIsBetter: false, good: 1000, ok: 3000, unit: "ms" },   // good below 1 s, ok up to 3 s, slow above 3 s
    latency: { higherIsBetter: false, good: 2000, ok: 5000, unit: "ms" },   // good below 2 s, ok up to 5 s, slow above 5 s
};
const spec = (metric) => { const s = PERF_LEVELS[metric]; if (!s) throw new Error(`unknown performance metric '${metric}'`); return s; };
const clamp01 = (x) => Math.max(0, Math.min(1, x));

export function perfLevel(metric, value) {
    if (!Number.isFinite(value)) return null;
    const s = spec(metric);
    if (s.higherIsBetter) return value >= s.good ? "good" : value >= s.ok ? "ok" : "slow";
    return value < s.good ? "good" : value <= s.ok ? "ok" : "slow";
}

export function perfGauge(metric, value) {
    if (!Number.isFinite(value)) return 0;
    const s = spec(metric);
    if (s.higherIsBetter) {
        if (value >= s.good) return 2 / 3 + clamp01((value - s.good) / s.good) / 3;
        if (value >= s.ok) return 1 / 3 + clamp01((value - s.ok) / (s.good - s.ok)) / 3;
        return clamp01(value / s.ok) / 3;
    }
    if (value < s.good) return 2 / 3 + clamp01(1 - value / s.good) / 3;
    if (value <= s.ok) return 1 / 3 + clamp01((s.ok - value) / (s.ok - s.good)) / 3;
    return clamp01(1 - (value - s.ok) / s.ok) / 3;
}

export function perfLegend(metric) {
    const s = spec(metric), text = (v) => (s.unit === "ms" ? `${v / 1000} s` : `${v}`);
    if (s.higherIsBetter) return `Good: at least ${s.good} ${s.unit} · ok: ${s.ok} to ${s.good} · slow: below ${s.ok}`;
    return `Good: below ${text(s.good)} · ok: ${text(s.good)} to ${text(s.ok)} · slow: above ${text(s.ok)}`;
}

export function perfTrend(metric, previous, current, tolerance = 0.05) {
    if (!Number.isFinite(previous) || !Number.isFinite(current) || previous <= 0) return null;
    const change = (current - previous) / previous;
    if (Math.abs(change) <= tolerance) return "same";
    return (change > 0) === spec(metric).higherIsBetter ? "better" : "worse";
}
