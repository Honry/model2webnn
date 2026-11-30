export type PerfMetric = 'tps' | 'ttft' | 'latency';
export type PerfLevel = 'good' | 'ok' | 'slow';
export declare const PERF_LEVELS: Record<PerfMetric, { higherIsBetter: boolean; good: number; ok: number; unit: string }>;
export declare function perfLevel(metric: PerfMetric, value: number): PerfLevel | null;
export declare function perfGauge(metric: PerfMetric, value: number): number;
export declare function perfLegend(metric: PerfMetric): string;
export declare function perfTrend(metric: PerfMetric, previous: number, current: number, tolerance?: number): 'better' | 'worse' | 'same' | null;
