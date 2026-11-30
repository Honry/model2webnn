export declare const SAMPLE_FPS: number[];
export declare const MAX_DECODE_FRAMES: number;
export declare const MAX_VIDEO_BYTES: number;
export declare function formatDuration(seconds: number): string;
export declare const framesFor: (tokenBudget: number, perGroup: number, temporal?: number) => number;
export interface SamplingPlan { times: number[]; count: number; total: number; sampled: boolean; fits: boolean; runtime: { fps: number; frameIndices: number[] | undefined } }
export declare function planSampling(options: { duration: number; fps?: number; maxFrames?: number; temporal?: number }): SamplingPlan;
export declare function videoSummary(plan: Pick<SamplingPlan, 'count' | 'total' | 'sampled'>, tokens: number, duration: number): string;
export declare function noRoomText(options?: { maxLength?: number; needed?: number }): string;
