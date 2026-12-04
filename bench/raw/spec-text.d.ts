export declare const SPEC_TIP: string;
export interface SpecStats { active?: boolean; note?: string; rows?: number; rounds?: number; drafted?: number; accepted?: number; plainSteps?: number; tokensPerRound?: number; reruns?: number; rerun?: 'full' | 'linear'; rerunDispatches?: number }
export interface SpecBuildOptions { grouped?: boolean; lmHead?: 'constant' | 'input'; concurrency?: number }
export declare function parseSpecParams(get: (name: string) => string | null | undefined): { mode: 'off' | 'lookup'; rows: number; ngram: number | undefined; rerun: 'full' | 'linear' | undefined; grouped: boolean | undefined; lmHead: 'constant' | 'input'; concurrency: number };
export declare const specOptionOf: (options?: { mode?: string; supported?: boolean; rows?: number; ngram?: number; rerun?: 'full' | 'linear' } & SpecBuildOptions) => { method: 'lookup'; rows: number; ngram?: number; rerun?: 'full' | 'linear'; grouped?: boolean; lmHead?: string; buildConcurrency?: number } | false;
export declare const specPrepareOptions: (options?: { rows?: number } & SpecBuildOptions) => { rows: number; grouped?: boolean; lmHead?: string; concurrency?: number };
export declare const specBuildOptionsText: (options?: SpecBuildOptions) => string;
export declare function specReasonText(reason: string | null | undefined): string;
export declare function specPreloadReason(options?: { architecture?: string; hasVerifyGraphs?: boolean; kvStyle?: string; windowed?: boolean }): string;
export declare function specRates(spec: SpecStats | null | undefined): { tokensPerRound: number; hit: number | null; plain: number | null } | null;
export declare function specReruns(spec: SpecStats | null | undefined): { count: number; rounds: number; linear?: true; dispatches?: number } | null;
export declare const specRerunCell: (reruns: { count: number; rounds: number; linear?: boolean }) => string;
export declare function specLine(spec: SpecStats | null | undefined): string;
export declare const specTip: (spec: SpecStats | null | undefined) => string;
export declare function specTurnText(spec: SpecStats | null | undefined): string;
export declare function specStateText(spec: SpecStats | null | undefined, mode?: string): string;
export declare function specPrepStep(event?: { stage?: string; loaded?: number; total?: number }): { loaded: number; total: number; numbers: { main?: string; of?: string; text?: string }; caption: string };
export declare const specReadyText: (ms: number) => string;
export declare const specSetupTip: (result: { buildMs?: number; graphs?: { name: string; ms: number }[] } | null | undefined, options?: SpecBuildOptions) => string;
export declare const specPreparedLog: (result: { buildMs?: number; graphs?: { name: string; ms: number }[] } | null | undefined, options?: SpecBuildOptions) => string;
export declare function runSpecPrep(options?: { prepare?: (options: { signal?: AbortSignal; onProgress: (event: any) => void }) => Promise<unknown>; signal?: AbortSignal; onStep?: (step: ReturnType<typeof specPrepStep>) => void }): Promise<{ status: 'ready' | 'cancelled' | 'unavailable'; result?: any }>;
export declare const LMHEAD_IGNORED: string;
export declare function parseLmHead(get: (name: string) => string | null | undefined, supported?: boolean): { asked: boolean; optOut: boolean; usable: boolean; option: 'input' | 'constant' | undefined; mode: 'input' | 'constant'; note: string };
export declare function lmHeadSessionText(stats: { lmHead?: 'constant' | 'input'; lmHeadNote?: string; lmHeadUploadMs?: number } | null | undefined, seconds?: (ms: number) => string): string;
