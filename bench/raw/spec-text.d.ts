export declare const SPEC_TIP: string;
export interface SpecStats { active?: boolean; note?: string; rows?: number; rounds?: number; drafted?: number; accepted?: number; plainSteps?: number; tokensPerRound?: number }
export declare function parseSpecParams(get: (name: string) => string | null | undefined): { mode: 'off' | 'lookup'; rows: number; ngram: number | undefined };
export declare const specOptionOf: (options?: { mode?: string; supported?: boolean; rows?: number; ngram?: number }) => { method: 'lookup'; rows: number; ngram?: number } | false;
export declare function specReasonText(reason: string | null | undefined): string;
export declare function specPreloadReason(options?: { architecture?: string; hasVerifyGraphs?: boolean; kvStyle?: string; windowed?: boolean }): string;
export declare function specRates(spec: SpecStats | null | undefined): { tokensPerRound: number; hit: number | null; plain: number | null } | null;
export declare function specLine(spec: SpecStats | null | undefined): string;
export declare const specTip: (spec: SpecStats | null | undefined) => string;
export declare function specTurnText(spec: SpecStats | null | undefined): string;
export declare function specStateText(spec: SpecStats | null | undefined, mode?: string): string;
