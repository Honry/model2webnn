export declare const DEFAULT_FOLLOWUPS: string[];
export declare function parseFollowups(followups: string | null | undefined, turns?: string | number | null): string[];
export declare const reuseText: (stats?: { reusedTokens?: number; promptTokens?: number }) => string;
export declare const reuseTip: () => string;
export declare function turnLine(index: number, total: number, result?: { prefillMs?: number; tps?: number; promptTokens?: number; generated?: number; reusedTokens?: number; prefillTokens?: number; reuse?: boolean }): string;
