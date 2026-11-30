export declare const DEFAULT_FOLLOWUPS: string[];
export declare function parseFollowups(followups: string | null | undefined, turns?: string | number | null): string[];
export declare const reuseText: (stats?: { reusedTokens?: number; promptTokens?: number }) => string;
export declare const reuseAvailability: (options?: { kvStyle?: string; slidingCache?: string }) => { available: boolean; note: string };
export declare const reuseTip: () => string;
export declare function followupAction(message: string): { kind: 'send' | 'regen' | 'edit'; text: string };
export declare function turnLine(index: number, total: number, result?: { prefillMs?: number; tps?: number; promptTokens?: number; generated?: number; reusedTokens?: number; prefillTokens?: number; reuse?: boolean }, kind?: 'send' | 'regen' | 'edit'): string;
