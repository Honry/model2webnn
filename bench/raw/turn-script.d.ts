export declare function alignGroups(groups: (string | number)[][], history: (string | number)[]): { continued: boolean; keep: number };
export declare const usesConversation: (options?: { hasFormat?: boolean; quiet?: boolean; reuse?: boolean; textRender?: boolean; turns?: { id?: number }[] }) => boolean;
export declare const DEFAULT_FOLLOWUPS: string[];
export declare function parseFollowups(followups: string | null | undefined, turns?: string | number | null): string[];
export declare const reuseText: (stats?: { reusedTokens?: number; promptTokens?: number }) => string;
export declare const reuseAvailability: (options?: { kvStyle?: string; slidingCache?: string }) => { available: boolean; note: string };
export interface ReuseSplit { reused: number; fresh: number; yours: number; images: number; videos: number; format: number }
export declare function reuseSplit(stats?: { promptTokens?: number; reusedTokens?: number; userTokens?: number; imageTokens?: number; videoTokens?: number }): ReuseSplit;
export declare const reuseSummary: (split: ReuseSplit, reason?: string) => string;
export declare const reuseDetail: (split: ReuseSplit) => string;
export declare const reuseTipText: (split: ReuseSplit) => string;
export declare const firstPromptText: (split: ReuseSplit, promptTokens: number) => string;
export declare function reuseReason(options?: { turn?: number; reuseOn?: boolean; supported?: boolean; fresh?: number; yourTokens?: number; trimmed?: boolean; cameraLeftOut?: boolean; edited?: boolean; reset?: boolean; stopped?: boolean }): string;
export declare const reuseTip: () => string;
export declare function followupAction(message: string): { kind: 'send' | 'regen' | 'edit' | 'skip'; text: string };
export declare function turnLine(index: number, total: number, result?: { prefillMs?: number; tps?: number; promptTokens?: number; generated?: number; reusedTokens?: number; prefillTokens?: number; reuse?: boolean }, kind?: 'send' | 'regen' | 'edit'): string;
