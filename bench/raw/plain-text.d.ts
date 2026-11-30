export declare const withTechnical: (plain: string, technical?: string) => string;
export declare function approxWords(tokens: number): number;
export declare function plainStatus(raw: string | null | undefined): string;
export declare function plainError(error: unknown, options?: { phase?: 'load' | 'answer'; memory?: boolean }): { summary: string; detail: string };
