export declare const parseSizes: (text: string | null | undefined) => number[];
export declare const sizesText: (selection: number[]) => string;
export declare function currentSelection(text: string | null | undefined, available: number[], single: number | string): number[];
export declare function toggleSize(selection: number[], size: number, available: number[]): number[];
export declare const sameSet: (a: number[], b: number[]) => boolean;
export declare const chunksSummary: (selection: number[], defaults: number[]) => string;
export declare const ignoredSizes: (asked: number[], available: number[]) => number[];
