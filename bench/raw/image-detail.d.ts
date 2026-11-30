export declare const DETAIL_LEVELS: readonly ['low', 'auto', 'high'];
export declare const detailLabel: (level: string) => string;
export declare const detailChipText: (image: { detail: string; tokens: number }) => string;
export declare function detailHints(input: {
  presets: [number, number][];
  patch: number;
  merge: number;
  budgets: Record<'low' | 'auto' | 'high', number>;
  choose: (grids: [number, number][], width: number, height: number, patch: number, detail: 'low' | 'auto' | 'high') => [number, number];
  picture?: { width: number; height: number } | null;
}): { group: string; options: Record<'low' | 'auto' | 'high', string>; tokens: Record<'low' | 'auto' | 'high', number> | null };
