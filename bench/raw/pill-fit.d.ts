export declare function priorityFrom(raw: string | number | null | undefined): number;
export declare function fitPills(items: { id: string; width: number; priority: number }[], available: number, options?: { gap?: number; overflowWidth?: number }): { visible: string[]; overflow: string[] };
