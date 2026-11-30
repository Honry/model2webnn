export declare const SKIP_POLL_MS: number;
export declare const MAX_RUN_MS: number;
export interface LiveFrame { image?: unknown; gray?: ArrayLike<number>; index?: number; [key: string]: unknown }
export interface LiveEvent { type: string; [key: string]: unknown }
export interface LiveLoop {
  start(): Promise<void>;
  resume(fresh?: boolean): Promise<void>;
  pause(reason?: string): Promise<void>;
  stop(): Promise<void>;
  setInterval(ms: number): void;
  setSkipUnchanged(on: boolean): void;
  invalidate(): void;
  idle(): Promise<void>;
  readonly state: 'idle' | 'running' | 'paused' | 'stopped';
  readonly stats: { processed: number; dropped: number; skipped: number; lastLatencyMs: number };
  readonly interval: number;
}
export declare function createLiveLoop(options: {
  capture: () => Promise<LiveFrame> | LiveFrame;
  ask: (frame: LiveFrame, signal: AbortSignal, onText: (text: string) => void) => Promise<any> | any;
  now?: () => number;
  sleep: (ms: number, signal?: AbortSignal) => Promise<void>;
  onEvent?: (event: LiveEvent) => void;
  intervalMs?: number;
  skipUnchanged?: boolean;
  changed?: (previous: ArrayLike<number>, current: ArrayLike<number>) => boolean;
  maxRunMs?: number;
  frameCounter?: (() => number) | null;
  createController?: () => AbortController;
}): LiveLoop;
