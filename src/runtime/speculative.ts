// Speculative decoding by prompt lookup (docs/models/speculative-decoding.md): the draft proposer and the options of the generate() loops.
// The verify pass itself (graphs, staging rows, accept / rollback) is in llm.ts; the host protocol of it (masks, selectors, lookupDraft) is in protocol.ts and checked against python/m2w/reference/protocol.py.

/** generate() option: `false` / absent = plain decoding. method 'lookup': after every accepted token the last `ngram` tokens of prompt + answer are searched earlier in that history, the tokens that followed the MOST
 *  RECENT earlier occurrence are the draft (up to rows - 1 of them); one verify pass over [last token, draft] decides how many of them the model would have produced itself. */
export type SpeculativeOptions = { method: 'lookup'; rows?: number; ngram?: number } | false;

export const DEFAULT_SPECULATIVE_ROWS = 8;
export const DEFAULT_SPECULATIVE_NGRAM = 3;

/** What a session can do for the option (LLM.speculativeSupport(), also on the other runtimes: they say no): `rows` = the verify row counts the package has for this session, `reason` = why not */
export interface SpeculativeSupport { supported: boolean; rows: number[]; reason?: string }

/** The verify row count to use for a request: the largest the package has that is not above `requested` (default 8), else the smallest it has; undefined when the package has none. */
export function pickVerifyRows(available: number[], requested = DEFAULT_SPECULATIVE_ROWS): number | undefined {
  const sorted = [...available].sort((a, b) => a - b);
  return [...sorted].reverse().find((r) => r <= requested) ?? sorted[0];
}

/** An incremental index of the history for lookupDraft(): push() every token (prompt first, then the answer), propose() = the draft of the end of the history. O(1) per token and per proposal, gives
 *  exactly what protocol.ts lookupDraft() (a scan, the reference) gives. */
export class NgramIndex {
  readonly tokens: number[] = [];
  private last = new Map<string, number>();   // the n-gram -> the start of its most recent occurrence that is followed by a token
  constructor(readonly ngram: number) {
    if (!(ngram >= 1)) throw new Error('ngram must be at least 1');
  }
  private key(start: number): string {
    let key = '' + this.tokens[start];
    for (let k = 1; k < this.ngram; k++) key += ',' + this.tokens[start + k];
    return key;
  }
  push(token: number): void {
    this.tokens.push(token);
    const start = this.tokens.length - 1 - this.ngram;   // the n-gram that ends before the new token now has a continuation
    if (start >= 0) this.last.set(this.key(start), start);
  }
  /** forget the tokens from `length` on (the history is shorter again) */
  truncate(length: number): void {
    if (length >= this.tokens.length) return;
    const kept = this.tokens.slice(0, length);
    this.tokens.length = 0; this.last.clear();
    for (const t of kept) this.push(t);
  }
  propose(maxDraft: number): number[] {
    const n = this.tokens.length;
    if (maxDraft < 1 || n <= this.ngram) return [];
    const start = this.last.get(this.key(n - this.ngram));
    if (start === undefined) return [];
    return this.tokens.slice(start + this.ngram, start + this.ngram + maxDraft);
  }
}
