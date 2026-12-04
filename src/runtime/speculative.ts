// Speculative decoding by prompt lookup (docs/models/speculative-decoding.md): the draft proposer and the options of the generate() loops.
// The verify pass itself (graphs, staging rows, accept / rollback) is in llm.ts; the host protocol of it (masks, selectors, lookupDraft) is in protocol.ts and checked against python/m2w/reference/protocol.py.

import type { Progress } from './package.js';
import type { Half } from './protocol.js';
import type { Stats, StepTiming } from './llm-common.js';

/** generate() option: `false` / absent = plain decoding. method 'lookup': after every accepted token the last `ngram` tokens of prompt + answer are searched earlier in that history, the tokens that followed the MOST
 *  RECENT earlier occurrence are the draft (up to rows - 1 of them); one verify pass over [last token, draft] decides how many of them the model would have produced itself. */
export type SpeculativeOptions = ({ method: 'lookup'; rows?: number; ngram?: number; rerun?: SpeculativeRerun } & SpeculativeBuildOptions) | false;

/** Qwen3.5 only (the other families ignore it): what a verify round that kept fewer rows than it fed dispatches again to rebuild the Gated DeltaNet states. 'full' (default for now) = the whole pass again (HEAD + every block, option (a));
 *  'linear' = only HEAD and the blocks of the linear layers, from the inputs the first pass produced for them (option (a'): about 1.1 instead of 1.6 decode steps per second pass at 4 rows). The default will become 'linear' after the device runs. */
export type SpeculativeRerun = 'full' | 'linear';

/** How the verify graphs are built when the option has to build them (prepareSpeculative takes the same): grouped true = the groups of blocks of the session's size instead of the single block graph (the default:
 *  groups compile much longer for about the same speed); lmHead 'input' = EXPERIMENT: the embedding table is bound to the verify lm_head as device tensors instead of being baked into the graph as a second copy of the constants
 *  (needs the plan's lm_head_input graph; may build or run differently on a device: compare); buildConcurrency = graphs built at the same time (default 1; more does not help on the NPU tested: the driver serialises the builds). */
export interface SpeculativeBuildOptions { grouped?: boolean; lmHead?: 'constant' | 'input'; buildConcurrency?: number }

/** llm.prepareSpeculative(): the same choices; onProgress gets { stage: 'speculative', message, loaded, total } after every step, `signal` aborts (the call rejects, nothing is left behind) */
export interface SpeculativePrepareOptions { rows?: number; grouped?: boolean; lmHead?: 'constant' | 'input'; concurrency?: number; onProgress?: Progress; signal?: AbortSignal }
/** What prepareSpeculative() did: supported false = nothing was built, `reason` says why; cached true = the graphs of these rows existed already (buildMs 0, graphs []); else buildMs = the wall time of the call and
 *  graphs = every step with its time: each graph build ('verify c8 head', 'verify c8 block x5', 'verify c8 tail', 'verify c8 lm_head'), 'verify c8 tensors' (activations) and, with lmHead 'input', 'verify c8 lm_head table upload'. */
export interface SpeculativePrepared { supported: boolean; reason?: string; rows?: number; grouped?: boolean; lmHead?: 'constant' | 'input'; cached: boolean; buildMs: number; graphs: { name: string; ms: number }[] }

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
 *  exactly what protocol.ts lookupDraft() (a scan, the reference) gives, with one option: `excluded` = token ids that are never indexed and never proposed (the placeholder ids of a prompt with pictures / videos:
 *  a run of the same placeholder matches itself, its draft would always be rejected). An n-gram that contains one is not indexed and the end of the history that contains one gets no draft; a draft is cut before the
 *  first excluded token (it may be empty). The excluded tokens stay in `tokens`; only their matching is off. Without the set the behaviour is exactly the reference's. */
export class NgramIndex {
  readonly tokens: number[] = [];
  private last = new Map<string, number>();   // the n-gram -> the start of its most recent occurrence that is followed by a token
  constructor(readonly ngram: number, private readonly excluded: ReadonlySet<number> | null = null) {
    if (!(ngram >= 1)) throw new Error('ngram must be at least 1');
  }
  private clean(start: number): boolean {
    if (!this.excluded?.size) return true;
    for (let k = 0; k < this.ngram; k++) if (this.excluded.has(this.tokens[start + k])) return false;
    return true;
  }
  private key(start: number): string {
    let key = '' + this.tokens[start];
    for (let k = 1; k < this.ngram; k++) key += ',' + this.tokens[start + k];
    return key;
  }
  push(token: number): void {
    this.tokens.push(token);
    const start = this.tokens.length - 1 - this.ngram;   // the n-gram that ends before the new token now has a continuation
    if (start >= 0 && this.clean(start)) this.last.set(this.key(start), start);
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
    if (maxDraft < 1 || n <= this.ngram || !this.clean(n - this.ngram)) return [];
    const start = this.last.get(this.key(n - this.ngram));
    if (start === undefined) return [];
    const draft = this.tokens.slice(start + this.ngram, start + this.ngram + maxDraft);
    if (!this.excluded?.size) return draft;
    const cut = draft.findIndex((t) => (this.excluded as ReadonlySet<number>).has(t));
    return cut < 0 ? draft : draft.slice(0, cut);
  }
}

/** What speculativeLoop() needs from a runtime (LLM implements it; the Gemma 4 and Qwen3.5 runtimes do the same). The members, and what each one must do:
 *  - stats:      the Stats object of THIS generation (read once when the loop starts; it must already hold specRounds / specDrafted / specAccepted / specPlainSteps = 0). The loop updates stepMs, steps, decodeSteps,
 *                decodeMs, tpotMs, tokensPerRound and the spec* counters; it never touches the other fields.
 *  - vocab, stride: the number of logits of a row that belong to the vocabulary, and the distance between two rows of the verify logits (vocab_padded).
 *  - cacheFull:  true when the next decode step would not fit into the main cache (the loop ends the answer then, as the plain loop does).
 *  - room:       the positions of the main cache that are still free (maxLength - position); a draft is never longer than room - 1, so the pass and the token after it fit.
 *  - lastStep:   the host / enqueue / wait times of the pass that ran last (step() or verifyPass()), copied into stats.steps.
 *  - step(token): one ordinary decode step: feeds `token` into the cache, returns the logits (vocab entries at least) of the next token.
 *  - verifyPass(token, draft): ONE pass over the rows [token, ...draft]; returns the logits of all of them (row i at i * stride: the distribution after the i-th row). Nothing is committed (commitVerify keeps
 *                the accepted rows). Throws when the rows do not fit.
 *  - commitVerify(fed): after a pass: the first fed.length rows (the pending token and the accepted draft tokens) are really in the sequence: advance the cache, the filled count and the position by them.
 *  - beforeVerify(draft) (optional, default none): called with the draft right before verifyPass (not before a plain step), so that a runtime can prefetch what the draft tokens need (per-layer embeddings).
 *  - sample(logits): picks the next token from the first `vocab` logits with the generation's sampler (greedy = argmax) AND records it for the presence penalty (the `seen` set): exactly one sampler draw per call.
 *  The loop does not catch errors: a failing step / pass propagates out of the generator (the runtime's generate() resets its cache). */
export interface SpeculativeHost {
  readonly stats: Stats;
  readonly vocab: number;
  readonly stride: number;
  readonly cacheFull: boolean;
  readonly room: number;
  readonly lastStep: Omit<StepTiming, 'samplingMs' | 'totalMs' | 'tokens'>;
  step(token: number): Promise<Half>;
  verifyPass(token: number, draft: number[]): Promise<Half>;
  commitVerify(fed: number[]): void;
  beforeVerify?(draft: number[]): void | Promise<void>;
  sample(logits: Half): number;
}

/** What one generation hands to speculativeLoop(): rows = the row count of the verify graphs (a draft has up to rows - 1 tokens), ngram = the lookup length, tokens = the prompt, first = the logits of the prompt's last
 *  token (from the prefill), stop = the stop tokens, max = maxNewTokens, signal = abort, start = performance.now() when the decode phase began (stats.decodeMs counts from it). */
export interface SpeculativeRun { rows: number; ngram: number; tokens: number[]; first: Half; stop: Set<number>; max: number; signal?: AbortSignal; start: number;
  /** token ids that are never drafted (NgramIndex `excluded`; Qwen3.5: the image / video placeholder ids), default none */
  excluded?: ReadonlySet<number> }

/** The decode loop of speculative decoding. Every round: the draft of the n-gram index (up to rows - 1 tokens, never more than the answer may still grow or the cache can take), one verify pass, then the
 *  tokens are drawn row by row with the normal sampler (greedy = argmax) and compared with the draft: a draw that equals the draft token is accepted and the next row is looked at, the first one that does not (or
 *  the row after the whole draft) is the round's last token. That is exact speculative sampling for a draft that is a point mass (the draw IS the replacement token, accepted with the probability of the draft token),
 *  and it consumes the sampler exactly like plain decoding: one draw per generated token, in order, with the presence-penalty set extended token by token. Rows are drawn lazily (up to the first mismatch).
 *  No draft: an ordinary decode step. A stop token / maxNewTokens inside a run ends the answer at that token; the cache holds the tokens a plain loop would have fed (the last one never). */
export async function* speculativeLoop(host: SpeculativeHost, run: SpeculativeRun): AsyncGenerator<number> {
  const { rows: verifyRows, ngram, tokens, first, stop, max, signal, start } = run;
  if (max < 1) return;
  const { vocab, stride, stats } = host, index = new NgramIndex(ngram, run.excluded ?? null);
  for (const t of tokens) index.push(t);
  const record = (passMs: number, samplingMs: number, emitted: number) => {
    stats.stepMs.push(passMs);
    stats.steps.push({ ...host.lastStep, samplingMs, totalMs: passMs + samplingMs, tokens: emitted });
    stats.decodeSteps += emitted;   // tokens produced by decode passes (the first token comes from the prefill)
    stats.decodeMs = performance.now() - start;
    stats.tpotMs = stats.decodeMs / stats.decodeSteps;
    stats.tokensPerRound = stats.decodeSteps / ((stats.specRounds as number) + (stats.specPlainSteps as number));
  };
  let sampleStart = performance.now();
  let token = host.sample(first);
  let samplingMs = performance.now() - sampleStart, generated = 1;
  yield token;
  index.push(token);
  while (!(stop.has(token) || generated >= max || host.cacheFull || signal?.aborted)) {
    const draft = index.propose(Math.min(verifyRows - 1, max - generated - 1, host.room - 1));
    const passStart = performance.now();
    if (!draft.length) {   // nothing to copy: an ordinary decode step
      const logits = await host.step(token);
      const passMs = performance.now() - passStart;
      sampleStart = performance.now();
      token = host.sample(logits);
      samplingMs = performance.now() - sampleStart;
      stats.specPlainSteps = (stats.specPlainSteps as number) + 1;
      record(passMs, samplingMs, 1);
      generated++; index.push(token);
      yield token;
      continue;
    }
    await host.beforeVerify?.(draft);
    const rows = await host.verifyPass(token, draft), passMs = performance.now() - passStart;
    sampleStart = performance.now();
    const emitted: number[] = [];
    let hits = 0;
    for (let i = 0; i <= draft.length; i++) {
      const t = host.sample(rows.subarray(i * stride, i * stride + vocab));
      emitted.push(t);
      if (i < draft.length && t === draft[i]) hits++;
      if (stop.has(t) || generated + emitted.length >= max || i === draft.length || t !== draft[i]) break;
    }
    samplingMs = performance.now() - sampleStart;
    host.commitVerify([token, ...emitted.slice(0, -1)]);   // the pending token and the emitted ones but the last (the next pending token; a stop token is never fed)
    stats.specRounds = (stats.specRounds as number) + 1; stats.specDrafted = (stats.specDrafted as number) + draft.length; stats.specAccepted = (stats.specAccepted as number) + hits;
    record(passMs, samplingMs, emitted.length);
    for (const t of emitted) { generated++; index.push(t); yield t; }
    token = emitted[emitted.length - 1];
  }
}
