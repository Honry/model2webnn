// KV cache reuse across turns (docs/superpowers/specs/2026-11-30-kv-reuse-design.md; python: reference/kv_reuse.py): the tokens whose K / V are in the cache, the longest common prefix with the next prompt,
// the identity of the pictures / video groups that filled the runs of vision pad tokens.
import type { Half } from './protocol.js';

export function commonPrefix(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.min(a.length, b.length);
  let i = 0;
  while (i < n && a[i] === b[i]) i++;
  return i;
}

/** The identity of a picture / temporal group: a content hash of its float16 patches (two 32-bit FNV-1a variants over the 16-bit words) + its length: the same pixels give the same key. */
export function visionKey(patches: Half): string {
  const words = new Uint16Array(patches.buffer, patches.byteOffset, patches.byteLength >> 1);
  let a = 0x811c9dc5, b = 0x9747b28c;
  for (let i = 0; i < words.length; i++) {
    a = Math.imul(a ^ words[i], 0x01000193);
    b = Math.imul(b + words[i] + 1, 0x85ebca6b) ^ (b >>> 13);
  }
  return `${(a >>> 0).toString(16).padStart(8, '0')}${(b >>> 0).toString(16).padStart(8, '0')}-${words.length}`;
}

/** A run of vision pad tokens of an (expanded) prompt: start, length, the key of the picture / group, which list it came from and its index there. */
export interface VisionRun { start: number; length: number; key: string; kind: 'image' | 'video'; index: number }

/** The runs of vision pad tokens in prompt order. `keys`: the keys of the images / of the temporal groups of all videos, in order. */
export function visionRuns(tokens: number[], imageToken: number, videoToken: number | undefined, keys: { image: string[]; video: string[] }): VisionRun[] {
  const runs: VisionRun[] = [], used = { image: 0, video: 0 };
  for (let i = 0; i < tokens.length;) {
    const kind = tokens[i] === imageToken ? 'image' : videoToken !== undefined && tokens[i] === videoToken ? 'video' : null;
    if (!kind) { i++; continue; }
    let j = i;
    while (j < tokens.length && tokens[j] === tokens[i]) j++;
    runs.push({ start: i, length: j - i, key: keys[kind][used[kind]], kind, index: used[kind]++ });
    i = j;
  }
  return runs;
}

/** The tokens fed into the KV cache (row j = position j), exactly: the prompt of the last generation plus the tokens its decode steps fed (the last SAMPLED token is NOT in it: the next decode step feeds it),
 *  and the vision runs among them. Any error in a prefill / step empties it. */
export class PromptCache {
  tokens: number[] = [];
  runs: { start: number; length: number; key: string }[] = [];

  reset() { this.tokens = []; this.runs = []; }
  commit(tokens: number[], runs: VisionRun[] = []) { this.tokens = tokens.slice(); this.runs = runs.map(({ start, length, key }) => ({ start, length, key })); }
  feed(token: number) { this.tokens.push(token); }
  /** keep the first n tokens (a prefill that stopped between chunks) */
  truncate(n: number) { this.tokens.length = Math.min(n, this.tokens.length); }

  /** How many leading tokens of the new prompt are in the cache: the common prefix, at most length - 1 (the last token is prefilled: its logits start the answer), cut back to the start of a vision run whose
   *  picture / group is not the cached one. */
  match(tokens: number[], runs: VisionRun[] = []): number {
    const lcp = Math.min(commonPrefix(this.tokens, tokens), tokens.length - 1);
    if (lcp <= 0) return 0;
    // the runs of vision pad tokens must be the same on both sides inside the prefix (a picture of the cache against text that happens to hold the same token ids is not a match)
    for (const run of runs) {
      if (run.start >= lcp) break;
      const mine = this.runs.find((r) => r.start === run.start);
      if (!mine || mine.length !== run.length || mine.key !== run.key) return run.start;
    }
    for (const mine of this.runs) {
      if (mine.start >= lcp) break;
      const run = runs.find((r) => r.start === mine.start);
      if (!run || mine.length !== run.length || mine.key !== run.key) return mine.start;
    }
    return lcp;
  }
}
