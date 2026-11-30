// Prompts from chat_format.json (pieces the Python compiler derived from the model's chat template; the runtime never runs jinja) and streaming chat on top of LLM.
import type { ChatFormat, ModelPackage } from './package.js';
import type { GenerateOptions, LLM } from './llm.js';

export interface Tokenizer {
  encode(text: string): number[];
  decode(ids: number[]): string;
}
/** `images`: how many pictures this user turn carries (Qwen3.5 with an image tower): the model's image prompt (<|vision_start|><|image_pad|><|vision_end|>) is written in front of the text once per picture.
 *  `videos`: the prompt text of every video of the turn (Qwen35LLM.videoPrompt(video): per temporal group "<t seconds>", start, pad tokens, end), written after the pictures and in front of the text */
export interface Turn { user: string; assistant?: string; images?: number; videos?: string[] }

const pad2 = (n: number) => String(n).padStart(2, '0');
/** strftime for the placeholders the compiler leaves in chat_format.json (<<date:%Y-%m-%d>> ...): %Y %m %d %H %M %S %% */
export function strftime(format: string, d: Date): string {
  return format.replace(/%([YmdHMS%])/g, (_, c) => ({ Y: String(d.getFullYear()), m: pad2(d.getMonth() + 1), d: pad2(d.getDate()), H: pad2(d.getHours()), M: pad2(d.getMinutes()), S: pad2(d.getSeconds()), '%': '%' }[c as string] as string));
}
export const fillPlaceholders = (text: string, now: Date) => text.replace(/<<date:([^>]*)>>/g, (_, f) => strftime(f, now));

/** The text to feed the model: the turns so far, the last turn without an assistant answer (the model answers next). */
export function buildPrompt(format: ChatFormat, turns: Turn[], system?: string, now = new Date(), imagePrompt = ''): string {
  let text = system ? format.first_prefix_with_system.replace('<<system>>', () => system) : format.first_prefix;
  turns.forEach((turn, i) => {
    text += (i ? format.next_user_prefix : '') + imagePrompt.repeat(turn.images ?? 0) + (turn.videos ?? []).join('') + turn.user;
    text += turn.assistant === undefined ? format.user_suffix_generation_prompt : format.user_suffix_assistant_prefix + turn.assistant + format.assistant_suffix;
  });
  return fillPlaceholders(text, now);
}

export interface ConversationOptions { system?: string; now?: Date; imagePrompt?: string }

/**
 * A multi-turn conversation as token ids that are exactly what the model was fed (KV cache reuse across turns, docs/superpowers/specs/2026-11-30-kv-reuse-design.md).
 * buildPrompt re-renders the history from text each turn; that differs from what the cache holds: the Qwen3 / Qwen3.5 templates write an empty think block after the assistant header of the generation
 * prompt but drop it when an earlier assistant turn is rendered again, and the generated ids need not be what the tokenizer makes of their text. The next prompt here is built from the ids:
 *   all answered turns (the prompt ids of each, the ids the model generated, the rest of assistant_suffix after the stop token) + the new user turn tokenized on its own
 * (every piece starts at a special token, so splitting there does not change the tokenization). The model therefore sees the think blocks of earlier turns that the official template would remove (a small,
 * documented deviation). `buildPrompt` stays the official re-render and the fallback: reuse then stops at the first token that differs.
 *   const conversation = new Conversation(format, tokenizer, { system, imagePrompt: model.vision?.image_prompt });
 *   const prompt = conversation.prompt('What is in the picture?', { images: 1 });
 *   const answer = []; for await (const t of llm.generate(prompt, { images })) answer.push(t);
 *   conversation.commit(prompt, answer);          // the ids that were generated, the stop token included
 *   conversation.pop();                           // regenerate / edit the last message: forget the last answered turn, then prompt() again
 */
export class Conversation {
  private turns: { prompt: number[]; answer: number[] }[] = [];
  private now: Date;
  constructor(private format: ChatFormat, private tokenizer: Tokenizer, private options: ConversationOptions = {}) { this.now = options.now ?? new Date(); }

  /** answered turns */
  get length() { return this.turns.length; }
  /** the ids of all answered turns (what the KV cache holds after the last one, except the last sampled token) */
  get ids(): number[] { return this.turns.flatMap((t) => [...t.prompt, ...t.answer]); }

  /** the prompt ids for the next answer: the answered turns + this user turn (`images`: pictures in it, `videos`: the prompt text of each video, Qwen35LLM.videoPrompt). Does not change the conversation. */
  prompt(user: string, extras: { images?: number; videos?: string[] } = {}): number[] {
    const { format, options } = this, first = this.turns.length === 0;
    const prefix = first ? (options.system ? format.first_prefix_with_system.replace('<<system>>', () => options.system as string) : format.first_prefix) : format.next_user_prefix;
    const text = fillPlaceholders(prefix + (options.imagePrompt ?? '').repeat(extras.images ?? 0) + (extras.videos ?? []).join('') + user + format.user_suffix_generation_prompt, this.now);
    return [...this.ids, ...this.tokenizer.encode(text)];
  }

  /** the turn was answered: `prompt` = what prompt() returned, `answer` = the ids that were generated (the stop token last, when the answer ended with one) */
  commit(prompt: number[], answer: number[]) {
    const history = this.ids.length;
    if (prompt.length < history || prompt.slice(0, history).some((t, i) => t !== this.ids[i])) throw new Error('this prompt does not continue the conversation (was it built by prompt() of this conversation?)');
    const end = /^<[^>]+>/.exec(this.format.assistant_suffix)?.[0];   // the end-of-turn token the template writes: the model generated it as its stop token (or did not: max tokens)
    const stopped = answer.length > 0 && end !== undefined && this.tokenizer.decode([answer[answer.length - 1]]) === end;
    const rest = stopped ? this.format.assistant_suffix.slice((end as string).length) : this.format.assistant_suffix;
    this.turns.push({ prompt: prompt.slice(history), answer: [...answer, ...(rest ? this.tokenizer.encode(rest) : [])] });
  }

  /** forget the last answered turn (regenerate / edit the last message) */
  pop() { this.turns.pop(); }
  clear() { this.turns = []; }
}

/** number of prompt tokens a single user message becomes (chat format included) */
export const countPromptTokens = (format: ChatFormat | null, tokenizer: Tokenizer, text: string, system?: string) =>
  tokenizer.encode(format ? buildPrompt(format, [{ user: text }], system) : text).length;

export interface ChatOptions extends GenerateOptions { system?: string; now?: Date }

/** Streams the answer to the last turn as text pieces (the stop token is not part of the text). */
export async function* chat(llm: LLM, tokenizer: Tokenizer, turns: Turn[], options: ChatOptions = {}): AsyncGenerator<string> {
  const format = llm.pkg.chatFormat;
  if (!format) throw new Error('this package has no chat_format.json (the model has no usable chat template): use llm.generate() with your own prompt');
  const ids = tokenizer.encode(buildPrompt(format, turns, options.system, options.now, llm.pkg.model.vision?.image_prompt));
  const stop = new Set(options.stopTokens ?? llm.pkg.model.eos_token_ids), generated: number[] = [];
  let shown = '';
  for await (const token of llm.generate(ids, options)) {
    if (stop.has(token)) break;
    generated.push(token);
    const text = tokenizer.decode(generated);
    if (text.endsWith('�')) continue;   // an incomplete UTF-8 sequence: wait for the next token
    yield text.slice(shown.length);
    shown = text;
  }
}

/** A tokenizer from the package's tokenizer.json with transformers.js (`lib` = the imported module, e.g. await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4')). */
export async function tokenizerFromTransformersJs(lib: { PreTrainedTokenizer: new (json: unknown, config: unknown) => any }, pkg: ModelPackage): Promise<Tokenizer> {
  const [json, config] = await Promise.all([pkg.source.text('tokenizer/tokenizer.json').then(JSON.parse), pkg.source.text('tokenizer/tokenizer_config.json').then(JSON.parse)]);
  const tokenizer = new lib.PreTrainedTokenizer(json, config);
  return {
    encode: (text) => Array.from(tokenizer.encode(text, { add_special_tokens: false }) as ArrayLike<number>),
    decode: (ids) => tokenizer.decode(ids, { skip_special_tokens: false }),
  };
}
