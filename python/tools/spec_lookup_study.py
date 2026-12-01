"""Prompt-lookup (n-gram) speculative decoding, how much of an answer would it have predicted? A ROUGH study on the CPU for the design note
docs/superpowers/specs/2026-12-01-speculative-decoding-design.md.

  python tools/spec_lookup_study.py gen  <hf model dir> <out dir> [--tasks a,b] [--max-new 200]    generate answers with a cached HF model (transformers + torch, CPU, bf16), greedy and sampled
  python tools/spec_lookup_study.py sim  <out dir> <tokenizer.json> [--ngram 3 --min-ngram 2 --draft 4 8 --pick last]   replay the answers: every round the n-gram lookup proposes a draft, the answer
                                                                                    tells how many of its tokens the model would have accepted

The mechanism (as in vLLM's ngram speculator / transformers' prompt_lookup_num_tokens): the last n tokens of prompt + answer-so-far are searched in that same history (n from --ngram down to
--min-ngram, most recent earlier occurrence), the K tokens that followed the match are the draft. Verification accepts the longest prefix of the draft that equals what the model produces; the round
always emits one more token (the model's own, a correction or the bonus after a fully accepted draft). A round without a match is a normal decode step.

Acceptance replay on a SAMPLED answer is an unbiased estimate of exact speculative sampling with a point-mass draft: the draft token d is accepted with probability p(d), which is the probability that the
sampler draws d, and the realised answer is one draw. With greedy decoding it is the exact match against the greedy continuation. The answers come from the model that is cached here (Qwen3.5-4B), not from
the Qwen3-4B of the package; the tokens are those of the tokenizer passed to `sim` (the answers are re-tokenised from their text), so the model family is the caveat, not the tokenizer.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def read(rel: str, start: int = 0, end: int | None = None) -> str:
    return (REPO / rel).read_text(encoding="utf-8")[start:end]


def tasks() -> dict:
    """name -> (user message, max new tokens). Documents of this repository: what a user pastes into a chat."""
    long_text = read("bench/raw/long-prompt.txt")
    kv_reuse = read("docs/models/kv-reuse.md", 0, 5200)
    sampling = read("src/runtime/sampling.ts")
    readme = read("README.md", 0, 3000)
    passages = "\n\n".join(f"Passage {i + 1}:\n{read(f, 0, 1700)}" for i, f in enumerate(["docs/models/kv-styles.md", "docs/models/kv-reuse.md", "docs/models/qwen35.md"]))
    paragraph = read("docs/models/kv-reuse.md", 330, 1250)
    return {
        "summary2": (f"{long_text}\n\nSummarize the text above in two sentences.", 120),
        "summary5": (f"{kv_reuse}\n\nSummarize the text above as five short bullet points.", 200),
        "qa_doc": (f"{long_text}\n\nAccording to the text, why is the shortcut (I - A)(I + A^2)(I + A^4)... not used, and what is used instead? Answer in a short paragraph and quote the text where useful.", 150),
        "code_edit": (f"```ts\n{sampling}```\n\nRewrite this file so that pickToken also supports a minP option (min-p sampling: drop candidates whose probability is below minP times the probability of the best one). Return the complete updated file in one code block.", 380),
        "rag": (f"{passages}\n\nQuestion: what does the runtime do on a rollback with the staged KV style, and what does it do for the other styles? Answer using only the passages above.", 160),
        "rewrite": (f"Rewrite the following paragraph in a more formal tone and keep every fact:\n\n{paragraph}", 220),
        "readme_sum": (f"{readme}\n\nSummarize this README for a new user in one paragraph.", 160),
        "free": ("Explain how speculative decoding works for a language model and when it helps.", 250),
    }


SAMPLING = {"greedy": dict(do_sample=False), "sampled": dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20), "sampled+presence": dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, presence=1.5)}


def generate(model_dir: str, out: Path, only: list, max_new_cap: int) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

    class Presence(LogitsProcessor):   # presence penalty like src/runtime/sampling.ts: every token generated so far, once, before the temperature
        def __init__(self, penalty: float, prompt_len: int):
            self.penalty, self.prompt_len = penalty, prompt_len

        def __call__(self, input_ids, scores):
            for token in set(input_ids[0, self.prompt_len:].tolist()):
                scores[0, token] -= self.penalty
            return scores

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).eval()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    for name, (user, max_new) in tasks().items():
        if only and name not in only:
            continue
        text = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer(text, return_tensors="pt")
        for mode, options in SAMPLING.items():
            target = out / f"{name}.{mode}.json"
            if target.exists():
                continue
            kwargs = dict(options)
            presence = kwargs.pop("presence", 0)
            processors = LogitsProcessorList([Presence(presence, ids.input_ids.shape[1])]) if presence else None
            with torch.no_grad():
                generated = model.generate(**ids, max_new_tokens=min(max_new, max_new_cap), logits_processor=processors, pad_token_id=tokenizer.eos_token_id, **kwargs)
            answer = generated[0, ids.input_ids.shape[1]:].tolist()
            target.write_text(json.dumps({"task": name, "mode": mode, "user": user, "answer": tokenizer.decode(answer, skip_special_tokens=True), "prompt_tokens": ids.input_ids.shape[1], "answer_tokens": len(answer)}))
            print(f"{name:12s} {mode:17s} prompt {ids.input_ids.shape[1]:5d} answer {len(answer):4d} tokens", flush=True)


class Lookup:
    """n-gram index of the history; propose() = the draft of the current end of the history"""

    def __init__(self, tokens: list, ngram: int, min_ngram: int, draft: int, pick: str):
        self.h, self.ngram, self.min_ngram, self.draft, self.pick = [], ngram, min_ngram, draft, pick
        self.index = {n: {} for n in range(min_ngram, ngram + 1)}
        for t in tokens:
            self.push(t)

    def push(self, token: int) -> None:
        self.h.append(token)
        for n, table in self.index.items():
            if len(self.h) >= n + 1:   # the n-gram that ENDS before the newest token, with the newest token as its continuation
                table.setdefault(tuple(self.h[-n - 1:-1]), []).append(len(self.h) - 1)   # position of the continuation

    def propose(self) -> list:
        for n in range(self.ngram, self.min_ngram - 1, -1):
            if len(self.h) < n:
                continue
            found = [p for p in self.index[n].get(tuple(self.h[-n:]), []) if p < len(self.h)]
            if found:
                p = found[-1] if self.pick == "last" else found[0]
                return self.h[p:p + self.draft]
        return []


def replay(prompt: list, answer: list, ngram: int, min_ngram: int, draft: int, pick: str) -> dict:
    lookup, t = Lookup(prompt, ngram, min_ngram, draft, pick), 0
    plain = verify = accepted = proposed = 0
    full = 0
    while t < len(answer):
        d = lookup.propose()
        if not d:
            emitted, plain = 1, plain + 1
        else:
            m = 0
            while m < len(d) and t + m < len(answer) and d[m] == answer[t + m]:
                m += 1
            emitted, verify, accepted, proposed = min(m + 1, len(answer) - t), verify + 1, accepted + m, proposed + len(d)
            full += m == len(d)
        for token in answer[t:t + emitted]:
            lookup.push(token)
        t += emitted
    n = len(answer)
    return {"tokens": n, "plain": plain, "verify": verify, "accepted": accepted, "proposed": proposed, "full": full, "passes": plain + verify,
            "per_draft_round": (accepted / verify) if verify else 0.0, "accept_rate": (accepted / proposed) if proposed else 0.0, "tokens_per_pass": n / (plain + verify),
            "draft_coverage": verify / (plain + verify)}


def simulate(out: Path, tokenizer_file: str, ngram: int, min_ngram: int, drafts: list, pick: str, ratios: list) -> None:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(tokenizer_file)
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False).ids  # noqa: E731
    rows = []
    for path in sorted(out.glob("*.json")):
        d = json.loads(path.read_text())
        prompt, answer = encode(d["user"]), encode(d["answer"])
        for K in drafts:
            r = replay(prompt, answer, ngram, min_ngram, K, pick)
            rows.append({**d, "K": K, "prompt_ids": len(prompt), **r, "user": None, "answer": None})
    header = f"{'task':11s} {'mode':17s} {'prompt':>6s} {'answer':>6s} {'K':>2s} | {'draft rounds':>12s} {'plain':>5s} | {'coverage':>8s} {'acc/round':>9s} {'acc rate':>8s} {'full':>4s} | {'tokens/pass':>11s} | speed-up at r = " + " ".join(f"{r:g}" for r in ratios)
    print(f"n-gram {min_ngram}-{ngram}, pick the {pick} match\n" + header)
    for r in rows:
        speed = [r["tokens"] / (r["plain"] + r["verify"] * x) for x in ratios]   # a plain step costs 1, a verify pass x decode steps (x independent of K here)
        print(f"{r['task']:11s} {r['mode']:17s} {r['prompt_ids']:6d} {r['tokens']:6d} {r['K']:2d} | {r['verify']:12d} {r['plain']:5d} | {r['draft_coverage']:8.2f} {r['per_draft_round']:9.2f} {r['accept_rate']:8.2f} {r['full']:4d} | {r['tokens_per_pass']:11.2f} | " + " ".join(f"{s:4.2f}" for s in speed))
    print("\nmean over the tasks (every task weighs the same), per K and mode")
    for K in drafts:
        for mode in SAMPLING:
            sel = [r for r in rows if r["K"] == K and r["mode"] == mode]
            if sel:
                tp = sum(r["tokens_per_pass"] for r in sel) / len(sel)
                speed = [sum(r["tokens"] / (r["plain"] + r["verify"] * x) for r in sel) / len(sel) for x in ratios]
                print(f"K={K:2d} {mode:17s} tokens/pass {tp:5.2f} | speed-up at r = " + " ".join(f"{x:g}:{s:4.2f}" for x, s in zip(ratios, speed)))
    (out / "summary.rows").write_text(json.dumps(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("model")
    g.add_argument("out")
    g.add_argument("--tasks", default="")
    g.add_argument("--max-new", type=int, default=400)
    s = sub.add_parser("sim")
    s.add_argument("out")
    s.add_argument("tokenizer")
    s.add_argument("--ngram", type=int, default=3)
    s.add_argument("--min-ngram", type=int, default=2)
    s.add_argument("--draft", type=int, nargs="+", default=[4, 8])
    s.add_argument("--pick", default="last", choices=["last", "first"])
    s.add_argument("--ratios", type=float, nargs="+", default=[1.2, 1.5, 2, 3, 4])
    a = ap.parse_args()
    if a.cmd == "gen":
        generate(a.model, Path(a.out), [t for t in a.tasks.split(",") if t], a.max_new)
    else:
        simulate(Path(a.out), a.tokenizer, a.ngram, a.min_ngram, a.draft, a.pick, a.ratios)
