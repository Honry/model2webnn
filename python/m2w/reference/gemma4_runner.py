"""Executes the COMPILED Gemma 4 graphs (HEAD / BLOCK per attention kind / TAIL / lm_head / flush) with the numpy interpreter and the packed weights, following the runtime protocol
(staged KV, chunked prefill): the executable specification of how the browser runtime drives them.

Per layer i the attention half has the kind `spec.layer_kind(i)` and the BLOCK graph that runs it is the one of the kind of layer i + 1 (BLOCK i = feed-forward half of layer i +
attention half of layer i + 1); HEAD is the attention half of layer 0 plus the per-layer-embedding prologue (it outputs ple_0 .. ple_{N-1}). A layer that shares K / V reads the cache
of its producer layer: in a decode step the main cache and the staging buffer AFTER this step's update, in a prefill chunk the cache after the update of the chunk (mask columns = cache rows).
KV protocols (opt.kv_style): staged (staging buffer + flush) as described above, onehot / scatterND / tensorScatter write the new rows into the main cache inside the graph; a layer that shares K / V
then reads the UPDATED cache of its producer (protocol.prefill_host_inputs / decode_host_inputs say which masks and selectors). tensorScatter: every chunk is full, the prompt is padded in front.
Speculative decoding (spec_rows > 0, staged protocol, no window caches; docs/models/speculative-decoding.md): verify() runs [pending token, draft ...] through the VERIFY graphs of spec_rows rows (the decode chain
with C-row activations: head / one block per kind / all-rows tail / C-row lm_head; the main cache is read-only, the rows go to the staging buffer, a layer that shares K / V reads its producer's main cache and
staging buffer after the producer's update in this pass), commit() keeps the accepted rows, a partial flush(count) makes room, generate_speculative() is the greedy loop (reference of the TS runtime).
Sliding window caches (opt.sliding_cache = "window"): the caches of the sliding layers are rings of opt.sliding_ring rows (protocol.cache_rows); the masks and the selectors of a prefill chunk / flush
are built for the rows of the cache of the layer type (the graphs already differ per kind, only their cache length changes).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np

from ..frontends.hf_llm.arch import ModelSpec
from ..frontends.hf_llm.builders import decoder as D
from ..frontends.hf_llm.builders import gemma4 as G
from ..ir import serialize
from ..ir.interpreter import run
from . import protocol
from .kv_reuse import PromptCache
from .speculative import generate_speculative
from .gemma4_package import Gemma4PackageReader


class Gemma4Runner:
    def __init__(self, spec: ModelSpec, weights_dir, *, max_length: int = 128, chunk_sizes=(16,), staging_rows: int = 8, opt: Optional[D.GraphOptions] = None,
                 graphs: Optional[dict] = None, prefill_fixed_tokens: int = 200, blocks_per_graph: int = 1, spec_rows: int = 0):
        self.spec = spec
        self.group = blocks_per_graph   # decode block groups (the prefill chain always runs one dispatch per block)
        self.opt = opt or D.GraphOptions(kv_style="staged", staging_rows=staging_rows)
        self.R, self.P = self.opt.staging_rows, max_length - 1
        self.ring = self.opt.sliding_ring if self.opt.sliding_cache == "window" else 0   # rows of the ring of the sliding layers (0: they hold all P rows)
        self.style = self.opt.kv_style
        self.spec_rows = spec_rows   # speculative decoding: the verify graphs of this many rows (0 = none); staged protocol, no window caches
        if spec_rows and (self.style != "staged" or self.ring or spec_rows > self.R):
            raise ValueError("speculative decoding needs the staged KV protocol, no window caches and a staging buffer of at least `spec_rows` rows")
        self.sizes = sorted(set(chunk_sizes))
        self.fixed_tokens = prefill_fixed_tokens
        self.reader = Gemma4PackageReader(spec, weights_dir)
        self.g = graphs or self._build_graphs()
        self.kinds = [spec.layer_kind(i) for i in range(spec.num_layers)]
        self.types = spec.layer_types
        self.producer = [p if p >= 0 else i for i, p in enumerate(spec.kv_producer or [-1] * spec.num_layers)]   # the layer whose cache layer i attends over
        self.attention_names = {k: [n for n, _, _ in G.attention_weight_specs(spec, k)] for k in G.KINDS}
        self.ffn_names = [n for n, _, _ in G.feed_forward_weight_specs(spec)]
        self.head_names = [n for n, _, _ in G.head_extra_weight_specs(spec)]
        self.externals = self._lm_head_externals()
        self.final_gamma = self.reader.raw(self.reader._role["final_norm"], "final_norm_gamma")
        self.reset()

    # ----------------------------------------------------------------------------------------------- graphs
    def _build_graphs(self) -> dict:
        s, opt, P = self.spec, self.opt, self.P
        flush = {t: G.build_flush_graph(s, t, staging_rows=self.R, past_len=P, opt=opt) for t in sorted(set(s.layer_types))} if opt.kv_style == "staged" else {}
        decode = {"head": G.build_head_graph(s, opt, seq=1, past_len=P), "blocks": {k: G.build_block_graph(s, opt, k, seq=1, past_len=P) for k in sorted(set(s.layer_kind(i) for i in range(s.num_layers)))},
                  "tail": G.build_tail_graph(s, opt, seq=1), "flush": flush}
        if self.group > 1:
            decode["groups"] = []   # the schedule: (first block, blocks, graph)
            built = {}
            for first, blocks in G.block_group_schedule(s, self.group):
                layout = G.block_group_layout(s, first, blocks)
                key = G.block_group_key(layout)
                if key not in built:
                    built[key] = G.build_block_group_graph(s, opt, layout, seq=1, past_len=P)
                decode["groups"].append((first, blocks, built[key]))
        prefill = {C: {"head": G.build_head_graph(s, opt, seq=C, past_len=P), "tail": G.build_tail_graph(s, opt, seq=C),
                       "blocks": {k: G.build_block_graph(s, opt, k, seq=C, past_len=P) for k in sorted(set(s.layer_kind(i) for i in range(s.num_layers)))}} for C in self.sizes}
        g = {"decode": decode, "prefill": prefill, "lm_head": G.build_lm_head_graph(s, opt)}
        if self.spec_rows:
            C, vopt = self.spec_rows, D.with_options(opt, staged_verify=True)
            g["verify"] = {"head": G.build_head_graph(s, vopt, seq=C, past_len=P), "tail": G.build_tail_graph(s, vopt, seq=C, all_rows=True), "lm_head": G.build_lm_head_graph(s, vopt, rows=C),
                           "blocks": {k: G.build_block_graph(s, vopt, k, seq=C, past_len=P) for k in sorted(set(s.layer_kind(i) for i in range(1, s.num_layers)))}}
        return g

    @classmethod
    def from_package(cls, package, spec: ModelSpec, *, variant: Optional[str] = None, max_length: int = 0, chunk_sizes=None, prefill_fixed_tokens: int = 200,
                     decode_group: int = 1, spec_rows: int = 0) -> "Gemma4Runner":
        package = Path(package)
        plan = json.loads((package / "plan.json").read_text(encoding="utf-8"))
        info = next(v for v in plan["variants"] if v["id"] == (variant or plan["default_variant"]))
        table = plan["graphs"][info["id"]]
        L = max_length or min(plan["max_lengths"])
        sizes = sorted(chunk_sizes or protocol.default_chunk_sizes(plan, table["prefill"][str(L)]))   # not given: plan.recommended.prefill_chunks (what the browser runs), else the smallest
        load = lambda path: serialize.load(package / path)   # noqa: E731
        d = table["decode"][str(L)]
        decode = {"head": load(d["head"]), "tail": load(d["tail"]), "blocks": {k: load(p) for k, p in d["blocks"].items()}, "flush": {t: load(p) for t, p in d.get("flush", {}).items()}}
        if decode_group > 1:
            if str(decode_group) not in d.get("block_groups", {}):
                raise ValueError(f"the package has no decode block groups of {decode_group} blocks (it has {', '.join(d.get('block_groups', {})) or 'none'})")
            loaded = {}
            decode["groups"] = [(e["first_block"], e["blocks"], loaded.setdefault(e["graph"], load(e["graph"]))) for e in d["block_groups"][str(decode_group)]]
        prefill = {}
        for C in sizes:
            f = table["prefill"][str(L)][str(C)]
            prefill[C] = {"head": load(f["head"]), "tail": load(f["tail"]), "blocks": {k: load(p) for k, p in f["blocks"].items()}}
        graphs = {"decode": decode, "prefill": prefill, "lm_head": load(table["lm_head"])}
        if spec_rows:   # the verify graphs of speculative decoding (plan.speculative): the files of `spec_rows` rows
            files = (table.get("verify") or {}).get(str(L), {}).get(str(spec_rows))
            if not files:
                raise ValueError(f"the package has no verify graphs of {spec_rows} rows for variant {info['id']} at max length {L} (plan.speculative)")
            graphs["verify"] = {"head": load(files["head"]), "tail": load(files["tail"]), "lm_head": load(files["lm_head"]), "blocks": {k: load(p) for k, p in files["blocks"].items()}}
        opt = D.GraphOptions(**{**{k: v for k, v in plan["profile"].items() if k in D.GraphOptions.__dataclass_fields__}, "compute_type": info["compute_type"], "kv_style": info["kv_style"],
                                "staging_rows": info.get("staging_rows", 64), "scatter_index_type": info.get("scatter_index_type", "int32")})
        return cls(spec, package / "weights", max_length=L, chunk_sizes=sizes, opt=opt, prefill_fixed_tokens=prefill_fixed_tokens, blocks_per_graph=decode_group,
                   graphs=graphs, spec_rows=spec_rows)

    def _lm_head_externals(self) -> dict:
        """The lm_head graph binds the embedding table as row blocks (lm_head_weight_<i> / lm_head_scale_<i>) when it is too big for one tensor: contiguous views of the table."""
        weight, scale = self.reader.embedding_rows_raw()
        out = {"lm_head_weight": weight, "lm_head_scale": scale}
        parts = G.lm_head_parts(self.spec, self.opt)
        rows = self.spec.vocab_padded // parts
        for i in range(parts if parts > 1 else 0):
            out[f"lm_head_weight_{i}"], out[f"lm_head_scale_{i}"] = weight[i * rows:(i + 1) * rows], scale[i * rows:(i + 1) * rows]
        return out

    # ----------------------------------------------------------------------------------------------- weights / host side
    def _weights(self, layer: int, names) -> dict:
        shard = self.reader._layer[layer]
        return {n: self.reader.raw(shard, n) for n in names if self.reader.has(shard, n)}

    def _embed(self, token: int) -> np.ndarray:
        return (self.reader.embedding_rows(token) * np.float32(self.spec.embed_scale)).astype(np.float16)

    def _ple_row(self, token: int) -> np.ndarray:
        return self.reader.ple_rows(token).astype(np.float16)

    def reset(self) -> None:
        self.cache = PromptCache()   # the tokens whose K / V are in the caches (KV reuse across turns)
        s = self.spec
        zeros = lambda i, rows: np.zeros((1, s.decoder_dims(s.layer_types[i]).num_kv_heads, rows, s.decoder_dims(s.layer_types[i]).head_dim), np.float16)  # noqa: E731
        own = [i for i in range(s.num_layers) if self.producer[i] == i]
        self.k = {i: zeros(i, self.rows_of(i)) for i in own}
        self.v = {i: zeros(i, self.rows_of(i)) for i in own}
        self.sk = {i: zeros(i, self.R) for i in own}
        self.sv = {i: zeros(i, self.R) for i in own}
        self.base = self.filled = self.position = self.pad = 0

    def rows_of(self, layer: int) -> int:
        """Rows of the K / V cache of a layer (a shared layer: of its producer's, which is of the same type)."""
        return protocol.cache_rows(self.types[layer], self.P, self.ring)

    @property
    def cache_full(self) -> bool:
        """No row left for the next decode step (tensorScatter: the padding rows in front of the prompt are used too)."""
        return self.position + (self.pad if self.style == "tensorScatter" else 0) >= self.P

    # ----------------------------------------------------------------------------------------------- one forward pass
    def _chain(self, graphs: dict, decode: bool, hidden, ple_token, rope, masks, selectors, last: bool, lm_head=None):
        """One forward pass over HEAD, the BLOCKs and (last chunk / decode) TAIL + lm_head. `lm_head`: the lm_head graph of a verify pass (C rows; `graphs` = the verify graphs: the decode chain with C-row
        activations, single blocks, selectors with C columns): the result is the logits of every row [C, vocab]."""
        s, N = self.spec, self.spec.num_layers
        staged_decode = decode and self.style == "staged"
        per_type = not decode and self.style == "staged"   # the staged prefill selectors exist per layer type: selectors = {type: {name: array}} (a ring layer and a full layer write different numbers of rows)

        def feeds_for(layer: int) -> dict:
            kind, t = self.kinds[layer], self.types[layer]
            cos, sin = rope[t]
            mode = "shared" if G.kind_shared(kind) else "own"
            p = self.producer[layer]
            feeds = {"rope_cos": cos, "rope_sin": sin, "attention_mask": masks[(t, mode)], "past_key": self.k[p], "past_value": self.v[p], **(selectors[t] if per_type else selectors),
                     **self._weights(layer, self.attention_names[kind])}
            if staged_decode:
                feeds.update(staging_key=self.sk[p], staging_value=self.sv[p])
            return feeds

        def store(layer: int, out: dict) -> None:
            if "updated_key" not in out:   # a shared layer writes nothing
                return
            if staged_decode:
                self.sk[layer], self.sv[layer] = out["updated_key"], out["updated_value"]
            else:
                self.k[layer], self.v[layer] = out["updated_key"], out["updated_value"]

        out = run(graphs["head"], {"hidden_states": hidden, "ple_token": ple_token, **{n: self.reader.raw(self.reader._role["head_extra"], n) for n in self.head_names}, **feeds_for(0)})
        store(0, out)
        residual, attention = out["residual"], out["attention_output"]
        ple = [out[f"ple_{i}"] for i in range(N)]
        if decode and self.group > 1 and lm_head is None:
            for first, blocks, graph in graphs["groups"]:
                out = run(graph, self._group_feeds(graph, first, residual, attention, ple, rope, masks, selectors))
                for j in range(blocks):
                    if f"b{j}_updated_key" in out:
                        store(first + j + 1, {"updated_key": out[f"b{j}_updated_key"], "updated_value": out[f"b{j}_updated_value"]})
                residual, attention = out["next_residual"], out["next_attention_output"]
        else:
            for i in range(N - 1):
                out = run(graphs["blocks"][self.kinds[i + 1]], {"residual": residual, "attention_output": attention, "per_layer_input": ple[i], **self._weights(i, self.ffn_names), **feeds_for(i + 1)})
                store(i + 1, out)
                residual, attention = out["next_residual"], out["next_attention_output"]
        if not last:
            return None
        tail = run(graphs["tail"], {"residual": residual, "attention_output": attention, "per_layer_input": ple[N - 1], **self._weights(N - 1, self.ffn_names), "final_norm_gamma": self.final_gamma})
        if lm_head is not None:
            rows = run(lm_head, {"final_hidden_states": tail["final_hidden_states"]}, externals=self.externals)["logits"]
            return rows.reshape(rows.shape[1], -1)[:, : s.vocab].astype(np.float32)
        logits = run(self.g["lm_head"], {"final_hidden_states": tail["final_hidden_states"]}, externals=self.externals)["logits"]
        return logits.reshape(-1)[: s.vocab].astype(np.float32)

    def _group_feeds(self, graph, first: int, residual, attention, ple, rope, masks, selectors) -> dict:
        """The feeds of a decode block group, bound by the NAMES of its inputs (the contract of plan.json chain.block_groups; the TS runtime does the same): residual / attention_output of
        the first block, the controls per layer type, and b<j>_ = the block of layers first + j (feed-forward half) and first + j + 1 (attention half)."""
        feeds = {"residual": residual, "attention_output": attention}
        for name in graph.inputs:
            m = re.fullmatch(r"b(\d+)_(.+)", name)
            if m:
                j, rest = int(m.group(1)), m.group(2)
                ffn_layer, layer = first + j, first + j + 1
                p = self.producer[layer]
                if rest == "per_layer_input":
                    feeds[name] = ple[ffn_layer]
                elif rest in ("past_key", "past_value"):
                    feeds[name] = (self.k if rest == "past_key" else self.v)[p]
                elif rest in ("staging_key", "staging_value"):
                    feeds[name] = (self.sk if rest == "staging_key" else self.sv)[p]
                elif rest in self.ffn_names:
                    feeds[name] = self.reader.raw(self.reader._layer[ffn_layer], rest)
                elif rest in self.attention_names[self.kinds[layer]]:
                    feeds[name] = self.reader.raw(self.reader._layer[layer], rest)
                else:
                    raise KeyError(f"nothing is bound to the group input {name}")
            elif name in selectors:
                feeds[name] = selectors[name]
            elif name not in feeds:
                c = re.fullmatch(r"(.+)_(rope_cos|rope_sin|attention_mask|attention_mask_shared)", name)
                if c is None:
                    raise KeyError(f"nothing is bound to the group input {name}")
                t, control = c.groups()
                feeds[name] = {"rope_cos": rope[t][0], "rope_sin": rope[t][1], "attention_mask": masks[(t, "own")], "attention_mask_shared": masks[(t, "shared")]}[control]
        return feeds

    # ----------------------------------------------------------------------------------------------- prefill / decode
    def plan(self, token_count: int) -> list:
        return protocol.plan_prefill(self.sizes, token_count, self.fixed_tokens)

    def reusable(self, tokens: list, reuse: bool = True) -> int:
        """How many leading tokens of `tokens` the caches already hold (KV reuse across turns): 0 when not reusable (reuse off, tensorScatter pads the prompt in FRONT, window rings)."""
        if not reuse or self.style == "tensorScatter" or self.ring:
            return 0
        return self.cache.match(tokens)

    def _roll_back(self, lcp: int) -> None:
        """Make the caches hold exactly the first `lcp` tokens (rows >= lcp are stale: masked, overwritten by the prefill). Staged: the newest rows may be in the staging buffer: flush it first."""
        if self.style == "staged" and self.filled > 0 and lcp > self.base:
            self._flush()
        self.position = lcp

    def prefill(self, tokens: list, plan: Optional[list] = None, reuse: bool = True) -> np.ndarray:
        """reuse: the leading tokens that the caches hold from the last generation are not prefilled again (self.reused); the layers that share K / V and the per-layer embedding rows see the suffix only."""
        s, n, P = self.spec, len(tokens), self.P
        lcp = self.reusable(tokens, reuse)
        m = n - lcp   # the tokens to prefill
        plan = plan or self.plan(m)
        if sum(plan) < m or sum(plan[:-1]) >= m:
            raise ValueError(f"the chunk plan {plan} does not fit a prompt of {m} tokens")
        if n >= P:
            raise ValueError(f"the prompt ({n} tokens) does not fit into the {P}-row cache")
        if self.style == "tensorScatter" and sum(plan) > P:
            raise ValueError(f"the prompt ({n} tokens, {sum(plan)} rows of chunks) does not fit into the {P}-row cache")
        if lcp:
            self._roll_back(lcp)
        else:
            self.reset()
        self.reused = lcp
        pad_total = protocol.prompt_padding(self.style, plan, n)
        ple_size = s.num_layers * s.ple_dim
        logits, start = None, lcp
        for index, C in enumerate(plan):
            if self.style == "staged":
                valid = min(C, n - start)
                pad, first = C - valid, start
                own, shared = protocol.prefill_masks(s, P, C, start, valid, self.ring), protocol.incache_prefill_masks(s, P, C, start, valid, self.ring)
                selectors = {}
                for t in s.mask_types():
                    rows = protocol.cache_rows(t, P, self.ring)
                    keep, selector = protocol.prefill_selectors(rows, C, start, valid, wrap=rows < P)
                    selectors[t] = {"rows_to_keep": keep, "row_selector": selector}
            else:
                host = protocol.prefill_host_inputs(s, self.style, P, C, start, n, pad_total, s.num_kv_heads, np.dtype(self.opt.scatter_index_type))
                valid, pad, first, own, shared, selectors = host["valid"], host["pad"], host["first"], host["masks"], host["shared_masks"], host["selectors"]
            hidden = np.zeros((1, C, s.hidden), np.float16)
            ple_token = np.zeros((1, C, ple_size), np.float16)
            for i in range(valid):
                hidden[0, pad + i] = self._embed(tokens[first + i])
                ple_token[0, pad + i] = self._ple_row(tokens[first + i])
            rope = protocol.rope_tables(s, list(range(first, first + valid)), C, pad)
            masks = {**{(t, "own"): m for t, m in own.items()}, **{(t, "shared"): m for t, m in shared.items()}}
            logits = self._chain(self.g["prefill"][C], False, hidden, ple_token, rope, masks, selectors, index == len(plan) - 1)
            start += C if self.style == "tensorScatter" else valid
        self.base, self.filled, self.position, self.pad = n, 0, n, pad_total
        self.cache.commit(tokens)
        return logits

    def _flush(self, count: Optional[int] = None) -> None:
        """Move the staging rows into the main caches: all R rows, or (speculative decoding) only the first `count` valid ones."""
        for i in self.k:
            rows = self.rows_of(i)
            keep, selector = protocol.flush_selectors(rows, self.R, self.base, wrap=rows < self.P, count=count)
            out = run(self.g["decode"]["flush"][self.types[i]], {"past_key": self.k[i], "past_value": self.v[i], "new_key": self.sk[i], "new_value": self.sv[i],
                                                                  "rows_to_keep": keep, "row_selector": selector})
            self.k[i], self.v[i] = out["updated_key"], out["updated_value"]
        self.base += self.R if count is None else count
        self.filled = 0

    def step(self, token: int) -> np.ndarray:
        s, P, R = self.spec, self.P, self.R
        if self.cache_full:
            raise ValueError("the KV cache is full")
        if self.style == "staged" and self.filled == R:
            self._flush()
        pos = self.position
        rope = protocol.rope_tables(s, [pos], 1, 0)
        host = protocol.decode_host_inputs(s, self.style, P, R, pos, self.base, self.filled, self.pad, s.num_kv_heads, np.dtype(self.opt.scatter_index_type), self.ring)
        masks = {**{(t, "own"): m for t, m in host["masks"].items()}, **{(t, "shared"): m for t, m in host["shared_masks"].items()}}
        logits = self._chain(self.g["decode"], True, self._embed(token).reshape(1, 1, -1), self._ple_row(token).reshape(1, 1, -1), rope, masks, host["selectors"], True)
        self.cache.feed(token)
        self.filled += 1
        self.position += 1
        return logits

    def verify(self, token: int, draft: list) -> np.ndarray:
        """The VERIFY pass of speculative decoding: the rows [token] + draft (at most spec_rows) in ONE chain over the verify graphs; returns the logits of every real row [1 + len(draft), vocab] (row i = the
        distribution after consuming row i). The rows are written into the staging buffer (it is flushed first, partially, when it has no room); NOTHING is committed: commit() keeps the accepted ones.
        Padding rows (a short draft) repeat the last real row (finite, masked like it, they write nothing)."""
        s, P, R, C = self.spec, self.P, self.R, self.spec_rows
        valid = 1 + len(draft)
        if not C or valid > C:
            raise ValueError(f"a verify pass of {valid} rows needs verify graphs of at least that many rows (spec_rows = {C})")
        if self.position + valid > P:
            raise ValueError("the KV cache has no room for the verify pass")
        if self.filled + valid > R:
            self._flush(self.filled)   # only the real rows: the stale ones behind them stay out of the caches
        tokens = [token, *draft]
        hidden = np.zeros((1, C, s.hidden), np.float16)
        ple_token = np.zeros((1, C, s.num_layers * s.ple_dim), np.float16)
        for i in range(C):
            t = tokens[min(i, valid - 1)]
            hidden[0, i], ple_token[0, i] = self._embed(t), self._ple_row(t)
        rope = protocol.verify_rope_tables(s, self.position, valid, C)
        verify_masks = protocol.verify_masks(s, P, R, C, self.base, self.filled, valid, self.ring)
        masks = {**{(t, "own"): m for t, m in verify_masks.items()}, **{(t, "shared"): m for t, m in verify_masks.items()}}   # staged: a shared layer reads main cache + staging buffer like an own one
        keep, selector = protocol.verify_selectors(R, C, self.filled, valid)
        rows = self._chain(self.g["verify"], True, hidden, ple_token, rope, masks, {"staging_rows_to_keep": keep, "staging_row_selector": selector}, True, lm_head=self.g["verify"]["lm_head"])
        return rows[:valid]

    def commit(self, fed: list) -> None:
        """After verify(): the first len(fed) rows of the pass are really in the sequence (the pending token and the accepted draft tokens): they stay in the staging buffer, the rest is dropped (masked,
        overwritten by the next pass / step)."""
        for t in fed:
            self.cache.feed(t)
        self.filled += len(fed)
        self.position += len(fed)

    def generate_speculative(self, tokens: list, max_new_tokens: int, eos=(), rows: int = 0, ngram: int = 3, drafter=None) -> tuple:
        """Greedy decoding with speculative decoding by prompt lookup (see reference.speculative): (generated token ids, stats); the tokens of generate() up to float noise."""
        return generate_speculative(self, tokens, max_new_tokens, eos, rows, ngram, drafter)

    def generate(self, tokens: list, max_new_tokens: int, eos=()) -> tuple:
        logits = self.prefill(tokens)
        out, all_logits = [], [logits]
        for _ in range(max_new_tokens):
            token = int(np.argmax(logits))
            out.append(token)
            if token in eos or len(out) == max_new_tokens or self.cache_full:
                break
            logits = self.step(token)
            all_logits.append(logits)
        return out, all_logits
