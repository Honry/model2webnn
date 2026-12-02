"""Executes the COMPILED graphs (HEAD / BLOCK / TAIL / lm_head / flush) with the numpy interpreter and the packed weights, following the runtime protocol:
chunked prefill (one or several chunk sizes, the last chunk left-padded), decode with one of the KV protocols (staged / onehot / tensorScatter / scatterND, see protocol.py).
It is the executable specification of the browser runtime and checks graphs + weights + per-layer-type masks / RoPE end to end on the CPU.

Layer types: the BLOCK graph for layer i also holds the attention half of layer i+1, so rope_cos / rope_sin / attention_mask are bound with the tables of the type
of layer i+1 (HEAD: layer 0). A sliding-attention layer differs from a full one only in that mask (and its RoPE table): the graph is the same.

Two ways to get the graphs: built from GraphOptions (unit tests), or read from a package (`PackageRunner.from_package`: the files `m2w compile` wrote, the ones the browser loads).

Sliding window caches (opt.sliding_cache = "window", staged protocol): the sliding layers hold a ring of opt.sliding_ring rows (protocol.cache_rows), so the BLOCK / flush graphs exist per layer
TYPE (graphs["decode"]["blocks"] / ["flush"]: type -> graph, prefill: ["blocks"]) and the decode block groups per (first block, blocks); masks and selectors are built per layer type.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from ..frontends.hf_llm.arch import ModelSpec
from ..frontends.hf_llm.builders import decoder as D
from ..ir import serialize
from ..ir.interpreter import run
from ..quantize import unpack_int4
from . import protocol
from .kv_reuse import PromptCache


class PackageRunner:
    kv_hook = None   # experimental: m2w.reference.kv_quant.KVQuant (int8 KV cache study)

    def __init__(self, spec: ModelSpec, weights_dir, *, max_length: int = 128, chunk_size: int = 16, chunk_sizes=None, staging_rows: int = 8,
                 opt: Optional[D.GraphOptions] = None, kv_style: Optional[str] = None, compute_type: Optional[str] = None, value_layout: Optional[str] = None, decode_group: int = 1, prefill_group: int = 1,
                 prefill_fixed_tokens: int = 200, graphs: Optional[dict] = None, per_block_controls: Optional[bool] = None, spec_rows: int = 0):
        self.spec, self.dir = spec, Path(weights_dir)   # a directory with manifest.json and the shards
        opt = opt or D.GraphOptions(kv_style="staged", staging_rows=staging_rows)
        changes = {k: v for k, v in (("kv_style", kv_style), ("compute_type", compute_type), ("value_layout", value_layout)) if v}
        self.opt = D.with_options(opt, **changes) if changes else opt
        self.R, self.P, self.style = self.opt.staging_rows, max_length - 1, self.opt.kv_style
        self.sizes = sorted(set(chunk_sizes or [chunk_size]))
        self.fixed_tokens = prefill_fixed_tokens
        self.decode_group, self.prefill_group = decode_group, prefill_group
        self.spec_rows = spec_rows   # speculative decoding: the verify graphs of this many rows (0 = none); staged protocol, no window caches
        self.per_block = len(set(spec.layer_types)) > 1 if per_block_controls is None else per_block_controls   # block groups: rope / mask per block (hybrid models)
        self.windowed = self.opt.sliding_cache == "window"   # sliding layers hold a ring of `ring` rows
        self.ring = self.opt.sliding_ring if self.windowed else 0
        if self.windowed and (self.style != "staged" or prefill_group > 1):
            raise ValueError("sliding window caches need the staged KV protocol and no prefill block groups")
        if spec_rows and (self.style != "staged" or self.windowed or spec_rows > self.R):
            raise ValueError("speculative decoding needs the staged KV protocol, no window caches and a staging buffer of at least `spec_rows` rows")
        if self.P < min(self.sizes):
            raise ValueError("max_length is smaller than the prefill chunk")
        manifest = json.loads((self.dir / "manifest.json").read_text())
        self.files = {(f["role"], f.get("layer")): f for f in manifest["files"]}
        dims = spec.decoder_dims()
        self.g = graphs or self._build_graphs(dims)
        self.attention_names = {n for n, _, _ in D.attention_weight_specs(dims, self.opt)}
        self.ffn_names = {n for n, _, _ in D.feed_forward_weight_specs(dims, self.opt)}
        self.externals = {t["name"]: self._tensor(f, t) for f in manifest["files"] if f["role"] == "embedding" for t in f["tensors"]}
        self.final_gamma = self._tensor(self.files[("final_norm", None)], self.files[("final_norm", None)]["tensors"][0])
        self.reset()

    # -------------------------------------------------------------------------------------------------- graphs
    def rows_of(self, layer: int) -> int:
        """Rows of the K / V cache of a layer."""
        return protocol.cache_rows(self.spec.layer_types[layer], self.P, self.ring)

    def _build_windowed_graphs(self, dims) -> dict:
        opt, P, n, types = self.opt, self.P, self.spec.num_layers, self.spec.layer_types
        rows = lambda t: D.cache_rows(opt, t, P)   # noqa: E731
        blocks = lambda seq: {t: D.build_block_graph(dims, opt, seq=seq, past_len=rows(t)) for t in sorted(set(types[1:]))}   # noqa: E731
        groups = {}
        if self.decode_group > 1:
            for first in range(0, n - 1, self.decode_group):
                count = min(self.decode_group, n - 1 - first)
                lens = [rows(types[first + j + 1]) for j in range(count)]
                groups[(first, count)] = D.build_block_group_graph(dims, opt, block_count=count, seq=1, past_len=P, past_lens=lens, per_block_controls=True)
        g = {"decode": {"head": D.build_head_graph(dims, opt, seq=1, past_len=rows(types[0])), "blocks": blocks(1), "tail": D.build_tail_graph(dims, opt, seq=1), "groups": groups,
                        "flush": {t: D.build_kv_update_graph(dims, seq=self.R, past_len=rows(t)) for t in sorted(set(types))}},
             "prefill": {}, "lm_head": D.build_lm_head_graph(dims, opt)}
        for C in self.sizes:
            g["prefill"][C] = {"head": D.build_head_graph(dims, opt, seq=C, past_len=rows(types[0])), "blocks": blocks(C), "tail": D.build_tail_graph(dims, opt, seq=C)}
        return g

    def _build_graphs(self, dims) -> dict:
        if self.windowed:
            return self._build_windowed_graphs(dims)
        opt, P, n = self.opt, self.P, self.spec.num_layers
        counts = lambda k: sorted({k, (n - 1) % k} - {0})   # noqa: E731
        g = {"decode": {"head": D.build_head_graph(dims, opt, seq=1, past_len=P), "block": D.build_block_graph(dims, opt, seq=1, past_len=P),
                        "tail": D.build_tail_graph(dims, opt, seq=1), "groups": {}},
             "prefill": {}, "lm_head": D.build_lm_head_graph(dims, opt)}
        if self.style == "staged":
            g["decode"]["flush"] = D.build_kv_update_graph(dims, seq=self.R, past_len=P)
        if self.decode_group > 1:
            g["decode"]["groups"] = {c: D.build_block_group_graph(dims, opt, block_count=c, seq=1, past_len=P, per_block_controls=self.per_block) for c in counts(self.decode_group)}
        if self.spec_rows:
            C, vopt = self.spec_rows, D.with_options(opt, staged_verify=True)
            g["verify"] = {"head": D.build_head_graph(dims, vopt, seq=C, past_len=P), "block": D.build_block_graph(dims, vopt, seq=C, past_len=P),
                           "tail": D.build_tail_graph(dims, vopt, seq=C, all_rows=True), "lm_head": D.build_lm_head_graph(dims, vopt, rows=C),
                           "groups": ({c: D.build_block_group_graph(dims, vopt, block_count=c, seq=C, past_len=P, per_block_controls=self.per_block) for c in counts(self.decode_group)}
                                      if self.decode_group > 1 else {})}
        for C in self.sizes:
            g["prefill"][C] = {"head": D.build_head_graph(dims, opt, seq=C, past_len=P), "block": D.build_block_graph(dims, opt, seq=C, past_len=P),
                               "tail": D.build_tail_graph(dims, opt, seq=C), "groups": {}}
            if self.prefill_group > 1:
                g["prefill"][C]["groups"] = {c: D.build_block_group_graph(dims, opt, block_count=c, seq=C, past_len=P, per_block_controls=self.per_block) for c in counts(self.prefill_group)}
        return g

    @classmethod
    def from_package(cls, package, spec: ModelSpec, *, variant: Optional[str] = None, max_length: int = 0, chunk_sizes=None, decode_group: int = 1, prefill_group: int = 1,
                     prefill_fixed_tokens: int = 200, spec_rows: int = 0) -> "PackageRunner":
        """The runner of one variant of a package, with the graph files of its plan.json (what the browser runtime loads)."""
        package = Path(package)
        plan = json.loads((package / "plan.json").read_text(encoding="utf-8"))
        info = next(v for v in plan["variants"] if v["id"] == (variant or plan["default_variant"]))
        table = plan["graphs"][info["id"]]
        L = max_length or min(plan["max_lengths"])
        sizes = sorted(chunk_sizes or protocol.default_chunk_sizes(plan, table["prefill"][str(L)]))   # not given: plan.recommended.prefill_chunks (what the browser runs), else the smallest
        load = lambda path: serialize.load(package / path)   # noqa: E731
        decode_files = table["decode"][str(L)]
        windowed = plan["profile"].get("sliding_cache") == "window"
        loaded: dict = {}
        load_once = lambda path: loaded.setdefault(path, load(path))   # noqa: E731  (types with the same cache rows share a graph file)
        if windowed:   # per layer type: blocks / flush; the groups are a schedule of [first_block, blocks, graph]
            decode = {"head": load(decode_files["head"]), "blocks": {t: load_once(p) for t, p in decode_files["blocks"].items()}, "tail": load(decode_files["tail"]),
                      "flush": {t: load_once(p) for t, p in decode_files["flush"].items()},
                      "groups": {(e["first_block"], e["blocks"]): load_once(e["graph"]) for e in decode_files["block_groups"][str(decode_group)]} if decode_group > 1 else {}}
        else:
            decode = {"head": load(decode_files["head"]), "block": load(decode_files["block"]), "tail": load(decode_files["tail"]),
                      "groups": {int(c): load(path) for c, path in decode_files.get("block_groups", {}).items()} if decode_group > 1 else {}}
            if decode_files.get("flush"):
                decode["flush"] = load(decode_files["flush"])
        prefill = {}
        for C in sizes:
            files = table["prefill"][str(L)][str(C)]
            if windowed:
                prefill[C] = {"head": load(files["head"]), "blocks": {t: load_once(p) for t, p in files["blocks"].items()}, "tail": load(files["tail"])}
            else:
                prefill[C] = {"head": load(files["head"]), "block": load(files["block"]), "tail": load(files["tail"]),
                              "groups": {int(c): load(path) for c, path in files.get("block_groups", {}).items()} if prefill_group > 1 else {}}
        graphs = {"decode": decode, "prefill": prefill, "lm_head": load(table["lm_head"])}
        if spec_rows:   # the verify graphs of speculative decoding (plan.speculative): the files of `spec_rows` rows
            files = (table.get("verify") or {}).get(str(L), {}).get(str(spec_rows))
            if not files:
                raise ValueError(f"the package has no verify graphs of {spec_rows} rows for variant {info['id']} at max length {L} (plan.speculative)")
            graphs["verify"] = {"head": load(files["head"]), "block": load(files["block"]), "tail": load(files["tail"]), "lm_head": load(files["lm_head"]),
                                "groups": {int(c): load(path) for c, path in files.get("block_groups", {}).items()} if decode_group > 1 else {}}
        opt = D.GraphOptions(**{**plan["profile"], "compute_type": info["compute_type"], "kv_style": info["kv_style"], "staging_rows": info.get("staging_rows", 64),
                                       "scatter_index_type": info.get("scatter_index_type", "int32"),
                                       "value_layout": info.get("value_layout", "natural")})
        return cls(spec, package / "weights", max_length=L, chunk_sizes=sizes, opt=opt, decode_group=decode_group, prefill_group=prefill_group,
                   prefill_fixed_tokens=prefill_fixed_tokens, graphs=graphs, per_block_controls=plan.get("block_group_controls") == "per_block", spec_rows=spec_rows)

    # -------------------------------------------------------------------------------------------------- weights
    def _tensor(self, shard: dict, entry: dict) -> np.ndarray:
        raw = np.fromfile(self.dir / shard["file"], dtype=np.uint8, count=entry["bytes"], offset=entry["offset"])
        shape = tuple(entry["shape"])
        if entry["dtype"] == "int4":
            return unpack_int4(raw, shape)
        return raw.view({"float16": np.float16, "uint8": np.uint8, "int8": np.int8}[entry["dtype"]]).reshape(shape)

    def _layer_weights(self, layer: int, names: set, prefix: str = "") -> dict:
        shard = self.files[("layer", layer)]
        return {prefix + t["name"]: self._tensor(shard, t) for t in shard["tensors"] if t["name"] in names}

    def _embed_row(self, token: int) -> np.ndarray:
        q, s = self.externals["lm_head_weight"], self.externals["lm_head_scale"]
        zero_point = float(self.externals["lm_head_zero_point"][token, 0]) if "lm_head_zero_point" in self.externals else 0.0   # int8-sym: no zero point
        return ((q[token].astype(np.float32) - zero_point) * float(s[token, 0])).astype(np.float16)

    # -------------------------------------------------------------------------------------------------- state
    def reset(self) -> None:
        self.cache = PromptCache()   # the tokens whose K / V are in the caches (KV reuse across turns)
        s = self.spec
        zeros = lambda rows: np.zeros((1, s.num_kv_heads, rows, s.head_dim), np.float16)  # noqa: E731
        self.k = [zeros(self.rows_of(i)) for i in range(s.num_layers)]
        transposed = self.opt.value_layout == "transposed"
        self.v = [np.zeros((1, s.num_kv_heads, s.head_dim, self.P) if transposed else (1, s.num_kv_heads, self.rows_of(i), s.head_dim), np.float16) for i in range(s.num_layers)]
        self.sk = [zeros(self.R) for _ in range(s.num_layers)]
        self.sv = [zeros(self.R) for _ in range(s.num_layers)]
        self.base = self.filled = self.pad = self.position = 0

    @property
    def cache_full(self) -> bool:
        """No row left for the next decode step (tensorScatter: the padding rows in front of the prompt are used too)."""
        return self.position + (self.pad if self.style == "tensorScatter" else 0) >= self.P

    def _chain(self, graphs: dict, decode: bool, hidden, rope, masks, selectors, last: bool, group: int, lm_head=None):
        """One forward pass over HEAD, the BLOCKs (single or in groups) and (last chunk / decode) TAIL + lm_head. `lm_head`: the lm_head graph of a verify pass (C rows; the graphs are the decode ones with
        C rows: the main cache read-only): the result is the logits of every row [C, vocab]."""
        s = self.spec
        types = s.layer_types
        staged_decode = decode and self.style == "staged"

        def controls(layer, prefix=""):
            cos, sin = rope[types[layer]]
            return {prefix + "rope_cos": cos, prefix + "rope_sin": sin, prefix + "attention_mask": masks[types[layer]]}

        per_type = self.windowed and not decode   # the prefill selectors of a window package exist per layer type (ring rows / full rows): selectors = {type: {name: array}}

        def shared(layer):
            return {**controls(layer), **(selectors[types[layer]] if per_type else selectors)}

        def cache_feeds(layer, prefix=""):
            feeds = {prefix + "past_key": self.k[layer], prefix + "past_value": self.v[layer]}
            if staged_decode:
                feeds.update({prefix + "staging_key": self.sk[layer], prefix + "staging_value": self.sv[layer]})
            return feeds

        def store(layer, out, prefix=""):
            if staged_decode:
                self.sk[layer], self.sv[layer] = out[prefix + "updated_key"], out[prefix + "updated_value"]
            else:
                self.k[layer], self.v[layer] = out[prefix + "updated_key"], out[prefix + "updated_value"]

        block_of = (lambda layer: graphs["blocks"][types[layer]]) if self.windowed else (lambda layer: graphs["block"])   # the graph of the attention half of `layer`
        out = run(graphs["head"], {"hidden_states": hidden, **shared(0), **cache_feeds(0), **self._layer_weights(0, self.attention_names)})
        store(0, out)
        residual, attention = out["residual"], out["attention_output"]
        layer = 0
        while layer < s.num_layers - 1:
            count = min(group, s.num_layers - 1 - layer) if group > 1 else 1
            if count == 1:
                out = run(block_of(layer + 1), {"residual": residual, "attention_output": attention, **shared(layer + 1), **cache_feeds(layer + 1),
                                            **self._layer_weights(layer + 1, self.attention_names), **self._layer_weights(layer, self.ffn_names)})
                store(layer + 1, out)
            else:
                feeds = {"residual": residual, "attention_output": attention, **(selectors if self.per_block else shared(layer + 1))}
                for j in range(count):
                    prefix = f"b{j}_"
                    if self.per_block:
                        feeds.update(controls(layer + j + 1, prefix))
                    feeds.update(self._layer_weights(layer + j, self.ffn_names, prefix))
                    feeds.update(self._layer_weights(layer + j + 1, self.attention_names, prefix))
                    feeds.update(cache_feeds(layer + j + 1, prefix))
                out = run(graphs["groups"][(layer, count)] if self.windowed else graphs["groups"][count], feeds)
                for j in range(count):
                    store(layer + j + 1, out, f"b{j}_")
            residual, attention = out["next_residual"], out["next_attention_output"]
            layer += count
        if not last:
            return None
        last_layer = s.num_layers - 1
        tail = run(graphs["tail"], {"residual": residual, "attention_output": attention, **self._layer_weights(last_layer, self.ffn_names),
                                    "final_norm_gamma": self.final_gamma})
        if lm_head is not None:
            rows = run(lm_head, {"final_hidden_states": tail["final_hidden_states"]}, externals=self.externals)["logits"]
            return rows.reshape(rows.shape[1], -1)[:, : s.vocab].astype(np.float32)
        logits = run(self.g["lm_head"], {"final_hidden_states": tail["final_hidden_states"]}, externals=self.externals)["logits"]
        return logits.reshape(-1)[: s.vocab].astype(np.float32)

    # -------------------------------------------------------------------------------------------------- prefill
    def plan(self, token_count: int) -> list:
        return protocol.plan_prefill(self.sizes, token_count, self.fixed_tokens)

    def reusable(self, tokens: list, reuse: bool = True) -> int:
        """How many leading tokens of `tokens` the caches already hold (KV reuse across turns): 0 when not reusable (reuse off, tensorScatter pads the prompt in FRONT, window rings)."""
        if not reuse or self.style == "tensorScatter" or self.windowed:
            return 0
        return self.cache.match(tokens)

    def _roll_back(self, lcp: int) -> None:
        """Make the caches hold exactly the first `lcp` tokens (rows >= lcp are stale: masked, overwritten by the prefill). Staged: the newest rows may be in the staging buffer: flush it first."""
        if self.style == "staged" and self.filled > 0 and lcp > self.base:
            self._flush()
        self.position = lcp

    def prefill(self, tokens: list, plan: Optional[list] = None, reuse: bool = True) -> np.ndarray:
        """Chunked prefill of the prompt; returns the logits of the last prompt token. reuse: the leading tokens that the caches hold from the last generation are not prefilled again (self.reused)."""
        s, n, P = self.spec, len(tokens), self.P
        lcp = self.reusable(tokens, reuse)
        m = n - lcp   # the tokens to prefill
        plan = plan or self.plan(m)
        scatter = self.style == "tensorScatter"
        rows = sum(plan)
        if rows < m or sum(plan[:-1]) >= m:
            raise ValueError(f"the chunk plan {plan} does not fit a prompt of {m} tokens")
        if n >= P or (scatter and rows > P):
            raise ValueError(f"the prompt ({n} tokens, {rows} rows of chunks) does not fit into the {P}-row cache")
        if lcp:
            self._roll_back(lcp)
        else:
            self.reset()
        self.reused = lcp
        pad_total = rows - n if scatter else 0
        logits, start = None, lcp
        for index, C in enumerate(plan):
            last = index == len(plan) - 1
            hidden = np.zeros((1, C, s.hidden), np.float16)
            if scatter:   # the chunk covers cache rows start..start+C-1, token i is in row pad_total + i
                for r in range(C):
                    if start + r - pad_total >= 0:
                        hidden[0, r] = self._embed_row(tokens[start + r - pad_total])
                rope = protocol.scatter_prefill_rope(s, C, start, pad_total)
                masks = protocol.scatter_prefill_masks(s, P, C, start, pad_total)
                selectors = {"kv_write_index": np.array([start], np.dtype(self.opt.scatter_index_type))}
                start += C
            else:
                valid = min(C, n - start)
                pad = C - valid
                for i in range(valid):
                    hidden[0, pad + i] = self._embed_row(tokens[start + i])
                rope = protocol.rope_tables(s, list(range(start, start + valid)), C, pad)
                if self.style == "scatterND":
                    masks = protocol.scatternd_prefill_masks(s, P, C, start, valid)
                    selectors = {"kv_indices": protocol.scatternd_prefill_indices(s.num_kv_heads, P, C, start, valid)}
                else:
                    masks = protocol.prefill_masks(s, P, C, start, valid, self.ring)
                    selectors = {}
                    for t in s.mask_types():   # one pair per layer type (a ring layer writes slot (start + i) mod ring)
                        rows = protocol.cache_rows(t, P, self.ring)
                        keep, selector = protocol.prefill_selectors(rows, C, start, valid, wrap=rows < P)
                        selectors[t] = {"rows_to_keep": keep, "row_selector": selector}
                    if not self.windowed:
                        selectors = selectors[s.mask_types()[0]]
                start += valid
            logits = self._chain(self.g["prefill"][C], False, hidden, rope, masks, selectors, last, self.prefill_group)
            if self.kv_hook is not None and not scatter:   # the experimental int8 KV study (kv_quant.py): the rows written by this chunk are rounded to the int8 grid
                self.kv_hook.after_prefill(self, start - valid, valid)
        self.base, self.filled, self.pad = n, 0, pad_total   # staged: the prompt is in the main cache, the staging buffer is empty
        self.position = n
        self.cache.commit(tokens)
        return logits

    # -------------------------------------------------------------------------------------------------- decode
    def _flush(self, count: Optional[int] = None) -> None:
        """Move the staging rows into the main cache: all R rows, or (speculative decoding) only the first `count` valid ones."""
        keep, selector = protocol.flush_selectors(self.P, self.R, self.base, count=count)
        for layer in range(self.spec.num_layers):
            graph = self.g["decode"]["flush"]
            if self.windowed:
                graph, rows = graph[self.spec.layer_types[layer]], self.rows_of(layer)
                keep, selector = protocol.flush_selectors(rows, self.R, self.base, wrap=rows < self.P, count=count)
            out = run(graph, {"past_key": self.k[layer], "past_value": self.v[layer], "new_key": self.sk[layer], "new_value": self.sv[layer],
                              "rows_to_keep": keep, "row_selector": selector})
            self.k[layer], self.v[layer] = out["updated_key"], out["updated_value"]
        self.base += self.R if count is None else count
        self.filled = 0

    def step(self, token: int) -> np.ndarray:
        """Feed one token at the current position; returns the logits for the next one."""
        s, P, R = self.spec, self.P, self.R
        if self.cache_full:
            raise ValueError("the KV cache is full")
        pos = self.position
        hidden = self._embed_row(token).reshape(1, 1, -1)
        rope = protocol.rope_tables(s, [pos], 1, 0)
        if self.style == "staged":
            if self.filled == R:
                self._flush()
            masks = protocol.decode_masks(s, P, R, pos, self.base, self.filled, self.ring)
            keep, selector = protocol.decode_selectors(R, self.filled)
            selectors = {"staging_rows_to_keep": keep, "staging_row_selector": selector}
        elif self.style == "onehot":
            masks = protocol.decode_masks_onehot(s, P, pos)
            keep, selector = protocol.decode_selectors_onehot(P, pos)
            selectors = {"rows_to_keep": keep, "row_selector": selector}
        elif self.style == "scatterND":
            masks = protocol.scatternd_decode_masks(s, P, pos)
            selectors = {"kv_indices": protocol.scatternd_decode_indices(s.num_kv_heads, pos)}
        else:
            masks = protocol.scatter_decode_masks(s, P, pos, self.pad)
            selectors = {"kv_write_index": np.array([self.pad + pos], np.dtype(self.opt.scatter_index_type))}
        logits = self._chain(self.g["decode"], True, hidden, rope, masks, selectors, True, self.decode_group)
        if self.kv_hook is not None:
            self.kv_hook.after_step(self, "staging" if self.style == "staged" else "main", self.filled if self.style == "staged" else pos)
        self.cache.feed(token)
        self.filled += 1
        self.position += 1
        return logits

    def verify(self, token: int, draft: list) -> np.ndarray:
        """The VERIFY pass of speculative decoding: the rows [token] + draft (at most spec_rows) in ONE chain over the verify graphs; returns the logits of every real row [1 + len(draft), vocab] (row i = the
        distribution after consuming row i). The rows are written into the staging buffer (it is flushed first, partially, when it has no room); NOTHING is committed: commit() keeps the accepted ones."""
        s, P, R, C = self.spec, self.P, self.R, self.spec_rows
        valid = 1 + len(draft)
        if not C or valid > C:
            raise ValueError(f"a verify pass of {valid} rows needs verify graphs of at least that many rows (spec_rows = {C})")
        if self.position + valid > P:
            raise ValueError("the KV cache has no room for the verify pass")
        if self.filled + valid > R:
            self._flush(self.filled)   # only the real rows: the stale ones behind them stay out of the cache
        hidden = np.zeros((1, C, s.hidden), np.float16)
        for i, t in enumerate([token, *draft]):
            hidden[0, i] = self._embed_row(t)
        rope = protocol.verify_rope_tables(s, self.position, valid, C)
        masks = protocol.verify_masks(s, P, R, C, self.base, self.filled, valid, self.ring)
        keep, selector = protocol.verify_selectors(R, C, self.filled, valid)
        selectors = {"staging_rows_to_keep": keep, "staging_row_selector": selector}
        rows = self._chain(self.g["verify"], True, hidden, rope, masks, selectors, True, self.decode_group, lm_head=self.g["verify"]["lm_head"])
        return rows[:valid]

    def commit(self, fed: list) -> None:
        """After verify(): the first len(fed) rows of the pass are really in the sequence (the pending token and the accepted draft tokens): they stay in the staging buffer, the rest is dropped (masked,
        overwritten by the next pass / step)."""
        for t in fed:
            self.cache.feed(t)
        self.filled += len(fed)
        self.position += len(fed)

    def generate_speculative(self, tokens: list, max_new_tokens: int, eos=(), rows: int = 0, ngram: int = 3, drafter=None) -> tuple:
        """Greedy decoding with speculative decoding by prompt lookup (the reference of the TS runtime). Returns (generated token ids, stats). Must give EXACTLY the tokens of generate() (up to float noise of the
        verify pass); stats: rounds (verify passes), drafted / accepted draft tokens, plain steps. `drafter(history, ngram, max_draft)` replaces protocol.lookup_draft (tests: drafts that miss at chosen rows)."""
        rows = rows or self.spec_rows
        stats = {"rounds": 0, "drafted": 0, "accepted": 0, "plain_steps": 0}
        logits = self.prefill(tokens)
        history, out = list(tokens), []
        token = int(np.argmax(logits))
        out.append(token), history.append(token)
        while not (token in eos or len(out) == max_new_tokens or self.cache_full):
            room, remaining = self.P - self.position, max_new_tokens - len(out)
            draft = (drafter or protocol.lookup_draft)(history, ngram, min(rows - 1, remaining - 1, room - 1))
            if not draft:   # a normal decode step
                token = int(np.argmax(self.step(token)))
                stats["plain_steps"] += 1
                out.append(token), history.append(token)
                continue
            logits = self.verify(token, draft)
            stats["rounds"] += 1
            stats["drafted"] += len(draft)
            emitted = []
            for i in range(len(draft) + 1):   # row i gives the token after the i-th row; it is a draft hit when it equals draft[i]
                t = int(np.argmax(logits[i]))
                emitted.append(t)
                if t in eos or len(out) + len(emitted) == max_new_tokens or i == len(draft) or t != draft[i]:
                    break
            stats["accepted"] += sum(1 for i, t in enumerate(emitted) if i < len(draft) and t == draft[i])
            self.commit([token, *emitted[:-1]])   # the pending token and the emitted ones except the last (which is the next pending token: not fed yet; a stop token is never fed)
            out.extend(emitted), history.extend(emitted)
            token = emitted[-1]
        return out, stats

    def generate(self, tokens: list, max_new_tokens: int, eos=()) -> tuple:
        """Greedy decoding. Returns (generated token ids, [logits of every step])."""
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
