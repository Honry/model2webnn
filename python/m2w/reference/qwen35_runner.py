"""Executes the COMPILED Qwen3.5 graphs (HEAD / BLOCK per kind / TAIL / lm_head / flush) with the numpy interpreter and the packed weights, following the runtime protocol (any KV protocol of
opt.kv_style for the full attention layers: staged / onehot / tensorScatter / scatterND, see protocol.prefill_host_inputs; a conv state and a recurrent state for the Gated DeltaNet layers, chunked
prefill with a left-padded last chunk, or, with tensorScatter, a prompt padded in front: the pad rows are no-ops of the recurrence in every case, `linear_prefill_controls` of the real rows of the
chunk): the executable specification of how the browser runtime drives them. `Qwen35PackageReader.hf_state_dict()` gives the dequantized weights under the HF names, to feed the transformers model as the independent reference.

BLOCK i = feed-forward half of layer i + attention half of layer i + 1 (the graph of ITS kind); HEAD = attention half of layer 0; TAIL = feed-forward half of the last layer + final norm.

Images (a package with an image tower, docs/models/qwen35-vision.md): `prefill(tokens, images=[(patches, grid), ...])` with one <|image_pad|> token per image in `tokens`: the pad is expanded to one token
per merge block of the grid, the image tower (qwen35_vision.Qwen35VisionRunner) turns the patches into image tokens whose rows REPLACE the embedding rows of the pad tokens, and the full attention layers
get 3-position interleaved MRoPE tables (protocol.mrope_positions / rope_tables_mrope); decode token i has the rope position i + rope_delta. Without images everything is as before.

Speculative decoding (spec_rows > 0, staged protocol; docs/models/speculative-decoding.md, docs/superpowers/specs/2026-12-04-speculative-decoding-qwen35-design.md): verify() runs [pending token, draft ...] through
the VERIFY graphs of spec_rows rows (the decode chain with C-row activations: head / one block per kind / all-rows tail / C-row lm_head; the full attention layers write the rows into the staging buffer, the main
cache is read-only). The states of the Gated DeltaNet layers are READ from the current state tensors and WRITTEN to spare ones: nothing is committed. commit(fed) keeps the first len(fed) rows: all rows
fed accepted -> the spare states become the states (swap); fewer -> the SAME pass is run again from the unchanged states with only the first len(fed) rows valid (controls valid_mask / conv_select), then
swapped. The re-run has two modes (option rerun): "full" (option (a)) dispatches the whole chain again (head + every block); "linear" (option (a'), the default) dispatches only the head and the blocks whose
attention half is a Gated DeltaNet layer, each with the inputs it had in the first pass (verify() keeps them: the residual / attention_output that entered the block), because only the linear states depend on
how many rows are valid: the first n rows of every activation of the first pass are already right and the full attention layers wrote their staging rows. The rope positions of the rows are decode's (the
rope_delta of image / video positions included). generate_speculative() is the greedy loop (reference.speculative).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from ..frontends.hf_llm.arch import ModelSpec
from ..frontends.hf_llm.builders import decoder as D
from ..frontends.hf_llm.builders import qwen35 as Q
from ..frontends.hf_llm.pack_qwen35 import rope_permutation
from ..quantize import dequantize_int4
from ..ir import serialize
from ..ir.interpreter import run
from . import protocol
from .kv_reuse import PromptCache, vision_key, vision_runs
from .gemma4_package import Gemma4PackageReader
from .speculative import generate_speculative


class Qwen35PackageReader(Gemma4PackageReader):
    """The generic part (raw tensors of a shard, the embedding table) comes from the Gemma reader; this adds the HF-named dequantized view with every package transformation undone."""

    def _gamma(self, shard, name) -> np.ndarray:
        return self.raw(shard, name).astype(np.float32).reshape(-1)

    # ----------------------------------------------------------------------------------------------- the image tower
    def vision_shard(self, role: str, layer=None, grid=None) -> dict:
        """The manifest entry of a vision shard: role vision_head | vision_merger | vision_pos_embed | vision_block (layer) | vision_grid (grid = (h, w))."""
        for f in self.files:
            if f["role"] == role and (layer is None or f.get("layer") == layer) and (grid is None or tuple(f.get("grid", ())) == tuple(grid)):
                return f
        raise KeyError(f"the package has no {role} shard (layer {layer}, grid {grid})")

    def vision_linear(self, shard: dict, name: str) -> np.ndarray:
        """[out, in] float32 of a linear weight of the image tower as the graph sees it: dequantizeLinear gives float16 (scale dtype), int8: q * scale, int8g128 / int4: group-wise."""
        mode = self.manifest["quant"]["vision"]["weights"]
        weight = self.raw(shard, name + "_weight")
        if mode == "int8":
            return (weight.astype(np.float32) * self.raw(shard, name + "_scale").astype(np.float32)).astype(np.float16).astype(np.float32)
        if mode in ("int4", "int8g128"):
            return dequantize_int4(weight, self.raw(shard, name + "_scale"))
        return weight.astype(np.float32)

    def vision_hf_state_dict(self, prefix: str = "model.visual.") -> dict:
        """The dequantized image tower under the transformers names (Qwen3_5VisionModel): the Conv3d kernel back to [hidden, channels, temporal, patch, patch]."""
        v = self.spec.vision
        flat = lambda shard, name: self.raw(shard, name).astype(np.float32).reshape(-1)  # noqa: E731
        head, merger = self.vision_shard("vision_head"), self.vision_shard("vision_merger")
        out = {prefix + "patch_embed.proj.weight": self.vision_linear(head, "patch_embed").reshape(v["hidden"], v["channels"], v["temporal_patch_size"], v["patch_size"], v["patch_size"]),
               prefix + "patch_embed.proj.bias": flat(head, "patch_embed_bias"),
               prefix + "pos_embed.weight": self.raw(self.vision_shard("vision_pos_embed"), "pos_embed_table").astype(np.float32),
               prefix + "merger.norm.weight": flat(merger, "merger_norm_gamma"), prefix + "merger.norm.bias": flat(merger, "merger_norm_beta")}
        for key in ("fc1", "fc2"):
            out[f"{prefix}merger.linear_{key}.weight"], out[f"{prefix}merger.linear_{key}.bias"] = self.vision_linear(merger, "merger_" + key), flat(merger, f"merger_{key}_bias")
        for i in range(v["depth"]):
            shard, p = self.vision_shard("vision_block", layer=i), f"{prefix}blocks.{i}."
            for norm in ("norm1", "norm2"):
                out[p + norm + ".weight"], out[p + norm + ".bias"] = flat(shard, norm + "_gamma"), flat(shard, norm + "_beta")
            for ours, theirs in (("qkv", "attn.qkv"), ("proj", "attn.proj"), ("fc1", "mlp.linear_fc1"), ("fc2", "mlp.linear_fc2")):
                out[p + theirs + ".weight"], out[p + theirs + ".bias"] = self.vision_linear(shard, ours), flat(shard, ours + "_bias")
        return out

    def hf_state_dict(self, prefix: str = "model.") -> dict:
        spec = self.spec
        d = spec.decoder_dims("full_attention")
        out = {prefix + "embed_tokens.weight": self.embedding_rows(slice(0, spec.vocab)).astype(np.float32),
               prefix + "norm.weight": self._gamma(self._role["final_norm"], "final_norm_gamma") - 1.0}
        out["lm_head.weight"] = out[prefix + "embed_tokens.weight"]
        for i in range(spec.num_layers):
            shard, kind, p = self._layer[i], spec.layer_kind(i), f"{prefix}layers.{i}."
            out[p + "input_layernorm.weight"] = self._gamma(shard, "input_layernorm_gamma") - 1.0
            out[p + "post_attention_layernorm.weight"] = self._gamma(shard, "post_attention_layernorm_gamma") - 1.0
            gate_up = self._dequant(shard, "gate_up_projection")
            out[p + "mlp.gate_proj.weight"], out[p + "mlp.up_proj.weight"] = gate_up[:spec.ffn], gate_up[spec.ffn:]
            out[p + "mlp.down_proj.weight"] = self._dequant(shard, "down_projection")
            if kind == "linear_attention":
                ld = Q.linear_dims(spec)
                qkvz = self._dequant(shard, "qkvz_projection")
                out[p + "linear_attn.in_proj_qkv.weight"], out[p + "linear_attn.in_proj_z.weight"] = qkvz[:ld["conv_width"]], qkvz[ld["conv_width"]:]
                ba = self.raw(shard, "ba_weight").astype(np.float32)
                out[p + "linear_attn.in_proj_b.weight"], out[p + "linear_attn.in_proj_a.weight"] = ba[:ld["v_heads"]], ba[ld["v_heads"]:]
                out[p + "linear_attn.conv1d.weight"] = np.transpose(self.raw(shard, "conv_weight").astype(np.float32)[:, 0, :], (1, 0))[:, None, :]
                out[p + "linear_attn.A_log"] = np.log(self.raw(shard, "decay_rate").astype(np.float32).reshape(-1))
                out[p + "linear_attn.dt_bias"] = self.raw(shard, "dt_bias").astype(np.float32).reshape(-1)
                out[p + "linear_attn.norm.weight"] = self.raw(shard, "norm_gamma").astype(np.float32).reshape(-1)
                out[p + "linear_attn.out_proj.weight"] = self._dequant(shard, "output_projection")
            else:
                rot = int(d.head_dim * float(spec.rope["full_attention"].get("partial_rotary_factor", 1.0)))
                inverse = np.argsort(rope_permutation(d.head_dim, rot))
                aw, kw = d.attention_width, d.kv_width
                merged = self._dequant(shard, "qkvg_projection")
                query = merged[:aw].reshape(d.num_heads, d.head_dim, -1)[:, inverse]
                gate = merged[aw:2 * aw].reshape(d.num_heads, d.head_dim, -1)
                out[p + "self_attn.q_proj.weight"] = np.stack([query, gate], axis=1).reshape(d.num_heads * 2 * d.head_dim, -1)   # per head: [query | gate]
                out[p + "self_attn.k_proj.weight"] = merged[2 * aw:2 * aw + kw].reshape(d.num_kv_heads, d.head_dim, -1)[:, inverse].reshape(kw, -1)
                out[p + "self_attn.v_proj.weight"] = merged[2 * aw + kw:]
                out[p + "self_attn.o_proj.weight"] = self._dequant(shard, "output_projection")
                out[p + "self_attn.q_norm.weight"] = (self._gamma(shard, "query_norm_gamma") - 1.0)[inverse]
                out[p + "self_attn.k_norm.weight"] = (self._gamma(shard, "key_norm_gamma") - 1.0)[inverse]
        return out


RERUN_MODES = ("full", "linear")


class Qwen35Runner:
    def __init__(self, spec: ModelSpec, weights_dir, *, max_length: int = 128, chunk_sizes=(16,), staging_rows: int = 8, opt: Optional[D.GraphOptions] = None,
                 graphs: Optional[dict] = None, prefill_fixed_tokens: int = 200, blocks_per_graph: int = 1, spec_rows: int = 0, rerun: str = "linear"):
        if rerun not in RERUN_MODES:
            raise ValueError(f"rerun must be one of {RERUN_MODES}, not {rerun!r}")
        self.spec = spec
        self.rerun = rerun   # speculative decoding: what commit() dispatches again when it keeps fewer rows than the pass fed: "full" = head + every block (option (a)), "linear" = head + the linear blocks (option (a'))
        self.group = blocks_per_graph   # decode block groups (the prefill chain always runs one dispatch per block)
        self.opt = opt or D.GraphOptions(kv_style="staged", staging_rows=staging_rows)
        self.R, self.P = self.opt.staging_rows, max_length - 1
        self.style = self.opt.kv_style
        self.spec_rows = spec_rows   # speculative decoding: the verify graphs of this many rows (0 = none); staged protocol
        if spec_rows and (self.style != "staged" or spec_rows > self.R):
            raise ValueError("speculative decoding needs the staged KV protocol and a staging buffer of at least `spec_rows` rows")
        self.sizes = sorted(set(chunk_sizes))
        self.fixed_tokens = prefill_fixed_tokens
        self.reader = Qwen35PackageReader(spec, weights_dir)
        self.vision = None   # a qwen35_vision.Qwen35VisionRunner when the package has an image tower (from_package)
        self.g = graphs or self._build_graphs()
        self.kinds = [spec.layer_kind(i) for i in range(spec.num_layers)]
        self.attention_names = {k: [n for n, _, _ in Q.attention_weight_specs(spec, k)] for k in Q.KINDS if k in spec.layer_types}
        self.ffn_names = [n for n, _, _ in Q.feed_forward_weight_specs(spec)]
        self.externals = self._lm_head_externals()
        self.final_gamma = self.reader.raw(self.reader._role["final_norm"], "final_norm_gamma")
        self.reset()

    # ----------------------------------------------------------------------------------------------- graphs
    def _build_graphs(self) -> dict:
        s, opt, P = self.spec, self.opt, self.P
        kinds = sorted(set(s.layer_kind(i) for i in range(1, s.num_layers)))
        decode = {"head": Q.build_head_graph(s, opt, seq=1, past_len=P), "blocks": {k: Q.build_block_graph(s, opt, k, seq=1, past_len=P) for k in kinds}, "tail": Q.build_tail_graph(s, opt, seq=1)}
        if opt.kv_style == "staged":
            decode["flush"] = Q.build_flush_graph(s, staging_rows=self.R, past_len=P)
        if self.group > 1:
            decode["groups"], built = [], {}   # the schedule: (first block, blocks, graph)
            for first, blocks in Q.block_group_schedule(s, self.group):
                kinds_of = Q.block_group_kinds(s, first, blocks)
                key = Q.block_group_key(kinds_of)
                if key not in built:
                    built[key] = Q.build_block_group_graph(s, opt, kinds_of, seq=1, past_len=P)
                decode["groups"].append((first, blocks, built[key]))
        prefill = {C: {"head": Q.build_head_graph(s, opt, seq=C, past_len=P), "tail": Q.build_tail_graph(s, opt, seq=C),
                       "blocks": {k: Q.build_block_graph(s, opt, k, seq=C, past_len=P) for k in kinds}} for C in self.sizes}
        g = {"decode": decode, "prefill": prefill, "lm_head": Q.build_lm_head_graph(s, opt)}
        if self.spec_rows:
            C = self.spec_rows
            vopt = D.with_options(opt, staged_verify=True, verify_linear=Q.verify_linear_core(C))
            g["verify"] = {"head": Q.build_head_graph(s, vopt, seq=C, past_len=P), "tail": Q.build_tail_graph(s, vopt, seq=C, all_rows=True), "lm_head": Q.build_lm_head_graph(s, vopt, rows=C),
                           "blocks": {k: Q.build_block_graph(s, vopt, k, seq=C, past_len=P) for k in kinds}}
        return g

    @classmethod
    def from_package(cls, package, spec: ModelSpec, *, variant: Optional[str] = None, max_length: int = 0, chunk_sizes=None, prefill_fixed_tokens: int = 200,
                     decode_group: int = 1, spec_rows: int = 0, rerun: str = "linear") -> "Qwen35Runner":
        package = Path(package)
        plan = json.loads((package / "plan.json").read_text(encoding="utf-8"))
        info = next(v for v in plan["variants"] if v["id"] == (variant or plan["default_variant"]))
        table = plan["graphs"][info["id"]]
        L = max_length or min(plan["max_lengths"])
        sizes = sorted(chunk_sizes or protocol.default_chunk_sizes(plan, table["prefill"][str(L)]))   # not given: plan.recommended.prefill_chunks (what the browser runs), else the smallest
        load = lambda path: serialize.load(package / path)   # noqa: E731
        d = table["decode"][str(L)]
        decode = {"head": load(d["head"]), "tail": load(d["tail"]), "blocks": {k: load(p) for k, p in d["blocks"].items()}}
        if d.get("flush"):
            decode["flush"] = load(d["flush"])
        if decode_group > 1:
            if str(decode_group) not in d.get("block_groups", {}):
                raise ValueError(f"the package has no decode block groups of {decode_group} blocks (it has {', '.join(d.get('block_groups', {})) or 'none'})")
            loaded: dict = {}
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
        runner = cls(spec, package / "weights", max_length=L, chunk_sizes=sizes, opt=opt, prefill_fixed_tokens=prefill_fixed_tokens, blocks_per_graph=decode_group, graphs=graphs, spec_rows=spec_rows, rerun=rerun)
        if "vision" in plan and spec.vision:
            from .qwen35_vision import Qwen35VisionRunner

            runner.vision = Qwen35VisionRunner(package, spec)
        return runner

    def _lm_head_externals(self) -> dict:
        weight, scale = self.reader.embedding_rows_raw()
        out = {"lm_head_weight": weight, "lm_head_scale": scale}
        parts = Q.lm_head_parts(self.spec, self.opt)
        rows = self.spec.vocab_padded // parts
        for i in range(parts if parts > 1 else 0):
            out[f"lm_head_weight_{i}"], out[f"lm_head_scale_{i}"] = weight[i * rows:(i + 1) * rows], scale[i * rows:(i + 1) * rows]
        return out

    # ----------------------------------------------------------------------------------------------- weights / state
    def _weights(self, layer: int, names) -> dict:
        shard = self.reader._layer[layer]
        return {n: self.reader.raw(shard, n) for n in names if self.reader.has(shard, n)}

    def _embed(self, token: int) -> np.ndarray:
        return (self.reader.embedding_rows(token) * np.float32(self.spec.embed_scale)).astype(np.float16)

    def reset(self) -> None:
        s = self.spec
        d = s.decoder_dims("full_attention")
        full = [i for i in range(s.num_layers) if s.layer_types[i] == "full_attention"]
        zeros = lambda rows: np.zeros((1, d.num_kv_heads, rows, d.head_dim), np.float16)  # noqa: E731
        self.k, self.v = {i: zeros(self.P) for i in full}, {i: zeros(self.P) for i in full}
        self.sk, self.sv = {i: zeros(self.R) for i in full}, {i: zeros(self.R) for i in full}
        self.cache = PromptCache()   # the tokens whose K / V are in the caches and whose states the linear layers hold (KV reuse across turns)
        self.snapshots: dict = {}    # position -> (conv, rec) states of the linear layers at that position (the arrays are never changed in place: a snapshot is a shallow copy of the dicts)
        self.conv, self.rec = {}, {}
        if s.linear:
            ld = Q.linear_dims(s)
            for i in range(s.num_layers):
                if s.layer_types[i] == "linear_attention":
                    self.conv[i] = np.zeros((1, Q.CONV_TAPS - 1, ld["conv_width"]), np.float16)
                    self.rec[i] = np.zeros((1, ld["v_heads"], ld["k_dim"], ld["v_dim"]), np.float16)
        self.base = self.filled = self.position = self.pad = 0
        self.rope_delta = 0
        self._pending = None   # a verify pass that commit() has not seen yet: its spare states and its inputs (for the re-run with fewer rows)
        self.passes = self.reruns = 0   # speculative decoding: verify passes run (re-runs included) / re-runs of a pass with only the accepted rows valid
        self.rerun_dispatches = 0       # the graph dispatches spent on re-runs: N (head + N - 1 blocks) per re-run in mode "full", head + the linear blocks in mode "linear"

    @property
    def cache_full(self) -> bool:
        """No row left for the next decode step (tensorScatter: the padding rows in front of the prompt are used too)."""
        return self.position + (self.pad if self.style == "tensorScatter" else 0) >= self.P

    # ----------------------------------------------------------------------------------------------- one forward pass
    def _chain(self, graphs: dict, decode: bool, hidden, rope, masks, selectors, controls, last: bool, lm_head=None, spare=None, save=None, rerun=None):
        """One forward pass over HEAD, the BLOCKs and (last chunk / decode) TAIL + lm_head. `lm_head` (the lm_head graph of a verify pass, C rows; `graphs` = the verify graphs: the decode chain with C-row
        activations, single blocks): the result is the logits of every row [C, vocab]. `spare` = (conv, rec) dicts: the new states of the linear layers go there instead of replacing the current ones (verify passes).
        `save` (a dict, verify passes): filled with layer -> (residual, attention_output) that entered the block of every linear layer (its inputs; the head's input is `hidden`). `rerun` (such a dict, the
        option (a') re-run): only the head and the linear blocks are dispatched, each with ITS saved inputs, nothing else (no full attention block, tail or lm_head); returns None."""
        s, N = self.spec, self.spec.num_layers
        shared_inputs = {"rope_cos", "rope_sin", "attention_mask", "staging_rows_to_keep", "staging_row_selector", "rows_to_keep", "row_selector", "kv_indices", "kv_write_index"}
        staged_decode = decode and self.style == "staged"

        def feeds_for(layer: int) -> dict:
            kind = self.kinds[layer]
            weights = self._weights(layer, self.attention_names[kind])
            if kind == "linear_attention":
                return {"conv_state": self.conv[layer], "recurrent_state": self.rec[layer], **controls, **weights}
            cos, sin = rope["full_attention"]
            feeds = {"rope_cos": cos, "rope_sin": sin, "attention_mask": masks["full_attention"], "past_key": self.k[layer], "past_value": self.v[layer], **selectors, **weights}
            if staged_decode:
                feeds.update(staging_key=self.sk[layer], staging_value=self.sv[layer])
            return feeds

        def store(layer: int, out: dict) -> None:
            if self.kinds[layer] == "linear_attention":
                conv, rec = (self.conv, self.rec) if spare is None else spare
                conv[layer], rec[layer] = out["new_conv_state"], out["new_recurrent_state"]
            elif staged_decode:
                self.sk[layer], self.sv[layer] = out["updated_key"], out["updated_value"]
            else:
                self.k[layer], self.v[layer] = out["updated_key"], out["updated_value"]

        if rerun is not None:
            if self.kinds[0] == "linear_attention":
                store(0, run(graphs["head"], {"hidden_states": hidden, **feeds_for(0)}))
            for i in range(N - 1):
                if self.kinds[i + 1] == "linear_attention":
                    residual, attention = rerun[i + 1]
                    store(i + 1, run(graphs["blocks"]["linear_attention"], {"residual": residual, "attention_output": attention, **self._weights(i, self.ffn_names), **feeds_for(i + 1)}))
            return None
        out = run(graphs["head"], {"hidden_states": hidden, **feeds_for(0)})
        store(0, out)
        residual, attention = out["residual"], out["attention_output"]
        self.trace = [residual]   # the hidden state entering layer i (the residual of its BLOCK): what tools/qwen35_trace.py writes for the on-device comparison (bench/raw/qwen35check.html)
        if decode and self.group > 1 and "groups" in graphs:   # (the verify graphs are single blocks: no groups)
            for first, blocks, graph in graphs["groups"]:
                feeds = {"residual": residual, "attention_output": attention}
                for j in range(blocks):
                    for n, v in self._weights(first + j, self.ffn_names).items():
                        feeds[f"b{j}_{n}"] = v
                    for n, v in feeds_for(first + j + 1).items():   # the controls are shared by the blocks of the group, the weights and the state have the prefix of their block
                        feeds[n if n in shared_inputs else f"b{j}_{n}"] = v
                out = run(graph, {n: v for n, v in feeds.items() if n in graph.inputs})
                for j in range(blocks):
                    store(first + j + 1, {n[len(f"b{j}_"):]: v for n, v in out.items() if n.startswith(f"b{j}_")})
                residual, attention = out["next_residual"], out["next_attention_output"]
                self.trace.append(residual)   # a group has no boundary values inside: one trace entry per group
        else:
            for i in range(N - 1):
                if save is not None and self.kinds[i + 1] == "linear_attention":
                    save[i + 1] = (residual, attention)   # (the arrays are never changed in place: the references keep the values)
                out = run(graphs["blocks"][self.kinds[i + 1]], {"residual": residual, "attention_output": attention, **self._weights(i, self.ffn_names), **feeds_for(i + 1)})
                store(i + 1, out)
                residual, attention = out["next_residual"], out["next_attention_output"]
                self.trace.append(residual)
        if not last:
            return None
        tail = run(graphs["tail"], {"residual": residual, "attention_output": attention, **self._weights(N - 1, self.ffn_names), "final_norm_gamma": self.final_gamma})
        self.trace.append(tail["final_hidden_states"])
        if lm_head is not None:
            rows = run(lm_head, {"final_hidden_states": tail["final_hidden_states"]}, externals=self.externals)["logits"]
            return rows.reshape(rows.shape[1], -1)[:, : s.vocab].astype(np.float32)
        logits = run(self.g["lm_head"], {"final_hidden_states": tail["final_hidden_states"]}, externals=self.externals)["logits"]
        return logits.reshape(-1)[: s.vocab].astype(np.float32)

    # ----------------------------------------------------------------------------------------------- prefill / decode
    def plan(self, token_count: int) -> list:
        return protocol.plan_prefill(self.sizes, token_count, self.fixed_tokens)

    def prefill(self, tokens: list, plan: Optional[list] = None, images: Optional[list] = None, videos: Optional[list] = None, reuse: bool = True) -> np.ndarray:
        """images: [(patches [N, patch_vector], grid)] in the order of the <|image_pad|> tokens of `tokens` (protocol.prepare_image makes them).
        videos: [[(patches, grid) of every temporal group] of every video] (protocol.prepare_video: its "groups"); `tokens` already holds the prompt of the video (protocol.video_prompt_text: "<t seconds>"
        + start + one <|video_pad|> per group token + end per temporal group, tokenized by the caller): every run of <|video_pad|> takes the output of the image tower for the next group.
        An entry may be (patches, grid, key) and, for a picture / group whose tokens are in the cache from the last generation, patches may be None (the key identifies it; no pixel data is needed).
        reuse: the leading tokens that the caches and the linear-attention states hold from the last generation are not prefilled again (self.reused, KV reuse across turns). self.prompt = the expanded token list."""
        s, P = self.spec, self.P
        self._pending = None   # a verify pass that was not committed is dropped
        positions, delta, runs, entries = None, 0, [], {}
        if images or videos:
            if self.vision is None:
                raise ValueError("this package has no image tower (compile it with a vision checkpoint, or `m2w add-vision`)")
            image_grids = [tuple(e[1]) for e in images or []]
            groups = [group for video in videos or [] for group in video]
            if groups and s.vision.get("video_token_id") is None:
                raise ValueError("this package's model.json has no video_token_id (compiled before video input: `m2w refresh-vision`)")
            tokens = protocol.expand_image_tokens(s, tokens, image_grids)
            ordered = protocol.ordered_grids(s, tokens, image_grids, [tuple(e[1]) for e in groups])
            positions, delta = protocol.mrope_positions(s, tokens, ordered)
            entries = {"image": list(images or []), "video": groups}
            key_of = lambda e: e[2] if len(e) > 2 else vision_key(e[0])   # noqa: E731
            pads = {s.vision["image_token_id"]: "image", s.vision.get("video_token_id", -1): "video"}
            runs = vision_runs(tokens, pads, {kind: [key_of(e) for e in es] for kind, es in entries.items()})
        self.prompt, n = list(tokens), len(tokens)
        lcp = self._reuse_point(tokens, runs, reuse)   # (nothing is changed yet: every check below may still raise, and a failed prefill must leave the runner as it was)
        m = n - lcp   # the tokens to prefill
        plan = plan or self.plan(m)
        if sum(plan) < m or sum(plan[:-1]) >= m:
            raise ValueError(f"the chunk plan {plan} does not fit a prompt of {m} tokens")
        if n >= P or (self.style == "tensorScatter" and sum(plan) > P):
            raise ValueError(f"the prompt ({n} tokens, {sum(plan)} rows of chunks) does not fit into the {P}-row cache")
        rows = {}
        for start, length, key, kind, index in runs:   # the tower runs for the pictures / groups that have a token past the reused prefix
            if start + length <= lcp:
                continue
            patches, grid = entries[kind][index][:2]
            if patches is None:
                raise ValueError(f"the {kind} {index + 1} has no pixel data but its tokens are not in the cache (reused: {lcp} tokens, it starts at {start})")
            embeds = self.vision.encode(np.asarray(patches, np.float16), grid)
            for r in range(len(embeds)):
                rows[start + r] = embeds[r]
        if lcp:
            if lcp != len(self.cache.tokens):   # an edit / regenerate: the linear states of the snapshot at the cut
                self.conv, self.rec = (dict(d) for d in self.snapshots[lcp])
            self._roll_back(lcp)
        else:
            self.reset()
        self.reused = lcp
        pad_total = protocol.prompt_padding(self.style, plan, n)
        snapshots = {lcp: (dict(self.conv), dict(self.rec))} if lcp and self.style != "tensorScatter" else {}   # the state at the start of the suffix: editing the last message resumes from it
        logits, start = None, lcp
        for index, C in enumerate(plan):
            if index == len(plan) - 1 and index > 0 and self.style != "tensorScatter":
                snapshots[start] = (dict(self.conv), dict(self.rec))   # before the last chunk: regenerating the same prompt resumes from it and prefills one chunk
            host = protocol.prefill_host_inputs(s, self.style, P, C, start, n, pad_total, s.num_kv_heads, np.dtype(self.opt.scatter_index_type))
            valid, pad, first = host["valid"], host["pad"], host["first"]   # the pad rows are in front of the chunk (the last chunk; with tensorScatter the first chunk(s) of the prompt)
            hidden = np.zeros((1, C, s.hidden), np.float16)
            for i in range(valid):
                hidden[0, pad + i] = rows[first + i] if first + i in rows else self._embed(tokens[first + i])
            rope = protocol.rope_tables(s, list(range(first, first + valid)), C, pad) if positions is None else protocol.rope_tables_mrope(s, positions[:, first:first + valid], C, pad)
            valid_mask, conv_perm = protocol.linear_prefill_controls(C, valid)   # a pad row is a no-op of the Gated DeltaNet recurrence and skipped by the conv state, wherever it is in front
            logits = self._chain(self.g["prefill"][C], False, hidden, rope, host["masks"], host["selectors"], {"valid_mask": valid_mask, "conv_perm": conv_perm}, index == len(plan) - 1)
            start += C if self.style == "tensorScatter" else valid
        self.snapshots = snapshots
        self.base, self.filled, self.position, self.rope_delta, self.pad = n, 0, n, delta, pad_total
        self.cache.commit(tokens, runs)
        return logits

    def _reuse_point(self, tokens: list, runs: list, reuse: bool) -> int:
        """How many leading tokens the caches AND the linear-attention states hold. The states advance with every token: a continuation (the whole cache is a prefix of the prompt) needs nothing, otherwise the
        states at the cut are needed: the largest snapshot position <= the common prefix, else nothing is reused. Does not change the runner (prefill restores the snapshot after its checks)."""
        if not reuse or self.style == "tensorScatter":
            return 0
        lcp = self.cache.match(tokens, runs)
        if lcp and lcp != len(self.cache.tokens):
            usable = [p for p in self.snapshots if p <= lcp]
            lcp = max(usable, default=0)
        return lcp

    def _roll_back(self, lcp: int) -> None:
        """Make the KV caches hold exactly the first `lcp` tokens (rows >= lcp are stale: masked, overwritten by the prefill). Staged: the newest rows may be in the staging buffer: flush it first."""
        if self.style == "staged" and self.filled > 0 and lcp > self.base:
            self._flush()
        self.position = lcp

    def _flush(self, count: Optional[int] = None) -> None:
        """Move the staging rows into the main caches: all R rows, or (speculative decoding) only the first `count` valid ones."""
        keep, selector = protocol.flush_selectors(self.P, self.R, self.base, count=count)
        for i in self.k:
            out = run(self.g["decode"]["flush"], {"past_key": self.k[i], "past_value": self.v[i], "new_key": self.sk[i], "new_value": self.sv[i], "rows_to_keep": keep, "row_selector": selector})
            self.k[i], self.v[i] = out["updated_key"], out["updated_value"]
        self.base += self.R if count is None else count
        self.filled = 0

    def step(self, token: int) -> np.ndarray:
        s, P, R = self.spec, self.P, self.R
        if self.cache_full:
            raise ValueError("the KV cache is full")
        self._pending = None
        if self.style == "staged" and self.filled == R:
            self._flush()
        pos = self.position
        rope = protocol.rope_tables(s, [pos + self.rope_delta], 1, 0)   # the rope position of a text token after an image is shifted by rope_delta; the cache rows / masks use the sequence index
        host = protocol.decode_host_inputs(s, self.style, P, R, pos, self.base, self.filled, self.pad, s.num_kv_heads, np.dtype(self.opt.scatter_index_type))
        logits = self._chain(self.g["decode"], True, self._embed(token).reshape(1, 1, -1), rope, host["masks"], host["selectors"], {}, True)
        self.cache.feed(token)
        self.filled += 1
        self.position += 1
        return logits

    def verify(self, token: int, draft: list) -> np.ndarray:
        """The VERIFY pass of speculative decoding: the rows [token] + draft (at most spec_rows) in ONE chain over the verify graphs; returns the logits of every real row [1 + len(draft), vocab] (row i = the
        distribution after consuming row i). The full attention layers write the rows into the staging buffer (flushed first, partially, when it has no room); the linear layers READ their states from the
        current state tensors and WRITE the states after the real rows into spare ones (padding rows of a short draft repeat the last real row and are not valid: valid_mask 0). NOTHING is committed:
        commit() keeps the accepted rows. The rows have the rope positions of decode steps (position + rope_delta + i). The inputs that every linear block had in this pass are kept
        (`_pending["saved"]`) for the re-run of the mode "linear"."""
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
        for i in range(C):
            hidden[0, i] = self._embed(tokens[min(i, valid - 1)])
        rope = protocol.verify_rope_tables(s, self.position + self.rope_delta, valid, C)   # decode's position of row i: the sequence index + the rope delta of image / video positions
        masks = protocol.verify_masks(s, P, R, C, self.base, self.filled, valid)
        keep, selector = protocol.verify_selectors(R, C, self.filled, valid)
        pass_inputs = {"hidden": hidden, "rope": rope, "masks": masks, "selectors": {"staging_rows_to_keep": keep, "staging_row_selector": selector}, "valid": valid}
        spare, saved = ({}, {}), {}
        rows = self._chain(self.g["verify"], True, hidden, rope, masks, pass_inputs["selectors"], protocol.verify_controls(C, valid), True, lm_head=self.g["verify"]["lm_head"], spare=spare, save=saved)
        self.passes += 1
        self._pending = {**pass_inputs, "spare": spare, "saved": saved}
        return rows[:valid]

    def commit(self, fed: list) -> None:
        """After verify(): the first len(fed) rows of the pass are really in the sequence (the pending token and the accepted draft tokens). All the rows that were fed: the spare states are swapped in. Fewer: the
        same pass runs again from the states before it with only the first len(fed) rows valid, then its states are swapped in. Mode "full": the whole chain again (head + every block; the staging rows it
        writes are the same for the accepted rows, the others are masked and overwritten later). Mode "linear": only the head and the linear blocks, each with the inputs it had in the first pass (the first n
        rows of those are right whatever the rest of the pass fed; the full attention layers keep the staging rows of the first pass). The staging rows, `filled`, `position` and the prompt cache advance by
        len(fed), as decode steps would."""
        p = self._pending
        if p is None:
            raise ValueError("commit() without a verify() pass")
        n = len(fed)
        if not 1 <= n <= p["valid"]:
            raise ValueError(f"cannot commit {n} rows of a pass of {p['valid']} rows")
        spare = p["spare"]
        if n < p["valid"]:   # the states of the pass are the states after ALL its rows: run it again, only the accepted rows valid
            spare, controls = ({}, {}), protocol.verify_controls(self.spec_rows, n)
            if self.rerun == "linear":
                self._chain(self.g["verify"], True, p["hidden"], p["rope"], p["masks"], p["selectors"], controls, False, spare=spare, rerun=p["saved"])
                self.rerun_dispatches += len(p["saved"]) + (1 if self.kinds[0] == "linear_attention" else 0)   # the head + the linear blocks
            else:
                self._chain(self.g["verify"], True, p["hidden"], p["rope"], p["masks"], p["selectors"], controls, False, spare=spare)
                self.rerun_dispatches += self.spec.num_layers   # the head + N - 1 blocks
            self.passes += 1
            self.reruns += 1
        self.conv, self.rec = spare   # swap: new dicts (the snapshots of the prompt keep their arrays)
        for t in fed:
            self.cache.feed(t)
        self.filled += n
        self.position += n
        self._pending = None

    def generate_speculative(self, tokens: list, max_new_tokens: int, eos=(), rows: int = 0, ngram: int = 3, drafter=None, images: Optional[list] = None, videos: Optional[list] = None) -> tuple:
        """Greedy decoding with speculative decoding by prompt lookup (see reference.speculative): (generated token ids, stats); the tokens of generate() up to float noise. A prompt with pictures / videos:
        `images` / `videos` as in prefill(). The default drafter never proposes placeholder tokens (the <|image_pad|> / <|video_pad|> ids): an n-gram of placeholders matches itself, its draft is always rejected."""
        vision = self.spec.vision or {}
        placeholders = {vision[k] for k in ("image_token_id", "video_token_id") if vision.get(k) is not None}

        def lookup(history: list, n: int, max_draft: int) -> list:
            if any(t in placeholders for t in history[len(history) - n:]):
                return []
            draft = protocol.lookup_draft(history, n, max_draft)
            cut = next((i for i, t in enumerate(draft) if t in placeholders), len(draft))
            return draft[:cut]

        return generate_speculative(self, tokens, max_new_tokens, eos, rows, ngram, drafter or lookup, prefill={"images": images, "videos": videos})

    def generate(self, tokens: list, max_new_tokens: int, eos=(), images: Optional[list] = None) -> tuple:
        logits = self.prefill(tokens, images=images)
        out, all_logits = [], [logits]
        for _ in range(max_new_tokens):
            token = int(np.argmax(logits))
            out.append(token)
            if token in eos or len(out) == max_new_tokens or self.cache_full:
                break
            logits = self.step(token)
            all_logits.append(logits)
        return out, all_logits
