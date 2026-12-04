"""m2w compile: a Hugging Face decoder -> a model package for the static NPUW-style WebNN runtime.

    <out>/m2w.json            the single entry point: format, compiler version, target, requires, file index (sizes, sha256), model + plan summary
    <out>/model.json          ModelSpec (architecture, dims, layer types, RoPE per layer type, tokens)
    <out>/plan.json           which graph for which phase / max length / chunk, how weights and per-layer-type inputs are bound
    <out>/chat_format.json    prompt pieces derived from the chat template
    <out>/graphs/*.json       m2w-graph documents (spec/graph.schema.json)
    <out>/weights/            manifest.json + per-layer shards (hf_llm/pack.py)
    <out>/tokenizer/          tokenizer.json, tokenizer_config.json, generation_config.json, ...
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Optional

from . import __version__
from .frontends.hf_llm import arch, chat_format, hub, pack, pack_gemma4, pack_qwen35, vision as V
from .frontends.hf_llm.builders import decoder as D
from .frontends.hf_llm.builders import gemma4 as G
from .frontends.hf_llm.builders import qwen35 as Q
from .frontends.hf_llm.builders import qwen35_vision as QV
from .frontends.hf_llm.safetensors_io import TensorStore
from .ir import check_tensor_limit, serialize

TARGET = "webnn-ov-npu"
PACKAGE_FORMAT = "m2w-package"
PACKAGE_VERSION = 0
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json", "chat_template.jinja", "chat_template.json",
                   "vocab.json", "merges.txt")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _sequence(value) -> tuple:
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def variant_id(kv_style: str, staging_rows: int, compute_type: str) -> str:
    return f"staged-r{staging_rows}-{compute_type}" if kv_style == "staged" else f"{kv_style}-{compute_type}"


def expand_variants(kv_styles, staging_rows, compute_types, natural_values: bool = False) -> list:
    """The graph variants of a package: kv style x staging rows (staged only) x compute type. Weights are shared by all of them.
    `natural_values`: the hybrid families (Gemma 4, Qwen3.5) have the natural value cache layout in every style (the transposed layout of the one-hot variants of the Qwen3-like family is not built for them)."""
    variants = []
    for kv in _sequence(kv_styles):
        if kv not in ("staged", "onehot", "tensorScatter", "scatterND"):
            raise ValueError(f"unknown kv style '{kv}' (staged | onehot | tensorScatter | scatterND)")
        for ct in _sequence(compute_types):
            for rows in (_sequence(staging_rows) if kv == "staged" else (_sequence(staging_rows)[0],)):
                v = {"id": variant_id(kv, rows, ct), "kv_style": kv, "compute_type": ct}
                if kv == "staged":
                    v["staging_rows"] = int(rows)
                if kv == "tensorScatter":
                    v["scatter_index_type"] = "int32"
                if kv == "onehot":
                    v["value_layout"] = "natural" if natural_values else "transposed"   # the layout of the hand-written one-hot graphs; faster than natural on the NPU (staged / tensorScatter need natural)
                variants.append(v)
    return variants


SLIDING_CACHES = ("full", "window")


def resolve_sliding_cache(spec: arch.ModelSpec, opt: D.GraphOptions, variants, chunks, prefill_blocks_per_graph=(1,)) -> D.GraphOptions:
    """opt with the ring size of a sliding_cache = "window" package filled in (see docs/superpowers/specs/2026-11-27-sliding-window-kv-design.md); "full": opt without a ring.
    Window caches need sliding layers with a window, the staged KV protocol and no prefill block groups (the main-cache selectors of the prefill graphs are shared by name)."""
    if opt.sliding_cache not in SLIDING_CACHES:
        raise ValueError(f"unknown sliding cache '{opt.sliding_cache}' ({' | '.join(SLIDING_CACHES)})")
    if opt.sliding_cache == "full":
        return D.with_options(opt, sliding_ring=0)
    if not spec.sliding_window or "sliding_attention" not in spec.layer_types:
        raise ValueError(f"sliding cache 'window': {spec.architecture} has no sliding-attention layers with a window")
    if any(v["kv_style"] != "staged" for v in variants):
        raise ValueError("sliding cache 'window' supports the staged KV protocol only (the one-hot / scatter variants address the cache by absolute row)")
    if any(k > 1 for k in prefill_blocks_per_graph):
        raise ValueError("sliding cache 'window': prefill block groups are not supported (prefill blocks per graph must be 1)")
    shared_reader = any(p >= 0 and spec.layer_types[i] == "sliding_attention" for i, p in enumerate(spec.kv_producer or []))
    return D.with_options(opt, sliding_ring=D.sliding_ring_rows(spec.sliding_window, max(chunks), max(v["staging_rows"] for v in variants), shared_reader))


def profile_of(opt: D.GraphOptions, skip=()) -> dict:
    """plan.profile: the GraphOptions the weights and all variants share (what differs between variants is in `variants`); the sliding window cache keys only for a window package (absent = full)."""
    skipped = {"kv_style", "staging_rows", "compute_type", "scatter_index_type", "staged_verify", "verify_linear", *skip} | (set() if opt.sliding_cache == "window" else {"sliding_cache", "sliding_ring"})
    return {k: v for k, v in asdict(opt).items() if k not in skipped}


def type_code(layer_type: str) -> str:
    return {"sliding_attention": "s", "full_attention": "f"}[layer_type]


def write_graphs_windowed(spec: arch.ModelSpec, opt: D.GraphOptions, out: Path, variants, max_lengths, chunks, blocks_per_graph) -> dict:
    """The graphs of a Qwen3-like hybrid model with sliding window caches (staged protocol): a sliding and a full layer differ in the length of the cache, so BLOCK / flush exist per layer TYPE
    (decode.blocks / decode.flush: type -> graph; prefill.blocks), HEAD is built for the type of layer 0, and the decode block groups are cut per sequence of layer types
    (decode.block_groups[K] = [{first_block, blocks, key, graph}], key = s / f joined by '-'). Types whose caches have the same length share a graph file."""
    dims = spec.decoder_dims()
    types = spec.layer_types
    block_types, cache_types = sorted(set(types[1:])), sorted(set(types))
    tables: dict = {}
    for variant in variants:
        vopt = D.with_options(opt, kv_style="staged", compute_type=variant["compute_type"], staging_rows=variant["staging_rows"])
        gdir = out / "graphs" / variant["id"]
        gdir.mkdir(parents=True, exist_ok=True)

        def emit(graph) -> str:
            check_tensor_limit(graph)
            serialize.dump(graph, gdir / f"{graph.name}.json")
            return f"graphs/{variant['id']}/{graph.name}.json"

        table: dict = {"lm_head": emit(D.build_lm_head_graph(dims, vopt)), "decode": {}, "prefill": {}}
        for L in max_lengths:
            past = L - 1
            rows = lambda t: D.cache_rows(vopt, t, past)   # noqa: E731

            def per_type(names, make) -> dict:   # layer type -> graph file; one graph for the types with the same cache rows
                by_rows: dict = {}
                return {t: by_rows[rows(t)] if rows(t) in by_rows else by_rows.setdefault(rows(t), emit(make(t))) for t in names}

            decode = {"head": emit(D.build_head_graph(dims, vopt, seq=1, past_len=rows(types[0]), name=f"decode_head_L{L}")),
                      "blocks": per_type(block_types, lambda t: D.build_block_graph(dims, vopt, seq=1, past_len=rows(t), name=f"decode_block_{t}_L{L}")),
                      "tail": emit(D.build_tail_graph(dims, vopt, seq=1, name="decode_tail")),
                      "flush": per_type(cache_types, lambda t: D.build_kv_update_graph(dims, seq=vopt.staging_rows, past_len=rows(t), name=f"kv_flush_{t}_L{L}")),
                      "block_groups": {}}
            for k in blocks_per_graph:
                if k > 1:
                    schedule, built = [], {}
                    for first in range(0, spec.num_layers - 1, k):
                        count = min(k, spec.num_layers - 1 - first)
                        block_layers = [types[first + j + 1] for j in range(count)]   # the attention half of block j is that of layer first + j + 1
                        key = "-".join(type_code(t) for t in block_layers)
                        lens = tuple(rows(t) for t in block_layers)
                        if lens not in built:
                            built[lens] = emit(D.build_block_group_graph(dims, vopt, block_count=count, seq=1, past_len=past, past_lens=list(lens), per_block_controls=True,
                                                                         name=f"decode_group_{key}_L{L}"))
                        schedule.append({"first_block": first, "blocks": count, "key": key, "graph": built[lens]})
                    decode["block_groups"][str(k)] = schedule
            table["decode"][str(L)] = decode
            table["prefill"][str(L)] = {}
            for C in chunks:
                if C > past:
                    continue
                table["prefill"][str(L)][str(C)] = {
                    "head": emit(D.build_head_graph(dims, vopt, seq=C, past_len=rows(types[0]), name=f"prefill_head_L{L}_C{C}")),
                    "blocks": per_type(block_types, lambda t: D.build_block_graph(dims, vopt, seq=C, past_len=rows(t), name=f"prefill_block_{t}_L{L}_C{C}")),
                    "tail": emit(D.build_tail_graph(dims, vopt, seq=C, name=f"prefill_tail_C{C}"))}
        tables[variant["id"]] = table
    return tables


def verify_variants(variants, verify_rows) -> list:
    """The variants that get verify graphs (speculative decoding): the STAGED ones whose staging buffer holds a whole verify pass (staging_rows >= the largest row count)."""
    return [v["id"] for v in variants if v["kv_style"] == "staged" and v.get("staging_rows", 0) >= max(verify_rows)]


def write_verify_graphs(spec: arch.ModelSpec, vopt: D.GraphOptions, table: dict, emit, max_lengths, verify_rows, blocks_per_graph, per_block: bool) -> None:
    """table["verify"][max length][C] = the verify graphs of C rows (speculative decoding, docs/models/speculative-decoding.md): head / block / tail (ALL C rows) / lm_head (C rows, the embedding table baked as constants) / lm_head_input (the same with the table as graph inputs: an experiment) / block_groups: the
    graphs of a decode step with S = C rows, a read-only main cache, the rows written into the staging buffer (GraphOptions.staged_verify)."""
    dims = spec.decoder_dims()
    counts = lambda k: sorted({k, (spec.num_layers - 1) % k} - {0})   # noqa: E731
    vopt = D.with_options(vopt, staged_verify=True)
    lm_heads = {C: emit(D.build_lm_head_graph(dims, vopt, rows=C, name=f"verify_lm_head_C{C}")) for C in verify_rows}
    lm_heads_input = {C: emit(D.build_lm_head_graph(dims, vopt, rows=C, weight_mode="input", name=f"verify_lm_head_input_C{C}")) for C in verify_rows}   # EXPERIMENT: the table as graph inputs, not baked constants
    table["verify"] = {}
    for L in max_lengths:
        past = L - 1
        table["verify"][str(L)] = {}
        for C in verify_rows:
            entry = {"head": emit(D.build_head_graph(dims, vopt, seq=C, past_len=past, name=f"verify_head_L{L}_C{C}")),
                     "block": emit(D.build_block_graph(dims, vopt, seq=C, past_len=past, name=f"verify_block_L{L}_C{C}")),
                     "tail": emit(D.build_tail_graph(dims, vopt, seq=C, name=f"verify_tail_C{C}", all_rows=True)), "lm_head": lm_heads[C], "lm_head_input": lm_heads_input[C], "block_groups": {}}
            for k in blocks_per_graph:
                if k > 1:
                    for count in counts(k):
                        entry["block_groups"][str(count)] = emit(D.build_block_group_graph(dims, vopt, block_count=count, seq=C, past_len=past, name=f"verify_block_x{count}_L{L}_C{C}",
                                                                                           per_block_controls=per_block))
            table["verify"][str(L)][str(C)] = entry


def write_graphs(spec: arch.ModelSpec, opt: D.GraphOptions, out: Path, variants, max_lengths, chunks, blocks_per_graph, prefill_blocks_per_graph=(1,), spec_verify_rows=()) -> dict:
    """Write the graphs of every variant (graphs/<variant id>/) and return the plan's 'graphs' table: variant id -> lm_head / decode / prefill (names relative to the package root); `spec_verify_rows`
    (speculative decoding): also the verify graphs of C rows for the staged variants (table["verify"])."""
    dims = spec.decoder_dims()
    counts = lambda k: sorted({k, (spec.num_layers - 1) % k} - {0})   # noqa: E731
    per_block = len(set(spec.layer_types)) > 1   # block groups of a hybrid model take the rope / mask of every block as separate inputs
    tables: dict = {}
    for variant in variants:
        vopt = D.with_options(opt, kv_style=variant["kv_style"], compute_type=variant["compute_type"], staging_rows=variant.get("staging_rows", opt.staging_rows),
                           value_layout=variant.get("value_layout", "natural"))
        gdir = out / "graphs" / variant["id"]
        gdir.mkdir(parents=True, exist_ok=True)

        def emit(graph) -> str:
            check_tensor_limit(graph)   # WebNN rejects tensors above 2 GiB
            serialize.dump(graph, gdir / f"{graph.name}.json")
            return f"graphs/{variant['id']}/{graph.name}.json"

        table: dict = {"lm_head": emit(D.build_lm_head_graph(dims, vopt)), "decode": {}, "prefill": {}}
        for L in max_lengths:
            past = L - 1
            decode = {"head": emit(D.build_head_graph(dims, vopt, seq=1, past_len=past, name=f"decode_head_L{L}")),
                      "block": emit(D.build_block_graph(dims, vopt, seq=1, past_len=past, name=f"decode_block_L{L}")),
                      "tail": emit(D.build_tail_graph(dims, vopt, seq=1, name="decode_tail")), "block_groups": {}}
            if vopt.kv_style == "staged":
                decode["flush"] = emit(D.build_kv_update_graph(dims, seq=vopt.staging_rows, past_len=past, name=f"kv_flush_L{L}"))
            for k in blocks_per_graph:
                if k > 1:
                    for count in counts(k):
                        decode["block_groups"][str(count)] = emit(D.build_block_group_graph(dims, vopt, block_count=count, seq=1, past_len=past, name=f"decode_block_x{count}_L{L}",
                                                                                                  per_block_controls=per_block))
            table["decode"][str(L)] = decode
            table["prefill"][str(L)] = {}
            for C in chunks:
                if C > past:
                    continue
                prefill = {"head": emit(D.build_head_graph(dims, vopt, seq=C, past_len=past, name=f"prefill_head_L{L}_C{C}")),
                           "block": emit(D.build_block_graph(dims, vopt, seq=C, past_len=past, name=f"prefill_block_L{L}_C{C}")),
                           "tail": emit(D.build_tail_graph(dims, vopt, seq=C, name=f"prefill_tail_C{C}")), "block_groups": {}}
                for k in prefill_blocks_per_graph:
                    if k > 1:
                        for count in counts(k):
                            prefill["block_groups"][str(count)] = emit(D.build_block_group_graph(dims, vopt, block_count=count, seq=C, past_len=past,
                                                                                                name=f"prefill_block_x{count}_L{L}_C{C}", per_block_controls=per_block))
                table["prefill"][str(L)][str(C)] = prefill
        if spec_verify_rows and variant["id"] in verify_variants(variants, spec_verify_rows):
            write_verify_graphs(spec, vopt, table, emit, max_lengths, spec_verify_rows, blocks_per_graph, per_block)
        tables[variant["id"]] = table
    return tables


def write_verify_graphs_gemma4(spec: arch.ModelSpec, vopt: D.GraphOptions, table: dict, emit, max_lengths, verify_rows, block_kinds) -> None:
    """table["verify"][max length][C] = the verify graphs of C rows of a Gemma 4 variant (speculative decoding, docs/models/speculative-decoding.md): head / blocks (attention kind -> graph, the kinds of the
    decode plan: one per kind that occurs in layers 1..) / tail (ALL C rows) / lm_head (C rows, the 4 table parts of the decode lm_head as externals, independent of the cache length) / lm_head_input (the same with the table parts as graph inputs): the graphs of a decode
    step with S = C rows, a read-only main cache and the rows written into the staging buffer (GraphOptions.staged_verify); a layer that shares K / V reads its producer's main cache and staging buffer."""
    vopt = D.with_options(vopt, staged_verify=True)
    lm_heads = {C: emit(G.build_lm_head_graph(spec, vopt, rows=C, name=f"verify_lm_head_C{C}")) for C in verify_rows}
    lm_heads_input = {C: emit(G.build_lm_head_graph(spec, vopt, rows=C, weight_mode="input", name=f"verify_lm_head_input_C{C}")) for C in verify_rows}   # the table as graph inputs (session option lmHead 'input': one shared set of device tensors, no baked copy)
    table["verify"] = {}
    for L in max_lengths:
        past = L - 1
        table["verify"][str(L)] = {str(C): {
            "head": emit(G.build_head_graph(spec, vopt, seq=C, past_len=past, name=f"verify_head_L{L}_C{C}")),
            "blocks": {k: emit(G.build_block_graph(spec, vopt, k, seq=C, past_len=past, name=f"verify_block_{k}_L{L}_C{C}")) for k in block_kinds},
            "tail": emit(G.build_tail_graph(spec, vopt, seq=C, name=f"verify_tail_C{C}", all_rows=True)), "lm_head": lm_heads[C], "lm_head_input": lm_heads_input[C]} for C in verify_rows}


def write_graphs_gemma4(spec: arch.ModelSpec, opt: D.GraphOptions, out: Path, variants, max_lengths, chunks, blocks_per_graph=(1,), spec_verify_rows=()) -> dict:
    """The graphs of a Gemma-4-style model, per variant: head, one block per attention kind of layers 1.., tail, flush per layer type (own K / V), lm_head (+ lm_head_input: the same graph with the output table as graph INPUTS,
    session option lmHead 'input' of the runtime: one set of device tensors for the decode and the verify lm_head instead of a baked copy in each);
    decode only: for every K > 1 of blocks_per_graph the block groups (decode.block_groups[K] = the schedule of the N - 1 blocks, one graph per distinct sequence of kinds);
    `spec_verify_rows` (speculative decoding): also the verify graphs of C rows for the staged variants with staging_rows >= max(C) (table["verify"], write_verify_graphs_gemma4)."""
    block_kinds = sorted({spec.layer_kind(i) for i in range(1, spec.num_layers)})
    cache_types = sorted({spec.layer_types[i] for i in range(spec.num_layers) if not spec.kv_producer or spec.kv_producer[i] < 0})
    if any(v["kv_style"] == "scatterND" for v in variants) and len({spec.decoder_dims(t).num_kv_heads for t in cache_types}) > 1:
        raise ValueError("scatterND: the layer types have different numbers of K / V heads, kv_indices is one input shared by all layers")
    tables: dict = {}
    for variant in variants:
        vopt = D.with_options(opt, kv_style=variant["kv_style"], compute_type=variant["compute_type"], staging_rows=variant.get("staging_rows", opt.staging_rows),
                              scatter_index_type=variant.get("scatter_index_type", opt.scatter_index_type))
        staged = vopt.kv_style == "staged"
        gdir = out / "graphs" / variant["id"]
        gdir.mkdir(parents=True, exist_ok=True)

        def emit(graph) -> str:
            check_tensor_limit(graph)
            serialize.dump(graph, gdir / f"{graph.name}.json")
            return f"graphs/{variant['id']}/{graph.name}.json"

        table: dict = {"lm_head": emit(G.build_lm_head_graph(spec, vopt)), "lm_head_input": emit(G.build_lm_head_graph(spec, vopt, weight_mode="input", name="lm_head_input")), "decode": {}, "prefill": {}}   # lm_head_input: the same graph with the table as inputs (session option lmHead 'input')
        for L in max_lengths:
            past = L - 1
            table["decode"][str(L)] = {
                "head": emit(G.build_head_graph(spec, vopt, seq=1, past_len=past, name=f"decode_head_L{L}")),
                "blocks": {k: emit(G.build_block_graph(spec, vopt, k, seq=1, past_len=past, name=f"decode_block_{k}_L{L}")) for k in block_kinds},
                "tail": emit(G.build_tail_graph(spec, vopt, seq=1, name="decode_tail"))}
            if staged:   # the other protocols write the new rows inside the attention graphs: no flush
                table["decode"][str(L)]["flush"] = {t: emit(G.build_flush_graph(spec, t, staging_rows=vopt.staging_rows, past_len=past, name=f"kv_flush_{t}_L{L}", opt=vopt)) for t in cache_types}
            groups = {str(k): _gemma4_block_groups(spec, vopt, k, past, L, emit) for k in blocks_per_graph if k > 1}
            if groups:
                table["decode"][str(L)]["block_groups"] = groups
            table["prefill"][str(L)] = {}
            for C in chunks:
                if C > past:
                    continue
                table["prefill"][str(L)][str(C)] = {
                    "head": emit(G.build_head_graph(spec, vopt, seq=C, past_len=past, name=f"prefill_head_L{L}_C{C}")),
                    "blocks": {k: emit(G.build_block_graph(spec, vopt, k, seq=C, past_len=past, name=f"prefill_block_{k}_L{L}_C{C}")) for k in block_kinds},
                    "tail": emit(G.build_tail_graph(spec, vopt, seq=C, name=f"prefill_tail_C{C}"))}
        if spec_verify_rows and variant["id"] in verify_variants(variants, spec_verify_rows):
            write_verify_graphs_gemma4(spec, vopt, table, emit, max_lengths, spec_verify_rows, block_kinds)
        tables[variant["id"]] = table
    return tables


def _gemma4_block_groups(spec: arch.ModelSpec, vopt: D.GraphOptions, count: int, past: int, L: int, emit) -> list:
    """The schedule of the decode block groups of `count` blocks: [{first_block, blocks, key, graph}]; the graphs are shared by the groups with the same sequence of kinds (the key)."""
    if count > spec.num_layers - 1:
        raise ValueError(f"{count} blocks per graph: the model has {spec.num_layers - 1} blocks")
    schedule, built = [], {}
    for first, blocks in G.block_group_schedule(spec, count):
        layout = G.block_group_layout(spec, first, blocks)
        key = G.block_group_key(layout)
        if key not in built:
            built[key] = (layout, emit(G.build_block_group_graph(spec, vopt, layout, seq=1, past_len=past, name=f"decode_group_{key}_L{L}")))
        elif built[key][0] != layout:   # the same kinds but another cache sharing: would need its own graph
            raise ValueError(f"block groups with the kinds {key} differ in which block reads which cache: {built[key][0]} vs {layout}")
        schedule.append({"first_block": first, "blocks": blocks, "key": key, "graph": built[key][1]})
    return schedule


def default_variant_id(spec: arch.ModelSpec, variants: list) -> str:
    """The default variant of a package: the first one of the KV style the family recommends (families/*.json recommended.kv_style), else the first variant."""
    style = arch.recommended_session(spec).get("kv_style")
    return next((v["id"] for v in variants if v["kv_style"] == style), variants[0]["id"])


def kv_protocols_doc(note: str, opt: D.GraphOptions, shared: bool = False) -> dict:
    """plan.kv_protocols of a hybrid family: the same four protocols as the Qwen3-like family, what each does to its full attention layers. `shared`: layers that share K / V (Gemma 4)."""
    reads = (" A layer that shares K / V reads the cache of its producer: staged decode = its main cache + its staging buffer after this step's update, every other case = the UPDATED cache of the "
             "producer (an output of the producer's graph; its mask columns are cache rows)." if shared else "")
    return {
        "description": "how the KV cache is written and attended, by the kv_style of a variant (cache rows P = max_length - 1; row j holds position j; protocol.py / protocol.ts); " + note + reads,
        "staged": "prefill: chunks, the last chunk is left-padded, one-hot row selectors write the real rows; decode: the new row goes into a staging buffer (staging_rows rows), attention reads "
                  "concat(main cache, staging), the flush graph (per layer type with own K / V) moves the staging rows into the main cache every staging_rows steps",
        **_window_note(opt),
        "onehot": "prefill as staged; decode: the graph writes the new row into the main cache with one-hot selectors (rows_to_keep / row_selector), attention reads concat(cache, new row)",
        "scatterND": "prefill and decode: scatterND(cache, kv_indices, new rows) with the (0, head, cache row) of every new row, attention reads the updated cache; the pad rows of the "
                     "left-padded last chunk are parked behind the real rows",
        "tensorScatter": "prefill and decode: tensorScatter(cache, new rows, kv_write_index, axis 2), attention reads the updated cache; every chunk is full, the prompt padding is in FRONT "
                         "of the prompt (cache rows 0..pad-1)",
    }


def _window_note(opt: D.GraphOptions) -> dict:
    """kv_protocols entry of a package with sliding window caches (profile.sliding_cache = window)."""
    if opt.sliding_cache != "window":
        return {}
    return {"sliding_window_cache": f"profile.sliding_cache = window: the layers of type sliding_attention keep a ring of min(max_length - 1, {opt.sliding_ring}) rows (profile.sliding_ring) instead of "
                                    "max_length - 1: position p lives in slot p mod ring (prefill chunk rows and flushed staging rows alike), and the masks / selectors of the layers of that type "
                                    "are built for the slots (protocol.py cache_rows / slot_positions; docs/superpowers/specs/2026-11-27-sliding-window-kv-design.md). Staged protocol only. Qwen3-like models: the BLOCK and flush graphs "
                                    "exist per layer type (decode.blocks / decode.flush / prefill.blocks: type -> graph) and decode.block_groups[K] is a schedule [{first_block, blocks, key, graph}] cut per sequence of layer types."}


def build_plan_gemma4(spec: arch.ModelSpec, opt: D.GraphOptions, variants, graphs: dict, max_lengths, chunks, blocks_per_graph=(1,)) -> dict:
    kinds = sorted({spec.layer_kind(i) for i in range(spec.num_layers)})
    plan = {
        "format": "m2w-plan", "version": 0, "target": TARGET, "architecture_kind": "gemma4",
        "weights": {
            "description": "tensor names of the weights manifest: attention = by attention kind (the layer type and whether the layer has K / V of its own), ffn = the feed-forward half of every layer "
                           "(incl. the per-layer-embedding branch and the layer scalar), head_extra = the PLE projection bound to HEAD, ple_table = the per-layer embedding table (rows are read on the host)",
            "attention": {k: [n for n, _, _ in G.attention_weight_specs(spec, k)] for k in kinds},
            "ffn": [n for n, _, _ in G.feed_forward_weight_specs(spec)],
            "head_extra": [n for n, _, _ in G.head_extra_weight_specs(spec)],
            "final_norm": ["final_norm_gamma"],
            "embedding": [n for n, _, _ in G.lm_head_weight_specs(spec)],
            "ple_table": ["ple_weight", "ple_scale"],
        },
        "profile": profile_of(opt, skip=("value_layout",)),
        "variants": variants, "default_variant": default_variant_id(spec, variants),
        "max_lengths": list(max_lengths), "prefill_chunks": list(chunks), "blocks_per_graph": list(blocks_per_graph), "prefill_blocks_per_graph": [1],
        "graphs": graphs,
        "chain": {
            "description": "HEAD = attention half of layer 0 + the per-layer-embedding prologue (outputs ple_0 .. ple_{N-1}); BLOCK i (i = 0 .. N-2) = feed-forward half of layer i (input per_layer_input = ple_i) + "
                           "attention half of layer i + 1, the graph of its KIND (plan.graphs[..].blocks[kind]); TAIL = feed-forward half of layer N-1 + final norm; lm_head (with the logit softcap). The kind of "
                           "layer i is model.json layer_types[i] + '_own' | '_shared' (kv_producer[i] >= 0 = it attends over the cache of that layer).",
            "num_layers": spec.num_layers, "kinds": [spec.layer_kind(i) for i in range(spec.num_layers)],
        },
        "per_layer_type_inputs": {
            "description": "rope_cos / rope_sin [1,1,S,head_dim of the type] / attention_mask of an attention half are bound with the tables of the layer type of ITS layer; a shared layer's mask has the columns of "
                           "the cache it reads (prefill: P, decode: P + staging rows)",
            "inputs": ["rope_cos", "rope_sin", "attention_mask"],
        },
        "kv_protocols": kv_protocols_doc("only the layers with K / V of their own write a cache.", opt, shared=True),
        "host": {"embed_scale": spec.embed_scale, "ple": "per prompt token a row of the ple_table (int8 * row scale, float16) is bound to HEAD's ple_token input; the graph scales it by sqrt(ple_dim)",
                 "logit_softcap": spec.logit_softcap},
        "prefill_planning": "several chunk sizes: protocol plan_prefill() picks the chunk sequence of a prompt with the lowest sum of (fixed tokens + size); fixed tokens default 200",
        "logits": {"padded_vocab": spec.vocab_padded, "vocab": spec.vocab, "note": "argmax / sampling over the first `vocab` entries only"},
    }
    if any(k > 1 for k in blocks_per_graph):
        plan["chain"]["block_groups"] = {
            "description": "decode only: graphs.<variant>.decode.<max length>.block_groups[K] = the N - 1 BLOCKs cut into runs of K ([{first_block, blocks, key, graph}], the last run may be shorter), one "
                           "graph per distinct sequence of kinds (key: the kinds joined by '-', so / fo = sliding / full attention with K / V of its own, ss / fs = sliding / full attention sharing K / V). A group graph takes "
                           "residual + attention_output of its first block and returns next_residual + next_attention_output of its last block. Block j (BLOCK first_block + j) has the prefix b<j>_: "
                           "b<j>_per_layer_input (ple_<first_block + j>), the weights of the feed-forward half of layer first_block + j and of the attention half of layer first_block + j + 1, "
                           "and b<j>_past_key / b<j>_past_value / b<j>_staging_key / b<j>_staging_value = the main cache and staging buffer of the layer whose K / V that attention half reads "
                           "(model.json kv_producer); a block that reads the cache of a layer already read by an earlier block of the group has no cache inputs (it reuses that block's), and a block "
                           "that reads the cache of a layer INSIDE the group attends over the staging buffer after that layer's update, computed in the graph. Output b<j>_updated_key / "
                           "b<j>_updated_value (blocks with K / V of their own) = the spare staging buffer, to be swapped in. <layer type>_rope_cos / _rope_sin / _attention_mask: one per layer type "
                           "(the decode masks of own and shared layers are the same). Prefill has no groups (prefill_blocks_per_graph = [1]).",
            "kind_codes": {code: kind for kind, code in G.KIND_CODES.items()}}
    return plan


def write_verify_graphs_qwen35(spec: arch.ModelSpec, vopt: D.GraphOptions, table: dict, emit, max_lengths, verify_rows, block_kinds) -> None:
    """table["verify"][max length][C] = the verify graphs of C rows of a Qwen3.5 variant (speculative decoding, docs/models/speculative-decoding.md): head (layer 0 is a linear layer) / blocks (kind -> graph, the kinds of
    the decode plan: linear_attention / full_attention) / tail (ALL C rows) / lm_head (C rows, the parts of the decode lm_head as externals, independent of the cache length) / lm_head_input (the same with the table parts as graph inputs) / linear_core (the recurrence of the
    linear blocks of this C). Single blocks only. A full attention block is the staged verify block of the other families (read-only main cache, the rows go into the staging buffer); a linear block carries
    the two controls valid_mask [1,1,C,1] / conv_select [1,3,C+3,1] and gives the states after the FIRST k valid rows (all C: the states after the pass), so that a pass can be repeated with fewer rows."""
    vopts = {C: D.with_options(vopt, staged_verify=True, verify_linear=Q.verify_linear_core(C)) for C in verify_rows}
    lm_heads = {C: emit(Q.build_lm_head_graph(spec, vopts[C], rows=C, name=f"verify_lm_head_C{C}")) for C in verify_rows}
    lm_heads_input = {C: emit(Q.build_lm_head_graph(spec, vopts[C], rows=C, weight_mode="input", name=f"verify_lm_head_input_C{C}")) for C in verify_rows}   # the table as graph inputs (session option lmHead 'input')
    table["verify"] = {}
    for L in max_lengths:
        past = L - 1
        table["verify"][str(L)] = {str(C): {
            "head": emit(Q.build_head_graph(spec, vopts[C], seq=C, past_len=past, name=f"verify_head_L{L}_C{C}")),
            "blocks": {k: emit(Q.build_block_graph(spec, vopts[C], k, seq=C, past_len=past, name=f"verify_block_{k}_L{L}_C{C}")) for k in block_kinds},
            "tail": emit(Q.build_tail_graph(spec, vopts[C], seq=C, name=f"verify_tail_C{C}", all_rows=True)), "lm_head": lm_heads[C], "lm_head_input": lm_heads_input[C], "linear_core": vopts[C].verify_linear} for C in verify_rows}


def write_graphs_qwen35(spec: arch.ModelSpec, opt: D.GraphOptions, out: Path, variants, max_lengths, chunks, blocks_per_graph=(1,), spec_verify_rows=()) -> dict:
    """The graphs of a Qwen3.5-style hybrid model, per variant: head, one block per kind of attention half (linear_attention | full_attention) of layers 1.., tail, one flush (the full
    attention layers' caches), lm_head (+ lm_head_input: the table as graph inputs, see write_graphs_gemma4); decode only: for every K > 1 of blocks_per_graph the block groups (decode.block_groups[K] = the schedule of the N - 1 blocks, one graph per distinct
    sequence of kinds); `spec_verify_rows` (speculative decoding): also the verify graphs of C rows for the staged variants with staging_rows >= max(C) (table["verify"], write_verify_graphs_qwen35)."""
    bad = [C for C in chunks if C % Q.SUB_CHUNK]
    if bad:
        raise ValueError(f"the prefill chunk sizes of a Gated DeltaNet model must be multiples of {Q.SUB_CHUNK} (got {bad})")
    block_kinds = sorted({spec.layer_kind(i) for i in range(1, spec.num_layers)})
    tables: dict = {}
    for variant in variants:
        vopt = D.with_options(opt, kv_style=variant["kv_style"], compute_type=variant["compute_type"], staging_rows=variant.get("staging_rows", opt.staging_rows),
                              scatter_index_type=variant.get("scatter_index_type", opt.scatter_index_type))
        gdir = out / "graphs" / variant["id"]
        gdir.mkdir(parents=True, exist_ok=True)

        def emit(graph) -> str:
            check_tensor_limit(graph)
            serialize.dump(graph, gdir / f"{graph.name}.json")
            return f"graphs/{variant['id']}/{graph.name}.json"

        table: dict = {"lm_head": emit(Q.build_lm_head_graph(spec, vopt)), "lm_head_input": emit(Q.build_lm_head_graph(spec, vopt, weight_mode="input", name="lm_head_input")), "decode": {}, "prefill": {}}   # lm_head_input: the same graph with the table as inputs (session option lmHead 'input')
        for L in max_lengths:
            past = L - 1
            table["decode"][str(L)] = {
                "head": emit(Q.build_head_graph(spec, vopt, seq=1, past_len=past, name=f"decode_head_L{L}")),
                "blocks": {k: emit(Q.build_block_graph(spec, vopt, k, seq=1, past_len=past, name=f"decode_block_{k}_L{L}")) for k in block_kinds},
                "tail": emit(Q.build_tail_graph(spec, vopt, seq=1, name="decode_tail"))}
            if vopt.kv_style == "staged":   # the other protocols write the new rows inside the attention graphs: no flush
                table["decode"][str(L)]["flush"] = emit(Q.build_flush_graph(spec, staging_rows=vopt.staging_rows, past_len=past, name=f"kv_flush_L{L}"))
            groups = {str(k): _qwen35_block_groups(spec, vopt, k, past, L, emit) for k in blocks_per_graph if k > 1}
            if groups:
                table["decode"][str(L)]["block_groups"] = groups
            table["prefill"][str(L)] = {}
            for C in chunks:
                if C > past:
                    continue
                table["prefill"][str(L)][str(C)] = {
                    "head": emit(Q.build_head_graph(spec, vopt, seq=C, past_len=past, name=f"prefill_head_L{L}_C{C}")),
                    "blocks": {k: emit(Q.build_block_graph(spec, vopt, k, seq=C, past_len=past, name=f"prefill_block_{k}_L{L}_C{C}")) for k in block_kinds},
                    "tail": emit(Q.build_tail_graph(spec, vopt, seq=C, name=f"prefill_tail_C{C}"))}
        if spec_verify_rows and variant["id"] in verify_variants(variants, spec_verify_rows):
            write_verify_graphs_qwen35(spec, vopt, table, emit, max_lengths, spec_verify_rows, block_kinds)
        tables[variant["id"]] = table
    return tables


def _qwen35_block_groups(spec: arch.ModelSpec, vopt: D.GraphOptions, count: int, past: int, L: int, emit) -> list:
    """The schedule of the decode block groups of `count` blocks: [{first_block, blocks, key, graph}]; the graphs are shared by the groups with the same sequence of kinds (the key)."""
    if count > spec.num_layers - 1:
        raise ValueError(f"{count} blocks per graph: the model has {spec.num_layers - 1} blocks")
    schedule, built = [], {}
    for first, blocks in Q.block_group_schedule(spec, count):
        kinds = Q.block_group_kinds(spec, first, blocks)
        key = Q.block_group_key(kinds)
        if key not in built:
            built[key] = emit(Q.build_block_group_graph(spec, vopt, kinds, seq=1, past_len=past, name=f"decode_group_{key}_L{L}"))
        schedule.append({"first_block": first, "blocks": blocks, "key": key, "graph": built[key]})
    return schedule


def build_plan_qwen35(spec: arch.ModelSpec, opt: D.GraphOptions, variants, graphs: dict, max_lengths, chunks, blocks_per_graph=(1,)) -> dict:
    kinds = sorted(set(spec.layer_types))
    dims = Q.linear_dims(spec) if spec.linear else {}
    plan = {
        "format": "m2w-plan", "version": 0, "target": TARGET, "architecture_kind": "qwen35",
        "weights": {
            "description": "tensor names of the weights manifest: attention = by kind of the layer (linear_attention = Gated DeltaNet, full_attention), ffn = the feed-forward half of every layer",
            "attention": {k: [n for n, _, _ in Q.attention_weight_specs(spec, k)] for k in kinds},
            "ffn": [n for n, _, _ in Q.feed_forward_weight_specs(spec)],
            "final_norm": ["final_norm_gamma"],
            "embedding": [n for n, _, _ in Q.lm_head_weight_specs(spec)],
        },
        "profile": profile_of(opt, skip=("value_layout",)),
        "variants": variants, "default_variant": default_variant_id(spec, variants),
        "max_lengths": list(max_lengths), "prefill_chunks": list(chunks), "blocks_per_graph": list(blocks_per_graph), "prefill_blocks_per_graph": [1],
        "graphs": graphs,
        "chain": {
            "description": "HEAD = attention half of layer 0; BLOCK i (i = 0 .. N-2) = feed-forward half of layer i + attention half of layer i + 1, the graph of its KIND (plan.graphs[..].blocks[kind]); "
                           "TAIL = feed-forward half of layer N-1 + final norm; lm_head. The kind of layer i is model.json layer_types[i].",
            "num_layers": spec.num_layers, "kinds": [spec.layer_kind(i) for i in range(spec.num_layers)],
        },
        "per_layer_type_inputs": {
            "description": "full attention layers: rope_cos / rope_sin [1,1,S,head_dim] / attention_mask (partial rotary: the head dims are permuted at packing time, see model.json rope + pack_qwen35.py)",
            "inputs": ["rope_cos", "rope_sin", "attention_mask"],
        },
        "state": {
            "description": "linear attention (Gated DeltaNet) layers carry a state through the graphs instead of a KV cache: conv_state [1,3,conv_channels] and recurrent_state [1,v_heads,k_dim,v_dim] (float16) are "
                           "inputs of the layer's attention half and come back as new_conv_state / new_recurrent_state (the runtime swaps a state tensor with its spare); zero at the start of a prompt. "
                           "Prefill graphs (S > 1) take two controls: valid_mask [1,1,S,1] (0 for the pad rows of the left-padded last chunk: beta and g are zeroed, the pad rows do nothing to the state) and "
                           "conv_perm [1,S+3,S+3] (a permutation matrix applied to [conv_state rows | chunk rows]: the pad rows move in front of the state rows; the identity for a full chunk). "
                           "protocol.linear_prefill_controls() builds both.",
            "conv_channels": dims.get("conv_width"), "v_heads": dims.get("v_heads"), "k_dim": dims.get("k_dim"), "v_dim": dims.get("v_dim"),
            "layers": [i for i in range(spec.num_layers) if spec.layer_types[i] == "linear_attention"],
        },
        "kv_protocols": kv_protocols_doc("for the full attention layers only (a Gated DeltaNet layer has no KV cache: its state protocol is the same in every style; the pad rows of a chunk "
                                         "(in front of the last chunk, or of the whole prompt with tensorScatter) are no-ops of the recurrence and skipped by the conv state).", opt),
        "prefill_planning": "several chunk sizes: protocol plan_prefill() picks the chunk sequence of a prompt with the lowest sum of (fixed tokens + size); fixed tokens default 200",
        "logits": {"padded_vocab": spec.vocab_padded, "vocab": spec.vocab, "note": "argmax / sampling over the first `vocab` entries only"},
    }
    if any(k > 1 for k in blocks_per_graph):
        plan["chain"]["block_groups"] = {
            "description": "decode only: graphs.<variant>.decode.<max length>.block_groups[K] = the N - 1 BLOCKs cut into runs of K ([{first_block, blocks, key, graph}], the last run may be shorter), one "
                           "graph per distinct sequence of kinds (key: the kinds joined by '-', l / f = linear / full attention). A group graph takes residual + attention_output of its first block and returns "
                           "next_residual + next_attention_output of its last block. Block j (BLOCK first_block + j) has the prefix b<j>_: the weights of the feed-forward half of layer first_block + j and of the "
                           "attention half of layer first_block + j + 1 and its state: b<j>_conv_state / b<j>_recurrent_state (linear attention), b<j>_past_key / _past_value / _staging_key / _staging_value "
                           "(full attention). Outputs b<j>_new_conv_state / b<j>_new_recurrent_state / b<j>_updated_key / b<j>_updated_value = the spare tensors, to be swapped in. rope_cos / rope_sin / "
                           "attention_mask / staging_rows_to_keep / staging_row_selector are shared by the full attention blocks. Prefill has no groups (prefill_blocks_per_graph = [1]).",
            "kind_codes": {code: kind for kind, code in Q.KIND_CODES.items()}}
    return plan


def write_vision_graphs(spec: arch.ModelSpec, out: Path, grids, weights: str, compute_type: str) -> dict:
    """The image tower graphs of every grid preset (graphs/vision/<grid>_head|block|merger.json; independent of the text variants) -> plan.json `vision`."""
    gdir = out / "graphs" / "vision"
    gdir.mkdir(parents=True, exist_ok=True)

    def emit(graph) -> str:
        check_tensor_limit(graph)
        serialize.dump(graph, gdir / f"{graph.name}.json")
        return f"graphs/vision/{graph.name}.json"

    presets = []
    for grid in grids:
        V.check_grid(grid, spec.vision["merge_size"])
        g = V.grid_name(grid)
        graphs = {"head": emit(QV.build_head_graph(spec, grid, weights, compute_type, name=f"{g}_head")), "block": emit(QV.build_block_graph(spec, grid, weights, compute_type, name=f"{g}_block")),
                  "merger": emit(QV.build_merger_graph(spec, grid, weights, compute_type, name=f"{g}_merger"))}
        patches = grid[0] * grid[1]
        presets.append({"grid": list(grid), "patches": patches, "tokens": patches // spec.vision["merge_size"] ** 2, "graphs": graphs})
    return {
        "description": "the image tower in the NPUW-style split, one set of graphs per grid preset (grid = patches in height x width): HEAD (patches [N, patch_vector] -> hidden_states [1,N,hidden]: patch matmul + bias + the "
                       "position embedding of the grid), BLOCK x depth (ONE graph, weights bound per layer: hidden_states -> next_hidden_states), MERGER (hidden_states -> image_embeds [1,N/4,out_hidden]). "
                       "Patches are in merge-block order and in the (channel, temporal, kh, kw) order of the Conv3d kernel (protocol patchify). The external constants pos_embed (HEAD) and rope_cos / rope_sin "
                       "(BLOCK) are the tensors of the manifest file with role vision_grid and this grid; the weights are the manifest files vision_head / vision_block (layer i) / vision_merger.",
        "weights": weights, "compute_type": compute_type, "depth": spec.vision["depth"], "image_token_id": spec.vision["image_token_id"],
        "tensors": {"head": [n for n, _, _ in QV.head_weight_specs(spec, weights)], "block": [n for n, _, _ in QV.block_weight_specs(spec, weights)],
                    "merger": [n for n, _, _ in QV.merger_weight_specs(spec, weights)], "tables": list(QV.TABLES)},
        "presets": presets,
    }


def resolve_blocks_per_graph(spec: arch.ModelSpec, blocks_per_graph) -> tuple:
    """--blocks-per-graph not given: the single blocks and the recommended group size of the model family (so that the package contains the graphs the runtime defaults to)."""
    if blocks_per_graph is not None:
        return _sequence(blocks_per_graph)
    k = int(arch.recommended_session(spec).get("blocks_per_graph", 1))
    return (1, k) if k > 1 else (1,)


def default_chunks(spec: arch.ModelSpec, max_lengths, sliding_cache: str = "full") -> tuple:
    """The prefill chunk sizes of a build that names none: the family's recommended set that fits the smallest max length (the short suffix of a later chat turn runs the small chunk), else 64.
    A window cache keeps 64: its ring is window + the largest chunk rows."""
    rec = [int(c) for c in arch.recommended_session(spec).get("prefill_chunks", [])] if sliding_cache != "window" else []
    fit = sorted({c for c in rec if c < min(max_lengths)})
    return tuple(fit) if fit else (64,)


def recommended_for(spec: arch.ModelSpec, plan: dict) -> dict:
    """plan.recommended: the family's recommendation, restricted to what this package contains (a group size that was not built falls back to 1)."""
    rec = arch.recommended_session(spec)
    built = set(plan.get("blocks_per_graph", [1]))
    k = int(rec.get("blocks_per_graph", 1))
    out = {"blocks_per_graph": k if k in built else 1, "prefill_blocks_per_graph": int(rec.get("prefill_blocks_per_graph", 1)) if int(rec.get("prefill_blocks_per_graph", 1)) in set(plan.get("prefill_blocks_per_graph", [1])) else 1}
    chunks = [int(c) for c in rec.get("prefill_chunks", []) if int(c) in set(plan.get("prefill_chunks", []))]   # the prefill chunk sizes of the family's choice that the package has (none of them: the runtime picks the smallest)
    if chunks:
        out["prefill_chunks"] = chunks
    styles = {v["kv_style"] for v in plan.get("variants", [])}   # the KV protocol the family runs best with (when the package has a variant of it): the runtime's default variant
    if rec.get("kv_style") in styles:
        out["kv_style"] = rec["kv_style"]
    if rec.get("sampling"):   # the sampling parameters of the model card (greedy decoding of these models falls into repetition loops): the runtime uses them when the caller does not choose
        out["sampling"] = dict(rec["sampling"])
    return out


def _graphs_and_plan(spec: arch.ModelSpec, opt: D.GraphOptions, out: Path, variants, max_lengths, chunks, blocks_per_graph, prefill_blocks_per_graph, vision: Optional[dict] = None,
                     spec_verify_rows=()):
    """vision: {"weights", "grids", "compute_type"} of the image tower to write graphs for (the spec has a `vision` entry), else None. spec_verify_rows: the row counts of the verify graphs of speculative
    decoding (plan.speculative), () = none."""
    graphs, plan = _graphs_and_plan_core(spec, opt, out, variants, max_lengths, chunks, blocks_per_graph, prefill_blocks_per_graph, spec_verify_rows)
    plan["recommended"] = recommended_for(spec, plan)
    if vision:
        plan["vision"] = write_vision_graphs(spec, out, vision["grids"], vision["weights"], vision["compute_type"])
    return graphs, plan


def check_spec_verify(spec: arch.ModelSpec, opt: D.GraphOptions, variants, max_lengths, verify_rows) -> tuple:
    """The verify row counts of a build (sorted, unique), or an error when this model / these variants cannot have them: the Qwen3-like family (Qwen3, Aion), Gemma 4 and Qwen3.5 with a staged variant whose staging
    buffer has at least as many rows as the largest verify pass; sliding window caches are not supported (yet)."""
    rows = tuple(sorted({int(r) for r in verify_rows}))
    if not rows:
        return ()
    if min(rows) < 2:
        raise ValueError("verify graphs need at least 2 rows (the last token + one draft token)")
    if opt.sliding_cache == "window":
        raise ValueError("speculative decoding verify graphs are not available with sliding window caches")
    if not verify_variants(variants, rows):
        raise ValueError(f"no staged variant has staging_rows >= {max(rows)}: the verify pass of {max(rows)} rows must fit into the staging buffer")
    if max(rows) >= min(max_lengths):
        raise ValueError(f"verify rows {max(rows)} do not fit the smallest max length {min(max_lengths)}")
    return rows


def speculative_doc(verify_rows, variants, per_kind: bool = False, linear_core: Optional[dict] = None) -> dict:
    """plan.speculative: what the package has for speculative decoding (docs/models/speculative-decoding.md). Not enabled by plan.recommended: the caller (page option) switches it on. `per_kind` (Gemma 4, Qwen3.5): the
    verify graphs have `blocks` (attention kind -> graph) instead of `block` / `block_groups`. `linear_core` (Qwen3.5): rows -> the recurrence of the Gated DeltaNet verify blocks of that many rows; adds the two
    controls of the linear blocks, which the runtime builds for every pass."""
    graphs = "head / blocks (attention kind -> graph, as in decode) / tail with ALL rows / lm_head of `rows` rows" if per_kind else "head / block / tail with ALL rows / lm_head of `rows` rows / block_groups"
    doc = {
        "description": "speculative decoding by prompt lookup: after each accepted token the runtime looks for the last n tokens earlier in prompt + answer and proposes the tokens that followed as a draft; one VERIFY "
                       f"pass over [last token, draft tokens] (graphs.<variant>.verify.<max length>.<rows>: {graphs}) gives the logits of every "
                       "position. Staged KV only: the main cache is read-only, the rows are written into the staging buffer (staging_row_selector [R, rows], rows beyond the real ones write nothing), mask "
                       "[rows, cache rows + R] with a causal part inside the staging rows (protocol.verify_masks / verify_selectors); rejected rows stay in the staging buffer, hidden by the mask until overwritten.",
        "method": "lookup", "verify_rows": list(verify_rows), "variants": list(variants),
    }
    if linear_core is not None:
        doc["description"] += (" Qwen3.5: the states of the Gated DeltaNet layers are the states after ALL rows of a pass and cannot be rolled back, so a pass reads the states from the current state tensors and writes them into the "
                               "spare ones (swapped in by the commit); when only n of the rows fed are accepted the SAME pass is run again with the first n rows valid (controls valid_mask / conv_select of the linear blocks), then swapped. "
                               "The re-run is skipped when all rows fed are accepted. The full attention layers write the same staging rows again.")
        doc["linear_core"] = {str(rows): linear_core[rows] for rows in verify_rows}
        doc["controls"] = {
            "valid_mask": {"shape": [1, 1, "rows", 1], "dtype": "float16", "description": "1 for the first k rows of the pass (the rows that are fed), 0 for the others: beta and g of the recurrence are multiplied by it, a 0 row does nothing to the recurrent state"},
            "conv_select": {"shape": [1, 3, "rows + 3", 1], "dtype": "float16", "description": "one-hot: element [0, j, k + j, 0] = 1 for j = 0..2 picks the new conv state out of [3 state rows | rows of the pass] (k = valid rows; all rows: the last three)"}}
    return doc


def _graphs_and_plan_core(spec: arch.ModelSpec, opt: D.GraphOptions, out: Path, variants, max_lengths, chunks, blocks_per_graph, prefill_blocks_per_graph, spec_verify_rows=()):
    opt = resolve_sliding_cache(spec, opt, variants, chunks, prefill_blocks_per_graph)   # the ring size of a window package
    spec_verify_rows = check_spec_verify(spec, opt, variants, max_lengths, spec_verify_rows)
    if spec.builder == "qwen35":
        if any(k > 1 for k in prefill_blocks_per_graph):
            raise ValueError("block groups of Qwen3.5 packages are for decode only: prefill blocks per graph must be 1")
        graphs = write_graphs_qwen35(spec, opt, out, variants, max_lengths, chunks, blocks_per_graph, spec_verify_rows)
        plan = build_plan_qwen35(spec, opt, variants, graphs, max_lengths, chunks, blocks_per_graph)
        if spec_verify_rows:
            plan["speculative"] = speculative_doc(spec_verify_rows, verify_variants(variants, spec_verify_rows), per_kind=True, linear_core={C: Q.verify_linear_core(C) for C in spec_verify_rows})
        return graphs, plan
    if spec.builder == "gemma4":
        if any(k > 1 for k in prefill_blocks_per_graph):
            raise ValueError("block groups of Gemma 4 packages are for decode only: prefill blocks per graph must be 1 (prefill grouping gave no TTFT gain)")
        graphs = write_graphs_gemma4(spec, opt, out, variants, max_lengths, chunks, blocks_per_graph, spec_verify_rows)
        plan = build_plan_gemma4(spec, opt, variants, graphs, max_lengths, chunks, blocks_per_graph)
        if spec_verify_rows:
            plan["speculative"] = speculative_doc(spec_verify_rows, verify_variants(variants, spec_verify_rows), per_kind=True)
        return graphs, plan
    if opt.sliding_cache == "window":
        graphs = write_graphs_windowed(spec, opt, out, variants, max_lengths, chunks, blocks_per_graph)
        return graphs, build_plan(spec, opt, variants, graphs, max_lengths, chunks, blocks_per_graph, prefill_blocks_per_graph)
    graphs = write_graphs(spec, opt, out, variants, max_lengths, chunks, blocks_per_graph, prefill_blocks_per_graph, spec_verify_rows)
    plan = build_plan(spec, opt, variants, graphs, max_lengths, chunks, blocks_per_graph, prefill_blocks_per_graph)
    if spec_verify_rows:
        plan["speculative"] = speculative_doc(spec_verify_rows, verify_variants(variants, spec_verify_rows))
    return graphs, plan


def build_plan(spec: arch.ModelSpec, opt: D.GraphOptions, variants, graphs: dict, max_lengths, chunks, blocks_per_graph, prefill_blocks_per_graph=(1,)) -> dict:
    dims = spec.decoder_dims()
    return {
        "format": "m2w-plan", "version": 0, "target": TARGET,
        "weights": {
            "description": "tensor names of the weights manifest, by the half of the layer they feed (a graph input with such a name is bound to that tensor of the layer)",
            "attention": [n for n, _, _ in D.attention_weight_specs(dims, opt)],
            "ffn": [n for n, _, _ in D.feed_forward_weight_specs(dims, opt)],
            "final_norm": ["final_norm_gamma"],
            "embedding": [n for n, _, _ in D.lm_head_weight_specs(dims, opt)],
        },
        "profile": profile_of(opt),
        "variants": variants, "default_variant": default_variant_id(spec, variants),
        "block_group_controls": "per_block" if len(set(spec.layer_types)) > 1 else "shared",
        "max_lengths": list(max_lengths), "prefill_chunks": list(chunks), "blocks_per_graph": list(blocks_per_graph), "prefill_blocks_per_graph": list(prefill_blocks_per_graph),
        "graphs": graphs,
        "chain": {
            "description": "HEAD = attention half of layer 0; BLOCK i (i = 0 .. N-2) = feed-forward half of layer i + attention half of layer i+1; TAIL = feed-forward half of layer N-1 "
                           "+ final norm; lm_head. Per layer the runtime binds the weights of the 'attention_weights' layer and the 'ffn_weights' layer from the weights manifest.",
            "num_layers": spec.num_layers,
            "head": {"attention_layer": 0}, "block": {"ffn_layer": "i", "attention_layer": "i+1"}, "tail": {"ffn_layer": "N-1"},
        },
        "per_layer_type_inputs": {
            "description": "rope_cos / rope_sin / attention_mask of an attention half are bound with the tables of the layer type of ITS layer (see model.json: layer_types, rope, sliding_window)",
            "inputs": ["rope_cos", "rope_sin", "attention_mask"],
        },
        "kv_protocols": {
            "description": "how the KV cache is written and attended, by the kv_style of a variant (cache rows P = max_length - 1; row j holds position j; protocol.py / protocol.ts)",
            "staged": "prefill: chunks of the chunk size, the last chunk is left-padded, one-hot row selectors write the real rows; decode: the new row goes into a staging buffer "
                      "(staging_rows rows), attention reads concat(main cache, staging), the flush graph moves the staging rows into the main cache every staging_rows steps",
            **_window_note(opt),
            "onehot": "prefill as staged; decode: the graph writes the new row into the main cache with one-hot selectors (rows_to_keep / row_selector), attention reads concat(cache, new row)",
            "scatterND": "prefill and decode: scatterND(cache, kv_indices, new rows) with the (0, head, cache row) of every new row, attention reads the updated cache; the pad rows of the "
                         "left-padded last chunk are parked behind the real rows",
            "tensorScatter": "prefill and decode: tensorScatter(cache, new rows, kv_write_index, axis 2), attention reads the updated cache; every chunk is full, the prompt padding is in FRONT "
                             "of the prompt (cache rows 0..pad-1)",
        },
        "prefill_planning": "several chunk sizes: protocol plan_prefill() picks the chunk sequence of a prompt with the lowest sum of (fixed tokens + size); fixed tokens default 200",
        "logits": {"padded_vocab": spec.vocab_padded, "vocab": spec.vocab, "note": "argmax / sampling over the first `vocab` entries only"},
    }


def _write_index(out: Path, spec: arch.ModelSpec, source_name: str, plan: dict, manifest: dict, chat_file, tokenizer_files) -> dict:
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in ("m2w.json", "verification.json"))   # verification.json is the output of `m2w verify`, not part of the package
    index = {
        "format": PACKAGE_FORMAT, "version": PACKAGE_VERSION, "compiler": f"m2w {__version__}", "target": TARGET, "source": source_name,
        "model": "model.json", "plan": "plan.json", "chat_format": chat_file, "weights_manifest": "weights/manifest.json",
        "tokenizer": [f"tokenizer/{n}" for n in tokenizer_files],
        "requires": {"webnn": {"ops": ["dequantizeLinear", "gemm", "matmul", "softmax", "concat", "slice", "expand", "reduceMean", "transpose", "reshape", "cast"]
                               + (["tensorScatter"] if any(v["kv_style"] == "tensorScatter" for v in plan["variants"]) else [])
                               + (["scatterND"] if any(v["kv_style"] == "scatterND" for v in plan["variants"]) else [])
                               + (["tanh"] if plan.get("architecture_kind") == "gemma4" or "vision" in plan else [])
                               + (["clamp"] if "vision" in plan else [])
                               + (["exp", "softplus", "reduceSum"] if plan.get("architecture_kind") == "qwen35" else []),
                               "dataTypes": ["float16", "float32", "int4", "uint8"] + (["int8"] if "vision" in plan else []), "inputs_may_be_int4": True}},
        "files": [{"path": p.relative_to(out).as_posix(), "bytes": p.stat().st_size, "sha256": _sha256(p)} for p in files],
        "summary": {"layers": spec.num_layers, "max_lengths": plan["max_lengths"], "prefill_chunks": plan["prefill_chunks"], "variants": [v["id"] for v in plan["variants"]],
                    "weights_bytes": sum(f["bytes"] for f in manifest["files"])},
    }
    (out / "m2w.json").write_text(json.dumps(index, indent=1), encoding="utf-8", newline="\n")
    return index


def _add_end_of_turn_token(out: Path, spec: arch.ModelSpec) -> bool:
    """Adds the token that ends an assistant turn of the chat format to the eos tokens of the spec (True when it was missing)."""
    try:
        fmt = json.loads((out / "chat_format.json").read_text(encoding="utf-8"))
        token = chat_format.end_of_turn_token_id(fmt, json.loads((out / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return False
    if token is None or token in spec.eos_token_ids:
        return False
    spec.eos_token_ids = [token, *spec.eos_token_ids]
    return True


def refresh_stop_tokens(package_dir, progress: Callable[[str], None] = print) -> bool:
    """Adds the end-of-turn token of the chat format to the eos tokens of an existing package (compiled before this was done: it stopped only at <|endoftext|>); model.json and the file index are rewritten."""
    out = Path(package_dir)
    spec = arch.ModelSpec.from_dict(json.loads((out / "model.json").read_text(encoding="utf-8")))
    if not _add_end_of_turn_token(out, spec):
        return False
    (out / "model.json").write_text(json.dumps(spec.to_dict(), indent=1), encoding="utf-8", newline="\n")
    index_old = json.loads((out / "m2w.json").read_text(encoding="utf-8"))
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "weights" / "manifest.json").read_text(encoding="utf-8"))
    _write_index(out, spec, index_old.get("source", ""), plan, manifest, index_old.get("chat_format"), [Path(f).name for f in index_old.get("tokenizer", [])])
    progress(f"{out.name}: eos tokens {spec.eos_token_ids}")
    return True


def _bos_token(source: Path) -> str:
    """The text of the BOS token from tokenizer_config.json ('' when there is none): templates of models like Gemma start with it."""
    try:
        token = json.loads((source / "tokenizer_config.json").read_text(encoding="utf-8")).get("bos_token")
    except (OSError, ValueError):
        return ""
    return token.get("content", "") if isinstance(token, dict) else token or ""


def _check_lengths(spec: arch.ModelSpec, max_lengths, progress) -> None:
    for L in max_lengths:
        if L % 64:
            progress(f"warning: max length {L} is not a multiple of 64 (the NPU compiler returned NaN for some attention lengths that are not)")
        if L > spec.max_position_embeddings:
            raise ValueError(f"max length {L} exceeds the model's max_position_embeddings {spec.max_position_embeddings}")


def _load_preprocessor(source: Path) -> Optional[dict]:
    path = source / "preprocessor_config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _vision_options(spec: arch.ModelSpec, weights: str, grids, compute_type: str) -> Optional[dict]:
    if not spec.vision:
        return None
    if weights not in QV.WEIGHT_FORMATS:
        raise ValueError(f"unknown vision weight format '{weights}' ({' | '.join(QV.WEIGHT_FORMATS)})")
    return {"weights": weights, "grids": [tuple(g) for g in (grids or V.DEFAULT_GRIDS)], "compute_type": compute_type}


def compile_model(model: str, out_dir, *, max_lengths=(1024,), chunks=None, kv_styles=("staged",), staging_rows=(64,), compute_types=("float32",), blocks_per_graph=None,
                  prefill_blocks_per_graph=(1,), merge_projections: bool = True, lm_head_format: str = "int8-sym", search: bool = True, workers: int = 4,
                  endpoint: Optional[str] = None, cache_dir=None, progress: Callable[[str], None] = print, vision: bool = True, vision_weights: str = "int8g128",
                  vision_grids=None, vision_compute_type: str = "float32", sliding_cache: str = "full", spec_verify_rows=()) -> Path:
    """Graph variants = kv_styles x staging_rows (staged only) x compute_types; the first one is the default variant. Weights are shared by all variants.
    `chunks` (prefill chunk sizes): not given = the family's recommended set (default_chunks: 64 + 256 for Qwen3 / Aion / Gemma 4, 64 + 128 for Qwen3.5), so plan.recommended.prefill_chunks is in the package.
    `sliding_cache` "window": the sliding-attention layers keep a ring of window + chunk rows instead of the whole max length (staged protocol only; see the design note).
    A Qwen3.5 checkpoint with a vision tower gets the image tower too (images only): `vision_weights` int8 | int8g128 | int4 | float16, `vision_grids` the (grid_h, grid_w) presets in patches
    (default vision.DEFAULT_GRIDS), `vision_compute_type` of its graphs; vision=False leaves it out.
    `spec_verify_rows` (e.g. (4, 8)): also the verify graphs of speculative decoding for the staged variants (plan.speculative; Qwen3-like models, Gemma 4 and Qwen3.5; not with window caches)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for owned in ("graphs", "weights", "tokenizer"):   # directories the compiler owns: files of an earlier compile (another format, fewer layers ...) must not linger in the package
        shutil.rmtree(out / owned, ignore_errors=True)
    source = hub.resolve_model(model, cache_dir=cache_dir, endpoint=endpoint, progress=progress)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    generation_config = json.loads((source / "generation_config.json").read_text(encoding="utf-8")) if (source / "generation_config.json").exists() else {}
    spec = arch.spec_from_config(config, generation_config, _load_preprocessor(source))
    if not vision:
        spec.vision = {}
    vision_opt = _vision_options(spec, vision_weights, vision_grids, vision_compute_type)
    blocks_per_graph = resolve_blocks_per_graph(spec, blocks_per_graph)
    _check_lengths(spec, max_lengths, progress)
    chunks = tuple(chunks) if chunks else default_chunks(spec, max_lengths, sliding_cache)
    if spec.builder == "gemma4" and any(k > 1 for k in prefill_blocks_per_graph):   # before the (long) quantization
        raise ValueError("block groups of Gemma 4 packages are for decode only: prefill blocks per graph must be 1")
    hybrid = spec.builder in ("gemma4", "qwen35")
    opt = D.GraphOptions(merge_projections=merge_projections or hybrid, lm_head_format="int8-sym" if hybrid else lm_head_format, sliding_cache=sliding_cache)
    variants = expand_variants(kv_styles, staging_rows, compute_types, natural_values=hybrid)
    progress(f"{spec.architecture}: {spec.num_layers} layers, hidden {spec.hidden}, {spec.num_heads}/{spec.num_kv_heads} heads, vocab {spec.vocab} (padded {spec.vocab_padded}), "
             f"layer types {sorted(set(spec.layer_types))}")

    store = TensorStore.open(source)
    packer = {"gemma4": pack_gemma4, "qwen35": pack_qwen35}.get(spec.builder, pack)
    manifest = packer.pack_model(spec, store, out / "weights", opt, grid=pack.DEFAULT_GRID if search else None, workers=workers, progress=progress,
                                 **({"vision": {"weights": vision_opt["weights"], "grids": vision_opt["grids"]}} if vision_opt else {}))
    check_spec_verify(spec, opt, variants, max_lengths, spec_verify_rows)   # before the (long) quantization
    graphs, plan = _graphs_and_plan(spec, opt, out, variants, max_lengths, chunks, blocks_per_graph, prefill_blocks_per_graph, vision_opt, spec_verify_rows)
    (out / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8", newline="\n")

    chat_file = None
    try:
        fmt = chat_format.derive_chat_format(chat_format.load_template(source), spec.chat_template_kwargs, _bos_token(source))
        (out / "chat_format.json").write_text(json.dumps(fmt, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
        chat_file = "chat_format.json"
    except (chat_format.ChatTemplateError, OSError, KeyError) as e:
        progress(f"warning: no chat format derived ({e}); the runtime can only complete raw text")
    (out / "tokenizer").mkdir(exist_ok=True)
    tokenizer_files = [n for n in TOKENIZER_FILES if (source / n).exists() and not shutil.copy2(source / n, out / "tokenizer" / n)]
    _add_end_of_turn_token(out, spec)
    (out / "model.json").write_text(json.dumps(spec.to_dict(), indent=1), encoding="utf-8", newline="\n")

    source_name = Path(model).name if Path(model).is_dir() else model   # a local folder is recorded by its name, never by its absolute path
    if "/" not in source_name and source_name.count("--") == 1:
        source_name = source_name.replace("--", "/")   # the folder of the Hugging Face cache (org--name) is the model id org/name
    index = _write_index(out, spec, source_name, plan, manifest, chat_file, tokenizer_files)
    progress(f"wrote {out} ({index['summary']['weights_bytes'] / 2**20:.0f} MB of weights, {len(index['files'])} files, variants: {', '.join(index['summary']['variants'])})")
    return out


def rebuild_graphs(package_dir, *, max_lengths=None, chunks=None, kv_styles=None, staging_rows=None, compute_types=None, blocks_per_graph=None,
                   prefill_blocks_per_graph=None, sliding_cache: Optional[str] = None, spec_verify_rows=None, progress: Callable[[str], None] = print) -> Path:
    """Rewrite graphs/, plan.json and the file index of an existing package with other graph variants; the weights, tokenizer and model.json stay (no quantization).
    Whatever is not given stays as the package has it: max_lengths, chunks, the KV styles / staging rows / compute types of its variants, the block groups, the sliding cache (full | window), the verify
    graphs of speculative decoding (`spec_verify_rows`: the row counts to write, () = none)."""
    out = Path(package_dir)
    old = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    index_old = json.loads((out / "m2w.json").read_text(encoding="utf-8"))
    spec = arch.ModelSpec.from_dict(json.loads((out / "model.json").read_text(encoding="utf-8")))
    manifest = json.loads((out / "weights" / "manifest.json").read_text(encoding="utf-8"))
    chunks_given = bool(chunks)
    max_lengths, chunks = tuple(max_lengths or old["max_lengths"]), tuple(chunks or old["prefill_chunks"])
    blocks_per_graph = tuple(blocks_per_graph) if blocks_per_graph is not None else tuple(old.get("blocks_per_graph", [1]))   # not given: keep the groups the package has
    prefill_blocks_per_graph = tuple(prefill_blocks_per_graph) if prefill_blocks_per_graph is not None else tuple(old.get("prefill_blocks_per_graph", [1]))
    unique = lambda values: tuple(dict.fromkeys(values))   # noqa: E731  (in order)
    kv_styles = tuple(kv_styles) if kv_styles is not None else unique(v["kv_style"] for v in old["variants"])   # not given: the variants the package has
    staging_rows = tuple(staging_rows) if staging_rows is not None else unique(v["staging_rows"] for v in old["variants"] if "staging_rows" in v) or (64,)
    compute_types = tuple(compute_types) if compute_types is not None else unique(v["compute_type"] for v in old["variants"])
    _check_lengths(spec, max_lengths, progress)
    opt = D.GraphOptions(**{k: v for k, v in old["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    if sliding_cache:
        opt = D.with_options(opt, sliding_cache=sliding_cache)
    variants = expand_variants(kv_styles, staging_rows, compute_types, natural_values=spec.builder in ("gemma4", "qwen35"))
    shutil.rmtree(out / "graphs", ignore_errors=True)
    old_vision = old.get("vision")   # the image tower graphs of the package are rewritten too (same weights format and grids; the compute type is kept)
    vision_opt = {"weights": old_vision["weights"], "grids": [tuple(p["grid"]) for p in old_vision["presets"]], "compute_type": old_vision["compute_type"]} if old_vision and spec.vision else None
    verify_rows = tuple(spec_verify_rows) if spec_verify_rows is not None else tuple((old.get("speculative") or {}).get("verify_rows", ()))   # not given: the verify graphs the package has
    graphs, plan = _graphs_and_plan(spec, opt, out, variants, max_lengths, chunks, blocks_per_graph, prefill_blocks_per_graph, vision_opt, verify_rows)
    (out / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8", newline="\n")
    tokenizer_files = [Path(f).name for f in index_old.get("tokenizer", [])]
    index = _write_index(out, spec, index_old.get("source", ""), plan, manifest, index_old.get("chat_format"), tokenizer_files)
    progress(f"rewrote the graphs of {out}: variants {', '.join(index['summary']['variants'])}")
    missing = [c for c in default_chunks(spec, max_lengths, plan["profile"].get("sliding_cache", "full")) if c not in chunks]
    if not chunks_given and missing:   # the chunks of the package are kept; the family's recommended set needs these too
        progress(f"note: the package has no prefill chunk {', '.join(map(str, missing))} that the family recommends (plan.recommended.prefill_chunks): add them with --chunk {' '.join(map(str, sorted(set(chunks) | set(missing))))}")
    return out


def add_vision(package_dir, model: str, *, vision_weights: str = "int8g128", vision_grids=None, vision_compute_type: str = "float32", search: bool = True, workers: int = 4,
               endpoint: Optional[str] = None, cache_dir=None, progress: Callable[[str], None] = print) -> Path:
    """Add the image tower of the source checkpoint to an existing Qwen3.5 package (compiled without it, or with other options): vision weights + grid tables are packed, vision graphs and the plan are
    written, model.json / manifest / m2w.json are updated. The text weights and graphs stay (no text quantization)."""
    out = Path(package_dir)
    spec = arch.ModelSpec.from_dict(json.loads((out / "model.json").read_text(encoding="utf-8")))
    if spec.builder != "qwen35":
        raise ValueError("only Qwen3.5 packages have an image tower")
    source = hub.resolve_model(model, cache_dir=cache_dir, endpoint=endpoint, progress=progress)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    fresh = arch.spec_from_config(config, None, _load_preprocessor(source))
    if not fresh.vision:
        raise ValueError(f"{model} has no vision tower")
    spec.vision, spec.mrope, spec.tensors = fresh.vision, fresh.mrope, {**spec.tensors, "vision": fresh.tensors["vision"]}
    vision_opt = _vision_options(spec, vision_weights, vision_grids, vision_compute_type)
    manifest = json.loads((out / "weights" / "manifest.json").read_text(encoding="utf-8"))
    for entry in [f for f in manifest["files"] if f["role"].startswith("vision_")]:
        (out / "weights" / entry["file"]).unlink(missing_ok=True)
    manifest["files"] = [f for f in manifest["files"] if not f["role"].startswith("vision_")]
    manifest["files"] += pack_qwen35.pack_vision(spec, TensorStore.open(source), out / "weights", vision_opt["weights"], vision_opt["grids"], pack.DEFAULT_GRID if search else None, workers, progress)
    manifest["quant"]["vision"] = pack_qwen35.vision_quant_entry(vision_opt["weights"])
    (out / "weights" / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    shutil.rmtree(out / "graphs" / "vision", ignore_errors=True)
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    plan["vision"] = write_vision_graphs(spec, out, vision_opt["grids"], vision_opt["weights"], vision_opt["compute_type"])
    (out / "model.json").write_text(json.dumps(spec.to_dict(), indent=1), encoding="utf-8", newline="\n")
    (out / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8", newline="\n")
    index_old = json.loads((out / "m2w.json").read_text(encoding="utf-8"))
    index = _write_index(out, spec, index_old.get("source", ""), plan, manifest, index_old.get("chat_format"), [Path(f).name for f in index_old.get("tokenizer", [])])
    progress(f"added the image tower to {out}: {len(plan['vision']['presets'])} grids, {vision_opt['weights']} weights ({index['summary']['weights_bytes'] / 2**20:.0f} MB of weights in total)")
    return out


def refresh_vision_spec(package_dir, model: str, *, endpoint: Optional[str] = None, cache_dir=None, progress: Callable[[str], None] = print) -> bool:
    """Adds what video input needs to the vision entry of model.json of an existing Qwen3.5 package (compiled before video input: video_token_id, video_prompt; read from the source model's
    config.json, no weight is touched); model.json and the file index are rewritten. False when the package has them already."""
    out = Path(package_dir)
    spec = arch.ModelSpec.from_dict(json.loads((out / "model.json").read_text(encoding="utf-8")))
    if spec.builder != "qwen35" or not spec.vision:
        raise ValueError("only a Qwen3.5 package with an image tower has a vision entry to refresh")
    source = hub.resolve_model(model, cache_dir=cache_dir, endpoint=endpoint, weights=False)
    fresh = arch.spec_from_config(json.loads((source / "config.json").read_text(encoding="utf-8")), None, _load_preprocessor(source))
    added = {k: fresh.vision[k] for k in ("video_token_id", "video_prompt") if k in fresh.vision}
    if not added:
        progress(f"nothing to add: the source config of {model} has no video_token_id / video prompt (a checkpoint without video input)")
        return False
    if all(spec.vision.get(k) == v for k, v in added.items()):
        progress(f"nothing to add: the package has video input already ({added})")
        return False
    spec.vision.update(added)
    (out / "model.json").write_text(json.dumps(spec.to_dict(), indent=1), encoding="utf-8", newline="\n")
    index_old = json.loads((out / "m2w.json").read_text(encoding="utf-8"))
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "weights" / "manifest.json").read_text(encoding="utf-8"))
    _write_index(out, spec, index_old.get("source", ""), plan, manifest, index_old.get("chat_format"), [Path(f).name for f in index_old.get("tokenizer", [])])
    progress(f"{out.name}: video input added to the vision entry ({added})")
    return True


def set_recommended(package_dir, progress: Callable[[str], None] = print) -> Path:
    """Write plan.recommended of an existing package from the family's recommendation (no graph is rebuilt) and refresh the file index."""
    out = Path(package_dir)
    spec = arch.ModelSpec.from_dict(json.loads((out / "model.json").read_text(encoding="utf-8")))
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    plan["recommended"] = recommended_for(spec, plan)
    (out / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8", newline="\n")
    index_old = json.loads((out / "m2w.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "weights" / "manifest.json").read_text(encoding="utf-8"))
    _write_index(out, spec, index_old.get("source", ""), plan, manifest, index_old.get("chat_format"), [Path(f).name for f in index_old.get("tokenizer", [])])
    progress(f"{out}: recommended {plan['recommended']} (family {spec.family}; groups in the package: {plan.get('blocks_per_graph')})")
    return out


def repack_package(package_dir, progress: Callable[[str], None] = print) -> Path:
    """Convert the weight shards of an existing package to .safetensors (no quantization) and refresh the file index m2w.json."""
    out = Path(package_dir)
    manifest = pack.repack_to_safetensors(out / "weights")
    index_old = json.loads((out / "m2w.json").read_text(encoding="utf-8"))
    spec = arch.ModelSpec.from_dict(json.loads((out / "model.json").read_text(encoding="utf-8")))
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    index = _write_index(out, spec, index_old.get("source", ""), plan, manifest, index_old.get("chat_format"), [Path(f).name for f in index_old.get("tokenizer", [])])
    progress(f"{out}: {len(manifest['files'])} weight shards are .safetensors files now ({index['summary']['weights_bytes'] / 2**20:.0f} MB)")
    return out
