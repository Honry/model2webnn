# int8 KV cache: spike and design note

> **Status (2026-12-01): shelved, not built.** The NPU micro-benchmark (`bench/raw/kvint8.html`) showed that an int8 cache with in-graph dequantization is not faster than the float16 cache at any tested cache length: the decode block got slower, the per-row cost does not follow the bytes read, and the per-head-scale variant is far slower. The option would therefore only be a memory saver at long max lengths (it halves the cache), at a cost in decode speed and with accuracy that gets worse with the prompt length. Revisit only if long max lengths on small-memory devices become a requirement. The numbers are in the git-ignored `docs/npu-local/kv-int8-spike.md`.

Status: a SPIKE. Nothing here is wired into a package or a runtime; the experiments are `python/m2w/reference/kv_quant.py` (the quantizer), `python/tools/kv_quant_study_fast.py` /
`kv_quant_study.py` (accuracy on the CPU reference), `python/tools/kv_bytes_by_family.py` (bytes), and the micro-benchmark `bench/raw/kvint8.html` (one decode block with an int8 main cache, graphs from
`python/tools/kv_int8_bench_graphs.py`, built by `build_block_graph(..., kv_int8=...)`, default graphs unchanged). Measured numbers are not kept in tracked files (the CPU accuracy tables and the device
results go to `docs/npu-local/`).

## What it would buy

The KV cache is stored as float16 today: `K + V` of a row = `2 x kv_heads x head_dim x 2` bytes per layer that has its own cache. int8 with a float16 scale per token and head halves that (plus
`2 x kv_heads x 2` bytes of scale per row and layer: 1.6 % for head_dim 128, 0.8 % for 256).

| family | layers with a growing cache | float16 K+V per row (all layers) | stored at L = 4096 (f16 -> int8) | at L = 16384 (f16 -> int8) | bytes read per step vs weights, L = 4096 / 16384 |
|---|---|---|---|---|---|
| Qwen3-4B | 36 | 144 KiB | 576 -> 288 MiB | 2304 -> 1152 MiB | 21 % / 52 % of the step |
| Aion 2.3B | 28 (window 2048: sliding layers stop growing at 2048 rows) | 112 KiB | 448 -> 224 MiB (window cache: 280 -> 140) | 1792 -> 896 MiB (window cache: 616 -> 308) | 25 % (window 18 %) / 58 % (window 32 %) |
| Gemma 4 E4B | 24 own caches (20 sliding head_dim 256, 4 full head_dim 512, 2 KV heads); 18 layers share | 56 KiB | 224 -> 112 MiB (window cache: 84 -> 42) | 896 -> 448 MiB (window cache: 276 -> 138) | 13 % (window 5 %) / 38 % (window 16 %) |
| Qwen3.5-4B | 8 full-attention layers (the Gated DeltaNet layers keep a constant state) | 32 KiB | 128 -> 64 MiB | 512 -> 256 MiB | 5 % / 18 % |

(`weights` = what a decode step reads: all layer weights + the int8 lm_head table.) The KV cache is a memory question at long max lengths for Qwen3 / Aion (a 16k cache is 2.3 GiB / 1.8 GiB of
device memory on top of the weights), and a small share of the bytes of a step for Gemma 4 and Qwen3.5 at the max lengths the pages use. Whether a decode step gets faster depends on whether bytes are
the bottleneck, which is what the micro-benchmark measures.

## Accuracy: which scale granularity

The K cache is what matters (V per token costs almost nothing). The variants implementable in a static graph, measured on Qwen3-4B (tables: `docs/npu-local/kv-int8-spike.md`):

* K and V per token and head (scale tensor `[1, kv_heads, rows, 1]`, computed when the row is written): the best of the static variants, argmax of every teacher-forced step unchanged in all runs
  (Qwen3-4B 300 / 700 tokens, Aion 300 tokens); the K error grows with the context length.
* K per channel with the scale fixed after the first prefill chunk (KIVI): clearly worse here, because Qwen3 K has outlier channels / attention sinks in later chunks and decode rows that clip; a block-wise
  scale (per channel and block of rows) is better but still worse than per token; per channel with an ORACLE scale (maximum over the whole prompt, not available to a streaming prefill) is about as good as per token.
* one scale per head: a few argmax flips, worse.

Recommendation for a first implementation: per-token-per-head scales for K and V (no zero point), nothing that has to know the future of the sequence.

## Wiring (if it is built)

Only the STAGED protocol: its main cache is read-only in a decode step, so it can be int8; the newest `staging_rows` rows stay float16 in the staging buffer (exact) and are quantized when flushed.
onehot / scatterND / tensorScatter rewrite or scatter the whole cache in a decode step and would need int8 `scatterND` / `tensorScatter` plus a scale scatter: not planned.

* Plan: variants get `kv_dtype: "float16" | "int8"` (and `kv_scale: {"k": "tok", "v": "tok"}`); `plan.schema.json`; the variant id gains a suffix (`staged-r32-float32-kv8`). `plan.recommended` unchanged.
  `rebuild-graphs --kv-dtype int8` / `compile --kv-dtype` add the variants; weights are shared, only graphs change.
* Decode block: inputs `past_key` / `past_value` int8 `[1, kv_heads, P, head_dim]` and `past_key_scale` / `past_value_scale` float16 `[1, kv_heads, P, 1]`; `dequantizeLinear(past, scale[, zero point])` then the
  same attention (`concat` with the staging rows, which stay float16). The graph prototype is `Ctx.kv_int8` in `builders/decoder.py`.
* Flush graph (every `staging_rows` steps): quantizes the staging rows (`scale = reduceMax(abs(row)) / 127`, `quantizeLinear` / round + clamp + cast to int8) and merges them and their scales into the main
  cache with the same one-hot selectors (int8 -> float16 cast of the main cache, merge, cast back: integers up to 127 are exact in float16), or with `scatterND` on the int8 tensor if the NPU supports it.
* Prefill chunk graphs: the rows of the chunk attend float16 (exact) and the earlier chunks through `dequantizeLinear`; the chunk's rows are quantized as in the flush graph before they are written.
  The prefill update uses the same selectors, so KV reuse across turns is unchanged (rollback = position back; the scale rows are overwritten together with the rows). A rollback that cuts the staging
  rows still flushes first.
* Runtime (`llm.ts`, `llm-gemma4.ts`, `llm-qwen35.ts`): tensors of `dataType: 'int8'` for the main caches plus the scale tensors, in `allocateState`; `memory.ts` estimates 1 byte per element + scales;
  Gemma 4: the shared-KV layers read the producer's int8 cache and scales (the dequantize op runs per consumer layer unless a graph dequantizes once and shares it); Qwen3.5: only its 8 full-attention layers.
* Page: a "KV cache" option next to the KV protocol (`kvDtype=int8` in the URL), only offered when the package has such a variant; the memory line shows the saving.

## Open risks (what the micro-benchmark and a prototype have to answer)

1. Speed: the cost of `dequantizeLinear` on a `[1, 8, P, 128]` int8 tensor with a broadcast scale on the NPU (zero point const vs none, per-token vs per-head scale), against the halved read. The
   measured per-row slope of a decode step is far below what the bytes alone would cost (the GQA `repeat_kv` expansion and the attention math on `[1, 32, T, 128]` dominate), so int8 may save memory without
   saving time, or even lose time.
2. NPU compiler pitfalls known from the weights: zero scales are slow, `matmul + add` once returned wrong results, activation x activation dims 4 / 8 fail, attention length should be a multiple of 64;
   a `[1, kv_heads, P, 1]` tensor may be padded by the device to the tile size (its real size would be several times the nominal one).
3. In-graph quantization ops (`quantizeLinear`, `roundEven`, `clamp`, `cast` to int8) on the NPU plugin; the IR has no `quantizeLinear` yet (`ir/builder.py`, `ir-loader.ts`).
4. Accuracy outside the tested prompts: Qwen3 K outliers are handled by per-token scales, but the logit error of the K quantization GROWS with the context (700 tokens: a clearly larger error than 300, still
   the same argmax at every compared step); 4k and longer prompts were not tried and are what the memory saving is for. V per token costs about the float16 noise floor, so int8 for V only (a quarter of
   the bytes) is the conservative option. Other families (Gemma 4 K/V with 512-dim global heads, softcapping; Qwen3.5 8 full-attention layers) were not measured; Aion is almost lossless.
5. Flush cost: the main cache goes through int8 -> float16 -> int8 casts once per `staging_rows` steps, a new cost on top of today's flush.
6. Packages: the number of graphs grows by one variant set; the first build gets slower.
