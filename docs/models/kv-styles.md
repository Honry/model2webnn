# KV cache update styles and the other graph options, per model family

Every package carries graph VARIANTS: a KV style x a compute type (x staging rows for the staged style). The runtime picks one (`LoadOptions.kvStyle`, `computeType`, `stagingRows`, or `variant` by id); a caller
that does not choose gets `plan.recommended.kv_style` (from `families/*.json`, staged for all four families today), then the compute type / staging rows of `plan.default_variant`.
Design: [docs/superpowers/specs/2026-11-30-kv-styles-all-models-design.md](../superpowers/specs/2026-11-30-kv-styles-all-models-design.md). P = max length - 1 rows.

## The four styles

| style | prefill | decode | attention reads | WebNN ops |
|---|---|---|---|---|
| `staged` | a chunk is written into the main cache by one-hot selectors; the last chunk is left-padded | the new row goes into a staging buffer of R rows; a `flush` graph moves it into the main cache every R steps | main cache + chunk rows / staging buffer | matmul, mul, add |
| `onehot` | as staged | one-hot selectors write the new row into the main cache inside the graph | cache + the new row | matmul, mul, add |
| `scatterND` | `scatterND(cache, kv_indices, rows)`; the pad rows of the left-padded last chunk are parked behind the real rows | the same with one row | the updated cache | scatterND |
| `tensorScatter` | `tensorScatter(cache, rows, kv_write_index, axis 2)`; every chunk is full, the PROMPT is padded in front (cache rows 0 .. pad - 1) | the same, row `pad + position` | the updated cache | tensorScatter |

`m2w.json` `requires.webnn.ops` lists the scatter ops a package needs. A browser without one fails when the first graph that uses it is built, with `this browser has no MLGraphBuilder.tensorScatter`
(or `.scatterND`); pick another style then.

## What each family supports

| option (`m2w compile` / `rebuild-graphs`) | Qwen3, Aion | Gemma 4 | Qwen3.5 |
|---|---|---|---|
| `--kv-style staged onehot tensorScatter scatterND` | all four | all four | all four (full attention layers only) |
| `--staging-rows` | staged | staged | staged |
| `--compute-type float32 float16` | yes | yes | yes |
| value cache layout | natural; transposed in the onehot variant | natural | natural |
| `--blocks-per-graph K` (decode groups) | yes (any K) | yes (graphs per sequence of attention kinds) | yes (graphs per sequence of kinds) |
| `--prefill-blocks-per-graph K` | yes | no (1) | no (1) |
| `--chunk` | any | any | multiples of 16 |
| `--max-length` | multiples of 64 recommended | same | same |
| `--sliding-cache window` | staged only | staged only | no sliding layers: refused |
| layers that share K / V | none | read the producer's cache: staged decode = main cache + staging buffer, otherwise the UPDATED cache | none |
| other state | - | per-layer embeddings (host) | conv / recurrent state of the Gated DeltaNet layers (no style) |
| image input | - | - | yes, every style |

Default prefill chunks (`plan.recommended.prefill_chunks`, from `families/*.json`, used by the runtimes and the chat page when the caller does not choose, restricted to the sizes the package has): `[64, 256]` for Qwen3, Aion and Gemma 4 and `[64, 128]` for Qwen3.5, so the short suffix of a later chat turn runs a small chunk (see [kv-reuse.md](kv-reuse.md)); a build that names no `--chunk` gets that set (when it fits the max length; window caches keep 64), `m2w rebuild-graphs` keeps the chunks a package has, and `m2w recommend <package>` rewrites the recommendation of an existing package without rebuilding graphs. `m2w verify` and the Python reference runners use the same default.

Restrictions that apply in every family:
* the window cache (`--sliding-cache window`) needs the staged protocol and no prefill block groups;
* `scatterND` needs the same number of K / V heads in every layer type;
* tensorScatter pads the prompt in FRONT: the pad rows use cache rows (the usable context is shorter by the pad, at most one chunk), and a Qwen3.5 chunk may be all padding (the Gated DeltaNet state is untouched);
* the one-hot, scatterND and tensorScatter variants have no `flush` graph and no staging buffer (smaller state, one graph less to build), but the cache is rewritten (onehot) or scattered (the others) by every dispatch.

`m2w rebuild-graphs <package>` keeps the variants, groups, max lengths and chunks the package has unless an option says otherwise (`--kv-style onehot` rebuilds only that style).

Reuse of the KV cache across chat turns works for every style except tensorScatter: [docs/models/kv-reuse.md](kv-reuse.md). Speculative decoding (verify graphs, optional) needs the staged style: [speculative-decoding.md](speculative-decoding.md).

## Checking a style

Compare styles on the chat page (`kvStyle=` in the URL, or the KV protocol select) with greedy decoding: the text must be the same, TPOT and the graph build time differ. On the CPU every style of the tiny
packages is verified against the independent reference (`python -m m2w.cli verify <package> --source <model> --variant all`).
