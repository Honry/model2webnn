# The KV update styles for every model family

Qwen3 / Aion packages offer four ways to update the KV cache (`variant.kv_style`: staged, onehot, tensorScatter, scatterND); Gemma 4 and Qwen3.5 packages had only staged because their builders pinned it.
The user wants to compare the styles and choose later, on every model, so the options are now one set for all families (`docs/models/kv-styles.md` is the table).

## The styles on a layer that owns a cache (P = max_length - 1 rows)

| style | prefill | decode | attention reads |
|---|---|---|---|
| staged | chunk written by one-hot selectors, last chunk left-padded | new row into a staging buffer, `flush` graph every R steps | main cache + chunk rows / staging buffer |
| onehot | as staged | one-hot selectors write the new row into the main cache | cache + new row |
| scatterND | `scatterND(cache, kv_indices, rows)`, pad rows parked behind the real rows | the same, one row | the UPDATED cache |
| tensorScatter | `tensorScatter(cache, rows, kv_write_index)`, every chunk full, the PROMPT padded in front | the same, row `pad + pos` | the UPDATED cache |

One builder helper does this for the hybrids (`decoder.kv_attend` / `kv_total`), the Qwen3-like family keeps its own inline copy (`decoder.attention_half`, also the transposed value layout of its one-hot variants:
the hybrids use the natural layout in every style).

## Gemma 4

* Layers that own a cache use `kv_attend`. A layer that SHARES K / V reads the cache of its producer: staged decode = main cache + the staging buffer after the update (as before); every other case = the UPDATED
  cache of the producer, an output of the producer's graph (`updated_key` is the whole cache in the non-staged styles), with the mask columns = cache rows. onehot decode is the one case where own and shared
  layers read a different number of columns (cache + new row vs the updated cache): a block group then has a second mask input `<type>_attention_mask_shared`.
* Block groups: the producer's cache entry inside the group becomes its updated cache once the producer's block is built; selectors (`kv_indices` / `kv_write_index` / `rows_to_keep` ...) are shared inputs.
* No flush graphs outside staged. `sliding_cache = window` stays staged-only (clear error). scatterND needs the same number of K / V heads in every layer type (one shared `kv_indices`).

## Qwen3.5

* Only the 8 full attention layers have a cache; they use `kv_attend` (the `attn_split` option applies where the attention has two pieces). The Gated DeltaNet layers do not care about the style, but a pad row
  must stay a no-op wherever it is: `linear_prefill_controls(C, real rows of the chunk)` (valid_mask zeroes beta and g, conv_perm moves the pad rows in front of the conv state rows). With tensorScatter the
  padding is in front of the whole prompt, so a chunk can be all padding (valid = 0): the controls still leave both states untouched (tested against the transformers model and against the staged states).
* Images: MRoPE tables are cut with the same (first token, rows, pad) as the text tables, so tensorScatter's front padding needs nothing else.

## Host side (shared)

`protocol.py` `prompt_padding`, `chunk_rows`, `prefill_host_inputs`, `decode_host_inputs` and `src/runtime/kv-protocol.ts` (`promptPadding`, `chunkRows`, `maskColumns`, `prefillHost`, `decodeHost`) say, per style,
which rows of a chunk are real, which masks (own / shared) and which selectors a chunk or a decode step needs; the reference runners and `llm-gemma4.ts` / `llm-qwen35.ts` use them (the staged case with a
window ring stays in the runtimes: it knows the ring). `llm.ts` is not rewritten.

## The one surface

* `m2w compile` / `rebuild-graphs`: `--kv-style --staging-rows --compute-type --blocks-per-graph --prefill-blocks-per-graph --chunk --max-length --sliding-cache` for every family; `rebuild-graphs` keeps what the
  package has (max lengths, chunks, the KV styles / staging rows / compute types of its variants, groups) unless told otherwise.
* `families/*.json` `recommended.kv_style` (staged for all four today) -> `plan.recommended.kv_style` -> the default variant of the package (`plan.default_variant` = the first variant of that style) and of the
  runtimes (`resolveVariant`, shared by the three runtimes: a caller that does not choose gets the recommended style, then the default variant's compute type / staging rows).
* A style whose op the browser lacks fails when the first graph that uses it is built: `this browser has no MLGraphBuilder.tensorScatter` (`scatterND` likewise); `m2w.json` `requires.webnn.ops` lists the ops.
* Restrictions that stay: window caches = staged only; prefill block groups only for the Qwen3-like family; chunk sizes of Qwen3.5 are multiples of 16.

## Verification

Python: every style of the tiny Gemma 4 and Qwen3.5 (with and without block groups, images, a prompt padded by more than a chunk) against the independent references (`verify_package`, variants all) and against
the staged variant. TS: the validating mock on the regenerated golden packages, per style: bindings, mask / selector shapes and contents, dispatch counts, no flush outside staged.
