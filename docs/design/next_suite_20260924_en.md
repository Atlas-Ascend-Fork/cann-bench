# Next Version of Operators List and Name Migration (2026 - 09 - 24)

> **Historical Proposals**This document describes the selection/naming baseline for 2026 - 09 - 24. Statements such as "there are still 53 tasks" are only valid for the time when they were submitted. The official Season2 has been released. `tasks/`, with [Migration Instructions](../guide/season2_migration_en.md) And `suite_manifest.json` For reference only, this proposal JSON cannot be used directly to replace the execution list.

## Status and Scope

This list includes the major 60 items (the original main line retains 40 items, with the addition of 20 items), and the micro subset 16 items. The machine-readable list can be found in [next_suite_20260924.json](next_suite_20260924.json) This file is a list of selected topics, not the configuration for the evaluator to run.

The baseline is the official master. `1d31041fa1b6e2cfaf7caa696c4bae238933e78d`All newly added deliverables have been submitted to the bench_lab; there are still 53 items in the tasks. This time, only the names of 20 items selected by the bench_lab operator, along with their corresponding references and clear lists, are being standardized. The entire tasks directory remains identical to the baseline, including the original names, paths, documents, and use cases. bench_lab will not be migrated to tasks, and the 13 items that were not selected in the original tasks will not be deleted. The calculation, use case parameters, or difficulty statements will not be changed.

## Naming Rules

- Only the selected bench_lab items are uniformly lowercase with underscores. The operator fields and document titles of operator.name and cases use the same identifier; tasks retain their existing names and are not within the scope of this renaming.
- JSON `id` is a directory identifier and does not guarantee to be equal to an API name:`selection: retained` The API name of the tasks remains as before. `previous_name`;`selection: added` The API name of bench_lab remains as before. `id`. Global `rename_scope` indicates that only the selected bench_lab is adjusted.
- The directory and schema correspond to functions without the ai_infra prefix; Golden, oracle, and bench hooks are synchronized with test references.
- `GgufDequantMatmul` to `q4_0_dequant_matmul`. Maintain the block size, packaging, and dequantization semantics of Q4_0, neither expanding it to any lower bit format nor reading GGUF files.
- `ChannelwiseGatedDeltaAttention` to `kimi_delta_attention`(Display name: Kimi Delta Attention / KDA). Still only evaluates the state of channel gating, without expanding to a complete model, Decoder layer, or distributed communication tasks.
- The new identifier for bench_lab is the API after this migration; no runtime aliases for the old identifier are added. Corresponding old submissions and historical results are retained with their original names, using previous_name/previous_path for reference; old submission scripts involving these bench_lab items need to update their paths and entries. Tasks submission scripts do not need to be updated due to the renaming of PR.

## New items and sources

| Original name | New identifier | Planning level | Repository level | Source PR |
|---|---|---|---|---|
| ImageResizeNormalize | image_resize_normalize | L2 | L2 | [#291](https://gitcode.com/cann/cann-bench/pull/291) |
| EmbeddingHashTableLookupOrInsert | embedding_hash_table_lookup_or_insert | L3 | L3 | [#14](https://gitcode.com/cann/cann-bench/pull/14) |
| AiInfraAggregateHiddenGrad | aggregate_hidden_grad | L3 | L2 | [#171](https://gitcode.com/cann/cann-bench/pull/171) |
| AiInfraScatterBlockUpdate | scatter_block_update | L3 | L2 | [#171](https://gitcode.com/cann/cann-bench/pull/171) |
| CategoricalEmbeddingBag | categorical_embedding_bag | L3 | L2 | [#291](https://gitcode.com/cann/cann-bench/pull/291) |
| KvCacheAppend | kv_cache_append | L3 | L2 | [#291](https://gitcode.com/cann/cann-bench/pull/291) |
| GgufDequantMatmul | q4_0_dequant_matmul | L3 | L3 | [#291](https://gitcode.com/cann/cann-bench/pull/291) |
| AiInfraManifoldConstrainedHyperConnectionPostGrad | mhc_post_grad | L3 | L2 | [#171](https://gitcode.com/cann/cann-bench/pull/171) |
| AiInfraAggregateHidden | aggregate_hidden | L3 | L2 | [#152](https://gitcode.com/cann/cann-bench/pull/152) |
| DynamicMxQuant | dynamic_mx_quant | L4 | L3 | [#133](https://gitcode.com/cann/cann-bench/pull/133) |
| AiInfraFusedCausalConv1d | fused_causal_conv1d | L4 | L3 | [#171](https://gitcode.com/cann/cann-bench/pull/171) |
| LinearCrossEntropy | linear_cross_entropy | L4 | L4 | [#273](https://gitcode.com/cann/cann-bench/pull/273) |
| SelectiveScan | selective_scan | L4 | L4 | [#273](https://gitcode.com/cann/cann-bench/pull/273) |
| FftConv | fft_conv | L4 | L5 | [#273](https://gitcode.com/cann/cann-bench/pull/273) |
| FlashAttentionScoreGradEnhance | flash_attention_score_grad_enhance | L4 | L4 | [#103](https://gitcode.com/cann/cann-bench/pull/103) |
| ChannelwiseGatedDeltaAttention | kimi_delta_attention | L5 | L4 | [#317](https://gitcode.com/cann/cann-bench/pull/317) |
| CompressedSparseAttentionCore | compressed_sparse_attention_core | L5 | L4 | [#317](https://gitcode.com/cann/cann-bench/pull/317) |
| TensorProgramVm | tensor_program_vm | L5 | L5 | [#281](https://gitcode.com/cann/cann-bench/pull/281) |
| LactTttChunk | lact_ttt_chunk | L5 | L5 | [#278](https://gitcode.com/cann/cann-bench/pull/278) |
| SparseLightningIndexerGradKLLossEnhance | sparse_lightning_indexer_grad_kl_loss_enhance | L5 | L4 | [#103](https://gitcode.com/cann/cann-bench/pull/103) |

Number of planning levels: L1 = 2, L2 = 14, L3 = 27, L4 = 12, L5 = 5. Planning levels and proto.yaml statements are recorded separately and do not represent verified_level. The planning L5 for both attention cores is determined by this round of lists, and the repository statement remains L4. The rating rules or difficulty are not modified this time.

## Duplicate item handling

`FlashAttentionSparse`(PR # 104) no longer occupies an independent selection slot, represented by the original main line `sparse_flash_attention` represents this type of sparse attention computation. The community delivered directory `bench_lab/cv_agent_fa_bench/flash_attention_sparse` is fully retained and not deleted from the repository.

The two are not directly replaceable: API for community edition input sharing; KV for mainline edition, which supports different feature dimensions and additional attributes. Under conditions of legal and non-duplicate sparse indexing, K=V, and matching scaling, the core calculations overlap. There are differences in boundary/duplicate indexing, layout, and attribute ranges, so cases are not directly merged or aliased. Subsequent supplements will need to verify the contracts item by item.

`aggregate_hidden` and `fused_causal_conv1d` Similar items are retained. Algorithms from the same family are not directly considered duplicates.

## micro update

micro retains 12, exits 4, adds 4, and remains 16. According to the planned hierarchy, it is 1 / 6 / 5 / 3 / 1.

- Added:`image_resize_normalize`,`dynamic_mx_quant`,`linear_cross_entropy`,`kimi_delta_attention`.
- Exits micro:`foreach_addcdiv_scalar`,`apply_rotary_pos_emb`,`dequant_swiglu_quant`,`mla_prolog`The last three items remain in the large set. Exiting the micro environment does not mean deleting the repository deliverables.
- The complete list is in JSON. `micro: true` Historical micro policy documents retain the old version content.

## Pre-release matters

Configuration of evaluation platform tasks and migration from bench_lab to official tasks must be implemented during the release process; this list will not automatically switch online tasks. Execution environment, accuracy, and performance regression with NPU must be verified separately. This naming adjustment does not mean that the risk of public implementation reuse has decreased.

MX quantification currently supports delivery only to FP8 based on PR # 315. The statements about FP4 / FP8 in announcements and historical tables are corrected accordingly.
