# PagedAttentionKvCache Operator API

## 1. Operator Overview

Paged KV Cache Attention, reconstructs context from the paged K/V cache according to page_table, and supports GQA head expansion and causal mask

**Main Use Cases**:

- LLM paged attention decoding
- Management of multi-request KV cache blocks
- GQA + paged cache inference

**Operator Characteristics**:

- The shapes of k_cache / v_cache are [num_blocks,page_block_size,Hkv,D].
- cache_seqlens provides the effective context length for each batch.
- page_table defines the mapping from logical pages to physical pages.
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Reconstruct paged K/V cache through page_table and compute cache attention.
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/paged_attention_kv_cache/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
paged_attention_kv_cache(Tensor q, Tensor k_cache, Tensor v_cache, Tensor cache_seqlens, Tensor page_table, bool causal=True) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `bfloat16, float16` | q [B, Sq, Hq, D], k/v cache [Blocks, Page, Hkv, D], page_table [B, MaxBlocks]. | q input tensor |
| `k_cache` | Tensor | `bfloat16, float16` | q [B, Sq, Hq, D], k/v cache [Blocks, Page, Hkv, D], page_table [B, MaxBlocks]. | k_cache input tensor |
| `v_cache` | Tensor | `bfloat16, float16` | q [B, Sq, Hq, D], k/v cache [Blocks, Page, Hkv, D], page_table [B, MaxBlocks]. | v_cache input tensor |
| `cache_seqlens` | Tensor | `int32` | q [B, Sq, Hq, D], k/v cache [Blocks, Page, Hkv, D], page_table [B, MaxBlocks]. | cache_seqlens input tensor |
| `page_table` | Tensor | `int32` | q [B, Sq, Hq, D], k/v cache [Blocks, Page, Hkv, D], page_table [B, MaxBlocks]. | page_table input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| `causal` | bool | `True` | causal operator attribute |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- q shape is [B, Sq, Hq, D], while k_cache / v_cache shape is [Blocks, Page, Hkv, D].
- Hq must be divisible by Hkv; page_table / cache_seqlens must be able to reconstruct an effective KV sequence.
- causal controls the decoder causal mask; page_block_size is represented by the Page dimension of the cache tensor.

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 8 |
| `cache_seqlen` | 64 ~ 512 |
| `causal` | {False, True} |
| `dtype` | {bfloat16, float16} |
| `headdim` | 64 ~ 128 |
| `max_blocks_per_seq` | 4 ~ 64 |
| `nheads_kv` | 4 ~ 16 |
| `nheads_q` | 8 ~ 32 |
| `num_blocks` | 16 ~ 512 |
| `page_block_size` | 16 ~ 16 |
| `seqlen_q` | 1 ~ 200 |
| `input dtype tuple` | bfloat16/bfloat16/bfloat16/int32/int32 ; float16/float16/float16/int32/int32 |

## 4. Accuracy Requirements

Verification is performed using the Accuracy Evaluation Standard for Open-Source Ecosystem Operators. Mainly used are average relative error (MERE) and maximum relative error (MARE).

```text
MERE = avg(abs(actual - golden) / (abs(golden) + 1e-7))
MARE = max(abs(actual - golden) / (abs(golden) + 1e-7))
```

It is considered passed when MERE < Threshold corresponding to dtype and MARE < 10 * Threshold. For structured inputs such as sparse/page/mask/TND, the semantics of indexes, page tables, masks, or prefix lengths must be valid before comparison.

## 5. Standard Golden Code

The complete reference implementation for PyTorch is located in the same directory. `golden.py`The official entry is the function with the same name as 'schema':

```python
def paged_attention_kv_cache(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, cache_seqlens: torch.Tensor, page_table: torch.Tensor, causal: bool = True) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
