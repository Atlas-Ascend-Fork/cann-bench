# MultiHeadLatentAttention Operator API

## 1. Operator Overview

Paged single KV head latent attention, KV cache stores the generated single-head latent representation, and restores it from the paged cache through block_table. This golden example does not include the upstream projection matrix.

**Main Use Cases**:

- Paged single KV head cache inference
- latent KV cache attention
- headdim_qk and headdim_v are different types of attention

**Operator Characteristics**:

- q shape is [B,Sq,Hq,headdim_qk]
- kv_cache uses [num_blocks,page_block_size,1,headdim_qk]
- V uses the first headdim_v dimension of KV
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Reconstruct latent KV cache through block_table and compute broadcast single-KV-head attention.
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/multi_head_latent_attention/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
multi_head_latent_attention(Tensor q, Tensor kv_cache, Tensor block_table, Tensor cache_seqlens, bool causal=True) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `bfloat16` | q [B, Sq, Hq, Dqk], latent kv_cache [Blocks, Page, 1, Dqk], block_table [B, MaxBlocks]. | q input tensor |
| `kv_cache` | Tensor | `bfloat16` | q [B, Sq, Hq, Dqk], latent kv_cache [Blocks, Page, 1, Dqk], block_table [B, MaxBlocks]. | kv_cache input tensor |
| `block_table` | Tensor | `int32` | q [B, Sq, Hq, Dqk], latent kv_cache [Blocks, Page, 1, Dqk], block_table [B, MaxBlocks]. | block_table input tensor |
| `cache_seqlens` | Tensor | `int32` | q [B, Sq, Hq, Dqk], latent kv_cache [Blocks, Page, 1, Dqk], block_table [B, MaxBlocks]. | cache_seqlens input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| `causal` | bool | `True` | causal operator attribute |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- The shape of q is [B, Sq, Hq, Dqk], while the shape of kv_cache is [Blocks, Page, 1, Dqk].
- block_table/cache_seqlens must be able to reconstruct the effective KV sequence for each batch.
- Causal control decoder causal mask; page_block_size is represented by the Page dimension of kv_cache.

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 8 |
| `cache_seqlen` | 64 ~ 1024 |
| `causal` | {False, True} |
| `dtype` | {bfloat16} |
| `headdim_qk` | 576 ~ 576 |
| `headdim_v` | 512 ~ 512 |
| `max_blocks_per_seq` | 4 ~ 64 |
| `nheads_q` | 16 ~ 16 |
| `num_blocks` | 4 ~ 512 |
| `page_block_size` | 16 ~ 16 |
| `seqlen_q` | 1 ~ 128 |
| `input dtype tuple` | bfloat16/bfloat16/int32/int32 |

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
def multi_head_latent_attention(q: torch.Tensor, kv_cache: torch.Tensor, block_table: torch.Tensor, cache_seqlens: torch.Tensor, causal: bool = True) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
