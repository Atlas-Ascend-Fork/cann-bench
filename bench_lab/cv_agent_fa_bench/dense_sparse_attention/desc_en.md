# DenseSparseAttention Operator API

## 1. Operator Overview

Dense-Sparse Attention: The query selects the topk tokens from the paged/flatten KV cache based on indices to calculate attention.

**Main Use Cases**:

- Sparse KV is selected in the FlashMLA style.
- Retrieving attention for topk in long context.
- Inference of compressed KV cache.

**Operator Characteristics**:

- kv_cache shape is [num_blocks,page_block_size,1,headdim_qk].
- The indices have a shape of [B,Sq,topk].
- The last dimension of the output is headdim_v.
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Gather sparse KV entries from paged cache by indices, then compute top-k attention per query/head.
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/dense_sparse_attention/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
dense_sparse_attention(Tensor q, Tensor kv_cache, Tensor indices) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `bfloat16` | q [B, Sq, H, Dqk], kv_cache [Blocks, Page, 1, Dqk], indices [B, Sq, H, TopK]. | q input tensor |
| `kv_cache` | Tensor | `bfloat16` | q [B, Sq, H, Dqk], kv_cache [Blocks, Page, 1, Dqk], indices [B, Sq, H, TopK]. | kv_cache input tensor |
| `indices` | Tensor | `int32` | q [B, Sq, H, Dqk], kv_cache [Blocks, Page, 1, Dqk], indices [B, Sq, H, TopK]. | indices input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| - | - | - | No official operator attributes; shape/dtype is determined by the case input tensors. |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- The shape of q is [B, Sq, H, Dqk], while the shape of kv_cache is [Blocks, Page, 1, Dqk].
- The indices have a shape of [B, Sq, H, TopK]; the forward operation will clamp the indices within the range of the flattened KV cache.
- headdim_v is derived from the reference model based on the input Dqk, with the requirement that headdim_v <= Dqk.

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 16 |
| `headdim_qk` | 128 ~ 576 |
| `headdim_v` | 128 ~ 512 |
| `nheads` | 4 ~ 16 |
| `num_blocks` | 64 ~ 512 |
| `page_block_size` | 16 ~ 16 |
| `seqlen_q` | 1 ~ 256 |
| `topk` | 8 ~ 128 |
| `input dtype tuple` | bfloat16/bfloat16/int32 |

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
def dense_sparse_attention(q: torch.Tensor, kv_cache: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
