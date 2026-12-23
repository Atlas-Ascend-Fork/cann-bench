# FlashAttentionSparse Operator API

## 1. Operator Overview

Based on sparse indexing for FlashAttention, attention is calculated only from the topk KV tokens specified by the indices for each query position

**Main Use Cases**:

- Sparse attention for long sequences
- Topk retrieval formula KV selection
- GQA sparse reasoning verification

**Operator Characteristics**:

- The indices have a shape of [B, Sq, Hkv, topk].
- nheads_q can be an integer multiple of nheads_kv
- Map query head to the corresponding KV head
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Gather sparse KV entries by indices and compute sparse top-k attention.
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/flash_attention_sparse/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
flash_attention_sparse(Tensor q, Tensor kv, Tensor indices) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `bfloat16, float16` | q [B, Sq, Hq, D], kv [B, Skv, Hkv, D], indices [B, Sq, Hkv, TopK]. | q input tensor |
| `kv` | Tensor | `bfloat16, float16` | q [B, Sq, Hq, D], kv [B, Skv, Hkv, D], indices [B, Sq, Hkv, TopK]. | kv input tensor |
| `indices` | Tensor | `int32` | q [B, Sq, Hq, D], kv [B, Skv, Hkv, D], indices [B, Sq, Hkv, TopK]. | indices input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| - | - | - | No official operator attributes; shape/dtype is determined by the case input tensors. |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- q shape is [B, Sq, Hq, D], kv shape is [B, Skv, Hkv, D]
- Hq must be divisible by Hkv; indices shape is [B, Sq, Hkv, TopK]
- Indices will be clamped to the valid range of KV; topK is represented by the last dimension of indices and is not an official schema attribute

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 4 |
| `dtype` | {bfloat16, float16} |
| `headdim` | 128 ~ 512 |
| `nheads_kv` | 1 ~ 8 |
| `nheads_q` | 8 ~ 32 |
| `seqlen_kv` | 128 ~ 4096 |
| `seqlen_q` | 1 ~ 1024 |
| `topk` | 8 ~ 256 |
| `input dtype tuple` | bfloat16/bfloat16/int32 ; float16/float16/int32 |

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
def flash_attention_sparse(q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- The current golden implementation retains the upstream Python loop, posing a performance risk for large shapes; this is a performance risk, not a semantic error
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
