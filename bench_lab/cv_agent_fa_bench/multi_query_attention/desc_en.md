# MultiQueryAttention Operator API

## 1. Operator Overview

Multi-Query Attention, all query heads share a single K/V head, which then expands to the query head dimension for participation in attention.

**Main Use Cases**:

- LLM reduces the cache capacity of KV during inference
- Verification of the acceleration of single KV head attention
- Long context decoding scenarios

**Operator Characteristics**:

- k/v shape is [B, 1, S, D]
- K/V expands to n_heads before calculation
- Output shape is consistent with q
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Repeat single KV head over query heads, then compute scaled dot-product attention.
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/multi_query_attention/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
multi_query_attention(Tensor q, Tensor k, Tensor v) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `float16` | q [B, Hq, S, D], k/v [B, 1, S, D]. | q input tensor |
| `k` | Tensor | `float16` | q [B, Hq, S, D], k/v [B, 1, S, D]. | k input tensor |
| `v` | Tensor | `float16` | q [B, Hq, S, D], k/v [B, 1, S, D]. | v input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| - | - | - | No official operator attributes; shape/dtype is determined by the case input tensors. |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- q shape is [B, Hq, S, D], k/v shape is [B, 1, S, D].
- A single KV head will repeat up to Hq query heads
- The batch of q/k/v, seq_len, and head_dim must be consistent

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 16 |
| `d_k` | 128 ~ 512 |
| `dtype` | {float16} |
| `n_heads` | 4 ~ 32 |
| `seq_len` | 64 ~ 1024 |
| `input dtype tuple` | float16/float16/float16 |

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
def multi_query_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
