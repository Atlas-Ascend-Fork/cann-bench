# AdaptiveAttention Operator API

## 1. Operator Overview

Adaptive attention in the form of Grouped Query Attention, where the number of query heads can exceed the number of heads in KV. Before calculation, K/V are expanded according to the number of query heads into head groups.

**Main Use Cases**:

- Variations of GQA/MQA in LLM reasoning
- Attention layer with fewer heads than query heads in KV
- It is necessary to reduce the read bandwidth of KV while maintaining the number of output heads.

**Operator Characteristics**:

- Supports q: [B, Hq, S, D] and k/v: [B, Hkv, S, D].
- Hq must be divisible by Hkv.
- The output shape must match the query.
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
K_rep = repeat_interleave(K, Hq / Hkv); V_rep = repeat_interleave(V, Hq / Hkv); Y = softmax(Q @ K_rep^T / sqrt(D)) @ V_rep
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/adaptive_attention/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
adaptive_attention(Tensor q, Tensor k, Tensor v) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `float16` | q [B, Hq, S, D], k/v [B, Hkv, S, D], Hq % Hkv == 0. | q input tensor |
| `k` | Tensor | `float16` | q [B, Hq, S, D], k/v [B, Hkv, S, D], Hq % Hkv == 0. | k input tensor |
| `v` | Tensor | `float16` | q [B, Hq, S, D], k/v [B, Hkv, S, D], Hq % Hkv == 0. | v input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| - | - | - | No official operator attributes; shape/dtype is determined by the case input tensors. |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- q shape is [B, Hq, S, D], k/v shape is [B, Hkv, S, D].
- Hq must be divisible by Hkv; K/V participates in attention after being repeated to Hq in the head dimension.
- The batch, seq_len, and head_dim of q/k/v must be consistent, and the output shape must match q.

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 16 |
| `d_k` | 128 ~ 512 |
| `dtype` | {float16} |
| `n_heads` | 8 ~ 32 |
| `n_kv_heads` | 1 ~ 8 |
| `seq_len` | 128 ~ 2048 |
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
def adaptive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
