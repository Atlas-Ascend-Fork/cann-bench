# CrossformerAttention Operator API

## 1. Operator Overview

CrossFormer /Cross-window attention, supports optional addition of position_bias to attention scores

**Main Use Cases**:

- Attention within the visual Transformer window
- Attention with relative position bias
- N x N token relationship modeling

**Operator Characteristics**:

- position_bias is optional
- Bias shape is usually [H,N,N]
- Output shape is consistent with q
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Y = softmax(Q @ K^T / sqrt(D) + optional position_bias) @ V
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/crossformer_attention/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
crossformer_attention(Tensor q, Tensor k, Tensor v, Tensor? position_bias=None) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `float16` | q/k/v [B, H, N, D], optional position_bias [H, N, N]. | q input tensor |
| `k` | Tensor | `float16` | q/k/v [B, H, N, D], optional position_bias [H, N, N]. | k input tensor |
| `v` | Tensor | `float16` | q/k/v [B, H, N, D], optional position_bias [H, N, N]. | v input tensor |
| `position_bias` | Tensor? | `float16` | `[H, N, N]` | Optional input; default `None`If non-empty, add to attention scores |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| - | - | - | No official operator attributes; shape/dtype is determined by the case input tensors. |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- The q/k/v shape must be consistent, all being [B, H, N, D].
- position_bias can be replaced with None; when it is not None, the shape becomes [H, N, N] and it is added to the scores.
- position_bias is the input tensor and does not serve as a formal schema attribute.

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `N` | 16 ~ 100 |
| `batch_size` | 1 ~ 32 |
| `dtype` | {float16} |
| `has_position_bias` | {False, True} |
| `head_dim` | 64 ~ 64 |
| `num_heads` | 4 ~ 32 |
| `input dtype tuple` | float16/float16/float16 ; float16/float16/float16/float16 |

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
def crossformer_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, position_bias: torch.Tensor | None = None
) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
