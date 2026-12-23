# FlashAttentionCausal Operator API

## 1. Operator Overview

Scaled dot-product attention with causal mask. The directory name follows the spelling of the original operator "casual", with a semantic meaning of "causal".

**Main Use Cases**:

- Autoregressive language model training
- decoder causal attention
- Sequence modeling that cannot access future tokens

**Operator Characteristics**:

- Internally constructing a lower triangular causal mask
- Filling the upper triangular positions of the mask with -inf
- Output shape is consistent with q
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Y = softmax((Q @ K^T / sqrt(D)) + causal_mask) @ V
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/flash_attention_casual/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.

- `flash_attention_casual` Standardized naming in staging `flash_attention_causal`The semantic remains the same as the original directory.

## 3. API Specification

### Prototype

```python
flash_attention_causal(Tensor q, Tensor k, Tensor v) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `bfloat16, float16` | q/k/v [B, H, S, D] with causal lower-triangular masking. | q input tensor |
| `k` | Tensor | `bfloat16, float16` | q/k/v [B, H, S, D] with causal lower-triangular masking. | k input tensor |
| `v` | Tensor | `bfloat16, float16` | q/k/v [B, H, S, D] with causal lower-triangular masking. | v input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| - | - | - | No official operator attributes; shape/dtype is determined by the case input tensors. |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- The q/k/v shape must be consistent, all being [B, H, S, D].
- Forward internally constructs a lower triangular causal mask, allowing only the current position to access itself and historical tokens.
- The output shape is consistent with q.

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 8 |
| `dtype` | {bfloat16, float16} |
| `head_dim` | 128 ~ 512 |
| `num_heads` | 1 ~ 32 |
| `seq_len` | 1 ~ 4096 |
| `input dtype tuple` | bfloat16/bfloat16/bfloat16 ; float16/float16/float16 |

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
def flash_attention_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
