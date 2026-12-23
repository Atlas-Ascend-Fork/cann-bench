# QkRmsNorm Operator API

## 1. Operator Overview

`QkRmsNorm` Variant of the Q/K norm model used in Attention preprocessing. Perform RMSNorm on both the query and key tensors. This operator is used to replace the common QK norm structure in popular LLM / VLM. The goal is to reduce the duplicate memory access caused by two independent RMSNorm operations.

**Operator Characteristics**:

- Difficulty level: L2 (FusedComposite)
- Input is `q`,`k`,`gamma_q`,`gamma_k`
- The output is `(q_out, k_out)`
- Q and K are normalized along the last dimension respectively.`gamma_q` and `gamma_k` Independent

## 2. Operator Definition

For any input `x`RMSNorm is defined as:

```text
rms = sqrt(mean(x^2, dim=-1, keepdim=True) + eps)
y = x / rms * gamma
```

`QkRmsNorm` Calculate separately:

```text
q_out = rms_norm(q, gamma_q, eps)
k_out = rms_norm(k, gamma_k, eps)
```

## 3. API Specification

```python
cann_bench.qk_rms_norm(
    Tensor q,
    Tensor k,
    Tensor gamma_q,
    Tensor gamma_k,
    float eps=1e-6,
) -> (Tensor q_out, Tensor k_out)
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `q` | `[..., D]` | float16 / bfloat16 / float32 | Query tensor |
| `k` | `[..., D]` | float16 / bfloat16 / float32 | Key tensor |
| `gamma_q` | `[D]` | and `q` same | Query scaling parameter |
| `gamma_k` | `[D]` | and `k` same | Key scaling parameter |
| `eps` | Scalar | float | Numerical stabilization term, must be greater than 0 |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `q_out` | and `q` same | and `q` same | Output of Query RMSNorm |
| `k_out` | and `k` same | and `k` same | Key RMSNorm Output |

### Data Types

| Input dtype | Output dtype |
|---|---|
| float16 | float16 |
| bfloat16 | bfloat16 |
| float32 | float32 |

### Constraints

- `q.shape[-1] == gamma_q.shape[0]`
- `k.shape[-1] == gamma_k.shape[0]`
- `q` and `k` The leading dimensions can be different, but the last dimension must match the corresponding gamma.
- `eps > 0`;The first edition does not include `NaN`,`inf` Or negative numbers `eps` Must be used as valid input.
- The reference implementation uses float32 for intermediate calculations, then casts back to the input dtype.

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| rank(`q`), rank(`k`) | 2 ~ 4 | Overlapping `[B, S, D]` and `[B, S, H, D]` |
| `D` | 16 ~ 4096 | The public case covers 16 / 64 / 128 / 256 / 512 / 1024. |
| `eps` | `1e-12` ~ `1e-3` | Must be positive. |

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**:

1. Mean relative error (MERE): The mean relative error across the sampling points.

   $$
   \text{MERE} = \text{avg}(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

2. Maximum relative error (MARE): The maximum relative error across the sampling points.

   $$
   \text{MARE} = \max(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

**Pass Criteria**:

| Data Types | FLOAT16 | BFLOAT16 | FLOAT32 | HiFLOAT32 | FLOAT8 E4M3 | FLOAT8 E5M2 |
|----------|---------|----------|---------|-----------|-------------|-------------|
| **Pass Threshold** | 2^-10 | 2^-7 | 2^-13 | 2^-11 | 2^-3 | 2^-2 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

## 5. Standard Golden Code

```python
#!/usr/bin/python3
# coding=utf-8

import torch


def _rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    out_dtype = x.dtype
    x_f = x.float()
    gamma_f = gamma.float()
    variance = x_f.pow(2).mean(dim=-1, keepdim=True)
    y = x_f * torch.rsqrt(variance + eps)
    y = y * gamma_f
    return y.to(out_dtype)


def qk_rms_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    gamma_q: torch.Tensor,
    gamma_k: torch.Tensor,
    eps: float = 1e-6,
):
    """Q/K Double RMSNorm reference."""
    return _rms_norm(q, gamma_q, eps), _rms_norm(k, gamma_k, eps)
```
