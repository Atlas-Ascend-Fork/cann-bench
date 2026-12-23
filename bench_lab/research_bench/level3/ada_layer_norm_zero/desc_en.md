# AdaLayerNormZero Operator API

## 1. Operator Overview

`AdaLayerNormZero` For Diffusion Transformer / DiT models, the conditional vector generates shift, scale, and gate. The input tokens are modulated after LayerNorm processing.

**Operator Characteristics**:

- Difficulty level: L3 (FusedComposite)
- Covers LayerNorm + conditioning linear + split + elementwise modulation
- Output `(y, gate)`

## 2. Operator Definition

```text
normed = layer_norm(x, ln_weight, ln_bias, eps)
params = cond @ proj_weight.T + proj_bias
shift, scale, gate = split(params, 3, dim=-1)
y = normed * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
```

## 3. API Specification

```python
cann_bench.ada_layer_norm_zero(
    Tensor x,
    Tensor cond,
    Tensor ln_weight,
    Tensor ln_bias,
    Tensor proj_weight,
    Tensor? proj_bias=None,
    float eps=1e-6,
) -> (Tensor y, Tensor gate)
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `x` | `[B, T, D]` | float16 / bfloat16 / float32 | Token input |
| `cond` | `[B, C]` | and `x` same | Conditional vector |
| `ln_weight` | `[D]` | and `x` same | LayerNorm gamma |
| `ln_bias` | `[D]` | and `x` same | LayerNorm beta |
| `proj_weight` | `[3D, C]` | and `x` same | Weighting for conditioning linear |
| `proj_bias` | `[3D]` Or None | and `x` same | conditioning linear bias |
| `eps` | Scalar | float | LayerNorm epsilon must be greater than 0 |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `y` | `[B, T, D]` | and `x` same | Modulated token |
| `gate` | `[B, D]` | and `x` same | Gate output |

### Constraints

- `x` Must be 3D `[B, T, D]`.
- `cond.shape[0] == x.shape[0]`.
- `proj_weight.shape == [3D, C]`.
- `proj_bias` For None or shape `[3D]`.
- `eps > 0`.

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


def ada_layer_norm_zero(
    x: torch.Tensor,
    cond: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    proj_weight: torch.Tensor,
    proj_bias: torch.Tensor = None,
    eps: float = 1e-6,
):
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    if x.dim() != 3 or cond.dim() != 2:
        raise ValueError("x must be [B,T,D] and cond must be [B,C]")
    batch, _, hidden = x.shape
    if cond.shape[0] != batch:
        raise ValueError("cond batch must match x batch")
    if proj_weight.shape[0] != 3 * hidden:
        raise ValueError("proj_weight first dim must be 3 * hidden")

    out_dtype = x.dtype
    normed = torch.nn.functional.layer_norm(x.float(), (hidden,), ln_weight.float(), ln_bias.float(), eps)
    params = torch.nn.functional.linear(cond.float(), proj_weight.float(), None if proj_bias is None else proj_bias.float())
    shift, scale, gate = params.chunk(3, dim=-1)
    y = normed * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    return y.to(out_dtype), gate.to(out_dtype)
```
