# DynamicQuant Operator API

## 1. Operator Overview

Per-token symmetric dynamic quantization of the input tensor.

**Main Use Cases**:
- Dynamic Quantization in Large Language Model Inference Acceleration (Schemes such as W8A8, W4A8, etc.)
- KV Cache Quantization Compression for Memory Saving
- Online Quantization Processing during Model Deployment Phase

**Operator Characteristics**:
- Difficulty level: L2 (FusedComposite)
- Single-input, single-output, involving multi-step fusion calculations such as maximum value retrieval, scaling, and rounding
- The input supports tensors with dimensions ranging from 2 to 8

## 2. Operator Definition

### Formula

$$
scaleOut = \frac{\max_{\text{last-dim}}(|x|)}{127}
$$

$$
yOut = \text{round}\left(\frac{x}{scaleOut}\right)
$$

where:
- $\max_{\text{last-dim}}(|x|)$ Taking the absolute maximum value along the last-dim (for each token)
- The quantization target is fixed to int8 (corresponding to rounding to the nearest even integer) $dtypeMax = 127$)
- $\text{round}$ Rounded to the nearest integer (half-to-even)

> **Constraints for NPU API**: CANN `torch_npu.npu_dynamic_quant` Only per-token quantization is supported (along last-dim), axis parameters are not exposed; float32 input is not supported; 1D tensors are not supported. This operator specification is aligned with the true capabilities of NPU API.

## 3. API Specification

### Prototype

```python
cann_bench.dynamic_quant(Tensor x) -> (Tensor y, Tensor scale)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensor, shape ≥ 2 dimensions, dtype ∈ {float16, bfloat16} |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as input x | int8 | Quantized tensor |
| scale | `x.shape[:-1]` | float32 | Anti-quantization coefficients per token; required for downstream W8A8/KV cache anti-quantization operators |

### Data Types

| Input dtype | y dtype | scale dtype |
|-----------|---------|-------------|
| float16 | int8 | float32 |
| bfloat16 | int8 | float32 |

### Constraints

- Input x must be a tensor with dimensions ranging from 2 to 8 (NPU API has a hard requirement of ≥ 2 dimensions)
- Input dtype only supports float16/bfloat16 (NPU API does not support float32)
- Quantization is performed as symmetric quantization (zero_point is always 0), and the scale is calculated based on the absolute maximum value per token
- Output shape is exactly the same as the input shape
- Prevention of zero tokens with all zeros: Golden data is applied to abs_max `clamp(min=1e-12)` Ensure that scale > 0 to avoid 0/0 NaN (NPU implements similar behavior; users should still avoid large amounts of all-zero inputs to prevent invalid numerical values)
- Golden data `round(x / scale)` Application `clamp(-128, 127)` Preventing truncation of int8 by 256 in rare value boundary scenarios
- Special value behavior (consistent with golden, torch CPU format): If a token contains NaN, then the output of that token is `scale` NaN,`y` All 0 (NaN converted to 0 by int8); if it contains ±Inf without NaN, then `scale` Output +Inf,`y` All 0; comparisons are based on NaN == NaN, with Inf matching the same sign.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `rank(x)`(Number of input dimensions) | 2 ~ 8 | NPU and API have a hard requirement of ≥ 2; measured values of cases.csv range from 2 to 5 |
| Dimensions and their sizes `dim_i` | 1 ~ 16384 | cases.csv measured minimum 2, maximum 16, 384 |
| Size of last-dim (quantization granularity, length per token) | 1 ~ 16384 | cases.csv measured 67 ~ 16, 384; Take the max-abs for each token along this dimension |
| Total number of tokens (product of leading dimensions) | 1 ~ 2^20 | cases.csv measured maximum of approximately 163K (11 × 13 × 17 × 67) |
| Total number of elements in the tensor. | 1 ~ 2^30 | cases.csv measured maximum of approximately 128M |
| Input dtype | float16 / bfloat16 | NPU API does not support float32 |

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

**int8 outputs a special threshold**:

Quantization operators output integers, and rounding operations involve rounding errors, allowing an absolute error of ±1:

| Output type | Threshold | Description |
|----------|------|------|
| int8 | 1.0 | Allowable \|actual - golden\| ≤ 1 |

**Pass condition**:`|actual - golden| ≤ threshold`


## 5. Standard Golden Code

```python
import torch
from typing import Tuple

"""
PyTorch golden reference implementation of DynamicQuant.

Per-token symmetric dynamic quantization along the last dimension, matching the default behavior of torch_npu.npu_dynamic_quant.
Returns both y and scale. Downstream W8A8 and KV-cache dequantization require scale, so it cannot be omitted.
"""
def dynamic_quant(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric dynamic quantization (axis = -1, dtype_max = 127 → int8)

    Args:
        x: Input tensor (fp16 / bf16), with dimensions ≥ 2

    Returns:
        y:     Quantized tensor (int8, shape identical to x)
        scale: Per-token dequantization coefficients (float32, shape = x.shape[:-1])
    """
    x_compute = x.to(torch.float32)
    abs_max = torch.max(torch.abs(x_compute), dim=-1, keepdim=True)[0]
    # Clamp(min=1e-12) prevents 0/0 NaN from being triggered by zero tokens
    scale_out = abs_max.clamp(min=1e-12) / 127.0
    # Clamp(-128, 127) prevents truncation of int8 by 256
    y = torch.clamp(torch.round(x_compute / scale_out), -128, 127).to(torch.int8)
    scale = scale_out.squeeze(-1).to(torch.float32)
    return y, scale
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# 2D per-token quant
x = torch.randn(1024, 1024, dtype=torch.float16, device="npu")
y, scale = cann_bench.dynamic_quant(x)
# y.shape = (1024, 1024), y.dtype = int8
# scale.shape = (1024,),    scale.dtype = float32

# 4D per-token quantization (quantization at the last dimension of each row)
x = torch.randn(2, 8, 256, 256, dtype=torch.bfloat16, device="npu")
y, scale = cann_bench.dynamic_quant(x)
# y.shape     = (2, 8, 256, 256), y.dtype     = int8
# scale.shape = (2, 8, 256),       scale.dtype = float32

# Downstream dequantization (typical usage)
dequant_x = y.to(torch.float32) * scale.unsqueeze(-1)
```
