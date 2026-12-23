# AddRmsNormDynamicQuant Operator API

## 1. Operator Overview

Fusion of Add, RMSNorm, and dynamic quantization

**Main Use Cases**:
- Fusion of residual connection + normalization + quantization in large language model inference
- Integration of residual addition before RMSNorm and post-processing quantization in Transformer model
- Dynamic quantization preprocessing for low-precision inference of INT8

**Operator Characteristics**:
- Difficulty level: L3 (FusedComposite)
- Multi-input multi-output, fusion of Add, RMSNorm, and dynamic quantization operations
- Input x1 and x2 are tensors in ND format, with gamma as the scaling parameter

## 2. Operator Definition

### Formula

$$
y, xOut, scaleOut = \text{quantize}(\text{rmsnorm}(x_1 + x_2) \times \gamma)
$$

Specific steps:

1. **Add operation**:$xOut = x_1 + x_2$
2. **RMSNorm**:$y_{norm} = \frac{xOut}{\sqrt{\text{mean}(xOut^2) + \epsilon}} \times \gamma$
3. **Per-token symmetric dynamic quantization**(Along last-dim):
   - $scaleOut = \frac{\max_{\text{last-dim}}(|y_{norm}|)}{127}$ — Dequantization coefficient, shape = `x1.shape[:-1]`
   - $y = \text{round}(y_{norm} / scaleOut)$ — int8, shape = `x1.shape`
   - Used by downstream operators $scaleOut$ Restore to floating point:$x_{fp} = y \times scaleOut$

## 3. API Specification

### Prototype

```python
cann_bench.add_rms_norm_dynamic_quant(Tensor x1, Tensor x2, Tensor gamma, float epsilon) -> (Tensor y, Tensor xOut, Tensor scaleOut)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x1 | Tensor | Required | The 1th input tensor |
| x2 | Tensor | Required | The 2th input tensor |
| gamma | Tensor | Required | Scaling parameter |
| epsilon | float | 1e-6 | epsilon value |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as input x1 | int8 | Quantized output tensor |
| xOut | Same as input x1 | float16 / bfloat16 | Add result, x1 + x2 |
| scaleOut | `x1.shape[:-1]` | float32 | Dequantization coefficient per token (max/ 127); necessary for dequantization of downstream W8A8 / KV caches |

### Data Types

| Input (x1, x2, gamma) dtype | Output y dtype | Output xOut dtype | Output scaleOut dtype |
|---------------------------|-------------|----------------|-------------------|
| float16 | int8 | float16 | float32 |
| bfloat16 | int8 | bfloat16 | float32 |

### Constraints

- The shape and dtype of x1 and x2 must be consistent
- The dtype of gamma must be consistent with x1 and x2
- x1 in ND format
- epsilon is used for numerical stability of RMSNorm, default is 1e-6
- scaleOut shape = `x1.shape[:-1]`dtype = float32; semantics as follows:**Dequantization coefficient**(max/ 127), and `dynamic_quant` The output dtype must be consistent with...
- Quantized symmetrically (zero_point always equals 0), scale based on the absolute maximum value of last-dim per token
- Plus golden `clamp(min=1e-12)` To prevent 0 / 0 NaN from being triggered by zero inputs

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `M`(x1 / x2 in the 0 dimension, batch × seq) | 1 ~ 1048576 | cases.csv measured for 256 to 524288 |
| `N`(Last dimension of x1 / x2, hidden size) | 1 ~ 16384 | cases.csv measured from 128 to 16384; the last dimension of x2 / gamma must be equal to N |
| `epsilon` | 1e-12 ~ 1e-2 | cases.csv measured from 1e-6 to 1e-3; RMSNorm is a numerical stability item, default is 1e-6 |

Constraint: The shapes of x1 and x2 must be exactly the same as the dtype; the shape of gamma is `[N]` And the dtype is consistent with x1; normalization is performed along the last dimension.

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
import torch

"""
PyTorch golden reference implementation of AddRmsNormDynamicQuant.

Add, RMSNorm and per-token symmetrically quantified integration, alignment torch_npu. npu_add_rms_norm_dynamic_quant:
- scale is per-token inverse quantitative coefficient (max/ 127), Shape = x1. shape[:-1], dtype = fp32
- Downstream algorithms for scale reduction: x_fp = y_int8 * scale
"""
def add_rms_norm_dynamic_quant(
    x1: torch.Tensor,
    x2: torch.Tensor,
    gamma: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Formula:
        xOut     = x1 + x2
        y_norm   = xOut / sqrt(mean(xOut^2) + eps) * gamma
        scaleOut = row_max * (abs(y_norm)) / 127 # Anti-quantization coefficient, shape = x1, shape[:-1]
        yOut     = round(y_norm / scaleOut)         # int8, shape = x1.shape
    """

    out_dtype = x1.dtype
    x1 = x1.to(torch.float32)
    x2 = x2.to(torch.float32)
    gamma = gamma.to(torch.float32)

    xOut = x1 + x2
    variance = xOut.pow(2).mean(-1, keepdim=True)
    rms = torch.sqrt(variance + epsilon)
    y_norm = xOut / rms * gamma

    abs_max = y_norm.abs().amax(dim=-1, keepdim=True)
    scale_out = (abs_max.clamp(min=1e-12) / 127.0).to(torch.float32)
    y = torch.clamp((y_norm / scale_out).round(), -128, 127).to(torch.int8)
    scale = scale_out.squeeze(-1).to(torch.float32)

    return y, xOut.to(out_dtype), scale
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x1 = torch.randn(2, 4096, dtype=torch.float16, device="npu")
x2 = torch.randn(2, 4096, dtype=torch.float16, device="npu")
gamma = torch.ones(4096, dtype=torch.float16, device="npu")

y, xOut, scaleOut = cann_bench.add_rms_norm_dynamic_quant(x1, x2, gamma, 1e-6)  # Quantization of INT8
```
