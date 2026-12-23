# WeightQuantBatchMatmul Operator API

## 1. Operator Overview

Weight-based batch matrix multiplication operator, supports inverse quantization calculations for weights.

**Main Use Cases**:
- Acceleration of weight-based quantization in large language model inference
- Matrix multiplication calculations for low-precision (INT8) quantization models
- Quantized matrix operations in model compression and deployment scenarios

**Operator Characteristics**:
- Difficulty level: L3 (Contraction)
- Multi-input (x, weight, antiquantScale, optional antiquantOffset, optional bias) single-output
- Weight is the quantized weight (INT8), converted to floating-point through inverse quantization parameters before participating in matrix multiplication

## 2. Operator Definition

### Formula

$$
y = x \times \text{ANTIQUANT}(weight) + bias
$$

The inverse quantization formula is:

$$
\text{ANTIQUANT}(weight) = (weight + \text{antiquantOffset}) \times \text{antiquantScale}
$$

**Calculation steps**:
1. Perform inverse quantization (ANTIQUANT) on the quantized weight matrix
2. Execute matrix multiplication $x \times \text{ANTIQUANT}(weight)$
3. Add bias (optional)

## 3. API Specification

### Prototype

```python
cann_bench.weight_quant_batch_matmul(Tensor x, Tensor weight, Tensor antiquantScale, Tensor? antiquantOffset=None, Tensor? bias=None) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Left input matrix, shape is [M, K], dtype is float16 / bfloat16 |
| weight | Tensor | Required | Right input matrix (quantized weight), shape is [K, N], dtype is int8 |
| antiquantScale | Tensor | Required | Inverse quantization scale parameter, shape is [N] or [1, N], dtype is the same as x |
| antiquantOffset | Tensor | None | Inverse quantization offset parameter (optional), shape is the same as antiquantScale |
| bias | Tensor | None | Bias tensor (optional), shape is [N] or [1, N], dtype is float16 (when x = float16) or float32 (when x = bfloat16) |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [M, N] | Same as x | Output tensor |

### Data Types

| x dtype | weight dtype | antiquantScale dtype | antiquantOffset dtype | bias dtype | Output dtype |
|---------|-------------|---------------------|----------------------|-----------|-----------|
| float16 | int8 | float16 | float16 | float16 | float16 |
| bfloat16 | int8 | bfloat16 | bfloat16 | float32 | bfloat16 |

### Constraints

- The shape of x is [M, K], the shape of weight is [K, N], matrix multiplication requires K dimensions to be equal
- The shape of antiquantScale is [N] or [1, N], corresponding to the N dimensions of weight
- antiquantOffset (optional) has the same shape as antiquantScale
- bias (optional): shape is either [N] or [1, N]
- The dtype of antiquantScale / antiquantOffset must be the same as that of x (float16 / bfloat16)
- Rules for the dtype of bias: If x is float16, then bias must be float16; if x is bfloat16, then bias must be float32

### Supported Scope

The supported range of each dimension of the input tensor and parameters (refer to) `torch_npu.npu_weight_quant_batchmatmul` Quantization per channel for int8:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `M`(Row for x / Output row) | 1 ~ 512 | Main decode scenarios; measured 1 ~ 128 for cases.csv |
| `K`(Dimension of contraction) | 1 ~ 65535 | The K value of x and weight must be equal; typical hidden/intermediate scale; measured 2048 ~ 28672 for cases.csv |
| `N`(Column of weight / Output column) | 1 ~ 65535 | The last dimension of antiquantScale / antiquantOffset / bias equals N; typical hidden/intermediate scale; measured 1408 ~ 14336 for cases.csv |
| `antiquantOffset` | optional | Measured null for both cases.csv and non-null |
| `bias` | optional | Measured null for both cases.csv and non-null |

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
PyTorch golden reference implementation of WeightQuantBatchMatmul.

Weighting batch matrix multiplication operator
Formula: y = x @ ANTIQUANT(weight) + bias
      ANTIQUANT(weight) = (weight + antiquantOffset) * antiquantScale
"""
def weight_quant_batch_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    antiquantScale: torch.Tensor,
    antiquantOffset: torch.Tensor = None,
    bias: torch.Tensor = None
) -> torch.Tensor:
    """
    Weighting batch matrix multiplication operator

    Formula: y = x @ ANTIQUANT(weight) + bias
          ANTIQUANT(weight) = (weight + antiquantOffset) * antiquantScale

    Args:
        x: Left input matrix, shape [M, K], dtype float16 / bfloat16
        weight: Right input matrix (weighted), shape [K, N], dtype int8
        antiquantScale: Inverse quantization scale parameter, shape is [N] or [1, N]
        antiquantOffset: Inverse quantization offset parameter (optional), shape is the same as antiquantScale
        bias: Bias tensor (optional), shape is [N] or [1, N]

    Returns:
        Output tensor, shape is [M, N], dtype is the same as x
    """

    # Inverse quantization of weight: (weight + antiquantOffset) * antiquantScale
    weight_float = weight.float()  # [K, N]
    scale_float = antiquantScale.float()  # [N] or [1, N]

    if antiquantOffset is not None:
        offset_float = antiquantOffset.float()
        weight_dequant = (weight_float + offset_float) * scale_float
    else:
        weight_dequant = weight_float * scale_float

    # Matrix multiplication: [M, K] @ [K, N] = [M, N]
    x_float = x.float()
    y_float = torch.matmul(x_float, weight_dequant)

    # Add bias (optional)
    if bias is not None:
        bias_float = bias.float()
        y_float = y_float + bias_float

    y = y_float.to(x.dtype)
    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# LLaMA-7B attention O proj, single decode (M=1)
# x: [M, K] = [1, 4096]
x = torch.randn(1, 4096, dtype=torch.float16, device="npu")
# weight: [K, N] = [4096, 4096]
weight = torch.randint(-128, 127, (4096, 4096), dtype=torch.int8, device="npu")
# antiquantScale: [N] = [4096]
antiquantScale = torch.randn(4096, dtype=torch.float16, device="npu") * 0.05 + 0.05
# antiquantOffset: [N] = [4096] (optional)
antiquantOffset = torch.randn(4096, dtype=torch.float16, device="npu") * 0.1
# Bias: [N] = [4096] (optional)
bias = torch.randn(4096, dtype=torch.float16, device="npu") * 0.1

y = cann_bench.weight_quant_batch_matmul(x, weight, antiquantScale, antiquantOffset, bias)
# y shape: [M, N] = [1, 4096]
```
