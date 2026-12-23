# MaskedScale Operator API

## 1. Operator Overview

MaskedScale performs masking scaling on the input tensor, supporting different data type combinations of input tensor x and mask tensor.

**Main Use Cases**:
- Masking scaling in Transformer
- Masked multiplication implementation for Dropout
- Selective scaling in conditional computation

**Operator Characteristics**:
- Difficulty level: L1 (MaskPredicate)
- Dual-input, single-output, element-wise operation; the shapes of input x, mask, and output y must be consistent

## 2. Operator Definition

### Formula

$$
y = x \cdot mask \cdot scale
$$

## 3. API Specification

### Prototype

```python
cann_bench.masked_scale(Tensor x, Tensor mask, float scale=1.0) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensor |
| mask | Tensor | Required | Masked tensor, whose shape must match that of x |
| scale | float | 1.0 | Scaling factor |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as input x | Same as input x | Result of masking scaling |

### Data Types

Combinations of different data types allowed for x and mask:

| x dtype | mask dtype | y dtype |
|---------|-----------|---------|
| float16 | int8 / uint8 / float16 / bfloat16 / float32 | float16 |
| bfloat16 | int8 / uint8 / float16 / bfloat16 / float32 | bfloat16 |
| float32 | int8 / uint8 / float16 / bfloat16 / float32 | float32 |

### Constraints

- The shapes of input x and mask must be exactly the same, and the shape of output y must also be the same
- The output data type must be the same as that of input x
- Mask is typically set to 0 or 1, but not limited to this (continuous masking is also supported)

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `x` / `mask` Number of dimensions | 1 ~ 8 | cases.csv is tested for 1D to 5D; mask has the same shape as x |
| `x` / `mask` Size of each dimension | 1 ~ 1048576 | cases.csv measured in 2 to 1000007 across dimensions |
| `x` / `mask` Total number of elements | 1 ~ 64M | cases.csv is tested for ~1M to ~64M |
| `scale` | -1024.0 ~ 1024.0 | cases.csv is tested against -1.0 ~ 10.0 (including special values like inf/nan) |

Constraints:`mask` and `x` Shapes must be exactly the same; the output data type must be the same as that of `x` the input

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

def masked_scale(
    x: torch.Tensor, mask: torch.Tensor, scale: float = 1.0
) -> torch.Tensor:
    """
    Masking scaling of input tensors, supports different data types of x and mask

    Formula: y = x * mask * scale

    Args:
        x: Input tensor
        mask: Masked tensor
        scale: Scaling factor

    Returns:
        Masked scaling result
    """

    y = x * mask * scale
    return y.to(x.dtype)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1024, 1024, dtype=torch.float16, device="npu")
mask = torch.randint(0, 2, (1024, 1024), dtype=torch.int8, device="npu")
y = cann_bench.masked_scale(x, mask, scale=2.0)
```
