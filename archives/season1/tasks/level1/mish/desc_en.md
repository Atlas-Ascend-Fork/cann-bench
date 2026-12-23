# Mish Operator API

## 1. Operator Overview

Mish is a self-regulatory non-monotonic neural network activation function that has smooth, non-monotonic properties. In some scenarios, its performance is better than ReLU and Swish.

**Main Use Cases**:
- Activation layer for object detection models such as YOLOv4/v5
- Activation function to replace ReLU in deep convolutional networks
- Deep learning models requiring smooth gradients

**Operator Characteristics**:
- Difficulty level: L1 (Elementwise)
- Single input, single output, element-wise operation. The output shape is exactly the same as the input shape.
- Supports input dimensions from 0 to 8

## 2. Operator Definition

### Formula

$$
y = x \cdot \tanh(\text{softplus}(x)) = x \cdot \tanh(\ln(1 + e^x))
$$

### Special Cases

| Input | Output |
|------|------|
| x = 0 | y = 0 |
| x → +∞ | y → x (approaching identity) |
| x → -∞ | y → 0 |

## 3. API Specification

### Prototype

```python
cann_bench.mish(Tensor x) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input a tensor, supporting dimensions from 0 to 8 |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as input x | Same as input x | Mish activation result |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- The output shape is exactly the same as the input shape, and the output dtype is the same as the input dtype)
- No additional attributes or parameters

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `x` Number of dimensions (ndim) | 1 ~ 8 | cases.csv measured for 1 to 5 |
| `x` Single-dimensional size | 1 ~ 16384 | cases.csv measured for 2 to 8193 |
| `x` Total number of elements | 1 ~ 64M | cases.csv measured from ~1M to 64M  |

Constraint: output shape must be exactly the same as input shape, no broadcasting; no additional attributes.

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

def mish(
    x: torch.Tensor
) -> torch.Tensor:
    """
    Self-regulatory non-monotonic neural network activation function

    Formula: y = x * tanh(softplus(x))

    Args:
        x: Input tensor

    Returns:
        Output tensor, Mish activation result
    """
    return torch.nn.functional.mish(x)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1024, 1024, dtype=torch.float32, device="npu")
y = cann_bench.mish(x)
```
