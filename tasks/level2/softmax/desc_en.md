# Softmax Operator API

## 1. Operator Overview

Calculate Softmax normalization along the specified dimension.

**Main Use Cases**:
- In the output layer of the classification model, convert logits into probability distributions.
- Calculate attention weights in the attention mechanism.
- Policy probability output in reinforcement learning.

**Operator Characteristics**:
- Difficulty level: L2 (Normalization)
- Single input single output, involving multiple calculations such as exponential operations, summation, division, etc.
- The output element values are within the range of [0, 1], and the sum along the specified dimension is 1.

## 2. Operator Definition

### Formula

**Basic formula**:

$$
y_i = \frac{\exp(x_i)}{\sum_{j}\exp(x_j)}
$$

Numerical stable version (internal implementation):

$$
y_i = \frac{\exp(x_i - \max(x))}{\sum_{j}\exp(x_j - \max(x))}
$$

where:
- `x_i` For the i-th element of the input tensor along the specified dim dimension
- The output satisfies `0 <= y_i <= 1` And `sum(y) = 1`(along the dim dimension)
- The numerical stable version subtracts the maximum value to avoid exponential overflow

## 3. API Specification

### Prototype

```python
cann_bench.softmax(Tensor x, int dim=-1) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensor |
| dim | int | -1 | Calculate the dimension of Softmax |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as input x | Same as input x | The tensor after Softmax normalization |

### Data Types

| x dtype | Output dtype |
|---------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- x can be a tensor of any dimension
- dim specifies the dimension for calculating Softmax, supports negative indices
- The output shape and dtype are exactly the same as the input
- Attention should be paid to numerical stability: The internal implementation should use the technique of subtracting the maximum value to avoid exponential overflow
- Special value behavior (must be consistent with `torch.nn.functional.softmax` All originate from `x - max(x)` Renormalization):
  - A certain slice contains any `+inf`(Whether or not it contains other finite/`-inf` elements at the same time): The entire slice is output `NaN` (`inf - inf = NaN` Propagated along the slice)
  - If a certain slice is entirely `-inf`: Output of the entire slice `NaN` (`max = -inf`,`-inf - (-inf) = NaN`)
  - A certain slice contains `-inf` and finite elements:`-inf` Position output `0`The finite element is normalized using the normal softmax function.
  - Input contains `NaN`: Output of the entire slice `NaN`

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `x` Number of dimensions | 1 ~ 8 | cases.csv has been tested on dimensions ranging from 2 to 5. |
| `x` Dimensions and their sizes | 1 ~ 2097152 | cases.csv measured for 2 to 1000003 |
| `dim` | `[-rank, rank-1]` | cases.csv measured -1 / 0 / 1 / 2; supports negative indices |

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
PyTorch golden reference implementation of Softmax.

Calculate Softmax normalization along the specified dimension

Formula:
    y_i = exp(x_i) / sum(exp(x_j))

Reference for PyTorch and API: torch.nn.functional.softmax.
    https://pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html

Parameters:
    - x: Enter any dimension to the size
    - dim: int, default -1 - Calculate the dimensions of Softmax
"""


def softmax(
    x: torch.Tensor,
    dim: int = -1
) -> torch.Tensor:
    """
    Calculate Softmax normalization along the specified dimension

    Args:
        x: Input tensor, any shape
        dim: Dimension of Softmax normalization, default is -1 (last dimension)

    Returns:
        Tensor after Softmax normalization, shape same as input
        Output element values within the range of [0, 1], and the sum along the dim dimension is 1

    Examples:
        >>> x = torch.randn(1024, 2048)
        >>> y = softmax(x, dim=-1)
    """
    y = torch.nn.functional.softmax(x, dim=dim)

    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1024, 2048, dtype=torch.float32, device="npu")

y = cann_bench.softmax(x, dim=-1)
y = cann_bench.softmax(x, dim=0)
y = cann_bench.softmax(x, dim=1)
```
