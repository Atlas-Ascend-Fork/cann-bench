# Maximum Operator API

## 1. Operator Overview

Returns the maximum value between the two input tensors, supports broadcasting.

**Main Use Cases**:
- Implementation of activation function for ReLU (compared to taking the maximum with zero)
- Threshold limit in gradient clipping
- Selection of maximum value per element in multi-path feature fusion
- Lower bound constraint in numerical computation

**Operator Characteristics**:
- Difficulty level: L2 (Broadcast)
- Dual input, single output, element-wise operation, input supports broadcasting

## 2. Operator Definition

### Formula

$$
y = \max(x_1, x_2)
$$

Element-wise comparison $x_1$ and $x_2$Returns the larger value at each position

## 3. API Specification

### Prototype

```python
cann_bench.maximum(Tensor x1, Tensor x2) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x1 | Tensor | Required | The 1th input tensor |
| x2 | Tensor | Required | The 2th input tensor |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Broadcasted shape | Consistent with input | Output tensor, the maximum value between the two inputs |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| bfloat16 | bfloat16 |
| float16 | float16 |
| float32 | float32 |
| int8 | int8 |
| int32 | int32 |
| int64 | int64 |

### Constraints

- Two input shapes are as follows [Broadcasting according to PyTorch standard](https://pytorch.org/docs/stable/notes/broadcasting.html) Alignment: Right-alignment. The dimensions must be equal, or one side should be 1 (otherwise, it is considered 1). The output shape takes the maximum of each pair of dimensions. For example `[2,3,17,1024,101]` × `[1,1,1,1,101]` → `[2,3,17,1024,101]`
- The data types of the two input tensors must be the same
- Supports floating-point types (bfloat16, float16, float32) and integer types (int8, int32, int64)
- When the input contains NaN, the behavior is consistent with PyTorch. `torch.maximum` NaN will be propagated.
- When the input contains inf/-inf, it will be processed according to the normal numerical comparison rules.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `x1` rank | 1 ~ 8 | cases.csv is tested for 1D to 5D |
| `x2` rank | 1 ~ 8 | cases.csv has been tested for 1D to 5D; broadcasting to the right-alignment according to PyTorch, and the rank can be different `x1` Different |
| `x1` Dimensions and their sizes | 1 ~ 2097152 | cases.csv measured for 2 to 1000007 |
| `x2` Dimensions and their sizes | 1 ~ 2097152 | cases.csv measured 1 ~ 1000007; if it is 1, it indicates that this dimension participates in broadcasting |
| Total number of elements after broadcasting | ≤ 2 ^ 28 (approximately 256M) | The maximum 8192 × 16384 measured for cases.csv is 128M (case 6) |

Constraints:
- `x1` and `x2` The dtype must be strictly equal
- `x1` and `x2` The shape is determined according to [Broadcasting according to PyTorch standard](https://pytorch.org/docs/stable/notes/broadcasting.html) Right-alignment: The dimensions must be equal, or one side should be 1 (otherwise, it is considered 1); the output shape takes the maximum of each pair of dimensions
- The shape and dtype of the output tensor are determined by the broadcasting rules and the input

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
PyTorch golden reference implementation of Maximum.

Return the maximum value from the two input tensors, supports broadcasting
Formula: y = max(x1, x2)
"""
def maximum(
    x1: torch.Tensor, x2: torch.Tensor
) -> torch.Tensor:
    """
    Return the maximum value from the two input tensors, supports broadcasting

    Formula: y = max(x1, x2)

    Args:
        x1: The 1th input tensor
        x2: The 2th input tensor

    Returns:
        Output tensor, the maximum value from the two inputs
    """

    y = torch.maximum(x1, x2)
    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x1 = torch.randn(1024, 1024, dtype=torch.float16, device="npu")
x2 = torch.randn(1024, 1024, dtype=torch.float16, device="npu")
y = cann_bench.maximum(x1, x2)

# Broadcasting scenario: Scalar broadcasting
x1 = torch.randn(2, 8, 256, 256, dtype=torch.float32, device="npu")
x2 = torch.tensor([0.0], dtype=torch.float32, device="npu")
y = cann_bench.maximum(x1, x2)  # Similar to ReLU

# Integer types
x1 = torch.randint(-128, 127, (512, 512, 4), dtype=torch.int8, device="npu")
x2 = torch.randint(-10, 10, (1, 512, 1), dtype=torch.int8, device="npu")
y = cann_bench.maximum(x1, x2)
```
