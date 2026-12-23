# Cummin Operator API

## 1. Operator Overview

Calculate the cumulative minimum value in the input tensor.

**Main Use Cases**:
- Tracking of sliding minimum values in time series analysis
- Calculation of prefix minimum values in monotonic constraint optimization problems
- State transition assistance operations in dynamic programming

**Operator Characteristics**:
- Difficulty level: L2 (Reduction)
- P1 op: Direct alignment `torch.cummin` Official API, single input and dual output `(values, indices)`
- Cumulative reduction operation along a specified axis; the shape of values and indices is the same as the input

## 2. Operator Definition

### Formula

$$
y[i] = \min(x[0], x[1], \ldots, x[i]) \quad \text{along the specified axis}
$$

That is, for the $i$ th position of the output, its value is the minimum of all elements of the input from position 0 to the specified axis. $i$ The minimum value among all elements.

## 3. API Specification

### Prototype

```python
cann_bench.cummin(Tensor input, int dim) -> (Tensor values, Tensor indices)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| input | Tensor | Required | Input tensor |
| dim | int64 | Required | Axis for calculating the cumulative minimum value |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| values | The same as the input. | The same as the input. | Cumulative minimum value tensor |
| indices | The same as the input. | int64 | Index tensor corresponding to the cumulative minimum value |

### Data Types

| Input dtype | values dtype | indices dtype |
|-----------|--------------|---------------|
| float16  | float16  | int64 |
| float32  | float32  | int64 |
| int32    | int32    | int64 |
| bfloat16 | bfloat16 | int64 |

### Constraints

- `values` and `indices` Its shape is exactly the same as the input shape
- `dim` Supports negative indices (e.g., -1 represents the last dimension)
- The cumulative operation is performed sequentially from front to back along the specified axis
- `values` The dtype is the same as the input;`indices` Fixed as int64
- When there are equal minimum values along the axis,`indices` Updated to the most recently occurring index position (take the larger index if they are equal); consistent with `torch.cummin` The actual behavior of CPU has been verified through testing, and the golden output follows this pattern.
- Special value behavior (consistent with `torch.cummin` Consistent with testing results: Starting from the first NaN along the axis `values` Continuously output NaN,`indices` Stop at the position of the first NaN; ±Inf is compared according to its normal value (−Inf being the minimum value); comparisons are based on NaN == NaN.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `rank(x)`(Number of input dimensions) | 1 ~ 8 | cases.csv has been tested on dimensions ranging from 1 to 5. |
| The size of each dimension. `dim_i` | 1 ~ 1048576 | cases.csv has measured minimum values of 2, maximum values of 1, 000, and 003 |
| Total number of elements in the tensor. | 1 ~ 2^30 | cases.csv measures a maximum of approximately 256M |
| `dim` | -rank(x) ~ rank(x)-1 | Supports negative indices; measured values of cases.csv are -1 / 0 / 1 / 2 |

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


def cummin(input: torch.Tensor, dim: int):
    """Cummin operator Torch Golden reference implementation (P1 op, aligned with torch.cummin)

    Formula: values[i] = min(input[0], input[1],..., input[i]) along the specified axis
          indices[i] = argmin(input[0:i+1]) along the specified axis

    Args:
        input: Input tensor
        dim: Axis for calculating the cumulative minimum value

    Returns:
        torch.return_types.cummin (named tuple): (values, indices)
    """
    return torch.cummin(input, dim=dim)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1024, 1024, dtype=torch.float32, device="npu")
values, indices = cann_bench.cummin(x, dim=-1)   # Cumulative minimum value calculated along the last dimension

x = torch.randn(2, 8, 256, 256, dtype=torch.float16, device="npu")
values, indices = cann_bench.cummin(x, dim=2)    # Cumulative minimum value calculated along the 2 dimension
```
