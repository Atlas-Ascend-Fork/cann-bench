# ArgMax Operator API

## 1. Operator Overview

Return the index of the maximum value in the specified dimension of the tensor.

**Main Use Cases**:
- Obtain the predicted category in classification tasks (take the category index corresponding to the maximum logits)
- Calculate accuracy for Top-1
- Select the token with the highest probability in Greedy Decoding

**Operator Characteristics**:
- Difficulty level: L2 (SortSelect)
- P1 op: Direct alignment `torch.argmax` Official API
- Single input, single output, reduction operation along specified dimensions; input supports 0 - 8 dimensions

## 2. Operator Definition

### Formula

$$
\text{indices} = \arg\max_{axis=dim}(input)
$$

Returns the input tensor `input` In the specified dimension `dim` Index position of the maximum value

## 3. API Specification

### Prototype

```python
cann_bench.arg_max(Tensor input, int dim, bool keepdim=False) -> Tensor indices
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| input | Tensor | Required | Input tensor |
| dim | int64 | Required | Calculate the dimension of argmax |
| keepdim | bool | False | Whether to retain the reduction dimension |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| indices | Non-scalar inputs:`keepdim=True` When dim is present, the rank is the same as that of input, and the output shape is 1;`keepdim=False` When dim is not present, it is removed. For scalar inputs, the output shape is `[]`This does not apply. `keepdim` Impact | int64 | The tensor of the index of the maximum value |

### Data Types

| Input dtype | indices dtype |
|-----------|---------------|
| float16  | int64 |
| float32  | int64 |
| bfloat16 | int64 |
| int32    | int64 |
| int64    | int64 |

### Constraints

- The input supports tensors with dimensions ranging from 0 to 8
- For non-scalar inputs, `dim` Negative indices are supported (e.g., -1 represents the last dimension); for scalar inputs (rank= 0), `dim` can take `0` or `-1`, the output is a value `0` int64 scalar index
- `indices` The dtype is fixed to int64
- When `dim` When there are multiple identical maximum values in the dimension, return the position of the first occurrence (with the smallest index) `torch.argmax` (Number of input dimensions)
- Special value behavior (consistent with `torch.argmax` Consistent, as verified by actual measurement): When slicing contains NaN, NaN is considered the maximum value. The index of the first NaN is returned; ±Inf participates in the comparison at normal size.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `rank(input)`(Number of input dimensions) | 0 ~ 8 | cases.csv has been tested on dimensions ranging from 1 to 5. |
| The size of each dimension. `dim_i` | 1 ~ 2097152 | cases.csv has measured minimum values of 2, maximum values of 1, 048, and 583 |
| Total number of elements in the tensor. | 1 ~ 2^30 | The measured maximum value of cases.csv is approximately 67M (8192 × 8192) |
| `dim` | When rank(input) ≥ 1, the result is -rank(input) ~ rank(input) -1; when rank(input)= 0, the result is `0` or `-1` | Supports negative indices; measured values of cases.csv are -1 / 0 / 1 / 2 |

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

> **Note**:argmax outputs int64 indices, does not participate in floating-point verification for MERE / MARE, uses bitwise-equal or mismatch-rate to determine (see integer output branch in test_baseline_prec.py).


## 5. Standard Golden Code

```python
import torch


def arg_max(input: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    """ArgMax operator Torch Golden reference implementation (P1 op, aligned with torch.argmax)

    Formula: indices = argmax(input, dim=dim)

    Args:
        input: Input tensor
        dim: Dimension for calculating argmax
        keepdim: Whether to retain the reduction dimension, default False

    Returns:
        indices (int64): maximum value index tensor
    """
    return torch.argmax(input, dim=dim, keepdim=keepdim)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1024, 1024, dtype=torch.float32, device="npu")
indices = cann_bench.arg_max(x, dim=-1)            # Takes argmax along the last dimension, with output shape of [1024]

x = torch.randn(2, 8, 256, 256, dtype=torch.float16, device="npu")
indices = cann_bench.arg_max(x, dim=2, keepdim=True)  # Output shape: [2, 8, 1, 256]
```
