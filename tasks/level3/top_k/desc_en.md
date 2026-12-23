# TopK Operator API

## 1. Operator Overview

Returning k largest or smallest elements and their indices.

**Main Use Cases**:
- Selecting the k most qualified candidates in a recommendation system
- Obtaining the Top-K predicted categories and their confidence levels in classification tasks
- Accelerating partial sorting in search and ranking scenarios
- MoE (Mixture of Experts): Selecting the Top-K experts in routing

**Operator Characteristics**:
- Difficulty level: L3 (SortSelect)
- Single input, dual output (values and indices), supports input dimensions from 1 to 8, supports selecting the k largest or smallest elements along a specified dimension

## 2. Operator Definition

### Formula

$$
y, idx = \text{topk}(x, k, dim)
$$

Performing partial sorting on the input tensor x along the specified dimension dim, returning the k largest values (when largest=true) or the k smallest values (when largest=false) along with their corresponding indices

## 3. API Specification

### Prototype

```python
cann_bench.top_k(Tensor x, int k, int dim, bool largest) -> (Tensor y, Tensor idx)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensor, supports dimensions from 1 to 8 |
| k | int | Required | Number of topk elements returned (range: 1 <= k <= dim_size) |
| dim | int | Required | Sorting dimension (range: -ndim to ndim - 1) |
| largest | bool | true | Whether to return the largest value (returns the smallest value if false) |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as the input, but the size of the dim dimension becomes k | Same as input x | Output tensor, containing the values of the topk elements |
| idx | Same as y | int64 | Output index tensor (always int64) |

### Data Types

| Input dtype | Output dtype (y) | Output dtype (idx) |
|-----------|---------------|-----------------|
| int8 | int8 | int64 |
| uint8 | uint8 | int64 |
| int32 | int32 | int64 |
| int64 | int64 | int64 |
| float16 | float16 | int64 |
| float32 | float32 | int64 |
| bfloat16 | bfloat16 | int64 |

### Constraints

- The input supports tensors with dimensions ranging from 1 to 8
- The valid range is 1 <= k <= the size of the specified dimension
- dim supports negative indices, with a range of -ndim to ndim - 1
- Returns the k largest elements when largest=true, and the k smallest elements when largest=false
- Output shape is the same as the input, only the size of the dim dimension becomes k
- Tie behavior: When there are equal values for the kth place, determine which index to select**No guarantee** (`torch.topk` In parallel paths, it is an uncertain behavior, verified through actual testing); scoring is determined in a non-sequential manner —`values` Multisets must be consistent,`indices` Only validity verification is performed (the specified element must meet the top-k criteria).

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `ndim`(Number of input dimensions) | 1 ~ 8 | cases.csv has been tested for 1D / 2D / 3D / 4D / 5D |
| `x.shape[i]`(Sizes of each dimension) | 1 ~ 2^23 | cases.csv measured; 2 ~ 1048576 (1D maximum 1048576; 2D maximum single-dimensional 8193 (case 18: [255, 8193])); high-dimensional like 5D maximum 1013) |
| `numel(x)`(Total number of elements) | 1 ~ 2^26 | cases.csv measured ~917K ~ 64M |
| `k` | 1 ~ 2048 | cases.csv measured for 7 ~ 2000; constraint 1 ≤ k ≤ x.shape, [dim] |
| `dim` | -ndim ~ ndim-1 | cases.csv measured 0 / 1 / 2 / -1; supports negative indices |
| `largest` | {true, false} | cases.csv measured with both true / false coverage |
| `x.dtype` | int8 / uint8 / int32 / int64 / float16 / float32 / bfloat16 | cases.csv measured for int32 / int64 / float16 / float32 / bfloat16 (int8 / uint8 declared supported but not covered in cases) |

Constraints:`k` must satisfy `1 ≤ k ≤ x.shape[dim]`;`dim` Must be within the `[-ndim, ndim-1]` range; output `y` Shape and `x` the same but `y.shape[dim] = k`,`idx` and `y` with consistent shape and fixed dtype as int64.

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
PyTorch golden reference implementation of TopK.

Returning the k largest or smallest elements and their indices
Formula: y, idx = topk(x, k, dim)
"""
def top_k(
    x: torch.Tensor, k: int, dim: int, largest: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returning the k largest or smallest elements and their indices

    Formula: y, idx = topk(x, k, dim)

    Args:
        x: Input tensor
        k: Number of top k elements returned (range: 1 <= k <= dim_size)
        dim: Sorted dimension (range: -ndim ~ ndim - 1)
        largest: Whether to return the maximum value (returning the minimum value if false)

    Returns:
        y, idx
    """

    values, indices = torch.topk(x, k=k, dim=dim, largest=largest)
    return values, indices
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1024, 1024, dtype=torch.float16, device="npu")
y, idx = cann_bench.top_k(x, 10, -1, True)  # Take the largest 10 elements per row

x = torch.randn(2, 8, 256, 256, dtype=torch.float32, device="npu")
y, idx = cann_bench.top_k(x, 10, -1, False)  # Take the smallest 10 elements per row
```
