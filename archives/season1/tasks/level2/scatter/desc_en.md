# Scatter Operator API

## 1. Operator Overview

Update updates to data by index indices

**Main Use Cases**:
- Embedding table update and sparse gradient backpropagation
- One-hot encoding generation
- Message aggregation in graph neural networks (scatter_add)
- Construction and update of sparse tensors

**Operator Characteristics**:
- Difficulty level: L2 (ScatterUpdate)
- Three-input single-output, write the values of updates to the corresponding index positions in data according to the specified dimension

## 2. Operator Definition

### Formula

For 3D tensors, when dim=0:

$$
y[\text{index}[i][j][k]][j][k] = \text{src}[i][j][k]
$$

More generally, for any dimension dim:

$$
y[\text{index}_0][\text{index}_1] \cdots [\text{index}_{\text{dim}}] \cdots [\text{index}_{n-1}] = \text{updates}[i_0][i_1] \cdots [i_{n-1}]
$$

where $\text{index}_d = \text{indices}[i_0][i_1] \cdots [i_{n-1}]$ When $d = \text{dim}$Otherwise $\text{index}_d = i_d$.

When the reduce parameter is specified:
- **add**:$y[\ldots] = y[\ldots] + \text{updates}[\ldots]$
- **multiply**:$y[\ldots] = y[\ldots] \times \text{updates}[\ldots]$
- **amax**:$y[\ldots] = \max(y[\ldots], \text{updates}[\ldots])$
- **amin**:$y[\ldots] = \min(y[\ldots], \text{updates}[\ldots])$

## 3. API Specification

### Prototype

```python
cann_bench.scatter(Tensor data, int dim, Tensor indices, Tensor updates, str? reduce=None) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| data | Tensor | Required | Input data tensor |
| dim | int | Required | Along which dimension to scatter |
| indices | Tensor | Required | Index tensor, values must be within the range of [0, data.size(dim)) |
| updates | Tensor | Required | Update value tensor, with the same number of dimensions as data |
| reduce | str | None | Aggregation method, optional values: None (update), 'add', 'multiply', 'amin', 'amax' |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as data | Same as data | Output tensor, scatter result, same shape as data |

### Data Types

| data dtype | indices dtype | updates dtype | Output dtype |
|-----------|--------------|--------------|-----------|
| float16 | int32 / int64 | float16 | float16 |
| float32 | int32 / int64 | float32 | float32 |
| bfloat16 | int32 / int64 | bfloat16 | bfloat16 |
| int32 | int32 / int64 | int32 | int32 |
| int64 | int32 / int64 | int64 | int64 |

### Constraints

- The number of dimensions of data, indices, and updates must be the same
- The size of each dimension of indices cannot exceed the size of the corresponding data or updates
- The values in indices must be within the range of [0, data.size(dim))
- The dtype of updates and data must be the same
- The dtype of indices must be int32 or int64
- When reduce is None, it performs direct overwrite updates; when it is 'add', it performs accumulation; when it is 'multiply', it performs multiplication; when it is 'amax'/'amin', it takes the maximum/minimum value
- The output shape is exactly the same as the data shape
- When there are duplicate indices in indices:
  - `reduce=None`(Overwrite mode): The writing order is related to the specific implementation. Neither PyTorch nor NPU guarantees certainty. The final value may be any corresponding value `updates` Element
  - `reduce='add'/'multiply'/'amax'/'amin'`:The aggregate result is independent of order, and its semantics is equivalent to `scatter_reduce_(include_self=True)`

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `data` Number of dimensions | 1 ~ 8 | cases.csv is measured against 1 ~ 5.`data`,`indices`,`updates` The number of dimensions must be the same |
| `data` Dimensions and their sizes | 1 ~ 2097152 | cases.csv was tested against 2 ~ 1048583 (one-dimensional large tensor scenario) |
| `indices` Dimensions and their sizes | 1 ~ 2097152 | cases.csv was tested against 2 ~ 8193; each dimension ≤ the corresponding `data` Dimension size |
| `updates` Dimensions and their sizes | 1 ~ 2097152 | cases.csv was tested against 2 ~ 8193; the shape must be consistent with `indices` The output dtype must be consistent with... |
| `indices` Value | `[0, data.size(dim))` | cases.csv was tested to cover the entire index range |
| `dim` | 0 ~ 7 | cases.csv was tested against 0 / 1; negative indices are supported, and the equivalent range is `[-rank, rank-1]` |
| `reduce` | `None` / `add` / `multiply` / `amin` / `amax` | cases.csv was tested against all 5 values |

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
PyTorch golden reference implementation of Scatter.

Update updates to data by indices
Formula: y[index[i][j][k]] = src[i][j][k] (if dim == 0)
"""
def scatter(
    data: torch.Tensor, dim: int, indices: torch.Tensor, updates: torch.Tensor, reduce: str = None
) -> torch.Tensor:
    """
    Update updates to data by indices

    Formula: y[index[i][j][k]] = src[i][j][k] (if dim == 0)

    Args:
        data: Input data tensor
        dim: Along which dimension to scatter
        indices: Index tensor
        updates: Update value tensor
        reduce: Aggregation method (None /update, add, multiply, amin, amax)

    Returns:
        Output tensor, scatter result
    """

    y = data.clone()
    idx = indices.long()
    if reduce is None or reduce == 'update':
        y.scatter_(dim, idx, updates)
    elif reduce == 'add':
        y.scatter_add_(dim, idx, updates)
    elif reduce == 'multiply':
        y.scatter_reduce_(dim, idx, updates, reduce="prod", include_self=True)
    elif reduce == 'amin':
        y.scatter_reduce_(dim, idx, updates, reduce="amin", include_self=True)
    elif reduce == 'amax':
        y.scatter_reduce_(dim, idx, updates, reduce="amax", include_self=True)
    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

data = torch.randn(1024, 1024, dtype=torch.float16, device="npu")
indices = torch.randint(0, 1024, (1024, 512), dtype=torch.int32, device="npu")
updates = torch.randn(1024, 512, dtype=torch.float16, device="npu")
y = cann_bench.scatter(data, 1, indices, updates)  # dim= 1, direct update

# Reduce=Add mode
data = torch.randn(2048, 512, dtype=torch.float32, device="npu")
indices = torch.randint(0, 2048, (1024, 512), dtype=torch.int32, device="npu")
updates = torch.randn(1024, 512, dtype=torch.float32, device="npu")
y = cann_bench.scatter(data, 0, indices, updates, reduce="add")
```
