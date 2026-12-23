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
- **Scoring case conventions.**:`reduce=None` The scoring case ensures. `indices` No duplicates at the target position (behavior covering ambiguity does not count towards scoring); duplicate indices only appear with each reduce aggregation mode.
- Update cases generate a unique index according to the case seed; indices that meet the constraints remain unchanged after preprocessing. For multi-dimensional inputs, the indices within each target slice must be unique, and the index values must be within the valid range of the target dimension.
- Special value behavior: When reduce = None, data is only written without arithmetic operations; NaN/±Inf is retained as is; under reduce aggregation mode, operations are performed according to IEEE rules; comparisons are made according to NaN == NaN, with Inf matching the same sign.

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
    data: torch.Tensor,
    dim: int,
    indices: torch.Tensor,
    updates: torch.Tensor,
    reduce: str = None,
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
    if reduce is None or reduce == "update":
        y.scatter_(dim, idx, updates)
    elif reduce == "add":
        y.scatter_add_(dim, idx, updates)
    elif reduce == "multiply":
        y.scatter_reduce_(dim, idx, updates, reduce="prod", include_self=True)
    elif reduce == "amin":
        y.scatter_reduce_(dim, idx, updates, reduce="amin", include_self=True)
    elif reduce == "amax":
        y.scatter_reduce_(dim, idx, updates, reduce="amax", include_self=True)
    return y


def get_input(
    data: torch.Tensor,
    indices: torch.Tensor,
    updates: torch.Tensor,
    dim: int = 0,
    reduce: str = None,
    **kwargs,
):
    """Preserve valid update indices; normalize ambiguous duplicate-index inputs.

    Official update cases generate unique indices using their case seed. Inputs
    that already meet the update contract retain their original tensor object.
    Reduction cases retain their original indices, including repeated entries.
    """
    # Exchangeable reduction: Duplicate indices are well-defined, maintaining the original distribution.
    if reduce not in (None, "update"):
        return [data, indices, updates]

    ndim = indices.dim()
    dim_n = dim if dim >= 0 else ndim + dim
    D = int(data.shape[dim_n])
    n = int(indices.shape[dim_n])
    if D == 1 and n >= 1:
        return [data, torch.zeros_like(indices), updates]
    if n <= 1:
        return [data, indices, updates]
    if n > D:
        # The principle of the drawer: If unique indices do not exist, they are kept as they are (this step is not performed for current task suites).
        return [data, indices, updates]

    ordered = indices.movedim(dim_n, -1).sort(dim=-1).values
    in_bounds = bool(((indices >= 0) & (indices < D)).all())
    if in_bounds and not bool((ordered[..., 1:] == ordered[..., :-1]).any()):
        return [data, indices, updates]

    # Replace dim with the last dimension and flatten the leading dimension -> (slices, n), sampling independently for each slice.
    moved = indices.movedim(dim_n, -1)
    moved_shape = moved.shape
    slices = moved.numel() // n

    g = torch.Generator().manual_seed(0)  # Fixed seeds: Must be reproducible across evaluations
    out = torch.empty(slices, n, dtype=torch.int64)
    # Block limit for peak memory: The temporary displacement amount is chunk*D, and the maximum number of cases that can be processed is slices*D, up to 49.7M.
    chunk = max(1, min(slices, (1 << 22) // D or 1))
    for start in range(0, slices, chunk):
        stop = min(start + chunk, slices)
        # argsort(rand) means random displacement; taking the first n items yields n unique indices within [0, D).
        out[start:stop] = torch.rand(stop - start, D, generator=g).argsort(dim=1)[:, :n]

    new_indices = out.reshape(moved_shape).movedim(-1, dim_n).contiguous()
    new_indices = new_indices.to(dtype=indices.dtype, device=indices.device)
    return [data, new_indices, updates]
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
