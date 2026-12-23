# ScatterBlockUpdate Operator API

## 1. Operator Overview

ScatterBlockUpdate operator

**Main Use Cases**:
- Embedding table lookup and indexing
- Sequence feature extraction
- Top-K result retrieval

**Operator Characteristics**:
- Difficulty level: L3 (IndexGather)
- 3 inputs, 1 outputs, 0 attribute parameters
- Supports input in ND format

## 2. Operator Definition

### Formula

Let:
- `input` The shape be $(b_n, b_s, D)$
- `indices` The shape be $(T, 2)$, where $T$ Number of index entries to be updated
- `update` The shape be $(T, D)$

The operator is `input` above**In-place**Cover each row by index`output` That is, the updated version `input`(Both are the same block of memory)

$$
output = input
$$

$$
output\bigl[indices[k, 0],\; indices[k, 1],\; :\bigr] = update[k, :], \quad k = 0, 1, \dots, T-1
$$

where $indices[k, 0]$ and $indices[k, 1]$ Representing the position on $k$ Updates are located in `input` Positions on the 0 dimension and the 1 dimension`output` and `input` Share the same block of memory (in-place update); rows not touched by the index do not generate any read or write traffic. The index must not contain duplicate elements.

## 3. API Specification

### Prototype

```python
cann_bench.scatter_block_update(Tensor input, Tensor indices, Tensor update) -> Tensor input
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| input | Tensor | Required | Input tensor `input` |
| indices | Tensor | Required | Input tensor `indices` |
| update | Tensor | Required | Input tensor `update` |


### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| input | Dimension (shape) | bfloat16/float16/float32/int8 | Output tensor `input` |


### Data Types

| Parameter | Data Types | Data format | Discontinuous Tensor | Tensor to be updated, in-place update; required parameter, cannot be empty Tensor | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `input` | FLOAT16, BFLOAT16, FLOAT32, INT8 | ND | ($b_n$, $b_s$, $D$) | Supported | Index; required parameter, cannot be empty Tensor, no duplicate elements allowed |
| `indices` | INT32, INT64 | ND | ($T$, 2) | Supported | Update value; required parameter, cannot be empty Tensor |
| `update` | and `input` The output dtype must be consistent with... | and `input` The output dtype must be consistent with... | ($T$, $D$) | Supported | Update values. Required; must not be an empty Tensor. |
| `input`(Output) | Same as the input `input` The output dtype must be consistent with... | ND | ($b_n$, $b_s$, $D$) | - | Output tensor after in-place update |

### Constraints

1. **Input constraints**:
   - Input Tensor `input`,`indices`,`update` Must not be empty and must be a Device-side Tensor;
   - All input/output Tensors support only the following data formats `ACL_FORMAT_ND`;
2. **Memory Constraints**:
   - The Workspace memory needs to be requested on the Device side, and its size must strictly match the first section of the API return value.
   - Non-continuous Tensors do not need to be converted into continuous ones in advance; the operator handles this internally.

#### Specification Constraints

| Specification Items | Specifications | Specification Description |
| :--- | :--- | :--- |
| `b_n` | 1 ~ 16384 | `b_n` Supports values within the range of 1 to 16384. |
| `b_s` | 1 ~ 1024 | `b_s` Supports values within the range of 1 to 1024. |
| `D` | 1 ~ 256 | `D` Supports values within the range of 1 to 256. |
| `T` | 1 ~ 262144 | `T` Supports values within the range of 1 to 262144. |

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `ndim`(Number of input dimensions) | 2 ~ 3 | Cases: Actual measurement range |
| `dim_0`(Size of the 0 dimension) | 1 ~ 1048577 | Cases: Actual measurement range |
| `dim_1`(Size of the 1 dimension) | 1 ~ 2048 | Cases: Actual measurement range |
| `dim_2`(Size of the 2 dimension) | 1 ~ 2048 | Cases: Actual measurement range |
| `dtype` | bfloat16, float16, float32, int32, int64, int8 | Cases: Actual coverage |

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

import os
import torch
import random
import numpy as np
from typing import Optional


def make_noncontig(tensor: torch.Tensor, pad: int, dim: int, device: str):
    """Pasting after the given dimensions to keep the scales off-line at that dimension."""
    shape = list(tensor.shape)
    shape[dim] += pad
    padded = torch.zeros(shape, dtype=tensor.dtype, device=device)
    slices = [slice(None)] * tensor.dim()
    slices[dim] = slice(0, tensor.shape[dim])
    padded[tuple(slices)] = tensor
    return padded[tuple(slices)]


def get_input(input, indices, update, **kwargs):
    """
    Make a ruled structure for indices, and map T updates to the (bn, bs) position of input by line priority.
    If the case name contains noncontigiguous, input is constructed as a non-continuous number of 1 dimensions.
    """
    bn, bs, D = input.shape
    T, _ = indices.shape

    # Construction rule index: The 0 column is divided into blocks by bs, and the 1 column is cycled within each block.
    indices_flat = torch.arange(T, dtype=torch.int32, device=input.device)
    col1 = indices_flat // bs
    col2 = indices_flat % bs
    indices = torch.stack([col1, col2], dim=1)

    # Handling discontinuous input scenarios
    case_name = kwargs.get("case_name", "")
    case_idx = kwargs.get("case_idx", 0)
    if "noncontiguous" in case_name:
        random.seed(case_idx)
        pad = random.randint(1, 128)
        input = make_noncontig(input, pad=pad, dim=1, device=str(input.device))

    return (input, indices, update)


def scatter_block_update(
    input: torch.Tensor, indices: torch.Tensor, update: torch.Tensor
):
    """
    PyTorch golden reference implementation of ScatterBlockUpdate.

    Formula: scatter_block_update(...)
    """
    # Make a copy of input to avoid modifying it
    output = input.clone()
    if indices.shape[0] == 0:
        return output

    # The task requires distinct destination blocks. Assign those blocks in one
    # operation instead of dispatching a Python slice assignment for every row.
    # Keep the row-wise behavior for malformed update shapes: missing rows
    # raise, extra rows are ignored, and a flat update is not broadcast.
    if (
        indices.dtype in (torch.int32, torch.int64)
        and update.ndim == 2
        and update.shape[0] == indices.shape[0]
    ):
        rows, cols = indices.to(torch.int64).unbind(dim=1)
        # Normalize negative indices for duplicate detection only. Use the
        # original indices for assignment so out-of-bounds indices still fail.
        canonical_rows = torch.where(rows < 0, rows + input.shape[0], rows)
        canonical_cols = torch.where(cols < 0, cols + input.shape[1], cols)
        destinations = canonical_rows * input.shape[1] + canonical_cols
        if torch.unique(destinations).numel() == indices.shape[0]:
            output[rows, cols, :] = update.to(dtype=output.dtype)
            return output

    # Preserve the historical last-write-wins behavior for duplicate indices,
    # even though such inputs are outside the task's distinct-index contract.
    for k in range(indices.shape[0]):
        idx0 = indices[k, 0].item()
        idx1 = indices[k, 1].item()
        output[idx0, idx1, :] = update[k, :]
    return output
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

input = torch.randn(2048, 128, 1, dtype=torch.bfloat16, device="npu")
indices = torch.randn(2048, 2, dtype=torch.int32, device="npu")
update = torch.randn(2048, 1, dtype=torch.bfloat16, device="npu")
input = cann_bench.scatter_block_update(input, indices, update)
```
