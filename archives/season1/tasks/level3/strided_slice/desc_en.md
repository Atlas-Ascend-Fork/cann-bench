# StridedSlice Operator API

## 1. Operator Overview

Use a step size to multi-dimensional slice the input tensor, extracting sub-tensors. Supports functions such as begin_mask, end_mask control boundaries, shrink_axis_mask dimension reduction, new_axis_mask adding new dimensions, ellipsis_mask ellipsis, etc.

**Main Use Cases**:
- In deep learning models, feature maps are cropped and downsampled
- In sequence models, time steps or feature segments are extracted at intervals
- Flexible slicing operations on multi-dimensional tensors during data preprocessing
- Complex dimension manipulation achieved through masking mechanisms in model inference

**Operator Characteristics**:
- Difficulty level: L3 (LayoutTransform)
- Single input, single output; supports 0 - 8 dimension inputs, supports negative step sizes and various masking controls

## 2. Operator Definition

### Formula

$$
y[i,j,k,...] = x[\text{begin}[0]:\text{end}[0]:\text{strides}[0],\ \text{begin}[1]:\text{end}[1]:\text{strides}[1],\ \text{begin}[2]:\text{end}[2]:\text{strides}[2],\ ...]
$$

Functions of each masking parameter:
- **begin_mask**Binary masks are used, and the bit 1 indicates that the dimension starts from 0. The begin value is ignored.
- **end_mask**Binary mask. Bit 1 indicates that the dimension is cut to the end, and the end value is ignored.
- **ellipsis_mask**Binary mask. Bit 1 indicates that this dimension is marked with an ellipsis.
- **shrink_axis_mask**Binary mask. Bit 1 indicates that the corresponding dimension has been collapsed (dimension size: 1).
- **new_axis_mask**Binary mask. Bit 1 indicates the insertion of a new dimension with a size of 1 at this position.

## 3. API Specification

### Prototype

```python
cann_bench.strided_slice(Tensor x, int[] begin, int[] end, int[] strides, int begin_mask, int end_mask, int ellipsis_mask, int shrink_axis_mask, int new_axis_mask) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensor |
| begin | int[] | Required | Array of starting positions for slicing, length equal to the number of input dimensions |
| end | int[] | Required | Array of ending positions for slicing, length equal to the number of input dimensions |
| strides | int[] | Required | Array of step sizes for slicing, length equal to the number of input dimensions, supports negative step sizes |
| begin_mask | int64_t | — | Binary mask; bit 1 indicates that the dimension starts from 0, bit 0 uses the begin value |
| end_mask | int64_t | — | Binary mask; bit 1 indicates that the dimension cuts to the end, bit 0 uses the end value |
| ellipsis_mask | int64_t | — | Binary mask; bit 1 indicates that the dimension uses ellipsis notation |
| shrink_axis_mask | int64_t | — | Binary mask; bit 1 indicates that the dimension is truncated (dimension size becomes 1) |
| new_axis_mask | int64_t | — | Binary mask; bit 1 indicates that a new dimension of size 1 is inserted at this position |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Determined by begin, end, strides, and various masking parameters | Same as input x | Output tensor, slice result |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| int8 | int8 |
| uint8 | uint8 |
| int32 | int32 |
| int64 | int64 |
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- The input supports tensors with dimensions ranging from 0 to 8
- Arrays of begin, end, strides must have the same length as the number of input dimensions
- Each element in strides cannot be 0; supports negative step sizes (indicating reverse slicing)
- Begin and end support negative indices (indicating counting from the end)
- Each masking parameter corresponds to a dimension in binary form, with lower bits corresponding to lower dimensions
- The output dtype is the same as the input dtype

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `x` Number of dimensions (rank) | 0 ~ 8 | cases.csv: Measurement results for 1D / 2D / 3D / 4D |
| `x` Size of each dimension | 1 ~ 1048576 | cases.csv: Measured minimum value of 64, maximum value of 1048576 (1D). For 2D, maximum value is 8192 × 8192 |
| `x` Total number of elements | 1 ~ 2^30 | Measured maximum value of cases.csv is approximately 128M (case 20: [64,128,128,128]) |
| `x` dtype | int8 / uint8 / int32 / int64 / float16 / float32 / bfloat16 | cases.csv measured value, int32 / int64 / float16 / float32 / bfloat16 (int8 / uint8 not covered) |
| `begin[i]` | -2^31 ~ 2^31-1 | cases.csv actual measurement values of 0 to 1024 (negative index semantics is supported but not encountered in cases) |
| `end[i]` | -2^31 ~ 2^31-1 | cases.csv measured value, -1 / 64 ~ 524288 (-1 represents the penultimate) |
| `strides[i]` | -2 ^ 15 ~ 2 ^ 15 (not 0) | cases.csv is measured against 1 ~ 4 (negative step size semantics are supported but not shown in cases) |
| `len(begin)` / `len(end)` / `len(strides)` | Equal to `x` rank (or effective length adjusted considering ellipsis_mask / new_axis_mask) | Measured lengths of cases.csv / 1 / 2 / 3 / 4 |
| `begin_mask` | 0 ~ 2^8-1 | cases.csv measured against 0/1/3 |
| `end_mask` | 0 ~ 2^8-1 | cases.csv measured against 0/1/2 |
| `ellipsis_mask` | 0 ~ 2 ^ 8 - 1 (up to 1 position 1) | Measured values of cases.csv are 0 / 1 |
| `shrink_axis_mask` | 0 ~ 2^8-1 | cases.csv measured against 0/1/2 |
| `new_axis_mask` | 0 ~ 2^8-1 | cases.csv measured against 0/1/2 |

Constraints:`strides[i]` Cannot be 0;`ellipsis_mask` At most one can be 1;`shrink_axis_mask` Bitwise AND `new_axis_mask` Bitwise AND cannot be 1 at the same parameter position; slice result dimension sizes `ceil((end - begin) / strides) ≥ 0`.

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

def strided_slice(
    x: torch.Tensor, begin: list, end: list, strides: list,
    begin_mask: int = 0, end_mask: int = 0, ellipsis_mask: int = 0,
    shrink_axis_mask: int = 0, new_axis_mask: int = 0
) -> torch.Tensor:
    """
    Performing multi-dimensional slicing on input tensors using a step size, similar to TensorFlow and strided_slice

    Args:
        x: Input tensor
        begin: Array of starting positions for slicing
        end: Array of ending positions for slicing
        strides: Array of step sizes for slicing, supporting negative step sizes
        begin_mask: Binary mask; bit 1 indicates starting from 0 for that dimension
        end_mask: Binary mask; bit 1 indicates slicing to the end of that dimension
        ellipsis_mask: Binary mask; bit 1 indicates an ellipsis mark
        shrink_axis_mask: Binary mask; bit 1 indicates shrinking that dimension (taking a single element)
        new_axis_mask: Binary mask; bit 1 indicates inserting a new dimension

    Returns:
        Output tensor, the result of the slicing
    """
    ndim = x.dim()
    shape = x.shape

    # Handling ellipsis_mask
    ellipsis_pos = None
    for i in range(32):
        if ellipsis_mask & (1 << i):
            ellipsis_pos = i
            break

    # Calculating the number of new_axis elements
    num_new_axis = 0
    for i in range(len(begin) if begin else 0):
        if new_axis_mask & (1 << i):
            num_new_axis += 1

    indices = []
    input_dim_idx = 0
    param_idx = 0

    if ellipsis_pos is not None:
        num_params = len(begin) if begin else 0
        num_ellipsis_dims = ndim - (num_params - num_new_axis - 1)
        if num_ellipsis_dims < 0:
            num_ellipsis_dims = 0

    while input_dim_idx < ndim or param_idx < (len(begin) if begin else 0):
        if param_idx < len(begin) and (new_axis_mask & (1 << param_idx)):
            indices.append(None)
            param_idx += 1
            continue

        if ellipsis_pos is not None and param_idx == ellipsis_pos:
            for _ in range(num_ellipsis_dims):
                indices.append(slice(None, None, None))
                input_dim_idx += 1
            param_idx += 1
            continue

        if input_dim_idx < ndim and param_idx < len(begin):
            dim_size = shape[input_dim_idx]
            b = begin[param_idx] if param_idx < len(begin) else 0
            e = end[param_idx] if param_idx < len(end) else dim_size
            s = strides[param_idx] if param_idx < len(strides) else 1

            if b < 0:
                b = b + dim_size
            if e < 0:
                e = e + dim_size

            if begin_mask & (1 << param_idx):
                b = 0 if s > 0 else dim_size - 1

            if end_mask & (1 << param_idx):
                e = dim_size if s > 0 else -1

            if shrink_axis_mask & (1 << param_idx):
                indices.append(b)
            else:
                indices.append(slice(b, e, s))

            input_dim_idx += 1
            param_idx += 1
        elif input_dim_idx < ndim:
            indices.append(slice(None, None, None))
            input_dim_idx += 1
        else:
            if param_idx < len(begin) and (new_axis_mask & (1 << param_idx)):
                indices.append(None)
            param_idx += 1

    return x[tuple(indices)]
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1024, 1024, dtype=torch.float16, device="npu")
y = cann_bench.strided_slice(x, [0, 0], [512, 512], [2, 2], 0, 0, 0, 0, 0)

x = torch.randn(2, 8, 256, 256, dtype=torch.float32, device="npu")
y = cann_bench.strided_slice(x, [0, 0, 0, 0], [-1, -1, 128, 128], [1, 1, 2, 2], 0, 0, 0, 0, 0)
```
