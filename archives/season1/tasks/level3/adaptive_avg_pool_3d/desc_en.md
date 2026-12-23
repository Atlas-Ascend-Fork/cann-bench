# AdaptiveAvgPool3D Operator API

## 1. Operator Overview

Perform 3D adaptive average pooling on the input tensor.

**Main Use Cases**:
- Adaptive downsampling of spatial and temporal dimensions for 3D video features
- Spatial compression of point cloud and voxel data
- Global average pooling (output_size = 1) for feature aggregation in classification networks
- Unified output of different resolutions into a fixed size

**Operator Characteristics**:
- Difficulty level: L3 (Reduction)
- Single input, single output, input is a tensor with dimensions [N, C, D, H, W] and 5, output spatial dimension determined by output_size

## 2. Operator Definition

### Formula

$$
y = \text{adaptive\_avg\_pool3d}(x, \text{output\_size})
$$

Adaptive average pooling automatically calculates the pooling window size and step size for each output position based on the target output size, taking the average of elements within the window. For each output position $(d, h, w)$The corresponding input area is determined by both output_size and the input size.

## 3. API Specification

### Prototype

```python
cann_bench.adaptive_avg_pool_3d(Tensor x, int[] output_size) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensor, a 5-dimensional tensor with shape [N, C, D, H, W] |
| output_size | int[] | Required | Output size, in the format of [output_d, output_h, output_w] |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [N, C, output_size_d, output_size_h, output_size_w] | Same as input x | Output tensor, pooling result |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float32 | float32 |
| float16 | float16 |
| bfloat16 | bfloat16 |

### Constraints

- Input must be a 5-dimensional tensor, with a shape of [N, C, D, H, W]
- Specifies the spatial dimension size of the output output_size
- The output dtype is the same as the input dtype
- The N and C dimensions of the output remain the same as those of the input, only the spatial dimensions (D, H, W) change
- Does not support PyTorch `adaptive_avg_pool3d` Two extended forms:
  - 4D input without batch `[C, D, H, W]`(This operator is fixed for 5D)
  - `output_size` Includes `None` Reserved (indicating that this dimension is retained); this operator requires all three dimensions to be positive integers

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `N` (batch) | 1 ~ 16 | cases.csv measured for 1 to 8 |
| `C`(Channel) | 1 ~ 512 | cases.csv measured for 7 to 257 |
| `D`(Input depth) | 1 ~ 256 | cases.csv measured for 13 to 128 |
| `H`(input height)) | 1 ~ 256 | cases.csv measured for 15 to 128 |
| `W`(Input width) | 1 ~ 256 | cases.csv measured for 15 to 128 |
| `output_size[0]` (output_d) | 1 ~ 128 | cases.csv measured for 1 to 64 |
| `output_size[1]` (output_h) | 1 ~ 128 | cases.csv measured for 1 to 64 |
| `output_size[2]` (output_w) | 1 ~ 128 | cases.csv measured for 1 to 64 |

Constraints:`output_size` Must be a list of length 3, with elements ≥ 1; supports downsample (output_size < input spatial dimension) and upsample (output_size > input spatial dimension); output_size = [1,1,1] is equivalent to global average pooling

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
PyTorch golden reference implementation of AdaptiveAvgPool3D.

Complete 3D adaptive average pooling calculation of the input tensor
Formula: y = adaptive_avg_pool3d(x, output_size)
"""
def adaptive_avg_pool_3d(
    x: torch.Tensor, output_size: tuple[int, int, int]
) -> torch.Tensor:
    """
    Complete 3D adaptive average pooling calculation of the input tensor

    Formula: y = adaptive_avg_pool3d(x, output_size)

    Args:
        x: Input tensor, with shape [N, C, D, H, W]
        output_size: Output dimensions, in the format of (output_d, output_h, output_w)

    Returns:
        Output tensor, the result of pooling
    """

    y = torch.nn.functional.adaptive_avg_pool3d(x, output_size)
    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(2, 32, 16, 64, 64, dtype=torch.float16, device="npu")
y = cann_bench.adaptive_avg_pool_3d(x, [8, 8, 8])  # Adaptive pooling to 8x8x8

x = torch.randn(2, 64, 32, 128, 128, dtype=torch.float32, device="npu")
y = cann_bench.adaptive_avg_pool_3d(x, [1, 1, 1])  # Global average pooling
```
