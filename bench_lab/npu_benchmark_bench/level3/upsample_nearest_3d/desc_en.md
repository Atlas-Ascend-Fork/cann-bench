# UpsampleNearest3D Operator API

## 1. Operator Overview

Nearest neighbor 3D upsampling: Map each output voxel back to the nearest coordinate in the input feature volume according to the target size (D_out, H_out, W_out) without interpolation. Corresponding to ops-cv `upsample_nearest3d` AscendC kernel (aclnnUpsampleNearest3D).

**Main Use Cases**:
- 3D resolution improvement for video/volume data (CT, MRI, point cloud voxels)
- Feature map upsampling in 3D detection and segmentation network decoders
- Fast non-interpolation magnification of spatio-temporal features (T, H, W)

**Operator Characteristics**:
- Difficulty level: L3 (Vision).
- Single input, single output, input is a NC (D)(H)(W) 5-dimensional tensor
- Through `output_size` Attribute specifies the 3D size of the target, each dimension can be scaled independently

## 2. Operator Definition

### Formula

$$
y[n, c, i, j, k] = input\left[n, c,\ \left\lfloor \frac{i \cdot D_{in}}{D_{out}} \right\rfloor,\ \left\lfloor \frac{j \cdot H_{in}}{H_{out}} \right\rfloor,\ \left\lfloor \frac{k \cdot W_{in}}{W_{out}} \right\rfloor\right]
$$

Coordinate mapping is consistent with `torch.nn.functional.interpolate(input, size=output_size, mode="nearest")`(align_corners = False)

**Implementation Recommendations**Each output voxel independently calculates 3 source coordinates and performs one gather operation. The computational cost is proportional to the number of output elements. It can be distributed across multiple cores according to the N*C or output (D,H) slicing format.

## 3. API Specification

### Prototype

```python
cann_bench.upsample_nearest_3d(Tensor input, int[] output_size) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| input | Tensor | Required | Input 5D tensor [N, C, D_in, H_in, W_in] |
| output_size | ListInt | Required | Target output size (D_out, H_out, W_out) must be positive integers |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [N, C, D_out, H_out, W_out] | Same as the input input | Result of nearest neighbor 3D upsampling |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |

### Constraints

- Input is a 5-dimensional NCDHW tensor; N, C can be any positive integer, D, H, W must be greater than 0.
- `output_size` All three elements must be positive integers, with YAML represented as an integer list of length 3.
- The output dimensions can be greater than, equal to, or less than the corresponding input dimensions (supporting upsampling and downsampling), and the mapping uses a unified method `floor(i * in / out)`.
- The output data type must be consistent with the input data type.
- It is recommended that the number of elements per tensor does not exceed 64M (the output scale in this directory cases is controlled according to this constraint).

## 4. Standard Golden Code

```python
#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import torch
import torch.nn.functional as F

"""
PyTorch golden reference implementation of UpsampleNearest3D.

The nearest 3D is sampled and the nearest neighbouring source coordinates are taken by element by target size.
Formula: y[n, c, i, j, k] = input[n, c, floor(i * D_in / D_out), floor(j * H_in / H_out),
                              floor(k * W_in / W_out)]
"""


def upsample_nearest_3d(input: torch.Tensor, output_size: list) -> torch.Tensor:
    """
    Recent Neighbourhood 3D Sampling

    Formula: y[n, c, i, j, k] = input[n, c, floor(i * D_in / D_out), floor(j * H_in / H_out),
                                  floor(k * W_in / W_out)]

    Args:
        input: Input 5D tensor [N, C, D_in, H_in, W_in]
        output_size: Target output size (D_out, H_out, W_out)

    Returns:
        Output tensor [N, C, D_out, H_out, W_out]
    """
    size = (int(output_size[0]), int(output_size[1]), int(output_size[2]))
    return F.interpolate(input, size=size, mode="nearest")
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1, 8, 8, 64, 64, dtype=torch.float16, device="npu")
y = cann_bench.upsample_nearest_3d(x, [16, 128, 128])  # [1, 8, 16, 128, 128]

x32 = torch.randn(1, 4, 32, 256, 256, dtype=torch.float32, device="npu")
y32 = cann_bench.upsample_nearest_3d(x32, [64, 256, 256])  # [1, 4, 64, 256, 256]
```
