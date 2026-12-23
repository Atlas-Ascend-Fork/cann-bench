# SpatialTransformer Operator API

## 1. Operator Overview

SpatialTransformer (STN affine space transformation): Use a 2x3 affine matrix theta to map the output grid to the input coordinates, then perform bilinear sampling on the input tensor, equivalent to the combination of `F.affine_grid` + `F.grid_sample` Corresponding to ops-cv `spatial_transformer` AscendC kernel (compatible with TensorFlow SpatialTransformer), single-core completes affine grid generation + sampling in one operation

**Main Use Cases**:
- Image alignment, registration, and geometric correction (rotation, scaling, translation, cropping)
- STN: A learnable spatial transformation module in the network
- Affine registration preprocessing for video/medical images

**Operator Characteristics**:
- Difficulty level: L3 (Vision).
- Dual-input (feature map x and affine matrix theta), single-output; input is a tensor of dimensions NCHW × 4
- Supported `theta` Broadcast by batch`output_size` Maintain the input size`align_corners`And `default_theta` / `use_default_theta` Cover each element individually

## 2. Operator Definition

### Formula

$$
\text{grid} = \mathrm{affine\_grid}(\theta, [B, C, H_{out}, W_{out}], \text{align\_corners}),\qquad
y = \mathrm{grid\_sample}(x, \text{grid}, \text{align\_corners})
$$

For normalized output coordinates $(x_t, y_t) \in [-1, 1]^2$The affine mapping is

$$
\begin{aligned}
x_s &= \theta_{00} x_t + \theta_{01} y_t + \theta_{02}, \\
y_s &= \theta_{10} x_t + \theta_{11} y_t + \theta_{12},
\end{aligned}
$$

Then perform bilinear interpolation at the corresponding positions in the input feature map; out-of-bounds positions are filled with zero`padding_mode="zeros"`).

If `use_default_theta` If non-empty, then for the first element of the flattened theta, $k$ Otherwise, take the corresponding element of the input theta
When `use_default_theta[k] > 0` Take when `default_theta[k]`Otherwise, take the corresponding element of the input theta.

**Implementation Recommendations**First generate the output grid coordinates by batch, then perform affine transformation with a 2x3 matrix, and finally perform bilinear sampling pixel by pixel; can be split into N*C or output rows for multi-core processing

## 3. API Specification

### Prototype

```python
cann_bench.spatial_transformer(Tensor x, Tensor theta, int[] output_size, bool align_corners=False, float[] default_theta=[], int[] use_default_theta=[]) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input feature map [B, C, H, W] |
| theta | Tensor | Required | Affine transformation matrix [B, 2, 3] or [2, 3] (broadcast to batch when [2, 3]) |
| output_size | ListInt | Required | Target output size (out_h, out_w); elements <= 0 indicate maintaining the input H/W |
| align_corners | bool | false | Angle pixel center alignment flag |
| default_theta | ListFloat | [] | Default affine parameters (6), used in conjunction with use_default_theta |
| use_default_theta | ListInt | [] | 6 0/1 flags; 1 indicates taking the corresponding element of theta as default_theta |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [B, C, out_h, out_w] | Same as input x | Feature map after spatial transformation |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| x: float16, theta: float32 | float16 |
| x: float32, theta: float32 | float32 |

### Constraints

- Input x is a tensor of dimensions 4 × NCHW; theta is [B, 2, 3] or [2, 3], and the batch dimension must be consistent with x's B (or broadcast through [2, 3])
- `output_size` Length is 2; if any element <= 0, then maintain the input size for that dimension
- `default_theta` If non-empty, the length must be 6`use_default_theta` If non-empty, the length must be 6, with values being 0/1
- Sampling uses bilinear interpolation, and out-of-bounds coordinates are filled according to 0;`align_corners=False` Time-normalized coordinates cover the central area of the pixel.
- The output dtype is consistent with the input x's dtype; theta is only involved in grid calculations and does not change the output dtype.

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
PyTorch golden reference implementation of SpatialTransformer.

STN simulation space transformation: 2x3 imitation matrix theta to map the output grid to input coordinates and then double-linear sampling.
Formula: grid = affine_grid(theta, [B, C, H_out, W_out], align_corners)
      y = grid_sample(x, grid, align_corners)
"""


def spatial_transformer(
    x: torch.Tensor,
    theta: torch.Tensor,
    output_size: list,
    align_corners: bool = False,
    default_theta: list = None,
    use_default_theta: list = None,
) -> torch.Tensor:
    """
    STN imitation space transformation (affine_grid + grid_sample)

    Formula: grid = affine_grid(theta, [B, C, H_out, W_out], align_corners)
          y = grid_sample(x, grid, align_corners)

    Args:
        x: Input feature map [B, C, H, W]
        theta: Affine transformation matrix [B, 2, 3] or [2, 3] (broadcast to batch when [2, 3])
        output_size: Target output size (out_h, out_w), element < = 0 indicates following input size
        align_corners: Angle pixel center alignment flag
        default_theta: Default imitation parameters (6)
        use_default_theta: 6 for 0 / 1 mark, 1 for position to take default_theta

    Returns:
        Output tensor [B, C, out_h, out_w]
    """
    b, c, h, w = x.shape
    if theta.dim() == 2:                          # [2, 3] -> [B, 2, 3]
        theta = theta.unsqueeze(0).expand(b, -1, -1).contiguous()

    if use_default_theta:
        mask = torch.tensor(use_default_theta, dtype=torch.float32,
                            device=theta.device)
        default = torch.tensor(default_theta, dtype=theta.dtype,
                               device=theta.device)
        theta_flat = torch.where(mask[None, :] > 0,
                                 default[None, :].expand(b, 6),
                                 theta.reshape(b, 6))
        theta = theta_flat.reshape(b, 2, 3)

    out_h = h if output_size[0] <= 0 else int(output_size[0])
    out_w = w if output_size[1] <= 0 else int(output_size[1])

    grid = F.affine_grid(theta, (b, c, out_h, out_w),
                         align_corners=align_corners)
    # aclnnGridSampler2D requires the grid to be consistent with the input dtype.
    grid = grid.to(x.dtype)
    return F.grid_sample(x, grid, align_corners=align_corners)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(8, 64, 48, 48, dtype=torch.float16, device="npu")
theta = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float32).repeat(8, 1, 1)
y = cann_bench.spatial_transformer(x, theta, [48, 48])  # Identity transformation [8, 64, 48, 48]

# Use default_theta to cover some elements of theta
y2 = cann_bench.spatial_transformer(
    x, theta, [-1, -1], False,
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [1, 0, 1, 0, 0, 1],
)
```
