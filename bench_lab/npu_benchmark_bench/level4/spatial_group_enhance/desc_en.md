# SpatialGroupEnhance Operator API

## 1. Operator Overview

Spatial Group Enhance (SGE) is a spatial grouping enhancement module: divides channels into groups, and within each group, global average pooling is used to obtain group features. These features are multiplied element by element with each spatial location feature, and the sum is taken to obtain a position-specific importance score. Then, each of the g groups of each sample is standardized, and after affine transformation and sigmoid activation, a spatial gating mechanism is obtained, which is multiplied back into the input.
Average pooling is used to obtain group features. These features are multiplied element by element with the spatial position features, and the sum of the products gives the importance of each position. Then, the g groups of each sample are standardized, and spatial gating is obtained through group-by-affine and sigmoid operations. This gating is multiplied back into the input.
Group flattening:

**Main Use Cases**:
- Spatial attention enhancement in visual backbone networks such as image classification, object detection, and semantic segmentation
- Situations where extremely low overhead is required to enhance spatial prominence

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention)
- 3 tensors are input (input feature maps + 2 affine parameters per group) + 1 attributes
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16, maintaining the input dtype throughout.

## 2. Operator Definition

### Formula

Set the input as $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$Number of groups $G$Perform a 1x1 global average pooling.

$$
\mathbf{x}_r = \mathbf{x}.\mathrm{view}(BG,\ C/G,\ H,\ W)
$$

Global average pooling within groups and multiplying with individual feature values for summation:

$$
\mathbf{a} = \mathrm{GAP}(\mathbf{x}_r),\qquad
\mathbf{s} = \sum_{c=1}^{C/G} \mathbf{x}_r[:,c,:,:]\odot \mathbf{a}[:,c,:,:] \in \mathbb{R}^{BG\times H\times W}
$$

Standardization per sample (g groups together) and affine transformation per group:

$$
\mathbf{t} = \frac{\mathbf{s} - \mathrm{mean}(\mathbf{s})}{\mathrm{std}(\mathbf{s}) + 10^{-5}},\qquad
\mathbf{g} = \mathbf{t}.\mathrm{view}(B,G,H,W)\odot \mathbf{w} + \mathbf{b}
$$

$$
\mathbf{y} = \mathbf{x}_r \odot \sigma\!\left(\mathbf{g}.\mathrm{view}(BG,1,H,W)\right)
$$

where `std` Using PyTorch's default unbiased estimation (unbiased=True), consistent with the source implementation.

### Implementation Recommendations

1. By `groups` Switch back to each group `x` Considered as `[B*G, C//G, H, W]`Perform a 1x1 global average pooling.
2. `xn = x_reshaped * avg_pool` Summing the channel dimensions at the trailing edge `[B*G, 1, H, W]`Then reshaped to
   `[B*G, H*W]`.
3. In `dim=1` Taking the mean, dividing by `std + 1e-5`, then reshape it `[B, G, H, W]` and
   `weight`/`bias`(Shape `[1, G, 1, 1]`) Group-by-group affine transformation.
4. Multiplying the sigmoid gate with the grouped features, finally reshaping back to `[B, C, H, W]`; Maintain the input dtype throughout the process.

## 3. API Specification

### Prototype

```python
cann_bench.spatial_group_enhance(Tensor x, Tensor weight, Tensor bias, int groups) -> Tensor y
```

### Input Parameters

| Parameter | Type | Required | Description |
|------|------|------|------|
| x | Tensor | Yes | Input feature map [B, C, H, W] |
| weight | Tensor | Yes | Group scaling parameters [1, groups, 1, 1] |
| bias | Tensor | Yes | Group offset parameters [1, groups, 1, 1] |

### Attribute Description

| Parameter | Type | Default | Description |
|------|------|--------|------|
| groups | int | - | Number of channel groups, must be divisible by C |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [B, C, H, W] | Same as input | Output Feature Map [B, C, H, W] |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- The dtype of all tensor inputs must be consistent.
- x: [B, C, H, W]; weight/bias: [1, groups, 1, 1]; y: [B, C, H, W]; requires groups to be divisible by C

## 4. Accuracy Requirements

- Output vs. Input `x` The shapes and data types must be the same; the input dtype of the golden example is maintained throughout.
- Standardization is used `torch.std` Default unbiased estimation (unbiased=True), with 1e-5 added to prevent division by zero, consistent with the source implementation.
- Evaluation is conducted using conventional fp16 / bf16 / fp32 threshold comparisons; the golden case relies solely on explicit weight inputs, without random numbers.
- Compared with the source `Model` Comparing each case (weight/bias directly taken from `_cache`), The maxdiff for 20 cases is 0.

## 5. Standard Golden Code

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
PyTorch golden reference implementation of Spatial Group Enhance (SGE).

Grouping by channel, using global average holocaust characteristics to be comparable to spatially-by-space features, and then for each sample
g Each group is standardized and sigmoid receives space door control, and multi-entry.

Source achieves full-time input dtype (in-house inaccuracy); over and above standardized use estimates
torch.std Default Behaviour (unbiased=True), consistent with source.
"""


def spatial_group_enhance(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    groups: int,
) -> torch.Tensor:
    """
    Spatial Group Enhance Forward

    Args:
        x: Input feature map [B, C, H, W]
        weight: Group scaling parameters [1, groups, 1, 1]
        bias: Group offset parameters [1, groups, 1, 1]
        groups: Number of channel groups, must be divisible by C

    Returns:
        Enhanced feature map [B, C, H, W]
    """
    b, c, h, w = x.shape

    x_reshaped = x.view(b * groups, -1, h, w)           # (b*g, c//g, h, w)
    avg_pool = F.adaptive_avg_pool2d(x_reshaped, 1)     # (b*g, c//g, 1, 1)
    xn = x_reshaped * avg_pool                          # (b*g, c//g, h, w)
    xn = xn.sum(dim=1, keepdim=True)                    # (b*g, 1, h, w)
    t = xn.view(b * groups, -1)                         # (b*g, h*w)
    t = t - t.mean(dim=1, keepdim=True)
    std = t.std(dim=1, keepdim=True) + 1e-5
    t = t / std
    t = t.view(b, groups, h, w)                         # (b, g, h, w)
    t = t * weight + bias
    t = t.view(b * groups, 1, h, w)                     # (b*g, 1, h, w)
    out = x_reshaped * torch.sigmoid(t)
    return out.view(b, c, h, w)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W, G = 2, 256, 15, 15, 4

x = torch.randn(B, C, H, W, dtype=torch.float16, device="npu")
weight = torch.zeros(1, G, 1, 1, dtype=torch.float16, device="npu")
bias = torch.zeros(1, G, 1, 1, dtype=torch.float16, device="npu")

y = cann_bench.spatial_group_enhance(x, weight, bias, G)
# y: [2, 256, 15, 15], float16
```
