# ShuffleAttention Operator API

## 1. Operator Overview

Shuffle Attention is a lightweight visual attention module that divides channels into G groups, and each group is further divided into two parts:
The first half of the features undergo**Channel attention**(Global Average Pooling + Group-by-Group 1x1 Affine + Sigmoid) processing, while the second half of the features undergo
**Spatial attention**(GroupNorm + Group-by-Group 1x1 Affine + Sigmoid). The two branches are concatenated and processed in groups of 2.
Channel shuffling is performed to restore cross-group information interaction.

**Main Use Cases**:
- Efficient attention enhancement in visual backbone networks such as image classification and object detection.
- Situations where modeling in both channel and spatial dimensions is required, with low computational overhead.

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention)
- 7 tensors are input (input feature maps + GroupNorm affine + 4 group-by-group affines) + 3 attributes.
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16, maintaining the input dtype throughout.

## 2. Operator Definition

### Formula

Set the input as $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$Number of groups $G$, denote
$P=C/(2G)$First, the channels are divided into groups and flattened. $G$ Then, each channel is split into two parts. $[BG, 2P, H, W]$Then, it divides into two parts along the channel:

$$
\mathbf{x}_0,\mathbf{x}_1 = \mathrm{chunk}(\mathbf{x}, 2, \dim=1),\qquad \mathbf{x}_i\in\mathbb{R}^{BG\times P\times H\times W}
$$

Channel Attention Branch:

$$
\mathbf{a} = \sigma\!\left(\mathbf{w}_c \odot \mathrm{GAP}(\mathbf{x}_0) + \mathbf{b}_c\right),\qquad
\mathbf{y}_0 = \mathbf{x}_0 \odot \mathbf{a}
$$

Spatial attention branch (GroupNorm group number is) $P$That is, each group consists of 1 channels.

$$
\mathbf{s} = \sigma\!\left(\mathbf{w}_s \odot \mathrm{GroupNorm}(\mathbf{x}_1) + \mathbf{b}_s\right),\qquad
\mathbf{y}_1 = \mathbf{x}_1 \odot \mathbf{s}
$$

The two branches are concatenated and processed with channel shuffling in groups of 2.

$$
\mathbf{y} = \mathrm{Shuffle}_{2}\!\left(\mathrm{cat}([\mathbf{y}_0,\mathbf{y}_1], \dim=1)\right)
$$

Channel shuffling is equivalent to... `reshape(B, 2, C/2, H, W) -> permute(0,2,1,3,4) -> reshape(B, C, H, W)`.

### Implementation Recommendations

1. Input `x` First `view(B*G, -1, H, W)`Then... `chunk(2, dim=1)` Two sub-features are obtained.
2. Channel Branch:`adaptive_avg_pool2d` To 1x1, and broadcast multiplication with... `channel_weight`/`channel_bias`(Both shapes are...)
   `[1, P, 1, 1]`After sigmoid activation, multiply back with... `x_0`.
3. Spatial Branch:`F.group_norm(x_1, P, gn_weight, gn_bias, eps=1e-5)`Then, broadcast multiplication with...
   `spatial_weight`/`spatial_bias` After sigmoid activation, multiply back with... `x_1`.
4. After concatenation, perform channel shuffling on... `reshape -> permute -> reshape` Attributes are not involved in the calculation.`reduction` Attributes are not involved in the calculation.

## 3. API Specification

### Prototype

```python
cann_bench.shuffle_attention(Tensor x, Tensor gn_weight, Tensor gn_bias, Tensor channel_weight, Tensor channel_bias, Tensor spatial_weight, Tensor spatial_bias, int channel, int reduction, int G) -> Tensor y
```

### Input Parameters

| Parameter | Type | Required | Description |
|------|------|------|------|
| x | Tensor | Yes | Input feature map [B, C, H, W] |
| gn_weight | Tensor | Yes | GroupNorm Affine Weight [channel // (2G)] |
| gn_bias | Tensor | Yes | GroupNorm Affine Bias [channel // (2G)] |
| channel_weight | Tensor | Yes | Channel Attention Offset Parameter: [1, channel // (2G), 1, 1] |
| channel_bias | Tensor | Yes | Spatial Attention Scaling Parameter: [1, channel // (2G), 1, 1] |
| spatial_weight | Tensor | Yes | Spatial attention scaling parameters [1, channel // (2G), 1, 1] |
| spatial_bias | Tensor | Yes | Spatial Attention Offset Parameter [1, channel // (2G), 1, 1] |

### Attribute Description

| Parameter | Type | Default | Description |
|------|------|--------|------|
| channel | int | - | Number of channels determines the number of GroupNorm groups: channel // (2 * G). This value must be equal to x's C // (2 * G). |
| reduction | int | 16 | API Compatibility Attribute, not used in the source implementation |
| G | int | 8 | The number of groups must be an integer multiple of C, and C // G must be even. |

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
- x: [B, C, H, W]; P = channel // (2 * G); gn_weight / gn_bias: [P]; channel_weight / channel_bias / spatial_weight / spatial_bias: [1, P, 1, 1]; y: [B, C, H, W]. G must be an integer multiple of C, and C // G must be even.

## 4. Accuracy Requirements

- Output vs. Input `x` The shapes and data types must be the same; the input dtype of the golden example is maintained throughout.
- GroupNorm is calculated with eps = 1e-5 and the number of groups. `channel // (2G)`(Each group of 1 channels) calculations, compared with the source. `nn.GroupNorm` Consistent.
- Evaluation is conducted using conventional fp16 / bf16 / fp32 threshold comparisons; the golden case relies solely on explicit weight inputs, without random numbers.
- Compared with the source `Model` Case-by-case comparison between GroupNorm affine and 4 parameters directly taken from... `_cache`),
  The maxdiff for 20 cases is always 0.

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
PyTorch golden reference implementation of Shuffle Attention.

Split the channel by G group, divided into two groups: first half of the channel attention (global average + 1 x 1)
Parameter emulation + sigmoid, second half of space attention (GroupNorm + 1x1 Parameter
imitation + sigmoid, aggregating and pressing 2 for channel shuffle.

The source achieves the whole process to maintain the input dtype (in-house inaccuracy). GroupNorm takes the sum of channel / / (2 *G),
The number of corridors is the same as the number of channels for each sub-characterization.
"""


def shuffle_attention(
    x: torch.Tensor,
    gn_weight: torch.Tensor,
    gn_bias: torch.Tensor,
    channel_weight: torch.Tensor,
    channel_bias: torch.Tensor,
    spatial_weight: torch.Tensor,
    spatial_bias: torch.Tensor,
    channel: int,
    reduction: int = 16,
    G: int = 8,
) -> torch.Tensor:
    """
    Shuffle Attention Forward

    Args:
        x: Input feature map [B, C, H, W]
        gn_weight: GroupNorm Affine Weight [C // (2 * G)]
        gn_bias: GroupNorm Affine Bias [C // (2 * G)]
        channel_weight: Channel Attention Offset Parameter: [1, C // (2 * G), 1, 1]
        channel_bias: Spatial Attention Scaling Parameter: [1, C // (2 * G), 1, 1]
        spatial_weight: Spatial attention scaling parameters [1, C // (2 * G), 1, 1]
        spatial_bias: Spatial Attention Offset Parameter [1, C // (2 * G), 1, 1]
        channel: Channel Number Properties (API compatible, actual channel numbers taken from x.shape[1])
        reduction: API compatible parameters, source achieved unused
        G: The number of groups must be an integer multiple of C, and C // G must be even.

    Returns:
        Output Feature Map [B, C, H, W]
    """
    b, c, h, w = x.shape
    gn_groups = channel // (2 * G)

    # Groups: Each group of channels is further divided into two parts.
    x = x.view(b * G, -1, h, w)
    x_0, x_1 = x.chunk(2, dim=1)

    # ---------- Channel Attention Branch ----------
    avg_pool = F.adaptive_avg_pool2d(x_0, 1)
    x_channel = channel_weight * avg_pool + channel_bias
    x_channel = x_0 * torch.sigmoid(x_channel)

    # ---------- Spatial Attention Branch ----------
    x_spatial = F.group_norm(x_1, gn_groups, gn_weight, gn_bias, eps=1e-5)
    x_spatial = spatial_weight * x_spatial + spatial_bias
    x_spatial = x_1 * torch.sigmoid(x_spatial)

    # Concatenate and perform channel shuffling according to 2 groups.
    out = torch.cat([x_channel, x_spatial], dim=1)
    out = out.contiguous().view(b, -1, h, w)
    out = out.reshape(b, 2, -1, h, w)
    out = out.permute(0, 2, 1, 3, 4)
    return out.reshape(b, -1, h, w)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 2, 256, 9, 13
G = 8
P = C // (2 * G)

x = torch.randn(B, C, H, W, dtype=torch.float16, device="npu")
gn_weight = torch.ones(P, dtype=torch.float16, device="npu")
gn_bias = torch.zeros(P, dtype=torch.float16, device="npu")
channel_weight = torch.zeros(1, P, 1, 1, dtype=torch.float16, device="npu")
channel_bias = torch.ones(1, P, 1, 1, dtype=torch.float16, device="npu")
spatial_weight = torch.zeros(1, P, 1, 1, dtype=torch.float16, device="npu")
spatial_bias = torch.ones(1, P, 1, 1, dtype=torch.float16, device="npu")

y = cann_bench.shuffle_attention(
    x, gn_weight, gn_bias, channel_weight, channel_bias,
    spatial_weight, spatial_bias, C, 16, G,
)
# y: [2, 256, 9, 13], float16
```
