# CBAMBlock Operator API

## 1. Operator Overview

CBAM (Convolutional Block Attention Module) combines channel attention and spatial attention:
The channel branch processes the channel descriptions of global average pooling and global maximum pooling separately**Shared by MLP**(Two layers of bias-free 1x1 convolutions),
The sum of the two results is then sigmoided to obtain channel weights; the spatial branch takes the mean and maximum values along the channel dimension of the weighted features and concatenates them,
After a 2D convolution from 2 -> 1 + sigmoiding to obtain spatial weights; finally, it is added to the original input as a residual.

**Main Use Cases**:
- Plug-and-play attention enhancement in visual backbone networks (ResNet / ConvNeXt, etc.)
- Feature recalibration for tasks such as detection, segmentation, and fine-grained classification

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- 5 mandatory tensor inputs (input feature maps + all channel/spatial attention weights and biases) + 3 attributes
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Set $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$,$\mathrm{Avg}_c$,$\mathrm{Max}_c$ Specifically, global average pooling and global maximum pooling along the spatial dimension,
$f$ Shared two layers of MLP (1x1 convolutions + ReLU, without bias).

Channel attention:

$$
\mathbf{a}^{c} = \sigma\!\Big(f(\mathrm{Avg}_c(\mathbf{x})) + f(\mathrm{Max}_c(\mathbf{x}))\Big),
\qquad
\mathbf{u} = \mathbf{x}\odot\mathbf{a}^{c}
$$

Spatial attention:

$$
\mathbf{a}^{s} = \sigma\!\left(\mathrm{Conv2d}_{2\to1}\!\left(\mathrm{concat}\big(\mathrm{Max}_c^{ch}(\mathbf{u}),\ \mathrm{Mean}_c^{ch}(\mathbf{u})\big)\right)\right),
\qquad
\mathbf{y} = \mathbf{u}\odot\mathbf{a}^{s} + \mathbf{x}
$$

where $\mathrm{Mean}_c^{ch}$ / $\mathrm{Max}_c^{ch}$ Taking the mean/maximum value along the channel dimension (keepdim),
$\mathrm{Conv2d}_{2\to1}$ The kernel size is `kernel_size`, padding is `kernel_size // 2`, includes bias.

### Implementation Recommendations

1. The channel branch shares the same set of weights twice (,`ca_fc1_weight`,`ca_fc2_weight`), note that avg/max must reuse the same MLP.
2. The channel statistics of the spatial branch are calculated along `dim=1` Calculation, concatenation order is **max first, mean later**(Consistent with the source implementation).
3. The output must be restored to the original input. `x` Form residual signals.

## 3. API Specification

### Prototype

```python
cann_bench.cbam_block(
    x, ca_fc1_weight, ca_fc2_weight, sa_conv_weight, sa_conv_bias,
    channel, reduction=16, kernel_size=7
) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input feature map, shape `[B, C, H, W]` |
| ca_fc1_weight | Tensor | Required | The first layer of channel attention uses 1x1 convolution weights, shape `[hidden, C, 1, 1]`(No bias) |
| ca_fc2_weight | Tensor | Required | The second layer of channel attention uses 1x1 convolution weights, shape `[C, hidden, 1, 1]`(No bias) |
| sa_conv_weight | Tensor | Required | Spatial attention: 2 -> 1 convolution weights, shape `[1, 2, kernel_size, kernel_size]` |
| sa_conv_bias | Tensor | Required | Spatial attention: 2 -> 1 convolution biases, shape `[1]` |
| channel | int | Required | Number of input channels, retained for API compatibility; actual number of channels is taken from `x.shape[1]` |
| reduction | int | 16 | The bottleneck reduction ratio of MLP for channel attention |
| kernel_size | int | 7 | Size of spatial attention convolution kernels |

where `hidden = max(1, C // reduction)`.

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[B, C, H, W]`(Same as x) | Same as input | Feature map after attention refinement |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- `x` Must be of 4 dimension `[B, C, H, W]`; the dtype of all tensor inputs must be consistent.
- `hidden = max(1, C // reduction)`: When `C < reduction` The bottleneck width is taken as 1 (not 0).
- `channel` Only API compatibility is retained; actual number of channels is taken from `x.shape[1]`;`ca_fc1_weight` / `ca_fc2_weight` No bias.
- Spatial attention convolution padding is fixed as `kernel_size // 2`,`kernel_size` It is recommended to use an odd number to ensure that the output has the same size as the input.

## 4. Accuracy Requirements

- the output is in the form of a residual `u * sigmoid(...) + x`, of the same order of magnitude as the input; the evaluation is compared using the conventional fp16 / bf16 / fp32 thresholds.
- Golden maintains the input dtype semantics throughout; no random numbers, only explicit weight inputs.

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
PyTorch golden reference implementation of CBAMBlock.

Advanceal Block Attention Module (CBAM) forward: channel attention (avg-pool with
The order in which the two roads share MLP) and the attention in space (2 - > 1 volume after aggregating QZ/max)
Weighted, eventually with the disability.

Formula:
    ca = sigmoid(MLP(avgpool(x)) + MLP(maxpool(x)))
    out = x * ca
    sa = sigmoid(Conv2d(cat([max_c(out), mean_c(out)])))
    y = out * sa + x
"""


def cbam_block(
    x: torch.Tensor,
    ca_fc1_weight: torch.Tensor,
    ca_fc2_weight: torch.Tensor,
    sa_conv_weight: torch.Tensor,
    sa_conv_bias: torch.Tensor,
    channel: int,
    reduction: int = 16,
    kernel_size: int = 7,
) -> torch.Tensor:
    """
    CBAM block attention module forward

    Formula:
        ca = sigmoid(MLP(avgpool(x)) + MLP(maxpool(x)))
        out = x * ca
        sa = sigmoid(Conv2d(cat([max_c(out), mean_c(out)])))
        y = out * sa + x

    Args:
        x: Input feature map [B, C, H, W]
        ca_fc1_weight: Channel Attention Level 1x1 Volume weight [C // reduction, C, 1, 1] (no beas)
        ca_fc2_weight: Channel Attention Level 2 1x1 Volume weight [C, C // reduction, 1, 1] (no beas)
        sa_conv_weight: Space Attention 2 -> 1 volume weight [1, 2, kernel_size, kernel_size]
        sa_conv_bias: Space Attention 2-> 1 Volta-discretion [1]
        channel: Enter the number of channels, keep them for API compatibility, and the actual number of channels is taken from x.shape[1]
        reduction: The bottleneck reduction ratio of MLP for channel attention
        kernel_size: Size of spatial attention convolution kernels

    Returns:
        Ideas with attention, [B, C, H, W]
    """
    residual = x

    # ---------- Channel Attention ----------
    avg_p = F.adaptive_avg_pool2d(x, 1)
    max_p = F.adaptive_max_pool2d(x, 1)

    def shared_mlp(v):
        v = F.conv2d(v, ca_fc1_weight)
        v = F.relu(v)
        return F.conv2d(v, ca_fc2_weight)

    channel_att = torch.sigmoid(shared_mlp(avg_p) + shared_mlp(max_p))
    out = x * channel_att

    # ---------- Spatial Attention ----------
    avg_out = torch.mean(out, dim=1, keepdim=True)
    max_out = torch.max(out, dim=1, keepdim=True)[0]
    spatial_in = torch.cat([max_out, avg_out], dim=1)
    spatial_att = torch.sigmoid(
        F.conv2d(spatial_in, sa_conv_weight, sa_conv_bias, padding=kernel_size // 2)
    )
    out = out * spatial_att

    # ---------- Residual signals ----------
    return out + residual

```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 2, 32, 11, 7
reduction, kernel_size = 4, 5
hidden = max(1, C // reduction)

x = torch.randn(B, C, H, W, dtype=torch.float16, device="npu")
ca_fc1_weight = torch.randn(hidden, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
ca_fc2_weight = torch.randn(C, hidden, 1, 1, dtype=torch.float16, device="npu") * 0.05
sa_conv_weight = torch.randn(1, 2, kernel_size, kernel_size, dtype=torch.float16, device="npu") * 0.05
sa_conv_bias = torch.randn(1, dtype=torch.float16, device="npu") * 0.05

y = cann_bench.cbam_block(x, ca_fc1_weight, ca_fc2_weight, sa_conv_weight, sa_conv_bias,
                          C, reduction, kernel_size)
# y: [2, 32, 11, 7], float16
```
