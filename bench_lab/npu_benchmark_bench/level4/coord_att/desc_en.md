# CoordAtt Operator API

## 1. Operator Overview

CoordAtt (Coordinate Attention) breaks down channel attention into two one-dimensional coordinate directions of attention:
Global pooling is performed along the height direction (per column) and width direction (per row), resulting in two sets of channel descriptions with position information;
These are concatenated in the spatial dimension and then fused using 1x1 convolution + BatchNorm (batch statistics) + h_swish;
Then, it is split into two parts by H/W, each undergoing 1x1 convolution + sigmoid to generate coordinate attention weights;
Finally, it is broadcast back to the input in the form of `x * a_w * a_h` broadcast back to input in the form of

**Main Use Cases**:
- Lightweight attention in mobile vision backbone networks (such as MobileNet / EdgeNeXt, etc.)
- Requires retention of long-range spatial position information for detection and segmentation tasks

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- 9 required tensor inputs (input feature maps + three sets of 1x1 convolution weights/bias + BN parameters) + 3 attributes
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Set $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$Intermediate channel numbers $mip=\max(8, C/\text{reduction})$.

$$
\mathbf{x}^{h} = \mathrm{AdaptiveAvgPool}(\mathbf{x}, (\text{None}, 1)) \in \mathbb{R}^{B\times C\times H\times 1},
\qquad
\mathbf{x}^{w} = \mathrm{AdaptiveAvgPool}(\mathbf{x}, (1, \text{None})) \in \mathbb{R}^{B\times C\times 1\times W}
$$

$$
\mathbf{z} = \mathrm{hswish}\Big(\mathrm{BN}\big(\mathrm{Conv}_{1\times1}(\mathrm{concat}([\mathbf{x}^{h}, \mathbf{x}^{w}], \text{axis}=2))\big)\Big)
$$

$$
\mathbf{x}^{h}, \mathbf{x}^{w} = \mathrm{split}(\mathbf{z}, [H, W], \text{axis}=2),
\qquad
\mathbf{a}^{h} = \sigma(\mathrm{Conv}_{1\times1}(\mathbf{x}^{h})),
\qquad
\mathbf{a}^{w} = \sigma(\mathrm{Conv}_{1\times1}(\mathbf{x}^{w}))
$$

$$
\mathbf{y} = \mathbf{x}\odot\mathbf{a}^{w}\odot\mathbf{a}^{h}
$$

where $\mathrm{hswish}(v) = v\cdot\frac{\mathrm{ReLU6}(v+3)}{6}$BN uses statistics from the current batch
 (`training=True`,`momentum=0.1`,`eps=1e-5`).

### Implementation Recommendations

1. The pooling output shape in the H direction is `[B, C, H, 1]`; Pooling output in the W direction is `[B, C, 1, W]` After transposing, it becomes `[B, C, W, 1]`The two are concatenated along the 2 dimension to obtain the result. `[B, C, H+W, 1]`.
2. The fusion convolution is a 1x1 convolution (can be implemented using einsum), followed by BatchNorm using batch statistics (without running stats).
3. After splitting, the H branch remains `[B, C, H, 1]`;The W branch is `[B, C, W, 1]`, need to transpose back `[B, C, 1, W]` and then multiplied with the input broadcast.
4. The output is `x * a_w * a_h`Both attentions are output as sigmoid values, with a range of values $(0, 1)$.

## 3. API Specification

### Prototype

```python
cann_bench.coord_att(
    x, conv1_weight, conv1_bias, bn_weight, bn_bias,
    conv_h_weight, conv_h_bias, conv_w_weight, conv_w_bias,
    inp, oup, reduction=32
) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input feature map, shape `[B, C, H, W]` |
| conv1_weight | Tensor | Required | Fusion branch 1x1 convolution weights, shape `[mip, C, 1, 1]` |
| conv1_bias | Tensor | Required | Fusion branch: 1x1 convolution bias, shape `[mip]` |
| bn_weight | Tensor | Required | BatchNorm Scaling parameters, shape `[mip]` |
| bn_bias | Tensor | Required | BatchNorm Offset parameter, shape `[mip]` |
| conv_h_weight | Tensor | Required | H-direction attention 1x1 convolution weights, shape `[C, mip, 1, 1]` |
| conv_h_bias | Tensor | Required | H-direction attention 1x1 convolution biases, shape `[C]` |
| conv_w_weight | Tensor | Required | W-direction attention 1x1 convolution weights, shape `[C, mip, 1, 1]` |
| conv_w_bias | Tensor | Required | W-direction attention 1x1 convolution biases, shape `[C]` |
| inp | int | Required | Number of input channels, retained for API compatibility. The actual number of channels is determined by `x.shape[1]` Derivation |
| oup | int | Required | Number of output channels, retained for API compatibility, not involved in calculations |
| reduction | int | 32 | Ratio of intermediate channel dimensionality reduction`mip = max(8, C // reduction)` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[B, C, H, W]`(Same as x) | Same as input | Feature map after coordinate attention weighting |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- `x` Must be of 4 dimension `[B, C, H, W]`; the dtype of all tensor inputs must be consistent.
- `inp` / `oup` Retained only for API compatibility (compatible with source samples) `x.shape[1]` different sources). The actual number of channels is taken from `x.shape[1]`Intermediate channel `mip = max(8, C // reduction)`.
- BatchNorm always uses batch statistics (`training=True`,`momentum=0.1`,`eps=1e-5`Do not use running stats.
- The fused branch output is split as follows: `[H, W]` Therefore, the output channels must be `conv1_weight` The output channel must be `mip`.

## 4. Accuracy Requirements

- The 1x1 convolution implemented in the source reference uses explicit einsum; this golden implementation maintains the same floating-point precision as the input (runs within the evaluation framework using fp64), without additional fp32 downsampling, thus achieving the true mathematical value.
- The output is `x` The product of two $(0,1)$ Attention weights, with the numerical range not exceeding the absolute upper bound of the input.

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
PyTorch golden reference implementation of CoordAtt.

Coordinate Attention Forward: globalize along H and W, and collage after 1x1 volume +
BatchNorm (batch statistics) + h_swish has intermediate features, and split in H/W and 1 x 1 each
Volume + Sigmoid receives the coordinates weight of attention, multiplied by the input-by-elements.

Formula:
    x_h = adaptive_avg_pool2d(x, (None, 1))
    x_w = adaptive_avg_pool2d(x, (1, None)).permute(0, 1, 3, 2)
    y = h_swish(BN(Conv1x1(cat([x_h, x_w], dim=2))))
    x_h, x_w = split(y, [H, W], dim=2)
    a_h = sigmoid(Conv1x1(x_h))
    a_w = sigmoid(Conv1x1(x_w.permute(0, 1, 3, 2)))
    y = x * a_w * a_h
"""


def _conv1x1(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """1x1 volume visible einsum achieved, consistent with source reference."""
    weight = weight.squeeze(-1).squeeze(-1)
    out = torch.einsum("oc,bchw->bohw", weight, x)
    return out + bias.view(1, -1, 1, 1)


def coord_att(
    x: torch.Tensor,
    conv1_weight: torch.Tensor,
    conv1_bias: torch.Tensor,
    bn_weight: torch.Tensor,
    bn_bias: torch.Tensor,
    conv_h_weight: torch.Tensor,
    conv_h_bias: torch.Tensor,
    conv_w_weight: torch.Tensor,
    conv_w_bias: torch.Tensor,
    inp: int,
    oup: int,
    reduction: int = 32,
) -> torch.Tensor:
    """
    COORDINATE Attention Forward

    Formula:
        x_h = adaptive_avg_pool2d(x, (None, 1))
        x_w = adaptive_avg_pool2d(x, (1, None)).permute(0, 1, 3, 2)
        y = h_swish(BN(Conv1x1(cat([x_h, x_w], dim=2))))
        x_h, x_w = split(y, [H, W], dim=2)
        a_h = sigmoid(Conv1x1(x_h))
        a_w = sigmoid(Conv1x1(x_w.permute(0, 1, 3, 2)))
        y = x * a_w * a_h

    Args:
        x: Input feature map [B, C, H, W]
        conv1_weight: 1x1 volume weight [mip, C, 1, 1]
        conv1_bias: Integration bypass 1x1 roll-out bias [mip]
        bn_weight: BatchNorm Zoom Parameter [mip]
        bn_bias: BatchNorm offset Parameter [mip]
        conv_h_weight: H Direction Attention 1x1 Volume weight [C, mip, 1, 1]
        conv_h_bias: H-directional attention 1x1 Volume bias [C]
        conv_w_weight: W Direction Attention 1x1 Volume weight [C, mip, 1, 1]
        conv_w_bias: W directional attention 1x1 roll bias [C]
        inp: Enter the number of channels, keep them for API compatibility, and the actual number of channels by x.shape [1] Insulation
        oup: Number of output channels, retained for API compatibility, not involved in calculations
        reduction: Midway down-wibby, mip = max (8, C / reduction)

    Returns:
        [B, C, H, W]
    """
    identity = x
    b, c, h, w = x.shape

    x_h = F.adaptive_avg_pool2d(x, (None, 1))
    x_w = F.adaptive_avg_pool2d(x, (1, None)).permute(0, 1, 3, 2)

    y = torch.cat([x_h, x_w], dim=2)
    y = _conv1x1(y, conv1_weight, conv1_bias)
    y = F.batch_norm(
        y,
        torch.zeros_like(bn_weight),
        torch.ones_like(bn_weight),
        bn_weight,
        bn_bias,
        training=True,
        momentum=0.1,
        eps=1e-5,
    )
    y = y * (F.relu6(y + 3) / 6)

    x_h, x_w = torch.split(y, [h, w], dim=2)
    x_w = x_w.permute(0, 1, 3, 2)

    a_h = torch.sigmoid(_conv1x1(x_h, conv_h_weight, conv_h_bias))
    a_w = torch.sigmoid(_conv1x1(x_w, conv_w_weight, conv_w_bias))

    return identity * a_w * a_h

```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 2, 96, 9, 7
reduction = 16
mip = max(8, C // reduction)

x = torch.randn(B, C, H, W, dtype=torch.float16, device="npu")
conv1_weight = torch.randn(mip, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
conv1_bias = torch.randn(mip, dtype=torch.float16, device="npu") * 0.05
bn_weight = torch.rand(mip, dtype=torch.float16, device="npu") * 0.2 + 0.9
bn_bias = torch.randn(mip, dtype=torch.float16, device="npu") * 0.1
conv_h_weight = torch.randn(C, mip, 1, 1, dtype=torch.float16, device="npu") * 0.05
conv_h_bias = torch.randn(C, dtype=torch.float16, device="npu") * 0.05
conv_w_weight = torch.randn(C, mip, 1, 1, dtype=torch.float16, device="npu") * 0.05
conv_w_bias = torch.randn(C, dtype=torch.float16, device="npu") * 0.05

y = cann_bench.coord_att(x, conv1_weight, conv1_bias, bn_weight, bn_bias,
                         conv_h_weight, conv_h_bias, conv_w_weight, conv_w_bias,
                         C, C, reduction)
# y: [2, 96, 9, 7], float16
```
