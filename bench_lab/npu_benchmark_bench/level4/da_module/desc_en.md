# DAModule Operator API

## 1. Operator Overview

DAModule (Dual Attention Module) is a dual attention module in the visual domain: the position attention branch flattens the feature map
`B × N × C` (`N = H*W`Perform self-attention between spatial positions. The channel attention branch flattens the feature maps.
`B × C × N` Perform self-attention between channels. The results from both branches are converted back to the input dtype and then added element by element.

**Main Use Cases**:
- Enhance features in visual backbone networks such as image classification, object detection, and semantic segmentation.
- It is necessary to model both spatial long-range dependencies and channel-related characteristics simultaneously.

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention)
- 5 mandatory tensor inputs (input feature maps + convolutional weights/bias of two branches) + 1 optional attributes
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Set the input as $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$Number of spatial positions $N=H\cdot W$,
The convolutions of the two branches are $\mathrm{Conv}_{pos}$,$\mathrm{Conv}_{ch}$(Kernel size) $K$, padding $K/2$).

Position attention:

$$
\mathbf{p} = \mathrm{flatten}_{N}\!\left(\mathrm{Conv}_{pos}(\mathbf{x})\right)^{\top}\in\mathbb{R}^{B\times N\times C},
\qquad
\mathbf{A}_{pos} = \mathrm{softmax}\!\left(\frac{\mathbf{p}_f\,\mathbf{p}_f^{\top}}{\sqrt{C}}\right)
$$

$$
\mathbf{o}_{pos} = \mathrm{reshape}_{H\times W}\!\left(\mathbf{A}_{pos}\,\mathbf{p}_f\right)^{\top}\in\mathbb{R}^{B\times C\times H\times W}
$$

Channel attention:

$$
\mathbf{q} = \mathrm{flatten}_{N}\!\left(\mathrm{Conv}_{ch}(\mathbf{x})\right)\in\mathbb{R}^{B\times C\times N},
\qquad
\mathbf{A}_{ch} = \mathrm{softmax}\!\left(\frac{\mathbf{q}_f\,\mathbf{q}_f^{\top}}{\sqrt{H\cdot W}}\right)
$$

$$
\mathbf{o}_{ch} = \mathrm{reshape}_{H\times W}\!\left(\mathbf{A}_{ch}\,\mathbf{q}_f\right)\in\mathbb{R}^{B\times C\times H\times W}
$$

Final output:

$$
\mathbf{y} = \mathbf{o}_{pos} + \mathbf{o}_{ch}
$$

where $\mathbf{p}_f=\mathbf{p}.\mathrm{float}()$,$\mathbf{q}_f=\mathbf{q}.\mathrm{float}()$.

### Implementation Recommendations

1. Both convolutions use `padding = kernel_size // 2`,$K$ When the number is odd, the spatial size remains unchanged.
2. The attention score must be calculated under fp32 (source implementation first) `.float()` Then `bmm`After calculation is completed
   `.to(x.dtype)` Convert back to the input dtype.
3. The shape of the position branch's attention matrix is `[B, N, N]`The channel branch is `[B, C, C]`; when `N` or `C`
   Larger sizes consume more memory.
4. Both outputs are converted back to the input dtype before being added together. Do not store the results in fp32 in advance.

## 3. API Specification

### Prototype

```python
cann_bench.da_module(
    x, conv_pos_w, conv_pos_b, conv_ch_w, conv_ch_b,
    kernel_size
) -> Tensor y
```

### Input Parameters

| Parameter | Shape | Description |
|---|---|---|
| `x` | `[B, C, H, W]` | Input feature map |
| `conv_pos_w` | `[C, C, K, K]` | Position attention branch convolutional weights |
| `conv_pos_b` | `[C]` | Position attention branch convolutional biases |
| `conv_ch_w` | `[C, C, K, K]` | Channel attention branch convolutional weights |
| `conv_ch_b` | `[C]` | Channel attention branch convolutional biases |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| `kernel_size` | int | 3 | Kernel size of both convolutions, padding = kernel_size // 2 |

### Output

| Parameter | Shape | Description |
|---|---|---|
| `y` | `[B, C, H, W]` | Output feature map |

### Data Types

Both input and output support `float16`,`float32`,`bfloat16`And all tensors use the same dtype;
The intermediate attention score uses fp32.

### Constraints

- `conv_pos_w/conv_ch_w` Both the first and second dimensions must be equal `x.shape[1]`(i.e., C).
- `conv_pos_b/conv_ch_b` The length must be equal to C.
- The convolution output spatial size must be the same as the input, i.e., `kernel_size` It must be an odd number.
- Additional normalization or masking of the attention logits is prohibited. The softmax has one last dimension.

## 4. Accuracy Requirements

The attention score is calculated under fp32, and the output is converted back to the input dtype; the dtype of the golden version is replicated throughout the process.
The error between the result and the golden version must meet the unified accuracy threshold defined by the bench. It is recommended to use approximately $10^{-3}$The relative error of (fp16 / bf16) is used as a reference.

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
PyTorch golden reference implementation of DAModule.

Dual Attention Module: The locational focus and the channel focus are calculated by adding elements by elements.

    y_pos    = conv_pos(x).view(B, C, -1).permute(0, 2, 1)           # (B, N, C)
    attn_pos = softmax(bmm(y_pos.float(), y_pos.float()^T) * C^-0.5)
    out_pos  = bmm(attn_pos, y_pos.float()) -> (B, C, H, W) -> x.dtype

    y_ch     = conv_ch(x).view(B, C, -1)                             # (B, C, N)
    attn_ch  = softmax(bmm(y_ch.float(), y_ch.float()^T) * (H*W)^-0.5)
    out_ch   = bmm(attn_ch, y_ch.float()) -> (B, C, H, W) -> x.dtype

    y = out_pos + out_ch

dtype policy aligned with source: attention scores for both branches go up first fp32 Calculating,
The result is entered dtype back and then added; all inputs are used for the same dtype.
"""


def da_module(
    x: torch.Tensor,
    conv_pos_w: torch.Tensor,
    conv_pos_b: torch.Tensor,
    conv_ch_w: torch.Tensor,
    conv_ch_b: torch.Tensor,
    kernel_size: int,
) -> torch.Tensor:
    """
    Dual Attention Module Forward

    Args:
        x: Input feature map [B, C, H, W]
        conv_pos_w: Point Attention Branch Volume weight [C, C, K, K]
        conv_pos_b: Position Attention Shape [C]
        conv_ch_w: Channel attention branch volume weight [C, C, K, K]
        conv_ch_b: The channel's attention-repeated volume bias [C]
        kernel_size: Volume size, padding take kernel_size// 2

    Returns:
        Output Feature Map [B, C, H, W]
    """
    b, c, h, w = x.shape
    padding = kernel_size // 2

    # Position attention
    y_pos = F.conv2d(x, conv_pos_w, conv_pos_b, padding=padding).view(b, c, -1).permute(0, 2, 1)
    y_pos_f = y_pos.float()
    attn_pos = F.softmax(torch.bmm(y_pos_f, y_pos_f.transpose(1, 2)) * (c ** -0.5), dim=-1)
    out_pos = torch.bmm(attn_pos, y_pos_f).permute(0, 2, 1).view(b, c, h, w).to(x.dtype)

    # Channel attention
    y_ch = F.conv2d(x, conv_ch_w, conv_ch_b, padding=padding).view(b, c, -1)
    y_ch_f = y_ch.float()
    attn_ch = F.softmax(torch.bmm(y_ch_f, y_ch_f.transpose(1, 2)) * ((h * w) ** -0.5), dim=-1)
    out_ch = torch.bmm(attn_ch, y_ch_f).view(b, c, h, w).to(x.dtype)

    return out_pos + out_ch
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 1, 64, 23, 23
K = 3

x = torch.randn(B, C, H, W, dtype=torch.float16, device="npu")
conv_pos_w = torch.randn(C, C, K, K, dtype=torch.float16, device="npu") * 0.05
conv_pos_b = torch.zeros(C, dtype=torch.float16, device="npu")
conv_ch_w = torch.randn(C, C, K, K, dtype=torch.float16, device="npu") * 0.05
conv_ch_b = torch.zeros(C, dtype=torch.float16, device="npu")

y = cann_bench.da_module(x, conv_pos_w, conv_pos_b, conv_ch_w, conv_ch_b, K)
# y: [1, 64, 23, 23], float16
```
