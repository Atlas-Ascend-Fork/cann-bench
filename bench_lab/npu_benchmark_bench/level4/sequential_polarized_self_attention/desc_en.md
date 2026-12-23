# SequentialPolarizedSelfAttention Operator API

## 1. Operator Overview

Sequential Polarized Self-Attention is a visual attention module, connected in sequence**Channel-polarized attention**and
**Spatial-polarized attention**The channel branches generate value/query using 1x1 convolutions, and the channel description is obtained through softmax and matrix multiplication.
Then, channel gating is obtained by 1x1 convolutions with LayerNorm. The spatial branches generate query/value using 1x1 convolutions on the channel-weighted features, and spatial gating is obtained through softmax and matrix multiplication for each position.
It is necessary to simultaneously model the recalibration of features for both channel importance and spatial location importance.

**Main Use Cases**:
- Attention enhancement in visual backbone networks such as image classification, object detection, and semantic segmentation
- It is necessary to re-calibrate the features for both channel importance and spatial location importance simultaneously.

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention)
- 13 tensors are input (input feature maps + 5 weights/weights of 1x1 convolutions + LayerNorm affine matrices) + 3 API-compatible attributes.
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16, maintaining the input dtype throughout.

## 2. Operator Definition

### Formula

Set the input as $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$,$C_2=\max(1,\lfloor C/2\rfloor)$.

Channel polarization attention:

$$
\mathbf{v} = \mathrm{Conv}_{1\times1}(\mathbf{x})_v \in \mathbb{R}^{B\times C_2\times HW},\qquad
\mathbf{q} = \mathrm{softmax}\!\left(\mathrm{Conv}_{1\times1}(\mathbf{x})_q\right) \in \mathbb{R}^{B\times HW\times 1}
$$

$$
\mathbf{z} = \mathrm{Conv}_{1\times1}\!\left(\mathbf{v}\,\mathbf{q}\right) \in \mathbb{R}^{B\times C\times 1\times 1},\qquad
\mathbf{w}_c = \sigma\!\left(\mathrm{LayerNorm}(\mathbf{z})\right)
$$

$$
\mathbf{y}_c = \mathbf{w}_c \odot \mathbf{x}
$$

Spatial polarization attention:

$$
\mathbf{v}_s = \mathrm{Conv}_{1\times1}(\mathbf{y}_c)_v \in \mathbb{R}^{B\times C_2\times HW},\qquad
\mathbf{q}_s = \mathrm{softmax}\!\left(\mathrm{GAP}\left(\mathrm{Conv}_{1\times1}(\mathbf{y}_c)_q\right)\right) \in \mathbb{R}^{B\times 1\times C_2}
$$

$$
\mathbf{w}_s = \sigma\!\left(\mathbf{q}_s\,\mathbf{v}_s\right) \in \mathbb{R}^{B\times 1\times H\times W},\qquad
\mathbf{y} = \mathbf{w}_s \odot \mathbf{y}_c
$$

where $\sigma$ The activation function is sigmoid, and normalized_shape of LayerNorm is $C$For eps, use the default value of PyTorch or 1e-5.

### Implementation Recommendations

1. Channel branch: performs global average pooling on `x` Perform the first three 1x1 convolutions of 5 (value/query/output) in sequence. Note that the output of value and query should be reshaped to
   Reshape to `[B, C2, H*W]`, and the output of query should be reshaped to `[B, H*W, 1]` and then softmaxed over dim= 1.
2. `v @ q` Obtained `[B, C2, 1]`, and must be unsqueezed to `[B, C2, 1, 1]` before performing the 1x1 convolution output;
   LayerNorm acts on the last dimension (length C), and then is permuted/reshaped to `[B, C, 1, 1]` gating.
3. Spatial branches: After the 1x1 convolution of query, first perform `adaptive_avg_pool2d(..., (1,1))`, then reshape it
   `[B, C2, 1]`, then permute to `[B, 1, C2]` , and finally softmax over dim= -1;`q @ v` Obtained `[B, 1, H*W]`.
4. Calculations are performed using the input dtype throughout, without internal precision scaling;`mix_weight/use_channel/scale_factor`
   These attributes are only for API compatibility and do not participate in calculations.

## 3. API Specification

### Prototype

```python
cann_bench.sequential_polarized_self_attention(Tensor x, Tensor ch_wv_weight, Tensor ch_wv_bias, Tensor ch_wq_weight, Tensor ch_wq_bias, Tensor ch_wz_weight, Tensor ch_wz_bias, Tensor ln_weight, Tensor ln_bias, Tensor sp_wv_weight, Tensor sp_wv_bias, Tensor sp_wq_weight, Tensor sp_wq_bias, float mix_weight, bool use_channel, float scale_factor) -> Tensor y
```

### Input Parameters

| Parameter | Type | Required | Description |
|------|------|------|------|
| x | Tensor | Yes | Input feature map [B, C, H, W] |
| ch_wv_weight | Tensor | Yes | Channel attention: 1x1 convolution weights for value: [C2, C, 1, 1] |
| ch_wv_bias | Tensor | Yes | Channel attention: 1x1 convolution biases for value: [C2] |
| ch_wq_weight | Tensor | Yes | Channel Attention Query 1x1 Convolution Weight [1, C, 1, 1] |
| ch_wq_bias | Tensor | Yes | Channel Attention Query 1x1 Convolution Bias [1] |
| ch_wz_weight | Tensor | Yes | Channel Attention Output 1x1 Convolution Weight [C, C2, 1, 1] |
| ch_wz_bias | Tensor | Yes | Channel Attention Output 1x1 Convolution Bias [C] |
| ln_weight | Tensor | Yes | LayerNorm Affine Weight [C] |
| ln_bias | Tensor | Yes | LayerNorm Affine Bias [C] |
| sp_wv_weight | Tensor | Yes | Spatial Attention Value 1x1 Convolution Weight [C2, C, 1, 1] |
| sp_wv_bias | Tensor | Yes | Spatial Attention Value 1x1 Convolution Bias [C2] |
| sp_wq_weight | Tensor | Yes | Spatial Attention Query 1x1 Convolution Weight [C2, C, 1, 1] |
| sp_wq_bias | Tensor | Yes | Spatial Attention Query 1x1 Convolution Bias [C2] |

### Attribute Description

| Parameter | Type | Default | Description |
|------|------|--------|------|
| mix_weight | float | - | API Compatibility Attribute, not used in the source implementation |
| use_channel | bool | - | API Compatibility Attribute, not used in the source implementation |
| scale_factor | float | - | API Compatibility Attribute, not used in the source implementation |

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
- x: [B, C, H, W]; C2 = max(1, C // 2); ch_wv_weight/sp_wv_weight/sp_wq_weight: [C2, C, 1, 1]; ch_wq_weight: [1, C, 1, 1]; ch_wz_weight: [C, C2, 1, 1]; ln_weight/ln_bias: [C]; y: [B, C, H, W]

## 4. Accuracy Requirements

- Output vs. Input `x` Same shape, same dtype; the input dtype is maintained throughout for the golden case (the source implementation does not increase the precision).
- The network output consists of two layers of sigmoid gating multiplication, with values stable around the input level.
- Evaluation is conducted using conventional fp16 / bf16 / fp32 threshold comparisons; the golden case relies solely on explicit weight inputs, without random numbers.
- Compared with the source `Model` Compare case by case (within the source code, `_cache` where the 1x1 convolutions are directly taken from LayerNorm weights),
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
PyTorch golden reference implementation of Sequential Polarized Self-Attention.

Implement channel polarized attention and space polarized attention in turn and use LayerNorm on the portal control of channel attention:
    ch_wv_out = conv1x1_v(x).view(B, C2, HW)
    ch_wq_out = softmax(conv1x1_q(x).view(B, HW, 1), dim=1)
    ch_z      = conv1x1_z(ch_wv_out @ ch_wq_out)
    ch_weight = sigmoid(LayerNorm(ch_z)).view(B, C, 1, 1)
    channel_out = ch_weight * x
    sp_wv_out = conv1x1_v2(channel_out).view(B, C2, HW)
    sp_wq_out = softmax(adaptive_avg_pool2d(conv1x1_q2(channel_out), 1).view(B, 1, C2), dim=-1)
    sp_weight = sigmoid(sp_wq_out @ sp_wv_out).view(B, 1, H, W)
    y = sp_weight * channel_out

The source achieves the whole process to maintain input dtype (in-house inaccuracy). mix_weight/ use_channel/ scale_factor
Only API compatible parameters, source is not used, and this gold is also ignored.
"""


def sequential_polarized_self_attention(
    x: torch.Tensor,
    ch_wv_weight: torch.Tensor,
    ch_wv_bias: torch.Tensor,
    ch_wq_weight: torch.Tensor,
    ch_wq_bias: torch.Tensor,
    ch_wz_weight: torch.Tensor,
    ch_wz_bias: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    sp_wv_weight: torch.Tensor,
    sp_wv_bias: torch.Tensor,
    sp_wq_weight: torch.Tensor,
    sp_wq_bias: torch.Tensor,
    mix_weight: float = None,
    use_channel: bool = None,
    scale_factor: float = None,
) -> torch.Tensor:
    """
    Sequintic Polalized Self-Attention Forward

    Args:
        x: Input feature map [B, C, H, W]
        ch_wv_weight: Channel attention: 1x1 convolution weights for value: [C2, C, 1, 1]
        ch_wv_bias: Channel attention: 1x1 convolution biases for value: [C2]
        ch_wq_weight: Channel Attention Query 1x1 Convolution Weight [1, C, 1, 1]
        ch_wq_bias: Channel Attention Query 1x1 Convolution Bias [1]
        ch_wz_weight: Channel Attention Output 1x1 Convolution Weight [C, C2, 1, 1]
        ch_wz_bias: Channel Attention Output 1x1 Convolution Bias [C]
        ln_weight: LayerNorm Affine Weight [C]
        ln_bias: LayerNorm Affine Bias [C]
        sp_wv_weight: Spatial Attention Value 1x1 Convolution Weight [C2, C, 1, 1]
        sp_wv_bias: Spatial Attention Value 1x1 Convolution Bias [C2]
        sp_wq_weight: Spatial Attention Query 1x1 Convolution Weight [C2, C, 1, 1]
        sp_wq_bias: Spatial Attention Query 1x1 Convolution Bias [C2]
        mix_weight: API compatible parameters, source achieved unused
        use_channel: API compatible parameters, source achieved unused
        scale_factor: API compatible parameters, source achieved unused

    Returns:
        Output Feature Map [B, C, H, W]
    """
    b, c, h, w = x.shape
    c2 = max(1, c // 2)

    # ---------- Channel-polarized attention ----------
    ch_wv_out = F.conv2d(x, ch_wv_weight, ch_wv_bias).view(b, c2, -1)
    ch_wq_out = F.conv2d(x, ch_wq_weight, ch_wq_bias).view(b, -1, 1)
    ch_wq_out = F.softmax(ch_wq_out, dim=1)
    ch_wz_out = torch.matmul(ch_wv_out, ch_wq_out).unsqueeze(-1)
    ch_wz_out = F.conv2d(ch_wz_out, ch_wz_weight, ch_wz_bias).view(b, c, 1).permute(0, 2, 1)
    ch_weight = torch.sigmoid(F.layer_norm(ch_wz_out, (c,), ln_weight, ln_bias))
    ch_weight = ch_weight.permute(0, 2, 1).view(b, c, 1, 1)
    channel_out = ch_weight * x

    # ---------- Spatial Polarized Attention ----------
    sp_wv_out = F.conv2d(channel_out, sp_wv_weight, sp_wv_bias).view(b, c2, -1)
    sp_wq_out = F.conv2d(channel_out, sp_wq_weight, sp_wq_bias)
    sp_wq_out = F.adaptive_avg_pool2d(sp_wq_out, (1, 1)).view(b, -1, 1)
    sp_wq_out = F.softmax(sp_wq_out.permute(0, 2, 1), dim=-1)
    sp_wz_out = torch.matmul(sp_wq_out, sp_wv_out).view(b, 1, h, w)
    sp_weight = torch.sigmoid(sp_wz_out)

    return sp_weight * channel_out
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 2, 64, 17, 19
c2 = max(1, C // 2)

x = torch.randn(B, C, H, W, dtype=torch.float16, device="npu")
ch_wv_weight = torch.randn(c2, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
ch_wv_bias = torch.zeros(c2, dtype=torch.float16, device="npu")
ch_wq_weight = torch.randn(1, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
ch_wq_bias = torch.zeros(1, dtype=torch.float16, device="npu")
ch_wz_weight = torch.randn(C, c2, 1, 1, dtype=torch.float16, device="npu") * 0.05
ch_wz_bias = torch.zeros(C, dtype=torch.float16, device="npu")
ln_weight = torch.ones(C, dtype=torch.float16, device="npu")
ln_bias = torch.zeros(C, dtype=torch.float16, device="npu")
sp_wv_weight = torch.randn(c2, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
sp_wv_bias = torch.zeros(c2, dtype=torch.float16, device="npu")
sp_wq_weight = torch.randn(c2, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
sp_wq_bias = torch.zeros(c2, dtype=torch.float16, device="npu")

y = cann_bench.sequential_polarized_self_attention(
    x, ch_wv_weight, ch_wv_bias, ch_wq_weight, ch_wq_bias,
    ch_wz_weight, ch_wz_bias, ln_weight, ln_bias,
    sp_wv_weight, sp_wv_bias, sp_wq_weight, sp_wq_bias,
    0.3, False, 0.1,
)
# y: [2, 64, 17, 19], float16
```
