# ParallelPolarizedSelfAttention Operator API

## 1. Operator Overview

Parallel Polarized Self-Attention consists of parallel channel branches and spatial branches: The channel branch is composed of
`*1x1 conv -> Spatial softmax -> 1x1 conv -> LayerNorm -> Sigmoid*` Generate channel-level gating.
Spatial branches use 1x1 conv -> global average pooling softmax -> matrix multiplication -> sigmoid. `*1x1 conv -> Global Average Pooling softmax -> Matrix Multiplication -> Sigmoid*` Generate pixel-level gating.
Both types of gating are multiplied with the input and then added together.

**Main Use Cases**:
- Lightweight attention enhancement in the visual backbone network (polarized self-attention).
- It is necessary to emphasize the detection/separation tasks for important channels and spatial positions simultaneously.

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention)
- 13 tensors are input (input feature maps + all weights/bias of 6 Conv2ds and 1 LayerNorms).
- Attributes of 4:`use_channel` / `use_spatial` / `mix_weight` / `scale_factor`
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16

**Important notes about the attributes.**: Source `Model.forward` is only used `(x, scale_factor=None)`, And
`scale_factor` within the function; it only appears`use_channel` / `use_spatial` / `mix_weight` Only appears in
in the example attributes of the source json. The source forward function neither receives nor uses it. Therefore, these four attributes have
no

## 2. Operator Definition

### Formula

Let the input be $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$,$c_2=\max(1,\lfloor C/2\rfloor)$.

impact on the output of this operator. They are only used as API compatibility placeholders in the golden case.

$$
\mathbf{v}_c=\mathrm{Conv1x1}_{C\to c_2}(\mathbf{x})_{\text{flat}}\in\mathbb{R}^{B\times c_2\times HW},\qquad
\mathbf{q}_c=\mathrm{softmax}\!\left(\mathrm{Conv1x1}_{C\to1}(\mathbf{x})_{\text{flat}},\,dim=1\right)
$$

$$
\mathbf{z}_c=\mathrm{Conv1x1}_{c_2\to C}\!\left(\mathbf{v}_c\mathbf{q}_c\right)\in\mathbb{R}^{B\times C\times1},
\qquad
\mathbf{w}_c=\sigma\!\left(\mathrm{LayerNorm}_C(\mathbf{z}_c)\right)
$$

Spatial branch:

$$
\mathbf{v}_s=\mathrm{Conv1x1}_{C\to c_2}(\mathbf{x})_{\text{flat}},\qquad
\mathbf{q}_s=\mathrm{softmax}\!\left(\mathrm{GAP}(\mathrm{Conv1x1}_{C\to c_2}(\mathbf{x})),\,dim=-1\right)
$$

$$
\mathbf{w}_s=\sigma\!\left(\mathbf{q}_s\mathbf{v}_s\right)\in\mathbb{R}^{B\times1\times H\times W}
$$

Output:

$$
\mathbf{y}=\mathbf{w}_s\odot\mathbf{x}+\mathbf{w}_c\odot\mathbf{x}
$$

### Implementation Recommendations

1. Channel branches: `ch_wq` Yes `C -> 1` The 1x1 convolution of the channel branches, with the shape after flattening. `[B, HW, 1]`,**Along the spatial dimension**
   (dim= 1) for softmax.`ch_wv @ ch_wq` Obtained `[B, c2, 1]`, through `ch_wz` upgraded back to channel C.
2. LayerNorm acts on the last dimension of length C (input `[B, 1, C]`), eps uses the default PyTorch
   `1e-5`Explicit input for affine weight/bias.
3. The spatial branch `sp_wq` has a shape after global average pooling `[B, c2, 1]`, transpose `[B, 1, c2]` then c2 performs
   softmax; multiplied with `sp_wv [B, c2, HW]` matrix to obtain `[B, 1, HW]`, and then view it as `[B, 1, H, W]`.
4. and finally returned in the order of the source implementation `spatial_out + channel_out`.

## 3. API Specification

### Prototype

```python
cann_bench.parallel_polarized_self_attention(
    x,
    ch_wv_weight, ch_wv_bias, ch_wq_weight, ch_wq_bias,
    ch_wz_weight, ch_wz_bias, ln_weight, ln_bias,
    sp_wv_weight, sp_wv_bias, sp_wq_weight, sp_wq_bias,
    use_channel=False, use_spatial=False, mix_weight=0.5, scale_factor=0.1,
) -> Tensor y
```

### Input Parameters

| Parameter | Shape | Description |
|---|---|---|
| x | `[B, C, H, W]` | Input feature map |
| ch_wv_weight / ch_wv_bias | `[c2, C, 1, 1]` / `[c2]` | Channel branch value 1x1 convolution |
| ch_wq_weight / ch_wq_bias | `[1, C, 1, 1]` / `[1]` | Channel branch query 1x1 convolution |
| ch_wz_weight / ch_wz_bias | `[C, c2, 1, 1]` / `[C]` | Channel branch output 1x1 convolution |
| ln_weight / ln_bias | `[C]` / `[C]` | Channel branch LayerNorm affine parameters |
| sp_wv_weight / sp_wv_bias | `[c2, C, 1, 1]` / `[c2]` | Spatial branch value 1x1 convolution |
| sp_wq_weight / sp_wq_bias | `[c2, C, 1, 1]` / `[c2]` | Spatial branch query 1x1 convolution |
| use_channel | bool, default is False. | Not used in the source implementation |
| use_spatial | bool, default is False. | Not used in the source implementation |
| mix_weight | float, default 0.5 | Not used in the source implementation |
| scale_factor | float, default 0.1 | Not used in the source implementation |

where `c2 = max(1, C // 2)`.

### Output

| Parameter | Shape | Description |
|---|---|---|
| y | `[B, C, H, W]` | Output feature map, dtype consistent with input |

### Data Types

Input and output support `float16`,`float32`,`bfloat16`; all tensors use the same dtype, and the source implementation maintains this throughout
Input dtype.

### Constraints

- `c2 = max(1, C // 2)`When C is odd, it is rounded down. When C = 1, c2 = 1.
- Channel branch softmax along spatial dimension (`dim=1`), Spatial branch softmax along channel dimension`dim=-1`), Not to be confused.
- The four attributes have no impact on the output; they can be ignored during implementation.

## 4. Accuracy Requirements

The "golden" parameter maintains the input dtype throughout; there is no randomness. The expected values under fp32 are consistent with the source implementation bit by bit; for fp16 / bf16, refer to the relative values.
The error is approximately $10^{-3}$.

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
PyTorch golden reference implementation of Parallel Polarized Self-Attention.

Parallel calculation of the secondary route and the secondary road in space:

Passages:
    ch_wv = conv1x1_{C->C/2}(x).flatten(2)          # [B, C/2, HW]
    ch_wq = softmax(conv1x1_{C->1}(x).flatten(2), dim=1)  # [B, HW, 1]
    ch_wz = conv1x1_{C/2->C}(ch_wv @ ch_wq)         # [B, C, 1, 1]
    ch_w  = sigmoid(LayerNorm_C(ch_wz))             # [B, C, 1, 1]
Space bypass:
    sp_wv = conv1x1_{C->C/2}(x).flatten(2)          # [B, C/2, HW]
    sp_wq = softmax(avgpool(conv1x1_{C->C/2}(x)), dim=-1)  # [B, 1, C/2]
    sp_w  = sigmoid(sp_wq @ sp_wv)                  # [B, 1, H, W]
Output:
    y = sp_w * x + ch_w * x

The source achieves the whole process to maintain the input dtype (do not do fp32 litres).
Note: Source Model.forward only receives x and scale_factor, and scale_factor is not used in the function;
use_channel / use_spatial/ mix_weight appears only in source json, which is not received and is not used.
Therefore, all four of these attributes in this gold are compatible with the API and do not participate in the calculation.
"""


def parallel_polarized_self_attention(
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
    use_channel: bool = False,
    use_spatial: bool = False,
    mix_weight: float = 0.5,
    scale_factor: float = 0.1,
) -> torch.Tensor:
    """
    Parallel Polalized Self-Attention Forward

    Args:
        x: Input feature map [B, C, H, W]
        ch_wv_weight: value 1x1 volume weight [C/2, C, 1, 1]
        ch_wv_bias: value 1x1 block offset [C/2]
        ch_wq_weight: Query 1x1 volume weight [1, C, 1, 1]
        ch_wq_bias: Query 1x1 block offset [1]
        ch_wz_weight: Passage feeder output 1x1 volume weight [C, C/2, 1, 1]
        ch_wz_bias: Passage feeder output 1x1 volume bias [C]
        ln_weight: Passage secondary LayerNorm imitation weight [C]
        ln_bias: LayerNorm imitation bias [C]
        sp_wv_weight: value 1x1 volume weight [C/2, C, 1, 1]
        sp_wv_bias: value 1x1 volume bias [C/2]
        sp_wq_weight: Space feeder query 1x1 volume weight [C/2, C, 1, 1]
        sp_wq_bias: Space feeder query 1x1 volume bias [C/2]
        use_channel: Source forward not used (API compatible placeholder)
        use_spatial: Source forward not used (API compatible placeholder)
        mix_weight: Source forward not used (API compatible placeholder)
        scale_factor: Source forward not used (API compatible placeholder)

    Returns:
        Output Feature Map [B, C, H, W]
    """
    b, c, h, w = x.shape
    if b == 0 or c == 0 or h == 0 or w == 0:
        return x
    c2 = max(1, c // 2)

    # ---------- Channel Branch ----------
    ch_wv_out = F.conv2d(x, ch_wv_weight, ch_wv_bias).view(b, c2, -1)
    ch_wq_out = F.conv2d(x, ch_wq_weight, ch_wq_bias).view(b, -1, 1)
    ch_wq_out = F.softmax(ch_wq_out, dim=1)
    ch_wz_out = torch.matmul(ch_wv_out, ch_wq_out).unsqueeze(-1)
    ch_wz_out = F.conv2d(ch_wz_out, ch_wz_weight, ch_wz_bias).view(b, c, 1).permute(0, 2, 1)
    ch_weight = torch.sigmoid(
        F.layer_norm(ch_wz_out, (c,), ln_weight, ln_bias)
    ).permute(0, 2, 1).view(b, c, 1, 1)
    channel_out = ch_weight * x

    # ---------- Spatial Branch ----------
    sp_wv_out = F.conv2d(x, sp_wv_weight, sp_wv_bias).view(b, c2, -1)
    sp_wq_out = F.adaptive_avg_pool2d(
        F.conv2d(x, sp_wq_weight, sp_wq_bias), (1, 1)
    ).view(b, -1, 1)  # B, c2, 1
    sp_wq_out = F.softmax(sp_wq_out.permute(0, 2, 1), dim=-1)  # B, 1, c2
    sp_wz_out = torch.matmul(sp_wq_out, sp_wv_out).view(b, 1, h, w)
    sp_weight = torch.sigmoid(sp_wz_out)
    spatial_out = sp_weight * x

    return spatial_out + channel_out
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 2, 64, 23, 41
c2 = max(1, C // 2)
dt = torch.float16

x = torch.randn(B, C, H, W, dtype=dt, device="npu")

def conv_w(oc, ic):
    return torch.randn(oc, ic, 1, 1, dtype=dt, device="npu") * 0.05

y = cann_bench.parallel_polarized_self_attention(
    x,
    conv_w(c2, C), torch.zeros(c2, dtype=dt, device="npu"),
    conv_w(1, C), torch.zeros(1, dtype=dt, device="npu"),
    conv_w(C, c2), torch.zeros(C, dtype=dt, device="npu"),
    torch.ones(C, dtype=dt, device="npu"), torch.zeros(C, dtype=dt, device="npu"),
    conv_w(c2, C), torch.zeros(c2, dtype=dt, device="npu"),
    conv_w(c2, C), torch.zeros(c2, dtype=dt, device="npu"),
)
# y: [2, 64, 23, 41], float16
```
