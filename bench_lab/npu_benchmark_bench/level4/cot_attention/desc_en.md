# CoTAttention Operator API

## 1. Operator Overview

CoTAttention implements the forward pass of the Contextual Transformer (CoT) attention module. Unlike traditional self-attention, which performs a full-tensor softmax on the value, CoT first uses depth-wise convolutions to extract the neighborhood context from the input as the key branch; then, the key branch is concatenated with the input and processed through two layers of 1x1 convolutions to generate $K\times K$ The neighborhood context serves as the key branch; the key branch is concatenated with the input and then processed through two layers of 1x1 convolutions. $K\times K$ Neighborhood attention maps, performing position-wise weighted summation on the value branch, and finally adding it to the key branch residual.

**Main Use Cases**:
- Context enhancement in the visual backbone network (CoTNet series)
- Image classification/detection/segmentation requiring local neighborhood self-attention modeling

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention)
- 9 required tensor inputs: input feature maps + weights and biases for the key/value/attention convolutions
- 1 attributes `kernel_size`
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Let the input be $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$,$n=HW$Kernel size $K$ (`kernel_size`Padding $K//2$Number of groups
$g = 4$ ($C \bmod 4 = 0$)or $2$ ($C \bmod 2 = 0$)or $1$, bottleneck width $mid=\max(1, \lfloor C/4\rfloor)$.

$$
\begin{aligned}
\mathbf{k}_1 &= \mathrm{ReLU}\!\left(\mathrm{DepthWiseConv}_{K,g}(\mathbf{x})\right) \\
\mathbf{v} &= \mathrm{Conv}_{1\times1}(\mathbf{x}) \\
\mathbf{a} &= \mathrm{Conv}_{1\times1}\!\left(\mathrm{ReLU}\!\left(\mathrm{Conv}_{1\times1}\!\left([\mathbf{k}_1; \mathbf{x}]\right)\right)\right) \\
\mathbf{a} &= \frac{1}{K^2}\sum_{d=0}^{K^2-1}\mathrm{reshape}(\mathbf{a})_{:,:,d,:,:} \in \mathbb{R}^{B\times C\times n} \\
\mathbf{k}_2 &= \mathrm{softmax}_{n}(\mathbf{a}) \odot \mathbf{v} \\
\mathbf{y} &= \mathbf{k}_1 + \mathbf{k}_2
\end{aligned}
$$

The weights and biases for the three convolutions are all provided by explicit tensor inputs (the convolutional parameters initialized internally by the source implementation have been upgraded to operator inputs).

### Implementation Recommendations

1. Key branch:`F.conv2d(x, key_embed_weight, key_embed_bias, padding=K//2, groups=g)` Followed by ReLU.
2. Value branch:`F.conv2d(x, value_embed_weight, value_embed_bias)` Then reshaped to `[B, C, H*W]`.
3. Attention branch:`cat([k1, x], dim=1)` → `Conv1x1 + ReLU` → `Conv1x1`To obtain `[B, K*K*C, H, W]`Then reshaped to `[B, C, K*K, H, W]` And calculate the mean of the `K*K` dimension to get `[B, C, H*W]`.
4. Perform a softmax on the last dimension and multiply it with the value, then reshape back `[B, C, H, W]`Adding it to the key branch.

## 3. API Specification

### Prototype

```python
cann_bench.cot_attention(
    x,
    key_embed_weight, key_embed_bias,
    value_embed_weight, value_embed_bias,
    att_w1_weight, att_b1_bias,
    att_w2_weight, att_b2_bias,
    kernel_size=3,
) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input feature map `[B, C, H, W]` |
| key_embed_weight | Tensor | Required | Key branch grouped convolutional weights `[C, C // groups, K, K]` |
| key_embed_bias | Tensor | Required | Key branch grouped convolutional biases `[C]` |
| value_embed_weight | Tensor | Required | Value branch 1x1 convolutional weights `[C, C, 1, 1]` |
| value_embed_bias | Tensor | Required | Value branch 1x1 convolutional biases `[C]` |
| att_w1_weight | Tensor | Required | First layer of attention 1x1 convolutional weights `[mid, 2C, 1, 1]` |
| att_b1_bias | Tensor | Required | First layer of attention 1x1 convolutional biases `[mid]` |
| att_w2_weight | Tensor | Required | Second layer of attention 1x1 convolutional weights `[K*K*C, mid, 1, 1]` |
| att_b2_bias | Tensor | Required | Second layer of attention 1x1 convolutional biases `[K*K*C]` |
| kernel_size | int | 3 | Key branch grouped convolutional kernel size `K`(Odd number),`padding = K // 2` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[B, C, H, W]`(Same as x) | Same as input | CoT attention output |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `x` Must be of 4 dimension `[B, C, H, W]`The dtype of all tensor inputs must be consistent.
- Number of groups according to `groups = 4 if C % 4 == 0 else (2 if C % 2 == 0 else 1)` Derivation;`key_embed_weight` The second dimension must equal `C // groups`.
- Bottleneck width `mid = max(1, C // 4)`It needs to be compared with `att_w1_weight` the 0 dimension and `att_w2_weight` the 1 dimension.
- `att_w2_weight` The 0 dimension must be `K*K*C`;`padding = K // 2`.
- The convolutional output size is `H + 2*(K//2) - K + 1 = H`,`W + 2*(K//2) - K + 1 = W`(K is odd).
- Golden internally unified to fp32 after calculation, then cast back to input dtype; no random numbers, all weights come from input parameters.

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
PyTorch golden reference implementation of CoTAttention.

Contact Transformer (CoT) focuses on: the Key branch extracts the KxK neighbourhood context from a cluster volume.
The Value branch does 1x1 projection; the two and the input collage generate KxK neighbourhood attention through two layers of 1x1 volume.
Adds the difference between the weighting of the value and the key branch after the weighting.
Formula:
    k1  = ReLU(DepthWiseConv_{K}(x))
    v   = Conv1x1(x)
    att = Conv1x1(ReLU(Conv1x1(cat([k1, x]))))
    att = mean_{K x K}(reshape(att, [B, C, K*K, H, W]))
    k2  = softmax_{H*W}(att) * v
    y   = k1 + k2
"""


def cot_attention(
    x: torch.Tensor,
    key_embed_weight: torch.Tensor,
    key_embed_bias: torch.Tensor,
    value_embed_weight: torch.Tensor,
    value_embed_bias: torch.Tensor,
    att_w1_weight: torch.Tensor,
    att_b1_bias: torch.Tensor,
    att_w2_weight: torch.Tensor,
    att_b2_bias: torch.Tensor,
    kernel_size: int = 3,
) -> torch.Tensor:
    """
    CoT Attention Module Forward

    Formula:
        k1  = ReLU(DepthWiseConv_{K}(x))
        v   = Conv1x1(x)
        att = Conv1x1(ReLU(Conv1x1(cat([k1, x]))))
        att = mean_{K x K}(reshape(att, [B, C, K*K, H, W]))
        k2  = softmax_{H*W}(att) * v
        y   = k1 + k2

    Args:
        x: Input feature map [B, C, H, W]
        key_embed_weight: Key Branch Volume Weights [C, C // groups, K, K]
        key_embed_bias: Key Branch Group Volume Separation [C]
        value_embed_weight: Value Branch 1x1 Volume weight [C, C, 1, 1]
        value_embed_bias: value Branch 1x1 roll-out bias [C]
        att_w1_weight: Attention level 1x1 volume weight [mid, 2C, 1, 1]
        att_b1_bias: Attention level 1x1 volume bias [mid]
        att_w2_weight: Attention Level 2 1x1 Volume weight [K*K*C, mid, 1, 1]
        att_b2_bias: Attention level two, 1x1 roll bias [K*K*C]
        kernel_size: Key Group Volume Size K, Padding = K/ / 2

    Returns:
        CoT Focus Output [B, C, H, W]
    """
    b, c, h, w = x.shape
    n = h * w
    k = int(kernel_size)
    padding = k // 2
    groups = 4 if c % 4 == 0 else (2 if c % 2 == 0 else 1)

    # Unified calculation to fp32, to avoid overflow or accuracy loss in long reduction of fp16/bf16
    x_f = x.float()
    k1 = F.conv2d(
        x_f, key_embed_weight.float(), key_embed_bias.float(), padding=padding, groups=groups
    )
    k1 = F.relu(k1)
    v = F.conv2d(x_f, value_embed_weight.float(), value_embed_bias.float()).view(b, c, n)

    y = torch.cat([k1, x_f], dim=1)
    att = F.conv2d(y, att_w1_weight.float(), att_b1_bias.float())
    att = F.relu(att)
    att = F.conv2d(att, att_w2_weight.float(), att_b2_bias.float())
    att = att.reshape(b, c, k * k, h, w).mean(dim=2).reshape(b, c, n)

    k2 = torch.softmax(att, dim=-1) * v
    k2 = k2.view(b, c, h, w)
    return (k1 + k2).to(dtype=x.dtype)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W, K = 1, 384, 27, 23, 3
mid, groups = C // 4, 4

x = torch.randn(B, C, H, W, dtype=torch.float16, device="npu")
key_w = torch.randn(C, C // groups, K, K, dtype=torch.float16, device="npu") * 0.05
key_b = torch.randn(C, dtype=torch.float16, device="npu") * 0.05
val_w = torch.randn(C, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
val_b = torch.randn(C, dtype=torch.float16, device="npu") * 0.05
att_w1 = torch.randn(mid, 2 * C, 1, 1, dtype=torch.float16, device="npu") * 0.05
att_b1 = torch.randn(mid, dtype=torch.float16, device="npu") * 0.05
att_w2 = torch.randn(K * K * C, mid, 1, 1, dtype=torch.float16, device="npu") * 0.05
att_b2 = torch.randn(K * K * C, dtype=torch.float16, device="npu") * 0.05

y = cann_bench.cot_attention(
    x, key_w, key_b, val_w, val_b, att_w1, att_b1, att_w2, att_b2, K
)
# y.shape == (1, 384, 27, 23)
```
