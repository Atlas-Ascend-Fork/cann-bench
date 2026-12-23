# CrissCrossAttention Operator API

## 1. Operator Overview

CrissCrossAttention implements the forward of the Criss-Cross Attention module. It collects context keys along the row (horizontal) and column (vertical) for each spatial position on the feature map $W$ and $H$ context keys, then uses softmax to get cross-attention weights, and finally weights the elements in the same row/column of value. The two outputs are added together and then normalized as a learnable scalar `gamma` Scale and perform residual connections. This module can efficiently capture the full image context using two cross paths.

**Main Use Cases**:
- Long-range context modeling in semantic segmentation (CCNet series)
- Visual tasks that require low-complexity full-image context aggregation

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention)
- 8 required tensor inputs: input feature map + query/key/value trio of 1x1 convolutions with weights and biases + scaling scalar `gamma`
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Let the input be $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$The trio of 1x1 projections is as follows
$\mathbf{Q}=\mathrm{Conv}_{1\times1}^{q}(\mathbf{x})\in\mathbb{R}^{B\times C/8\times H\times W}$,
$\mathbf{K}=\mathrm{Conv}_{1\times1}^{k}(\mathbf{x})\in\mathbb{R}^{B\times C/8\times H\times W}$,
$\mathbf{V}=\mathrm{Conv}_{1\times1}^{v}(\mathbf{x})\in\mathbb{R}^{B\times C\times H\times W}$For spatial positions $(y,x)$:

$$
\begin{aligned}
e_H[b, y, x, j] &= \sum_c Q[b, c, y, x]\,K[b, c, j, x], \quad e_H[b, y, x, y] = -\infty \\
e_W[b, y, x, j] &= \sum_c Q[b, c, y, x]\,K[b, c, y, j] \\
\mathbf{a} &= \mathrm{softmax}\!\left([e_H; e_W], \dim=-1\right) \\
o_H[b, c, y, x] &= \sum_j V[b, c, j, x]\,a_H[b, y, x, j] \\
o_W[b, c, y, x] &= \sum_j V[b, c, y, j]\,a_W[b, y, x, j] \\
\mathbf{y} &= \gamma \cdot (o_H + o_W) + \mathbf{x}
\end{aligned}
$$

where $a_H$,$a_W$ The concatenated attention slices are for lateral and longitudinal parts respectively;`gamma` For shape `[1]` Explicit tensor input for

## 3. API Specification

### Prototype

```python
cann_bench.criss_cross_attention(
    x,
    conv_q_weight, conv_q_bias,
    conv_k_weight, conv_k_bias,
    conv_v_weight, conv_v_bias,
    gamma,
) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input feature map `[B, C, H, W]` |
| conv_q_weight | Tensor | Required | Query 1x1 projection convolution weights `[C//8, C, 1, 1]` |
| conv_q_bias | Tensor | Required | Query 1x1 projection convolution biases `[C//8]` |
| conv_k_weight | Tensor | Required | Key 1x1 projection convolution weights `[C//8, C, 1, 1]` |
| conv_k_bias | Tensor | Required | Key 1x1 projection convolution biases `[C//8]` |
| conv_v_weight | Tensor | Required | Value 1x1 projection convolution weights `[C, C, 1, 1]` |
| conv_v_bias | Tensor | Required | Value 1x1 projection convolution biases `[C]` |
| gamma | Tensor | Required | Learned scaling scalar for attention branch `[1]` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[B, C, H, W]`(Same as x) | Same as input | Criss-Cross attention output |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `x` Must be of 4 dimension `[B, C, H, W]`The dtype of all tensor inputs must be consistent.
- `C` Must be divisible by 8, and `C // 8 >= 1`The number of channels for query/key projections is `C // 8`Value projection is `C`.
- Diagonal of lateral energy (self-attention at the same spatial position) pre-softmaxed as $-\infty$.
- `gamma` Scalar tensor (shape `[1]`), output = `gamma * (o_H + o_W) + x`.
- Golden internal unification raised to fp32 before calculation, then cast back to input dtype; weights and `gamma` All come from explicit input parameters.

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
PyTorch golden reference implementation of CrissCrossAttention.

The cross-focus is calculated for each row (horizontal) and each column (vertical):
For each space position, collect the W key of the same line and the H key of the same row, and then softmax,
Weights the value peer/column elements, respectively. After adding the two-way result, the result is scaled to the standard size of the gamma and the difference.
Formula:
    Q = Conv1x1_q(x), K = Conv1x1_k(x), V = Conv1x1_v(x)
    e_H[b, y, x, j] = sum_c Q[b, c, y, x] * K[b, c, j, x],j = y time -inf
    e_W[b, y, x, j] = sum_c Q[b, c, y, x] * K[b, c, y, j]
    a = softmax(cat([e_H, e_W], dim=-1))
    o_H[b, c, y, x] = sum_j V[b, c, j, x] * a_H[b, y, x, j]
    o_W[b, c, y, x] = sum_j V[b, c, y, j] * a_W[b, y, x, j]
    y = gamma * (o_H + o_W) + x
"""


def criss_cross_attention(
    x: torch.Tensor,
    conv_q_weight: torch.Tensor,
    conv_q_bias: torch.Tensor,
    conv_k_weight: torch.Tensor,
    conv_k_bias: torch.Tensor,
    conv_v_weight: torch.Tensor,
    conv_v_bias: torch.Tensor,
    gamma: torch.Tensor,
) -> torch.Tensor:
    """
    Criss-Cross, focus forward.

    Formula:
        Q = Conv1x1_q(x), K = Conv1x1_k(x), V = Conv1x1_v(x)
        e_H[b, y, x, j] = sum_c Q[b, c, y, x] * K[b, c, j, x],j = y time -inf
        e_W[b, y, x, j] = sum_c Q[b, c, y, x] * K[b, c, y, j]
        a = softmax(cat([e_H, e_W], dim=-1))
        o_H[b, c, y, x] = sum_j V[b, c, j, x] * a_H[b, y, x, j]
        o_W[b, c, y, x] = sum_j V[b, c, y, j] * a_W[b, y, x, j]
        y = gamma * (o_H + o_W) + x

    Args:
        x: Input feature map [B, C, H, W]
        conv_q_weight: query 1x1 projection weight[C//8, C, 1, 1]
        conv_q_bias: query 1x1 projectile offset [C//8]
        conv_k_weight: Key 1x1 projection volume weight [C//8, C, 1, 1]
        conv_k_bias: Key 1x1 Slide Aggression [C//8]
        conv_v_weight: Value 1x1 projection weight [C, C, 1, 1]
        conv_v_bias: value 1x1 projectile offset [C]
        gamma: [1].

    Returns:
        Cris-Cross Focus Output [B, C, H, W]
    """
    x_f = x.float()
    b, c, h, w = x_f.shape

    proj_q = F.conv2d(x_f, conv_q_weight.float(), conv_q_bias.float())
    proj_k = F.conv2d(x_f, conv_k_weight.float(), conv_k_bias.float())
    proj_v = F.conv2d(x_f, conv_v_weight.float(), conv_v_bias.float())

    # Lateral energy: Fixed columns, scoring pairwise for all rows; Longitudinal energy: Fixed rows, scoring pairwise for all columns.
    # Directly perform einsum on [B, C, H, W] to avoid permute+bmm expansion for each column/row.
    energy_h = torch.einsum("bcyx,bcjx->byxj", proj_q, proj_k)
    energy_w = torch.einsum("bcyx,bcyj->byxj", proj_q, proj_k)

    # Set the lateral self-attention position (equal row indices) to -inf, consistent with the original implementation
    diag_mask = torch.eye(h, dtype=torch.bool, device=x_f.device).view(1, h, 1, h)
    energy_h = energy_h.masked_fill(diag_mask, float("-inf"))

    attn = F.softmax(torch.cat([energy_h, energy_w], dim=-1), dim=-1)
    attn_h = attn[..., :h]
    attn_w = attn[..., h:]

    out_h = torch.einsum("bcjx,byxj->bcyx", proj_v, attn_h)
    out_w = torch.einsum("bcyj,byxj->bcyx", proj_v, attn_w)
    out = gamma.float() * (out_h + out_w) + x_f
    return out.to(dtype=x.dtype)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 1, 128, 5, 7
x = torch.randn(B, C, H, W, dtype=torch.float32, device="npu")
q_w = torch.randn(C // 8, C, 1, 1, dtype=torch.float32, device="npu") * 0.1
q_b = torch.randn(C // 8, dtype=torch.float32, device="npu") * 0.1
k_w = torch.randn(C // 8, C, 1, 1, dtype=torch.float32, device="npu") * 0.1
k_b = torch.randn(C // 8, dtype=torch.float32, device="npu") * 0.1
v_w = torch.randn(C, C, 1, 1, dtype=torch.float32, device="npu") * 0.1
v_b = torch.randn(C, dtype=torch.float32, device="npu") * 0.1
gamma = torch.tensor([0.3], dtype=torch.float32, device="npu")

y = cann_bench.criss_cross_attention(x, q_w, q_b, k_w, k_b, v_w, v_b, gamma)
# y.shape == (1, 128, 5, 7)
```
