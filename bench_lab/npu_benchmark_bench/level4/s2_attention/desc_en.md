# S2Attention Operator API

## 1. Operator Overview

S2 (Spatial Shift + Split) Attention first expands the channels by a factor of 3 using a linear layer, then divides the channels into three parts:
The first part performs spatial shift in one direction, the second part in another direction, and the third part remains unchanged.
Three branches are generated through Split Attention (global average -> two-layer MLP + GELU -> branch softmax)
Channel weights are calculated, and after weighted fusion, they are restored through channel projection.

**Main Use Cases**:
- Lightweight spatial attention in the visual backbone network (S2 - MLP / S2 attention series)
- Introduce cross-spatial interaction with extremely low overhead

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention)
- 9 tensors are input (input feature maps + 4 sets of Linear weights/bias, all explicitly defined)
- No attributes
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Let the input be $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$First rearranged to NHWC style
$\mathbf{u}=\mathrm{permute}(\mathbf{x})\in\mathbb{R}^{B\times W\times H\times C}$.

$$
\mathbf{u}=\mathrm{Linear}_{C\to3C}(\mathbf{u}),\qquad
\mathbf{u}_1=\mathrm{shift}_1(\mathbf{u}_{:,:,:,:C}),\;
\mathbf{u}_2=\mathrm{shift}_2(\mathbf{u}_{:,:,:,C:2C}),\;
\mathbf{u}_3=\mathbf{u}_{:,:,:,2C:}
$$

$$
\mathbf{a}=\frac{1}{3N}\sum_{i=1}^{3}\sum_{j=1}^{N}\mathbf{u}_i^{(j)}\in\mathbb{R}^{B\times C},
\qquad
\mathbf{a}=\mathrm{softmax}\!\left(\mathrm{Linear}_{C\to3C}\!\left(\mathrm{GELU}\!\left(\mathrm{Linear}_{3C\to C}(\mathbf{a})\right)\right)\right)
$$

$$
\mathbf{y}=\mathrm{Linear}_{C\to C}\!\left(\sum_{i=1}^{3}\mathbf{a}_{:,i,:}\odot\mathbf{u}_i\right),
\qquad
\mathbf{y}=\mathrm{permute}(\mathbf{y})
$$

Two types of spatial shift divide the channel into four equal parts, and each segment is translated in the opposite direction along W or H
(See golden) `_spatial_shift1` / `_spatial_shift2`).

### Implementation Recommendations

1. `x` First `permute(0,3,2,1).contiguous()` Become `[B, W, H, C]`Then, through `mlp1` Expand to `3C`.
2. Channels are divided into `[0:C]`,`[C:2C]`,`[2C:3C]`; Two copies perform spatial shift (clone and slice)
   Assignment, source implementation used `c//4`,`c//2`,`3*c//4` Segmented)
3. Three copies `torch.stack([x1,x2,x3], dim=1)` Obtained `[B, 3, W, H, C]`, and then view it as `[B, 3, N, C]`.
4. Global average first `.float()` Then calculate the mean,`.to(x.dtype)` Return to the original dtype (to avoid fp16 large N overflow);
   Through `mlp3 -> GELU -> mlp4` Obtained `[B, 3, C]`, softmax is also completed under fp32 before casting back.
5. Weighted summation by branch,`mlp2` Projection, then permute back `[B, C, H, W]`.

## 3. API Specification

### Prototype

```python
cann_bench.s2_attention(
    x,
    mlp1_weight, mlp1_bias,
    mlp2_weight, mlp2_bias,
    mlp3_weight, mlp3_bias,
    mlp4_weight, mlp4_bias,
) -> Tensor y
```

### Input Parameters

| Parameter | Shape | Description |
|---|---|---|
| x | `[B, C, H, W]` | Input feature map |
| mlp1_weight / mlp1_bias | `[3C, C]` / `[3C]` | Channel expansion projection |
| mlp2_weight / mlp2_bias | `[C, C]` / `[C]` | Output projection |
| mlp3_weight / mlp3_bias | `[C, C]` / `[C]` | First layer of Split Attention |
| mlp4_weight / mlp4_bias | `[3C, C]` / `[3C]` | Second layer of Split Attention |

### Output

| Parameter | Shape | Description |
|---|---|---|
| y | `[B, C, H, W]` | Output feature map, dtype consistent with input |

### Data Types

Input and output support `float16`,`float32`,`bfloat16`; All tensors use the same dtype. Except for global average and
For softmax, fp32 is used for intermediate conversion, while the input dtype is maintained in the original implementation.

### Constraints

- `x` Must be of 4 dimension `[B, C, H, W]`; The C in the weight shape must be `x.shape[1]` Consistent.
- Used in segments of spatial shift `c//4`,`c//2`,`3*c//4`, and C does not have to be a multiple of 4.
- Global average and branch softmax must first be raised to fp32 before returning to the input dtype (consistent with the original implementation).

## 4. Accuracy Requirements

Golden maintains the dtype strategy of the original implementation (mean/softmax converted using fp32), without randomness. Under fp32, the expectation is consistent bit by bit.
fp16/bf16 reference relative error is approximately $10^{-3}$.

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
PyTorch golden reference implementation of S2 Attention.

S2 (Spatial Shift + Split) Attention: First, make a multiplication projection of 3, then cut the channel into 3.
Two of them are in two directions, the third remains the same; three branches are from Split Attention
Weighted integration (global average - > MLP - > GELU - MLP - > softmax weight) and final projection of the dimensions through the channel.

    1. x -> [B, W, H, C] -> Linear(C, 3C)
    2. x1 = shift1(x[..., :C]); x2 = shift2(x[..., C:2C]); x3 = x[..., 2C:]
    3. a = softmax (Linear(3C->C) -> GELU ->Linear (C->3C)) # weight for each channel of each branch
    4. y = Linear(C->C)(sum_k a_k * x_k)

Note: The source achieves a medium-global average that is consistent with the softmax that will rise first fp32 and past back into dtype, Ben gold;
The rest of the calculation maintains the input dtype (source achieves a non-comprehensive fp32-liter accuracy).
"""


def _spatial_shift1(x: torch.Tensor) -> torch.Tensor:
    """Move parts of the channel (source achieves spatial_shift1) in two directions, W/H."""
    b, w, h, c = x.shape
    out = x.clone()
    out[:, 1:, :, :c // 4] = x[:, :w - 1, :, :c // 4]
    out[:, :w - 1, :, c // 4:c // 2] = x[:, 1:, :, c // 4:c // 2]
    out[:, :, 1:, c // 2:c * 3 // 4] = x[:, :, :h - 1, c // 2:c * 3 // 4]
    out[:, :, :h - 1, 3 * c // 4:] = x[:, :, 1:, 3 * c // 4:]
    return out


def _spatial_shift2(x: torch.Tensor) -> torch.Tensor:
    """Moves two parts of the channel (source achieves spatial_shift2) in two directions along H/W."""
    b, w, h, c = x.shape
    out = x.clone()
    out[:, :, 1:, :c // 4] = x[:, :, :h - 1, :c // 4]
    out[:, :, :h - 1, c // 4:c // 2] = x[:, :, 1:, c // 4:c // 2]
    out[:, 1:, :, c // 2:c * 3 // 4] = x[:, :w - 1, :, c // 2:c * 3 // 4]
    out[:, :w - 1, :, 3 * c // 4:] = x[:, 1:, :, 3 * c // 4:]
    return out


def s2_attention(
    x: torch.Tensor,
    mlp1_weight: torch.Tensor,
    mlp1_bias: torch.Tensor,
    mlp2_weight: torch.Tensor,
    mlp2_bias: torch.Tensor,
    mlp3_weight: torch.Tensor,
    mlp3_bias: torch.Tensor,
    mlp4_weight: torch.Tensor,
    mlp4_bias: torch.Tensor,
) -> torch.Tensor:
    """
    S2 Attention Forward

    Args:
        x: Input feature map [B, C, H, W]
        mlp1_weight: Expand projection weights [3C, C]
        mlp1_bias: Expand projection bias [3C]
        mlp2_weight: Output projection weight[C, C]
        mlp2_bias: Output projection bias [C]
        mlp3_weight: Sprit Attention First Level Weight [C, C]
        mlp3_bias: Sprit Attention First Level [C]
        mlp4_weight: Sprit Attention Second Layer Weight [3C, C]
        mlp4_bias: Sprit Attention 2nd Layer Dividing [3C]

    Returns:
        Output Feature Map [B, C, H, W]
    """
    b, c, h, w = x.shape
    if b == 0 or c == 0 or h == 0 or w == 0:
        return x

    x = x.permute(0, 3, 2, 1).contiguous()  # B,C,H,W -> B,W,H,C
    x = F.linear(x, mlp1_weight, mlp1_bias)  # B,W,H,3C
    x1 = _spatial_shift1(x[:, :, :, :c])
    x2 = _spatial_shift2(x[:, :, :, c:2 * c])
    x3 = x[:, :, :, 2 * c:]
    x_all = torch.stack([x1, x2, x3], 1)  # B,3,W,H,C

    # ---------- Split Attention ----------
    B, k, W, H, C_ = x_all.shape
    x_all = x_all.view(B, k, -1, C_)  # B,3,N,C
    # The average along branch/Token dimension is performed under fp32 to avoid overflow in fp16 with large N
    a = x_all.float().mean(dim=(1, 2)).to(x.dtype)  # B,C
    a = F.linear(a, mlp3_weight, mlp3_bias)
    a = F.gelu(a)
    a = F.linear(a, mlp4_weight, mlp4_bias).view(B, 3, C_)  # B,3,C
    a = a.float().softmax(dim=1).to(x.dtype)  # B,3,C
    out = (a.unsqueeze(-2) * x_all).sum(1).view(B, W, H, C_)  # B,W,H,C
    out = F.linear(out, mlp2_weight, mlp2_bias)
    out = out.permute(0, 3, 2, 1)  # B,W,H,C -> B,C,H,W
    return out
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 8, 255, 14, 32
dt = torch.float32

x = torch.randn(B, C, H, W, dtype=dt, device="npu")

def lin_w(oc, ic):
    return torch.randn(oc, ic, dtype=dt, device="npu") * 0.05

y = cann_bench.s2_attention(
    x,
    lin_w(3 * C, C), torch.zeros(3 * C, dtype=dt, device="npu"),
    lin_w(C, C), torch.zeros(C, dtype=dt, device="npu"),
    lin_w(C, C), torch.zeros(C, dtype=dt, device="npu"),
    lin_w(3 * C, C), torch.zeros(3 * C, dtype=dt, device="npu"),
)
# y: [8, 255, 14, 32], float32
```
