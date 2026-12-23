# SKAttention Operator API

## 1. Operator Overview

SKAttention (Selective Kernel Attention) parallelly extracts multi-scale features through multiple kernel sizes.
Summarize the outputs of each branch and perform global average pooling. Use two fully connected layers to generate channel attention weights for each branch, along the branch dimension.**Branch Dimension**
After applying softmax, multi-branch features are weighted and fused. This allows the network to adaptively choose an appropriate receptive field size based on the input.

**Main Use Cases**:
- Selective receptive field enhancement in the visual backbone network (ResNet, MobileNet, etc.)
- Tasks that require multi-scale feature fusion, such as object detection and semantic segmentation.

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention / FusedComposite)
- 9 mandatory tensor inputs: input feature maps + 6 `List[Tensor]`(Convolution weights/bias for each branch, BN affine, FC weights/bias for dimension reduction) + 2 single tensors (FC weights/bias for dimension reduction)
- Attributes of 5:`channel`,`kernels` (list),`reduction`,`group`,`L`;`len(kernels)` That is, the number of branches K ∈ {2, 3, 4} determines the length of each TensorList
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Let the input be $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$List of kernel sizes for convolutional branches
$\{k_i\}_{i=0}^{K-1}$Number of convolutional groups $g$Bottleneck dimension $d=\max(L,\ C/\text{reduction})$.

Branch features (including BatchNorm training state batch statistics):

$$
\mathbf{U}_i = \mathrm{ReLU}\!\left(\mathrm{BN}_i\!\left(\mathrm{Conv}_{k_i,\,\text{groups}=g}(\mathbf{x})\right)\right),
\qquad i=0,\dots,K-1
$$

Summarize each branch and perform global average pooling:

$$
\mathbf{U} = \sum_{i=0}^{K-1}\mathbf{U}_i,\qquad
\mathbf{s} = \frac{1}{HW}\sum_{h,w}\mathbf{U}_{:,:,h,w}\in\mathbb{R}^{B\times C}
$$

Diminished full connection and branch-specific increased full connection:

$$
\mathbf{z} = W_{fc}\,\mathbf{s} + b_{fc}\in\mathbb{R}^{B\times d},\qquad
\mathbf{w}_i = W^{i}_{fcs}\,\mathbf{z} + b^{i}_{fcs}\in\mathbb{R}^{B\times C}
$$

Branch-specific softmax and weighted fusion:

$$
\mathbf{a} = \mathrm{softmax}_{i}\!\left(\mathbf{w}_i\right),\qquad
\mathbf{y} = \sum_{i=0}^{K-1}\mathbf{a}_i\odot\mathbf{U}_i
$$

### Implementation Recommendations

1. The i-th branch:`F.conv2d(x, conv_w[i], conv_b[i], padding=kernels[i]//2, groups=group)` → BatchNorm → ReLU.
2. **BatchNorm must use training state batch statistics**(Default of source Module) `training=True`):
   `F.batch_norm(y, None, None, bn_w[i], bn_b[i], training=True, momentum=0.1, eps=1e-5)`.
3. `U = sum(conv_outs)`;`S = U.mean(-1).mean(-1)`;`Z = F.linear(S, fc_w, fc_b)`.
4. Each branch `F.linear(Z, fcs_w[i], fcs_b[i]).view(B, C, 1, 1)`,`stack(dim=0)` Then `dim=0` Perform softmax, and then combine with branch features `stack(dim=0)` Weighted summation.

## 3. API Specification

### Prototype

```python
cann_bench.sk_attention(
    x, conv_w, conv_b, bn_w, bn_b, fc_w, fc_b, fcs_w, fcs_b,
    channel, kernels, reduction, group, L
) -> Tensor y
```

### Input Parameters

| Parameter | Type | Shape | Description |
|---|---|---|---|
| `x` | Tensor | `[B, C, H, W]` | Input feature map |
| `conv_w` | List[Tensor] | K `[C, C//group, k_i, k_i]` | Convolution weights for each branch |
| `conv_b` | List[Tensor] | K `[C]` | Convolution biases for each branch |
| `bn_w` | List[Tensor] | K `[C]` | Affine weights for BatchNorm in each branch |
| `bn_b` | List[Tensor] | K `[C]` | Affine biases for BatchNorm in each branch |
| `fc_w` | Tensor | `[d, C]` | Weighting for diminished full connection |
| `fc_b` | Tensor | `[d]` | Bias for diminished full connection |
| `fcs_w` | List[Tensor] | K `[C, d]` | Weighting for branch-specific increased full connection |
| `fcs_b` | List[Tensor] | K `[C]` | Bias for branch-specific increased full connection |

where `d = max(L, channel // reduction)`, K = len(kernels).

### Attributes

| Parameter | Type | Description |
|---|---|---|
| `channel` | int | Number of input channels (equal to C of x) |
| `kernels` | list[int] | List of kernel sizes for K convolutional branches, determining the length of each TensorList |
| `reduction` | int | Channel reduction ratio for full connection bottleneck |
| `group` | int | The number of volumes and groups must be divisible by the channel. |
| `L` | int | The lower bound of the bottleneck dimension, d = max(L, channel // reduction). |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `y` | `[B, C, H, W]`(Same as x) | Same as input | The feature map after selective receptive field fusion. |

### Data Types

`float16` / `float32` / `bfloat16`All tensor inputs and outputs use the same dtype.

### Constraints

- `channel` Equal to `x.shape[1]`, And `channel % group == 0`.
- The convolution padding is (same padding). All kernels in this task are odd numbers. `kernels[i] // 2`(same padding), all cores in this task are odd numbers.
- BatchNorm uses training state batch statistics (does not use running_mean / running_var).`momentum=0.1`,`eps=1e-5`.
- The length of all TensorLists is equal to `len(kernels)`.

## 4. Accuracy Requirements

- Golden uses the input dtype for calculations throughout, with the output dtype being the same as the input. It does not contain random numbers and relies solely on explicit weight inputs.
- The computation chain includes convolution, BatchNorm, global pooling, softmax, and weighted summation; evaluation is consistent with the bench's standards.
  Comparison of accuracy thresholds for fp16 / bf16 / fp32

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
from typing import List

"""
PyTorch golden reference implementation of SKAttention.

Selective Kernel Attention (SK Attention)：
    U_i = ReLU (BN_i (Conv2d (x, k_i, padding= k_i // 2, groups=group) # K branches
    U   = sum_i U_i
    S   = mean(U, dim=(-1, -2))                                       # [B, C]
    Z   = fc(S)                                                       # [B, d]
    w_i = softmax_i (fc_i (Z))#Softmax
    y   = sum_i (w_i * U_i)

Notes:
- Source achieves slow-in _cache with K group conv/ BN and fc/ fcs; Ben Golden uses List[Tensor]
  Branch by branch (TensorList length = pen (kernels)) with full mathematical parity.
- BatchNorm uses training (source Module default training = True),
  Momentum=0.1, eps=1e-5, which corresponds to the default value of nn.BatchNorm2d.
- Enter dtype calculation, output dtype is the same as the input.
"""


def sk_attention(
    x: torch.Tensor,
    conv_w: List[torch.Tensor],
    conv_b: List[torch.Tensor],
    bn_w: List[torch.Tensor],
    bn_b: List[torch.Tensor],
    fc_w: torch.Tensor,
    fc_b: torch.Tensor,
    fcs_w: List[torch.Tensor],
    fcs_b: List[torch.Tensor],
    channel: int,
    kernels: list,
    reduction: int,
    group: int,
    L: int,
) -> torch.Tensor:
    """
    Selective Kernel Attention (SK Attention)

    Args:
        x: Input feature map [B, C, H, W]
        conv_w: K Volume Branch Weight, I [C, C//group, k_i, k_i]
        conv_b: K Volume Branch Offset, Each [C]
        bn_w / bn_b: K BatchNorm imitation weights/distinguishing, each [C]
        fc_w / fc_b: Decreasing full-dimensional connection weight [d, C] / Offset [d], d = max (L, C//redation)
        fcs_w / fcs_b: K-liter full connection weight [C, d] / bias [C]
        channel: Enter the number of channels
        kernels: List of nuclear sizes for K volume branches
        reduction: Full-connected Bottleneck Route Reduction Ratio
        group: Volume Group
        L: Bottom Bounding of the Bottleneck

    Returns:
        Output feature [B, C, H, W], dtype is the same as x
    """
    b, c, h, w = x.shape
    if channel is None:
        channel = c
    d = max(L, channel // reduction)
    num_k = len(kernels)

    # ---------- Split ----------
    conv_outs = []
    for i in range(num_k):
        y = F.conv2d(x, conv_w[i], conv_b[i], padding=kernels[i] // 2, groups=group)
        y = F.batch_norm(
            y, None, None, bn_w[i], bn_b[i],
            training=True, momentum=0.1, eps=1e-5,
        )
        y = F.relu(y)
        conv_outs.append(y)
    feats = torch.stack(conv_outs, 0)  # (K, b, c, h, w)

    # ---------- Fuse ----------
    U = sum(conv_outs)  # (b, c, h, w)

    # ---------- Reduction ----------
    S = U.mean(-1).mean(-1)  # (b, c)
    Z = F.linear(S, fc_w, fc_b)  # (b, d)

    # ---------- Attention weights ----------
    weights = []
    for i in range(num_k):
        w = F.linear(Z, fcs_w[i], fcs_b[i]).view(b, c, 1, 1)  # (b, c, 1, 1)
        weights.append(w)
    attention_weights = torch.stack(weights, 0)  # (K, b, c, 1, 1)
    attention_weights = F.softmax(attention_weights, dim=0)  # softmax along the branch dimension.

    # ---------- Fuse ----------
    V = (attention_weights * feats).sum(0)  # (b, c, h, w)
    return V
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 4, 128, 11, 7
channel, kernels, reduction, group, L = 128, [3, 5, 7], 16, 1, 32
d = max(L, channel // reduction)
K = len(kernels)

x = torch.randn(B, C, H, W, dtype=torch.float16, device="npu")
conv_w = [
    torch.randn(C, C // group, k, k, dtype=torch.float16, device="npu") * 0.05 for k in kernels
]
conv_b = [torch.zeros(C, dtype=torch.float16, device="npu") for _ in range(K)]
bn_w = [torch.ones(C, dtype=torch.float16, device="npu") for _ in range(K)]
bn_b = [torch.zeros(C, dtype=torch.float16, device="npu") for _ in range(K)]
fc_w = torch.randn(d, channel, dtype=torch.float16, device="npu") * 0.05
fc_b = torch.zeros(d, dtype=torch.float16, device="npu")
fcs_w = [torch.randn(channel, d, dtype=torch.float16, device="npu") * 0.05 for _ in range(K)]
fcs_b = [torch.zeros(channel, dtype=torch.float16, device="npu") for _ in range(K)]

y = cann_bench.sk_attention(
    x, conv_w, conv_b, bn_w, bn_b, fc_w, fc_b, fcs_w, fcs_b,
    channel, kernels, reduction, group, L,
)
# y: [4, 128, 11, 7], float16
```
