# PSA Operator API

## 1. Operator Overview

PSA (Pyramid Squeeze Attention) is a multi-scale channel attention module. It divides the input channels into S groups, and each group is used
Incrementally increase the kernel size in each group to extract multi-scale features from different receptive fields (SPC, Split and Concolve); subsequently, each group...
Global average pooling and SE-style two-layer 1x1 convolutions generate channel weights (SPA, Squeeze and Attention).**Group Dimension**
Compared to channel-wise softmax, group-wise softmax allows different scales of branches to compete with each other, achieving adaptive multi-scale selection.
Compete with each other to achieve adaptive multi-scale selection.

**Main Use Cases**:
- Multi-scale channel attention enhancement in the visual backbone network and detection/separation heads
- It is necessary to recalibrate the features that integrate information from multiple receptive fields with low computational cost

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention / FusedComposite)
- 5 mandatory tensor inputs: input feature maps + 4 `List[Tensor]`(One convolution weight/bias per group, SE two 1x1 convolution weights per group)
- Attributes of 3:`channel`,`reduction`,`S`;`S` Determine the length of all TensorList (S ∈ {2, 4, 8})
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Let the input be $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$Number of groups $S$,
Number of channels within each group $c_i=C/S$Divide the input into groups based on channels $S$ Group (
$\mathbf{X}=[\mathbf{X}_0,\dots,\mathbf{X}_{S-1}]$,$\mathbf{X}_g\in\mathbb{R}^{B\times c_i\times H\times W}$.

The matrix multiplication result of the $g$ Group ($g=0,\dots,S-1$) uses convolutions with kernel size $k_g=2(g+1)+1$, padding $g+1$ Convolution:

$$
\mathbf{U}_g = \mathrm{Conv}_{k_g}\!\left(\mathbf{X}_g\right)
$$

Weight for SE (Global Average Pooling + Two Layers of Bias-Free 1x1 Convolutions):

$$
\mathbf{s}_g = \sigma\!\left(W^{se2}_g\,\mathrm{ReLU}\!\left(W^{se1}_g\,\mathrm{GAP}(\mathbf{U}_g)\right)\right)
\in\mathbb{R}^{B\times c_i\times 1\times 1}
$$

Group-wise softmax and weighted summation:

$$
\mathbf{a} = \mathrm{softmax}_{g}\!\left(\mathbf{s}_g\right),\qquad
\mathbf{y} = \sum_{g=0}^{S-1}\mathbf{U}_g\odot\mathbf{a}_g
$$

### Implementation Recommendations

1. `x.view(B, S, c_i, H, W)` Then call `F.conv2d(·, conv_w[g], conv_b[g], padding=g+1)`for the g-th group; the convolution kernel size is determined by the weight shape.
2. Note `view` Then first `clone`Avoid writing back in-place to contaminate the caller's input (this issue has been fixed in the source implementation).
3. SE Part:`adaptive_avg_pool2d(group, 1)` → `conv2d(se_w1[g])`(No bias) → `ReLU` → `conv2d(se_w2[g])`(No bias) → `Sigmoid`.
4. Take S `[B, c_i, 1, 1]` Weights `stack(dim=1)` After `expand_as` to `[B, S, c_i, H, W]`, in `dim=1` perform softmax, then multiply each element with the output of SPC and `view(B, -1, H, W)`.

## 3. API Specification

### Prototype

```python
cann_bench.psa(x, conv_w, conv_b, se_w1, se_w2, channel, reduction, S) -> Tensor y
```

### Input Parameters

| Parameter | Type | Shape | Description |
|---|---|---|---|
| `x` | Tensor | `[B, C, H, W]` | input it into the feature map, where C = S * ci |
| `conv_w` | List[Tensor] | S elements `[ci, ci, 2(g+1)+1, 2(g+1)+1]` | The group convolution weights for the gth group |
| `conv_b` | List[Tensor] | S elements `[ci]` | The group convolution biases for the gth group |
| `se_w1` | List[Tensor] | S elements `[ci//reduction, ci, 1, 1]` | The 1x1 convolution weights for the first layer of SE (no bias) |
| `se_w2` | List[Tensor] | S elements `[ci, ci//reduction, 1, 1]` | The 1x1 convolution weights for the second layer of SE (no bias) |

### Attributes

| Parameter | Type | Description |
|---|---|---|
| `channel` | int | Number of input channels parameter, number of channels within the group `ci = channel // S` |
| `reduction` | int | The channel reduction ratio of SE, which must be divisible by ci |
| `S` | int | Number of groups, which also determines the length of all TensorLists |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `y` | `[B, C, H, W]`(Same as x) | Same as input | Feature map after multi-scale attention weighting |

### Data Types

`float16` / `float32` / `bfloat16`All tensor inputs and outputs use the same dtype.

### Constraints

- `channel` and `x.shape[1]` Satisfy `(channel // S) * S == x.shape[1]`(In this task example, channel equals x)
- `ci = channel // S` It must be divisible by `reduction` Divisible and `ci // reduction >= 1`.
- The size of the convolution kernel for the gth group is fixed as `2*(g+1)+1`, padding is `g+1` (same padding).
- The length of all TensorLists is equal to `S`.

## 4. Accuracy Requirements

- Golden uses the input dtype for calculations throughout, with the output dtype being the same as the input. It does not contain random numbers and relies solely on explicit weight inputs.
- The calculation sequence is group convolution → global pooling → 1x1 convolution → softmax → weighted summation; evaluation is unified by the bench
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
PyTorch golden reference implementation of PSA.

Pyramid Squeeze Attention (PSA)：
    - SPC: Split the channel into group S, group g nuclear size 2 (g+ 1) +1 、padding g+ 1 Volume
      (ci = separate volume of each channel in each group, equivalent to the volume of the depthwise group)
    - SPA: average global poolation + two floors 1x1 volume (ReLU - > Sigmoid) is given the channel weight,
      Weighted sum of groups of features after group dimensions softmax

Notes:
- Source achieves the weight of S group conv / SE in _cache; Ben Golden uses List[Tensor]
  Group by group (TensorList length = S), full mathematically equivalent.
- Enter dtype calculation, output dtype is the same as the input.
"""


def psa(
    x: torch.Tensor,
    conv_w: List[torch.Tensor],
    conv_b: List[torch.Tensor],
    se_w1: List[torch.Tensor],
    se_w2: List[torch.Tensor],
    channel: int,
    reduction: int,
    S: int,
) -> torch.Tensor:
    """
    Pyramid Squeeze Attention (PSA)

    Args:
        x: Enter feature [B, C, H, W], C = S *ci
        conv_w: S-group volume weight, g is [ci, ci, 2(g+1)+1, 2(g+1)+1]
        conv_b: S-group volume offset, each [ci]
        se_w1: S Group SE 1x1 volume weight (no bias), each [ci//reduction, ci, 1, 1]
        se_w2: S Group SE Second Layer 1x1 Volume weight (no bias), each [ci, ci//reduction, 1, 1]
        channel: Enter the number of channel parameters (ci = channel / / S)
        reduction: SE channel reduction ratio
        S: Number of groups, with length of each TensorList

    Returns:
        Output feature [B, C, H, W], dtype is the same as x
    """
    b, c, h, w = x.shape
    # The convolution kernel size and padding for group g are determined by the group number: k = 2 *(g+ 1) +1, padding = g+ 1
    SPC_out = x.view(b, S, -1, h, w).clone()  # (b, S, ci, h, w)
    for idx in range(S):
        SPC_out[:, idx, :, :, :] = F.conv2d(
            SPC_out[:, idx, :, :, :], conv_w[idx], conv_b[idx], padding=idx + 1
        )

    # For each group of SEs: global average pooling -> 1x1 conv -> ReLU -> 1x1 conv -> Sigmoid
    se_outs = []
    for idx in range(S):
        group = SPC_out[:, idx, :, :, :]          # (b, ci, h, w)
        pooled = F.adaptive_avg_pool2d(group, 1)  # (b, ci, 1, 1)
        t = F.conv2d(pooled, se_w1[idx])
        t = F.relu(t, inplace=True)
        t = F.conv2d(t, se_w2[idx])
        se_outs.append(torch.sigmoid(t))
    SE_out = torch.stack(se_outs, dim=1)          # (b, S, ci, 1, 1)
    SE_out = SE_out.expand_as(SPC_out)            # (b, S, ci, h, w)

    # Group-level softmax + weighted summation
    softmax_out = F.softmax(SE_out, dim=1)
    PSA_out = SPC_out * softmax_out
    return PSA_out.view(b, -1, h, w)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 2, 64, 15, 15
channel, reduction, S = 64, 4, 4
ci = channel // S

x = torch.randn(B, C, H, W, dtype=torch.bfloat16, device="npu")
conv_w = [
    torch.randn(ci, ci, 2 * (g + 1) + 1, 2 * (g + 1) + 1, dtype=torch.bfloat16, device="npu") * 0.05
    for g in range(S)
]
conv_b = [torch.zeros(ci, dtype=torch.bfloat16, device="npu") for _ in range(S)]
se_w1 = [
    torch.randn(ci // reduction, ci, 1, 1, dtype=torch.bfloat16, device="npu") * 0.05
    for _ in range(S)
]
se_w2 = [
    torch.randn(ci, ci // reduction, 1, 1, dtype=torch.bfloat16, device="npu") * 0.05
    for _ in range(S)
]

y = cann_bench.psa(x, conv_w, conv_b, se_w1, se_w2, channel, reduction, S)
# y: [2, 64, 15, 15], bfloat16
```
