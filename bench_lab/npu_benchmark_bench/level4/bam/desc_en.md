# BAM Operator API

## 1. Operator Overview

BAM (Bottleneck Attention Module) is a lightweight convolutional attention module, connected after any convolutional backbone network.
It performs parallel computing**Channel attention**and**Spatial attention**: The channel branch serves as a bottleneck MLP for the channel description after global average pooling.
The spatial branch uses 1x1 convolutions for dimensionality reduction, followed by two layers of dilated convolutions to expand the receptive field, then upscaling to a single channel;
The two types of attention are combined and processed through a sigmoid to obtain element-wise gating, which is then stacked back into the input through residual connections.

**Main Use Cases**:
- Attention enhancement in visual backbone networks such as image classification, object detection, and semantic segmentation
- It is necessary to simultaneously model the recalibration of features for both channel and spatial importance

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- 13 mandatory tensor inputs (input feature maps + all weights and biases for both channel/spatial branches) + 4 attributes
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Set the input as $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$, bottleneck width $h=C/\text{reduction}$,
Global average pooling $\mathrm{GAP}(\mathbf{x})=\frac{1}{HW}\sum_{h,w}\mathbf{x}_{:,:,h,w}$.

Channel attention:

$$
\mathbf{c}_{b,:} = W_2\,\mathrm{ReLU}\!\left(W_1\,\mathrm{GAP}(\mathbf{x})_{b,:} + b_1\right) + b_2
\in \mathbb{R}^{C}
$$

Spatial attention ($\mathrm{Conv}^{(0)}_{1\times1}$ For dimensionality reduction, 1x1 convolutions are used,$\mathrm{Conv}^{(1)}_{k,d}$,$\mathrm{Conv}^{(2)}_{k,d}$ For kernel size, $k$, dilation rate, $d$ dilation convolutions are used,$\mathrm{Conv}^{(3)}_{1\times1}$ For upscaling, 1x1 convolutions are used):

$$
\mathbf{s}' = \mathrm{Conv}^{(3)}_{1\times1}\!\left(\mathrm{ReLU}\!\left(\mathrm{Conv}^{(2)}_{k,d}\!\left(\mathrm{ReLU}\!\left(\mathrm{Conv}^{(1)}_{k,d}\!\left(\mathrm{Conv}^{(0)}_{1\times1}(\mathbf{x})\right)\right)\right)\right)\right),
\qquad
\mathbf{s} = \mathrm{AdaptiveAvgPool}_{H\times W}(\mathbf{s}')
$$

Fusion and residual:

$$
\mathbf{y} = \mathbf{x} + \mathbf{x}\odot\sigma\!\left(\mathbf{c} \oplus \mathbf{s}\right)
$$

where $\oplus$ Represents channel/spatial broadcasting and addition,$\sigma$ Sigmoid.

### Implementation Recommendations

1. Channel branch: performs global average pooling on `x` to obtain `[B, C]`, perform them in sequence `Linear(C -> C/reduction) + ReLU` and `Linear(C/reduction -> C)`, then reshape it `[B, C, 1, 1]`.
2. Spatial branch:`1x1 conv (C -> C/reduction)` → two times `ReLU + dilated conv (k, dilation=d, padding=d)` → `1x1 conv (C/reduction -> 1)`, then restore to using adaptive average pooling at `[B, 1, H, W]`(When padding causes the convolution output size to deviate) $H\times W$ time by aligning with that pooling).
3. After adding the two broadcasts, apply sigmoid function, and then `x` Multiply and add to `x` Add together.
4. The contraction kernel logic (see rules and constraints) needs to be implemented on the host side. `x` of `H, W` Pre-determined `keff/deff`The shape of convolution weights has been provided by cases according to the same rules.

## 3. API Specification

### Prototype

```python
cann_bench.bam(
    x, mlp_fc1_weight, mlp_fc1_bias, mlp_fc2_weight, mlp_fc2_bias,
    conv1_weight, conv1_bias, conv2a_weight, conv2a_bias,
    conv2b_weight, conv2b_bias, conv3_weight, conv3_bias,
    channel, reduction=16, kernel_size=3, dilation_val=4
) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input feature map, shape `[B, C, H, W]` |
| mlp_fc1_weight | Tensor | Required | Weight for the first layer of channel MLP, shape `[C // reduction, C]` |
| mlp_fc1_bias | Tensor | Required | Bias for the first layer of channel MLP, shape `[C // reduction]` |
| mlp_fc2_weight | Tensor | Required | Weight for the second layer of channel MLP, shape `[C, C // reduction]` |
| mlp_fc2_bias | Tensor | Required | Bias for the second layer of channel MLP, shape `[C]` |
| conv1_weight | Tensor | Required | 1x1 dimensionality reduction convolution weights for spatial branch, shape `[C // reduction, C, 1, 1]` |
| conv1_bias | Tensor | Required | 1x1 dimensionality reduction convolution biases for spatial branch, shape `[C // reduction]` |
| conv2a_weight | Tensor | Required | Weight for the first dilation convolution, shape `[C // reduction, C // reduction, keff, keff]` |
| conv2a_bias | Tensor | Required | Bias for the first dilation convolution, shape `[C // reduction]` |
| conv2b_weight | Tensor | Required | Weight for the second dilation convolution, shape `[C // reduction, C // reduction, keff, keff]` |
| conv2b_bias | Tensor | Required | Bias for the second dilation convolution, shape `[C // reduction]` |
| conv3_weight | Tensor | Required | 1x1 dimensionality increase convolution weights for spatial branch, shape `[1, C // reduction, 1, 1]` |
| conv3_bias | Tensor | Required | 1x1 dimensionality increase convolution biases for spatial branch, shape `[1]` |
| channel | int | Required | The number of input channels C must be equal to `x.shape[1]`, used to derive the weight shape |
| reduction | int | 16 | Channel bottleneck dimensionality reduction ratio,`C // reduction` which is the bottleneck width |
| kernel_size | int | 3 | Size of the dilation convolution kernel for the spatial branch |
| dilation_val | int | 4 | Expansion rate of the dilation convolution for the spatial branch |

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
- `channel` Must be equal to `x.shape[1]`;`hidden = channel // reduction` Must be a positive integer.
- The padding of the dilated convolution equals `dilation_val`(Consistent with the source implementation).
- **Shrinking kernel logic**: Let `eff = dilation_val * (kernel_size - 1) + 1`,`m = min(H, W)`. When `eff > m` At that time, the source implementation will shrink the kernel and expand the rate:
  - If `m <= 1`, take `keff = 1, deff = 1`;
  - Otherwise `deff = min(dilation_val, m)`,`keff = min(kernel_size, (m - 1) // deff + 1)`, if `keff > 1` And if it is even, then `keff -= 1`.
  No trigger occurs `keff = kernel_size, deff = dilation_val`.`conv2a_weight`/`conv2b_weight` of `keff` This rule must be followed for derivation.
- The convolution output size of spatial branches may differ from `[H, W]` differently, ultimately by `adaptive_avg_pool2d` The output is in the form of residual `[H, W]`.

## 4. Accuracy Requirements

- the output is in the form of a residual `x + x * sigmoid(...)`, of the same order of magnitude as the input; the evaluation is compared using the conventional fp16 / bf16 / fp32 thresholds.
- The golden maintains the input dtype semantics throughout (executed with high precision within the framework), without random numbers, relying only on explicit weight inputs.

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
PyTorch golden reference implementation of BAM.

Bottleneck Attenation Module (BAM) Forward: Channel Focus (global average + two floors MLP)
Add to space attention (1x1 down-circulation + 2-story expansion volume + 1x1-lite volume) sigmoid
Get attention weights and do the disability connection.

Formula:
    c_attn = MLP(avgpool(x))
    s_attn = Conv1x1(Conv_kd(ReLU(Conv_kd(ReLU(Conv1x1(x))))))
    s_attn = adaptive_avg_pool2d(s_attn, (H, W))
    y = x + x * sigmoid(c_attn + s_attn)
"""


def bam(
    x: torch.Tensor,
    mlp_fc1_weight: torch.Tensor,
    mlp_fc1_bias: torch.Tensor,
    mlp_fc2_weight: torch.Tensor,
    mlp_fc2_bias: torch.Tensor,
    conv1_weight: torch.Tensor,
    conv1_bias: torch.Tensor,
    conv2a_weight: torch.Tensor,
    conv2a_bias: torch.Tensor,
    conv2b_weight: torch.Tensor,
    conv2b_bias: torch.Tensor,
    conv3_weight: torch.Tensor,
    conv3_bias: torch.Tensor,
    channel: int,
    reduction: int = 16,
    kernel_size: int = 3,
    dilation_val: int = 4,
) -> torch.Tensor:
    """
    BAM Bottleneck Attention Module Forward

    Formula:
        c_attn = MLP(avgpool(x))
        s_attn = Conv1x1(Conv_kd(ReLU(Conv_kd(ReLU(Conv1x1(x))))))
        s_attn = adaptive_avg_pool2d(s_attn, (H, W))
        y = x + x * sigmoid(c_attn + s_attn)

    Args:
        x: Input feature map [B, C, H, W]
        mlp_fc1_weight: Channel MLP First level weight [C // reduction, C]
        mlp_fc1_bias: Channel MLP First level bias [C // reduction]
        mlp_fc2_weight: Channel MLP Second layer weight [C, C // reduction]
        mlp_fc2_bias: Channels MLP Second floor bias [C]
        conv1_weight: Space feeder 1x1 drop-weed weight [C // reduction, C, 1, 1]
        conv1_bias: Space feeder 1x1 Declination Volta-Impressed [C // reduction]
        conv2a_weight: [C // reduction, C // reduction, keff, keff]
        conv2a_bias: [C // reduction]
        conv2b_weight: [C // reduction, C // reduction, keff, keff]
        conv2b_bias: 2nd Zooming Volta-Establishing [C // reduction]
        conv3_weight: Space feeder 1x1 liters of volume weight[1, C // reduction, 1, 1]
        conv3_bias: Space bypass 1x1 l-width volume bias [1]
        channel: Enter the number of channels to keep for API compatibility, which shall be equal to x.shape[1]
        reduction: We're going down the road bottleneck.
        kernel_size: Expand the volume core size
        dilation_val: Growth rate of expansion

    Returns:
        Ideas with attention, [B, C, H, W]
    """
    b, c, h, w = x.shape

    # Consistent with the source implementation: when the equivalent kernel of the dilated convolution exceeds the minimum spatial dimension, the shrinking kernel and dilation rate
    eff = dilation_val * (kernel_size - 1) + 1
    min_size = min(h, w)
    if eff > min_size:
        if min_size <= 1:
            safe_dilation = 1
            safe_kernel = 1
        else:
            safe_dilation = min(dilation_val, min_size)
            safe_kernel = min(kernel_size, (min_size - 1) // safe_dilation + 1)
            if safe_kernel > 1 and safe_kernel % 2 == 0:
                safe_kernel -= 1
        kernel_size = safe_kernel
        dilation_val = safe_dilation

    # ---------- Channel Attention ----------
    y_ch = F.adaptive_avg_pool2d(x, 1).reshape(b, c)
    y_ch = F.linear(y_ch, mlp_fc1_weight, mlp_fc1_bias)
    y_ch = F.relu(y_ch)
    y_ch = F.linear(y_ch, mlp_fc2_weight, mlp_fc2_bias).view(b, c, 1, 1)

    # ---------- Spatial Attention ----------
    y_sp = F.conv2d(x, conv1_weight, conv1_bias)
    y_sp = F.relu(F.conv2d(y_sp, conv2a_weight, conv2a_bias, padding=dilation_val, dilation=dilation_val))
    y_sp = F.relu(F.conv2d(y_sp, conv2b_weight, conv2b_bias, padding=dilation_val, dilation=dilation_val))
    y_sp = F.conv2d(y_sp, conv3_weight, conv3_bias)
    y_sp = F.adaptive_avg_pool2d(y_sp, (h, w))

    # ---------- Fusion + Residual ----------
    attn = torch.sigmoid(y_ch + y_sp)
    return x + x * attn

```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 2, 128, 19, 21
reduction, kernel_size, dilation_val = 16, 3, 4
hidden = C // reduction

x = torch.randn(B, C, H, W, dtype=torch.float16, device="npu")
mlp_fc1_weight = torch.randn(hidden, C, dtype=torch.float16, device="npu") * 0.05
mlp_fc1_bias = torch.randn(hidden, dtype=torch.float16, device="npu") * 0.05
mlp_fc2_weight = torch.randn(C, hidden, dtype=torch.float16, device="npu") * 0.05
mlp_fc2_bias = torch.randn(C, dtype=torch.float16, device="npu") * 0.05
conv1_weight = torch.randn(hidden, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
conv1_bias = torch.randn(hidden, dtype=torch.float16, device="npu") * 0.05
conv2a_weight = torch.randn(hidden, hidden, kernel_size, kernel_size, dtype=torch.float16, device="npu") * 0.05
conv2a_bias = torch.randn(hidden, dtype=torch.float16, device="npu") * 0.05
conv2b_weight = torch.randn(hidden, hidden, kernel_size, kernel_size, dtype=torch.float16, device="npu") * 0.05
conv2b_bias = torch.randn(hidden, dtype=torch.float16, device="npu") * 0.05
conv3_weight = torch.randn(1, hidden, 1, 1, dtype=torch.float16, device="npu") * 0.05
conv3_bias = torch.randn(1, dtype=torch.float16, device="npu") * 0.05

y = cann_bench.bam(
    x, mlp_fc1_weight, mlp_fc1_bias, mlp_fc2_weight, mlp_fc2_bias,
    conv1_weight, conv1_bias, conv2a_weight, conv2a_bias,
    conv2b_weight, conv2b_bias, conv3_weight, conv3_bias,
    C, reduction, kernel_size, dilation_val,
)
# y: [2, 128, 19, 21], float16
```
