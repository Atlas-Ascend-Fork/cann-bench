# TripletAttention Operator API

## 1. Operator Overview

Triplet Attention is a three-branch visual attention module: the three branches are located at (C,H), (C,W), and (H,W) respectively.
Perform Z-Pool operation on the dimension level (concatenation of channel dimension mean/max values), followed by k x k convolution and BatchNorm (training state batch).
Statistical data, ReLU, and sigmoid function are used to obtain the gate value, which is then multiplied back into the branch input; the average of the outputs from the three branches is calculated.

**Main Use Cases**:
- Cross-dimensional attention enhancement in visual backbone networks such as image classification and object detection
- Situations where cross-channel, height, and width interactions need to be modeled

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention)
- 13 tensors input (input feature maps + 3 convolutions/BN totaling 12 tensors) + 1 attributes
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16, maintaining the input dtype throughout.
- BatchNorm remains in training mode (batch statistics, momentum=0.1, eps=1e-5)

## 2. Operator Definition

### Formula

Set the input as $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$Convolution kernel size $k$(Odd number),
$P=(k-1)/2$. For the branch input tensors $\mathbf{t}$ Definition:

$$
\mathrm{ZPool}(\mathbf{t}) = \mathrm{cat}\!\left[\mathrm{mean}_{c}(\mathbf{t}),\ \mathrm{max}_{c}(\mathbf{t})\right] \in \mathbb{R}^{B\times 2\times H'\times W'}
$$

$$
\mathrm{gate}(\mathbf{t}) = \mathbf{t}\odot \sigma\!\left(\mathrm{ReLU}\!\left(\mathrm{BN}_{\text{train}}\!\left(\mathrm{Conv}_{k}(\mathrm{ZPool}(\mathbf{t}), \text{padding}=P)\right)\right)\right)
$$

Three branches:

$$
\mathbf{y}_{ch} = \mathrm{gate}(\mathbf{x}^{(0,3,1,2)})^{(0,2,3,1)},\qquad
\mathbf{y}_{cw} = \mathrm{gate}(\mathbf{x}^{(0,2,1,3)})^{(0,2,1,3)},\qquad
\mathbf{y}_{hw} = \mathrm{gate}(\mathbf{x})
$$

$$
\mathbf{y} = \frac{\mathbf{y}_{ch} + \mathbf{y}_{cw} + \mathbf{y}_{hw}}{3}
$$

BatchNorm uses training mode batch statistics (`training=True, momentum=0.1, eps=1e-5`),
Does not rely on running mean/var.

### Implementation Recommendations

1. The three branches share the same `gate` logic, only the permutation method differs:
   (C,H) branch `permute(0,3,1,2)` / Inverse `permute(0,2,3,1)`;
   (C,W) branch `permute(0,2,1,3)`(Self-inverse); (H,W) branch does not permute.
2. Z-Pool takes the mean and max along dim=1, and concatenates them into 2 channels before performing `F.conv2d(..., padding=(k-1)//2)`.
3. `F.batch_norm(y, None, None, bn_w, bn_b, training=True, momentum=0.1, eps=1e-5)`
   (or passes in a single set of zeros/ones running stats) to replicate the training mode BN implemented in the source code.
4. After passing through ReLU and sigmoid, the gating value is multiplied back into the branch input. The sum of the three branches is divided by 3; the input data type is maintained throughout the process.

## 3. API Specification

### Prototype

```python
cann_bench.triplet_attention(Tensor x, Tensor conv_ch_weight, Tensor conv_ch_bias, Tensor bn_ch_weight, Tensor bn_ch_bias, Tensor conv_cw_weight, Tensor conv_cw_bias, Tensor bn_cw_weight, Tensor bn_cw_bias, Tensor conv_hw_weight, Tensor conv_hw_bias, Tensor bn_hw_weight, Tensor bn_hw_bias, int kernel_size) -> Tensor y
```

### Input Parameters

| Parameter | Type | Required | Description |
|------|------|------|------|
| x | Tensor | Yes | Input feature map [B, C, H, W] |
| conv_ch_weight | Tensor | Yes | (C,H) branch convolution weights [1, 2, kernel_size, kernel_size] |
| conv_ch_bias | Tensor | Yes | (C,H) branch convolution bias [1] |
| bn_ch_weight | Tensor | Yes | (C,H) branch BatchNorm affine weights [1] |
| bn_ch_bias | Tensor | Yes | (C,H) branch BatchNorm affine bias [1] |
| conv_cw_weight | Tensor | Yes | (C,W) branch convolution weights [1, 2, kernel_size, kernel_size] |
| conv_cw_bias | Tensor | Yes | (C,W) branch convolution bias [1] |
| bn_cw_weight | Tensor | Yes | (C,W) branch BatchNorm affine weights [1] |
| bn_cw_bias | Tensor | Yes | (C,W) branch BatchNorm affine bias [1] |
| conv_hw_weight | Tensor | Yes | (H,W) branch convolution weights [1, 2, kernel_size, kernel_size] |
| conv_hw_bias | Tensor | Yes | (H,W) branch convolution bias [1] |
| bn_hw_weight | Tensor | Yes | (H,W) branch BatchNorm affine weights [1] |
| bn_hw_bias | Tensor | Yes | (H,W) branch BatchNorm affine bias [1] |

### Attribute Description

| Parameter | Type | Default | Description |
|------|------|--------|------|
| kernel_size | int | - | The size of the convolutional kernels for each branch is odd, padding = (kernel_size - 1) // 2 |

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
- x: [B, C, H, W]; each branch conv_weight: [1, 2, kernel_size, kernel_size]; conv_bias / bn_weight / bn_bias: [1]; y: [B, C, H, W]

## 4. Accuracy Requirements

- Output vs. Input `x` The shapes and data types must be the same; the input dtype of the golden example is maintained throughout.
- BatchNorm must use training-state batch statistics (not the inference state of running stats), momentum = 0.1, eps = 1e-5.
- Evaluation is conducted using conventional fp16 / bf16 / fp32 threshold comparisons; the golden case relies solely on explicit weight inputs, without random numbers.
- Compared with the source `Model.forward` Compare case by case (the same set of 12 tensors are passed to the source implementation in nested structure).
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
PyTorch golden reference implementation of Triplet Attention.

Three branches each (C,H,C,W), and the Z-Pool (channel dimensions mean/max fusion) and
k x k volume, BatchNorm uses a training mode (batch statistics, momentum=0.1, eps=1e-5),
ReLU and sigmoid get door control and multiply back the branch input, and the last three branches seek averages.

The source achieves the whole process to maintain the input dtype (in-house inaccuracy). The gate_weights of the source forward is embedded
Structure, Ben Golden to break it down into 12 standalone size input (conv weight/ bias for each branch + BN)
imitation of the weight/distinguishing of the radio.
"""


def triplet_attention(
    x: torch.Tensor,
    conv_ch_weight: torch.Tensor,
    conv_ch_bias: torch.Tensor,
    bn_ch_weight: torch.Tensor,
    bn_ch_bias: torch.Tensor,
    conv_cw_weight: torch.Tensor,
    conv_cw_bias: torch.Tensor,
    bn_cw_weight: torch.Tensor,
    bn_cw_bias: torch.Tensor,
    conv_hw_weight: torch.Tensor,
    conv_hw_bias: torch.Tensor,
    bn_hw_weight: torch.Tensor,
    bn_hw_bias: torch.Tensor,
    kernel_size: int,
) -> torch.Tensor:
    """
    Triplet Attention Forward

    Args:
        x: Input feature map [B, C, H, W]
        conv_ch_weight: (C,H) branch convolution weights [1, 2, kernel_size, kernel_size]
        conv_ch_bias: (C,H) branch convolution bias [1]
        bn_ch_weight: (C,H) branch BatchNorm affine weights [1]
        bn_ch_bias: (C,H) branch BatchNorm affine bias [1]
        conv_cw_weight: (C,W) branch convolution weights [1, 2, kernel_size, kernel_size]
        conv_cw_bias: (C,W) branch convolution bias [1]
        bn_cw_weight: (C,W) branch BatchNorm affine weights [1]
        bn_cw_bias: (C,W) branch BatchNorm affine bias [1]
        conv_hw_weight: (H,W) branch convolution weights [1, 2, kernel_size, kernel_size]
        conv_hw_bias: (H,W) branch convolution bias [1]
        bn_hw_weight: (H,W) branch BatchNorm affine weights [1]
        bn_hw_bias: (H,W) branch BatchNorm affine bias [1]
        kernel_size: Volume size (odd), padding = (kernel_size - 1)// 2

    Returns:
        Output Feature Map [B, C, H, W]
    """
    padding = (kernel_size - 1) // 2

    def gate_fn(t, conv_w, conv_b, bn_w, bn_b, permute=None, permute_back=None):
        if permute is not None:
            t = t.permute(permute)
        z = torch.cat([t.mean(dim=1, keepdim=True),
                       t.max(dim=1, keepdim=True)[0]], dim=1)
        y = F.conv2d(z, conv_w, conv_b, padding=padding)
        y = F.batch_norm(
            y, torch.zeros_like(bn_w), torch.ones_like(bn_w),
            bn_w, bn_b, training=True, momentum=0.1, eps=1e-5
        )
        y = F.relu(y)
        attn = torch.sigmoid(y)
        out = t * attn
        if permute_back is not None:
            out = out.permute(permute_back)
        return out

    x_ch = gate_fn(
        x, conv_ch_weight, conv_ch_bias, bn_ch_weight, bn_ch_bias,
        permute=(0, 3, 1, 2), permute_back=(0, 2, 3, 1)
    )
    x_cw = gate_fn(
        x, conv_cw_weight, conv_cw_bias, bn_cw_weight, bn_cw_bias,
        permute=(0, 2, 1, 3), permute_back=(0, 2, 1, 3)
    )
    x_hw = gate_fn(x, conv_hw_weight, conv_hw_bias, bn_hw_weight, bn_hw_bias)

    return (x_ch + x_cw + x_hw) / 3.0
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W, k = 2, 128, 9, 13, 7

x = torch.randn(B, C, H, W, dtype=torch.float16, device="npu")

def make_branch():
    conv_w = torch.randn(1, 2, k, k, dtype=torch.float16, device="npu") * 0.05
    conv_b = torch.zeros(1, dtype=torch.float16, device="npu")
    bn_w = torch.ones(1, dtype=torch.float16, device="npu")
    bn_b = torch.zeros(1, dtype=torch.float16, device="npu")
    return conv_w, conv_b, bn_w, bn_b

ch = make_branch()
cw = make_branch()
hw = make_branch()

y = cann_bench.triplet_attention(
    x,
    ch[0], ch[1], ch[2], ch[3],
    cw[0], cw[1], cw[2], cw[3],
    hw[0], hw[1], hw[2], hw[3],
    k,
)
# y: [2, 128, 9, 13], float16
```
