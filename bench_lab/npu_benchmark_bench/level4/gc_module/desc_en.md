# GCModule Operator API

## 1. Operator Overview

GCModule is the Global Context module of GCNet: generate global attention for each spatial position using 1 × 1 convolution from the input feature map
Logits, perform bottlenecking on global context (`Conv1x1 -> LayerNorm -> ReLU -> Conv1x1`) After transformation, add it to the input residual.
Although the source implementation defines softmax in `__init__` softmax is defined here, but `context_modeling` it has never been called; this task strictly follows the source behavior.
**no softmax normalization is performed on logits**.

**Main Use Cases**:
- Global context modeling in image classification, detection, and segmentation backbone networks
- It is necessary to enhance the re-calibration of long-range dependency visual features with extremely low parameters

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- 9 mandatory tensor inputs (input feature maps + all weights/bias of attention convolution and bottleneck transformation) + 2 attributes
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Set the input as $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$, bottleneck width $r=C/\text{reduction}$,
$\mathbf{x}_{\text{flat}}\in\mathbb{R}^{B\times C\times HW}$ For spatial flattening.

$$
\mathbf{a} = \mathrm{Conv1x1}_{C\to1}(\mathbf{x}) \in \mathbb{R}^{B\times 1\times HW}
$$

$$
\mathbf{g} = \mathbf{x}_{\text{flat}}\,\mathbf{a}^{\top} \in \mathbb{R}^{B\times C\times 1}
$$

$$
\mathbf{y} = \mathbf{x} + \mathrm{Conv1x1}_{r\to C}\!\left(\mathrm{ReLU}\!\left(\mathrm{LN}\!\left(\mathrm{Conv1x1}_{C\to r}(\mathbf{g})\right)\right)\right)
$$

### Implementation Recommendations

1. `conv1_w/conv1_b` Perform $1\times1$ Convolution to obtain `[B, 1, H, W]`, directly reshape to `[B, 1, H*W]`Do not perform softmax.
2. and `x` of `[B, C, H*W]` Perform batch matmul to obtain `[B, C, 1]`Then, use unsqueeze to transform it into `[B, C, 1, 1]`.
3. Two layers of bottleneck $1\times1$ Use between convolutions `LayerNorm([C//reduction, 1, 1])` and ReLU.
4. Finally, add element-wise with `x` Element-wise addition.

## 3. API Specification

### Prototype

```python
cann_bench.gc_module(
    x, conv1_w, conv1_b, t_w1, t_b1, ln_w, ln_b, t_w2, t_b2,
    channel, reduction
) -> Tensor y
```

### Input Parameters

| Parameter | Shape | Description |
|---|---|---|
| `x` | `[B, C, H, W]` | Input feature map |
| `conv1_w` | `[1, C, 1, 1]` | Attention 1 × 1 convolution weights |
| `conv1_b` | `[1]` | Attention 1 × 1 convolution biases |
| `t_w1` | `[C//reduction, C, 1, 1]` | First layer of bottleneck 1 × 1 convolution weights |
| `t_b1` | `[C//reduction]` | First layer of bottleneck 1 × 1 convolution biases |
| `ln_w` | `[C//reduction, 1, 1]` | LayerNorm affine weights |
| `ln_b` | `[C//reduction, 1, 1]` | LayerNorm affine biases |
| `t_w2` | `[C, C//reduction, 1, 1]` | Second layer of bottleneck 1 × 1 convolution weights |
| `t_b2` | `[C]` | Second layer of bottleneck 1 × 1 convolution biases |

### Output

| Parameter | Shape | Description |
|---|---|---|
| `y` | `[B, C, H, W]` | Output feature map |

### Data Types

Both input and output support `float16`,`float32`,`bfloat16`All tensors use the same dtype.

### Constraints

- `channel` Must be equal to `x.shape[1]`.
- `reduction` Must be divisible evenly `channel`, And `channel // reduction >= 1`.
- The source implementation does not perform softmax on attention logits; no additional normalization is allowed during implementation.

## 4. Accuracy Requirements

Golden values are calculated using the input dtype throughout; the error between the results and the golden values must meet the unified accuracy threshold defined in the bench test;
It is recommended to use $10^{-3}$The relative error of (fp16 / bf16) is used as a reference.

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
PyTorch golden reference implementation of GCModule.

GCNet GlobalContext module:
    attn    = conv1x1(x)                    # (B, 1, H, W) raw logits
    context = x_flat @ attn^T               # (B, C, 1, 1)
    y       = x + conv1x1(ReLU(LN(conv1x1(context))))

Note: Source achieves the definition of softmax in __init__, but context_modeling has never been called,
Ben Golden strictly follows source behaviour and does not do softmax integration.
"""


def gc_module(
    x: torch.Tensor,
    conv1_w: torch.Tensor,
    conv1_b: torch.Tensor,
    t_w1: torch.Tensor,
    t_b1: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    t_w2: torch.Tensor,
    t_b2: torch.Tensor,
    channel: int,
    reduction: int,
) -> torch.Tensor:
    """
    GCNet Global Context module

    Args:
        x: Input feature map [B, C, H, W]
        conv1_w: Attention 1x1 Volume weight [1, C, 1, 1]
        conv1_b: Attention, 1x1 roll bias [1]
        t_w1: Transform 1x1 volume weight [C//reduction, C, 1, 1]
        t_b1: Transform 1x1 volume offset [C//reduction]
        ln_w: LayerNorm Affine Weight [C//reduction, 1, 1]
        ln_b: LayerNorm Affine Bias [C//reduction, 1, 1]
        t_w2: Transform 2nd Layer 1x1 Volume weight [C, C//reduction, 1, 1]
        t_b2: Transform 2nd floor 1x1 volume bias [C]
        channel: Enter the number of channels (must equal C)
        reduction: Bottleneck Reduction Ratio

    Returns:
        Output Feature Map [B, C, H, W]
    """
    batch, channels, height, width = x.shape

    attn = F.conv2d(x, conv1_w, conv1_b)
    b_att, _, h_att, w_att = attn.shape
    attn = attn.view(b_att, 1, h_att * w_att)

    x_flat = x.view(batch, channels, -1)
    context = torch.bmm(x_flat, attn.transpose(1, 2)).unsqueeze(-1)

    y = F.conv2d(context, t_w1, t_b1)
    y = F.layer_norm(y, y.shape[1:], ln_w, ln_b)
    y = F.relu(y, inplace=True)
    y = F.conv2d(y, t_w2, t_b2)

    return x + y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 2, 512, 31, 11
reduction = 2
hidden = C // reduction

x = torch.randn(B, C, H, W, dtype=torch.float16, device="npu")
conv1_w = torch.randn(1, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
conv1_b = torch.zeros(1, dtype=torch.float16, device="npu")
t_w1 = torch.randn(hidden, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
t_b1 = torch.zeros(hidden, dtype=torch.float16, device="npu")
ln_w = torch.ones(hidden, 1, 1, dtype=torch.float16, device="npu")
ln_b = torch.zeros(hidden, 1, 1, dtype=torch.float16, device="npu")
t_w2 = torch.randn(C, hidden, 1, 1, dtype=torch.float16, device="npu") * 0.05
t_b2 = torch.zeros(C, dtype=torch.float16, device="npu")

y = cann_bench.gc_module(
    x, conv1_w, conv1_b, t_w1, t_b1, ln_w, ln_b, t_w2, t_b2,
    C, reduction,
)
# y: [2, 512, 31, 11], float16
```
