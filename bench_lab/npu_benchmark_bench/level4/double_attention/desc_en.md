# DoubleAttention Operator API

## 1. Operator Overview

DoubleAttention (Double Attention Network) models the interaction of second-order features using a global descriptor: first, 1 × 1 convolutions are used to obtain the fused features, attention distribution, and value features, respectively.
Obtain Aggregated Features $A$, Attention Distribution $B$ And Value Features $V$, and then calculate it through two batch matmul operations
`C × c_n` Multiply the global descriptor of size by the value feature, and finally reconstruct it back to the input channel dimension through 1 × 1 convolution.

**Main Use Cases**:
- Global second-order feature interaction in the visual classification/detection backbone
- Requires an attention module that captures long-range channel correlations at a low computational cost.

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention)
- 9 mandatory tensor inputs (input feature maps + weights and biases of 4 × 1 × 1 convolutions), with no attributes.
- Single output, shape matching the input `x` Consistency;`B/C/H/W` If either is 0, the input is returned as is.
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Set the input as $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$,$N=H\cdot W$,
Compression of the number of channels $c_n=\max(1, C/8)$The four 1 × 1 convolutions are respectively $\mathrm{Conv}_A$,$\mathrm{Conv}_B$,
$\mathrm{Conv}_V$(Output) $c_n$ Channel) and $\mathrm{Conv}_Z$(Output) $C$ channels.

$$
\mathbf{A} = \mathrm{flat}_N(\mathrm{Conv}_A(\mathbf{x}))\in\mathbb{R}^{B\times C\times N}
$$

$$
\mathbf{B} = \mathrm{softmax}_{N}\!\left(\mathrm{flat}_N(\mathrm{Conv}_B(\mathbf{x}))\right)\in\mathbb{R}^{B\times c_n\times N},
\qquad
\mathbf{V} = \mathrm{softmax}_{N}\!\left(\mathrm{flat}_N(\mathrm{Conv}_V(\mathbf{x}))\right)\in\mathbb{R}^{B\times c_n\times N}
$$

$$
\mathbf{G} = \mathbf{A}\,\mathbf{B}^{\top}\in\mathbb{R}^{B\times C\times c_n},
\qquad
\mathbf{Z} = \mathbf{G}\,\mathbf{V}\in\mathbb{R}^{B\times C\times N}
$$

$$
\mathbf{y} = \mathrm{Conv}_Z\!\left(\mathrm{reshape}_{H\times W}(\mathbf{Z})\right)\in\mathbb{R}^{B\times C\times H\times W}
$$

Among them, softmax is along the last dimension (spatial dimension) $N$) normalization.

### Implementation Recommendations

1. All four convolutions use a kernel size of 1, stride of 1, and no padding.`c_n = max(1, C // 8)`.
2. `B`,`V` The softmax along the spatial dimension is normalized. $N$ Perform normalization.
3. The source implementation calculates throughout using the input dtype. The softmax is not transferred to fp32, and the golden value must remain consistent.
4. Source `forward` Declared `a` / `v` Two external feature parameters that are never involved in the calculation; these are omitted in this task.
5. The source implementation returns the input directly when either condition is met; the implementation must maintain this pre-return semantics. `B/C/H/W` When either is 0, directly return the input. The implementation must maintain the semantics of this early return.

## 3. API Specification

### Prototype

```python
cann_bench.double_attention(
    x, conv_a_w, conv_a_b, conv_b_w, conv_b_b,
    conv_v_w, conv_v_b, conv_z_w, conv_z_b
) -> Tensor y
```

### Input Parameters

| Parameter | Shape | Description |
|---|---|---|
| `x` | `[B, C, H, W]` | Input feature map |
| `conv_a_w` | `[C, C, 1, 1]` | Weight of convolution A |
| `conv_a_b` | `[C]` | Bias of convolution A |
| `conv_b_w` | `[c_n, C, 1, 1]` | Weight of attention convolution B |
| `conv_b_b` | `[c_n]` | Bias of attention convolution B |
| `conv_v_w` | `[c_n, C, 1, 1]` | Weight of attention convolution V |
| `conv_v_b` | `[c_n]` | Bias of attention convolution V |
| `conv_z_w` | `[C, C, 1, 1]` | Weight of reconstruction convolution Z |
| `conv_z_b` | `[C]` | Bias of reconstruction convolution Z |

where `c_n = max(1, C // 8)`.

### Output

| Parameter | Shape | Description |
|---|---|---|
| `y` | `[B, C, H, W]` | Output feature map |

### Data Types

Both input and output support `float16`,`float32`,`bfloat16`All tensors use the same dtype.

### Constraints

- `conv_b_w/conv_v_w` The first dimension must equal `c_n = max(1, C // 8)`The second dimension must equal C.
- The biases of the four convolutions are all present (the source implementation uses `nn.Conv2d` Default bias= True).
- `B/C/H/W` When either is 0, the output should be the original input, without any errors.
- Source forward `a` / `v` Parameters are not used; the API does not provide these two inputs.

## 4. Accuracy Requirements

The golden value is calculated throughout using the input dtype; the error between the result and the golden value must meet the unified accuracy threshold of bench.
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
PyTorch golden reference implementation of DoubleAttention.

Double Attention Network: Interact with a global description.

    A  = convA(x).view(B, C, N)                       # C = c_m
    B  = softmax(convB(x).view(B, c_n, N), dim=-1)    # c_n = max(1, C // 8)
    V  = softmax(convV(x).view(B, c_n, N), dim=-1)
    G  = bmm(A, B^T)                                  # (B, C, c_n)
    Z  = bmm(G, V).view(B, C, H, W)
    y  = convZ(Z)

The source achieves a / v external parameter that is not actually involved in the calculation, this gold omitted;
The source achieves the whole process using input dtype calculation (softmax does not do fp32 up), which is consistent with this gold.
b / c / h / w Any 0 time source achieves direct return of input, and this gold also returns early.
"""


def double_attention(
    x: torch.Tensor,
    conv_a_w: torch.Tensor,
    conv_a_b: torch.Tensor,
    conv_b_w: torch.Tensor,
    conv_b_b: torch.Tensor,
    conv_v_w: torch.Tensor,
    conv_v_b: torch.Tensor,
    conv_z_w: torch.Tensor,
    conv_z_b: torch.Tensor,
) -> torch.Tensor:
    """
    Double Attention Forward

    Args:
        x: Input feature map [B, C, H, W]
        conv_a_w: Collapse Volume A Weights[C, C, 1, 1]
        conv_a_b: Collapse Volume A Offset [C]
        conv_b_w: Focus Volk B Weight [c_n, C, 1, 1]
        conv_b_b: Focus Volk B bias [c_n]
        conv_v_w: Focus Volk V Weight [c_n, C, 1, 1]
        conv_v_b: Attention Volk V bias [c_n]
        conv_z_w: Rebuild Volume Z Weight [C, C, 1, 1]
        conv_z_b: Rebuild Volume Z Offset [C]

    Returns:
        Output feature [B, C, H, W]; if you enter any dimension 0, return the input as it is
    """
    b, c, h, w = x.shape
    if b == 0 or c == 0 or h == 0 or w == 0:
        return x

    c_m = c
    c_n = max(1, c // 8)

    a = F.conv2d(x, conv_a_w, conv_a_b).view(b, c_m, -1)
    b_mat = F.softmax(F.conv2d(x, conv_b_w, conv_b_b).view(b, c_n, -1), dim=-1)
    v = F.softmax(F.conv2d(x, conv_v_w, conv_v_b).view(b, c_n, -1), dim=-1)

    global_descriptors = torch.bmm(a, b_mat.permute(0, 2, 1))
    tmp_z = torch.bmm(global_descriptors, v)
    tmp_z = tmp_z.view(b, c_m, h, w)
    return F.conv2d(tmp_z, conv_z_w, conv_z_b)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 3, 1024, 31, 21
c_n = max(1, C // 8)

x = torch.randn(B, C, H, W, dtype=torch.float16, device="npu")
conv_a_w = torch.randn(C, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
conv_a_b = torch.zeros(C, dtype=torch.float16, device="npu")
conv_b_w = torch.randn(c_n, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
conv_b_b = torch.zeros(c_n, dtype=torch.float16, device="npu")
conv_v_w = torch.randn(c_n, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
conv_v_b = torch.zeros(c_n, dtype=torch.float16, device="npu")
conv_z_w = torch.randn(C, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
conv_z_b = torch.zeros(C, dtype=torch.float16, device="npu")

y = cann_bench.double_attention(
    x, conv_a_w, conv_a_b, conv_b_w, conv_b_b,
    conv_v_w, conv_v_b, conv_z_w, conv_z_b,
)
# y: [3, 1024, 31, 21], float16
```
