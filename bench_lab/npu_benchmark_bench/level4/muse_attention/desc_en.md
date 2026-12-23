# MUSEAttention Operator API

## 1. Operator Overview

MUSE (Multi-Scale) Attention is a multi-scale self-attention module for visual backbone networks. It combines standard multi-head
The scaled dot product self-attention (MHA) is connected in parallel with a multi-scale convolution branch: the convolution branch processes the projected value sequence
The depthwise separable one-dimensional convolution of kernel = 1 / 3 / 5, with the results of the three paths being learned through a softmax dynamic parameter.
and summed together after adaptive average pooling to the query length, then added to the self-attention output.

**Main Use Cases**:
- Multi-scale global modeling in visual backbone networks such as image classification, object detection, and semantic segmentation
- Requires simultaneous use of long-range dependencies between tokens and local multi-scale receptive fields for feature/sequence modeling

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- 22 tensors are input (3 main inputs + 19 sets of internal weights/bias, all explicitly defined) + 4 integer attributes
- Single output, with shape being `[B, nq, d_model]`
- Supports float16 / float32 / bfloat16, the source implementation maintains the input dtype throughout (no precision increase for fp32)

## 2. Operator Definition

### Formula

Set $\mathbf{Q}\in\mathbb{R}^{B\times n_q\times d_{model}}$,
$\mathbf{K},\mathbf{V}\in\mathbb{R}^{B\times n_k\times d_{model}}$, projection matrix
$W_q,W_k\in\mathbb{R}^{h d_k\times d_{model}}$,$W_v\in\mathbb{R}^{h d_v\times d_{model}}$,
$W_o\in\mathbb{R}^{d_{model}\times h d_v}$.

$$
\mathbf{q}=W_q\mathbf{Q},\quad \mathbf{k}=W_k\mathbf{K},\quad \mathbf{v}=W_v\mathbf{V}
$$

$$
\mathbf{A}=\mathrm{softmax}\!\left(\frac{\mathbf{q}\mathbf{k}^{\top}}{\sqrt{d_k}}\right),
\qquad
\mathbf{o}=W_o\left(\mathbf{A}\mathbf{v}\right)
$$

Divide $\mathbf{v}$ Rearranged to $\mathbf{v}_2\in\mathbb{R}^{B\times h d_v\times n_k}$Convolutional branch:

$$
\mathbf{c}_1=\mathrm{Conv1d}_{1\times1}(\mathbf{v}_2)
$$

$$
\mathbf{c}_3=\mathrm{Conv1d}_{1\times1}\!\left(\mathrm{DWConv1d}_{k=3,\,groups=h d_v,\,p=1}(\mathbf{v}_2)\right)
$$

$$
\mathbf{c}_5=\mathrm{Conv1d}_{1\times1}\!\left(\mathrm{DWConv1d}_{k=5,\,groups=h d_v,\,p=2}(\mathbf{v}_2)\right)
$$

$$
\mathbf{w}=\mathrm{softmax}(\mathbf{dy\_paras})\in\mathbb{R}^{3},\qquad
\mathbf{o}_2=w_0\mathbf{c}_1+w_1\mathbf{c}_3+w_2\mathbf{c}_5
$$

$$
\mathbf{y}=\mathbf{o}+\left(\mathrm{AdaptiveAvgPool1d}_{n_q}(\mathbf{o}_2)\right)^{\top}
\quad(\text{pool only when } n_k\ne n_q)
$$

### Implementation Recommendations

1. The four sets of projections Q/K/V/O are all multiplied by explicit weights + `F.linear`q/k/v are respectively reshaped and permuted into
   `[B, h, nq, d_k]`,`[B, h, d_k, nk]`,`[B, h, nk, d_v]`.
2. Attention logits are divided by `sqrt(d_k)` and the last dimension is softmaxed (no dropout).
3. The input of the convolutional branch is**After projection**the value is:`v.permute(0,1,3,2).reshape(B, h*d_v, nk)`.
   For kernel= 1, there is no depthwise layer (identity mapping), only pointwise convolution; for kernels= 3 / 5, there is depthwise convolution
   convolution `groups=h*d_v`The weight shapes are as follows `[h*d_v, 1, 3]`,`[h*d_v, 1, 5]`.
4. `dy_paras` First perform softmax, then perform weighted summation in the order $w_0,w_1,w_2$ (maintaining the addition order of the source implementation).
5. When `nk != nq` Then, for `[B, d_model, nk]` Perform `adaptive_avg_pool1d` to `nq`Finally, it is transposed and combined with
   attention output.

## 3. API Specification

### Prototype

```python
cann_bench.muse_attention(
    queries, keys, values,
    fc_q_weight, fc_q_bias, fc_k_weight, fc_k_bias,
    fc_v_weight, fc_v_bias, fc_o_weight, fc_o_bias,
    conv1_weight, conv1_bias,
    conv3_depth_weight, conv3_depth_bias,
    conv3_point_weight, conv3_point_bias,
    conv5_depth_weight, conv5_depth_bias,
    conv5_point_weight, conv5_point_bias,
    dy_paras,
    d_model, d_k, d_v, h,
) -> Tensor y
```

### Input Parameters

| Parameter | Shape | Description |
|---|---|---|
| queries | `[B, nq, d_model]` | Query |
| keys | `[B, nk, d_model]` | Key |
| values | `[B, nk, d_model]` | Value |
| fc_q_weight / fc_q_bias | `[h*d_k, d_model]` / `[h*d_k]` | Q projection weight/bias |
| fc_k_weight / fc_k_bias | `[h*d_k, d_model]` / `[h*d_k]` | K projection weight/bias |
| fc_v_weight / fc_v_bias | `[h*d_v, d_model]` / `[h*d_v]` | V projection weight/bias |
| fc_o_weight / fc_o_bias | `[d_model, h*d_v]` / `[d_model]` | Output projection weight/bias |
| conv1_weight / conv1_bias | `[d_model, h*d_v, 1]` / `[d_model]` | kernel= 1 pointwise convolution |
| conv3_depth_weight / conv3_depth_bias | `[h*d_v, 1, 3]` / `[h*d_v]` | kernel= 3 depthwise convolution (groups=h* d_v) |
| conv3_point_weight / conv3_point_bias | `[d_model, h*d_v, 1]` / `[d_model]` | kernel= 3 branch pointwise convolution |
| conv5_depth_weight / conv5_depth_bias | `[h*d_v, 1, 5]` / `[h*d_v]` | kernel= 5 depthwise convolution (groups=h* d_v) |
| conv5_point_weight / conv5_point_bias | `[d_model, h*d_v, 1]` / `[d_model]` | kernel= 5 branch pointwise convolution |
| dy_paras | `[3]` | Multi-scale dynamic parameters, initialized to all 1 in the source implementation |
| d_model | int | Model dimension must be equal to the last dimension of the main input |
| d_k | int | The q/k dimension of each head |
| d_v | int | The v dimension of each head |
| h | int | Number of heads |

### Output

| Parameter | Shape | Description |
|---|---|---|
| y | `[B, nq, d_model]` | Fusion output |

### Data Types

Both input and output support `float16`,`float32`,`bfloat16`All tensors use the same dtype. The source implementation is consistent throughout.
Maintain the input dtype during calculation.

### Constraints

- `d_model` Must be equal to `queries/keys/values.shape[-1]`.
- `h*d_v` This is both the number of channels in the convolutional branch and the groups for the depthwise convolution.
- `nk != nq` Dependence on time `adaptive_avg_pool1d` Alignment of sequence length.
- `dy_paras` Must be used after softmax; direct weighting is not allowed.

## 4. Accuracy Requirements

Golden uses the input dtype for calculations throughout (consistent with the source implementation), without randomness, relying only on explicit weight inputs.
The expected value of fp32 is bit-for-bit consistent with the source implementation; fp16 / bf16 refer to relative errors of approximately $10^{-3}$.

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

import math

import torch
import torch.nn.functional as F

"""
PyTorch golden reference implementation of MUSE Attention.

MUSE (Multi-Scale) Attention links the standard multi-purpose dots from attention to multiscale volume branches:
Volta branch to post-simulate value in descending order (nucle size 1/ 3/ 5),
The three-way output is weighted by a learning-based softmax dynamic parameter, then aligned to the length of query by adjusting to average query.
Finally, it adds to the self-regulated output-by-element.

The source achieves the whole process to maintain the input dtype (do not do fp32 litres).
"""


def muse_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    fc_q_weight: torch.Tensor,
    fc_q_bias: torch.Tensor,
    fc_k_weight: torch.Tensor,
    fc_k_bias: torch.Tensor,
    fc_v_weight: torch.Tensor,
    fc_v_bias: torch.Tensor,
    fc_o_weight: torch.Tensor,
    fc_o_bias: torch.Tensor,
    conv1_weight: torch.Tensor,
    conv1_bias: torch.Tensor,
    conv3_depth_weight: torch.Tensor,
    conv3_depth_bias: torch.Tensor,
    conv3_point_weight: torch.Tensor,
    conv3_point_bias: torch.Tensor,
    conv5_depth_weight: torch.Tensor,
    conv5_depth_bias: torch.Tensor,
    conv5_point_weight: torch.Tensor,
    conv5_point_bias: torch.Tensor,
    dy_paras: torch.Tensor,
    d_model: int,
    d_k: int,
    d_v: int,
    h: int,
) -> torch.Tensor:
    """
    MUSE Multiscale Attention Forward

    Args:
        queries: Query [B, nq, d_model]
        keys: Key [B, nk, d_model]
        values: Value [B, nk, d_model]
        fc_q_weight: Q Project weight [h*d_k, d_model]
        fc_q_bias: Q Projectivation Offset[h*d_k]
        fc_k_weight: K Projectiv weight [h*d_k, d_model]
        fc_k_bias: K Projection Offset [h*d_k]
        fc_v_weight: V projection weight [h*d_v, d_model]
        fc_v_bias: V Projectivate [h*d_v]
        fc_o_weight: Output projection weight[d_model, h*d_v]
        fc_o_bias: Output projection bias [d_model]
        conv1_weight: 1 Nuclear pointwise Volume weight [d_model, h*d_v, 1]
        conv1_bias: 1 Nuclear Pointwise Volume Dilution [d_model]
        conv3_depth_weight: 3 nuclear depthwise volume weight [h*d_v, 1, 3] (groups=h* d_v)
        conv3_depth_bias: 3 nuclear depthwise volume bias[h*d_v]
        conv3_point_weight: 3 Nuclear pointwise Volume weight [d_model, h*d_v, 1]
        conv3_point_bias: 3 Nuclear Pointwise Volume Dilution [d_model]
        conv5_depth_weight: 5 nuclear depthwise volume weight [h*d_v, 1, 5] (groups=h* d_v)
        conv5_depth_bias: 5 nuclear depthwise volume bias[h*d_v]
        conv5_point_weight: 5 Nuclear pointwise Volume weight [d_model, h*d_v, 1]
        conv5_point_bias: 5 Nuclear Pointwise Volume Dilution [d_model]
        dy_paras: Multiscale Dynamic Parameter [3], source initialized to full 1
        d_model: Model dimensions
        d_k: query/key dimensions for each head
        d_v: value dimensions for each head
        h: Number of heads

    Returns:
        Output[B, nq, d_model]
    """
    b_s, nq = queries.shape[:2]
    nk = keys.shape[1]
    in_ch = h * d_v

    # ---------- Self-attention branch ----------
    q = F.linear(queries, fc_q_weight, fc_q_bias).view(b_s, nq, h, d_k).permute(0, 2, 1, 3)
    k = F.linear(keys, fc_k_weight, fc_k_bias).view(b_s, nk, h, d_k).permute(0, 2, 3, 1)
    v = F.linear(values, fc_v_weight, fc_v_bias).view(b_s, nk, h, d_v).permute(0, 2, 1, 3)

    att = torch.matmul(q, k) / math.sqrt(d_k)
    att = F.softmax(att, dim=-1)

    out = torch.matmul(att, v).permute(0, 2, 1, 3).contiguous().view(b_s, nq, h * d_v)
    out = F.linear(out, fc_o_weight, fc_o_bias)

    # ---------- Multi-scale convolution branch ----------
    v2 = v.permute(0, 1, 3, 2).contiguous().view(b_s, -1, nk)

    # kernel= 1: Depthwise operation degenerates to identity mapping, with only pointwise convolutions
    conv1_out = F.conv1d(v2, conv1_weight, conv1_bias)
    # kernel=3：depthwise(groups=in_ch) + pointwise
    mid3 = F.conv1d(v2, conv3_depth_weight, conv3_depth_bias, padding=1, groups=in_ch)
    conv3_out = F.conv1d(mid3, conv3_point_weight, conv3_point_bias)
    # kernel=5：depthwise(groups=in_ch) + pointwise
    mid5 = F.conv1d(v2, conv5_depth_weight, conv5_depth_bias, padding=2, groups=in_ch)
    conv5_out = F.conv1d(mid5, conv5_point_weight, conv5_point_bias)

    # Dynamic parameter softmax weighted summation
    w = F.softmax(dy_paras, dim=0)
    out2 = w[0] * conv1_out + w[1] * conv3_out + w[2] * conv5_out

    # Sequence length alignment
    if nk != nq:
        out2 = F.adaptive_avg_pool1d(out2, nq)
    out2 = out2.permute(0, 2, 1)

    return out + out2
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, nq, nk = 2, 17, 29
d_model, d_k, d_v, h = 64, 32, 32, 2
in_ch = h * d_v
dt = torch.float16

queries = torch.randn(B, nq, d_model, dtype=dt, device="npu")
keys = torch.randn(B, nk, d_model, dtype=dt, device="npu")
values = torch.randn(B, nk, d_model, dtype=dt, device="npu")

def w(*shape):
    return (torch.randn(*shape, dtype=dt, device="npu") * 0.05)

y = cann_bench.muse_attention(
    queries, keys, values,
    w(h * d_k, d_model), torch.zeros(h * d_k, dtype=dt, device="npu"),
    w(h * d_k, d_model), torch.zeros(h * d_k, dtype=dt, device="npu"),
    w(h * d_v, d_model), torch.zeros(h * d_v, dtype=dt, device="npu"),
    w(d_model, h * d_v), torch.zeros(d_model, dtype=dt, device="npu"),
    w(d_model, in_ch, 1), torch.zeros(d_model, dtype=dt, device="npu"),
    w(in_ch, 1, 3), torch.zeros(in_ch, dtype=dt, device="npu"),
    w(d_model, in_ch, 1), torch.zeros(d_model, dtype=dt, device="npu"),
    w(in_ch, 1, 5), torch.zeros(in_ch, dtype=dt, device="npu"),
    w(d_model, in_ch, 1), torch.zeros(d_model, dtype=dt, device="npu"),
    torch.ones(3, dtype=dt, device="npu"),
    d_model, d_k, d_v, h,
)
# y: [2, 17, 64], float16
```
