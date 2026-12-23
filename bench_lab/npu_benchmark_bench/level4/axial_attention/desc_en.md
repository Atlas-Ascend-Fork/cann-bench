# AxialAttention Operator API

## 1. Operator Overview

Axial Attention operator. It performs multi-head self-attention on the feature maps along the height axis (H) and width axis (W). The results of these two processes are combined and then written back into the original feature map layout. The linear projection parameters of q / kv are shared between the two axes.

**Main Use Cases**:
- Axial Attention in image/video backbone networks
- Visual Transformer variants that need to model both row and column dependencies simultaneously

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- Input feature map `x`:`[B, C, H, W]`
- Weights: Shared `to_q` / `to_kv` Projection and `to_out` Output projection
- Output:`[B, C, H, W]`
- Source implementation `to_q` / `to_kv` Linear layers have no bias,`to_out` With bias

## 2. Operator Definition

### Formula

$$
\begin{aligned}
q_H &= X_H W_q^\top,\quad [k_H, v_H] = X_H W_{kv}^\top \\
y_H &= \mathrm{OutProj}\big(\mathrm{softmax}(q_H k_H^\top / \sqrt{d_h})\, v_H\big) \\
q_W &= X_W W_q^\top,\quad [k_W, v_W] = X_W W_{kv}^\top \\
y_W &= \mathrm{OutProj}\big(\mathrm{softmax}(q_W k_W^\top / \sqrt{d_h})\, v_W\big) \\
y &= \mathrm{reshape}(y_H + y_W) \in \mathbb{R}^{B \times C \times H \times W}
\end{aligned}
$$

where `X_H` For sequences expanded row by row `(B*W, H, C)`,`X_W` For sequences expanded column by column `(B*H, W, C)`,`d_h = dim_heads`(If not specified, it is `dim / heads`),`OutProj` With bias.


## 3. API Specification

### Prototype

```python
cann_bench.axial_attention(Tensor x, Tensor to_q_weight, Tensor to_kv_weight, Tensor to_out_weight, Tensor to_out_bias, int dim, int heads, int dim_heads) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input feature map `[B, C, H, W]` |
| to_q_weight | Tensor | Required | Query projection weights `[heads*d_h, C]` |
| to_kv_weight | Tensor | Required | Key/value projection weights `[2*heads*d_h, C]` |
| to_out_weight | Tensor | Required | Output projection weights `[C, heads*d_h]` |
| to_out_bias | Tensor | Required | Output projection bias `[C]` |
| dim | int | Required | Feature dimension must be equal to `C` |
| heads | int | Required | Number of attention heads |
| dim_heads | int | Required | The dimension of each head `d_h` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[B, C, H, W]` | Same as input | Output feature map |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `dim == x.shape[1] == C`
- `to_q_weight.shape == [heads*d_h, C]`,`to_kv_weight.shape == [2*heads*d_h, C]`,`to_out_weight.shape == [C, heads*d_h]`,`to_out_bias.shape == [C]`, where `d_h = dim_heads`
- `C % heads == 0`(When `dim_heads` Requirements when not explicitly specified `dim_heads = dim / heads` Divisible
- Output dtype is consistent with `x` The output dtype must be consistent with...
- Golden values are calculated internally using fp32 and then converted back to the input dtype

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
PyTorch golden reference implementation of AxialAttention.

Axial Attention: Multiple attentions along the height and width axes, combined with two-way outputs.
    y_H = out_proj(softmax(q_H k_H^T / sqrt(d_h)) v_H)
    y_W = out_proj(softmax(q_W k_W^T / sqrt(d_h)) v_W)
    y   = reshape(y_H + y_W)  -> [B, C, H, W]
q/kv of which to_q/ to_kv linear layers are shared, and to_q/ to_kv is achieved by source without beas.
"""


def axial_attention(
    x: torch.Tensor,
    to_q_weight: torch.Tensor,
    to_kv_weight: torch.Tensor,
    to_out_weight: torch.Tensor,
    to_out_bias: torch.Tensor,
    dim: int,
    heads: int,
    dim_heads: int,
) -> torch.Tensor:
    """
    Axial Attention (H-axis + W-Axes Add)

    Formula:
        y_H = out_proj(softmax(q_H k_H^T / sqrt(d_h)) v_H)
        y_W = out_proj(softmax(q_W k_W^T / sqrt(d_h)) v_W)
        y   = reshape(y_H + y_W)  -> [B, C, H, W]

    Args:
        x: Input feature map [B, C, H, W]
        to_q_weight: query projector weight [heads * d_h, C]
        to_kv_weight: Key/value Project weight [2 * heads * d_h, C]
        to_out_weight: Output projection weight[C, heads * d_h]
        to_out_bias: Output projection bias [C]
        dim: & Characteristic dimensions (must equal C)
        heads: Number of attention heads
        dim_heads: The dimensions of each head d_h

    Returns:
        Output Feature Map [B, C, H, W]
    """
    b, c, h, w = x.shape
    effective_dim = int(dim)
    effective_heads = int(heads)
    head_dim = int(dim_heads) if dim_heads is not None else effective_dim // effective_heads

    x_perm = x.permute(0, 2, 3, 1).contiguous().float()  # [B, H, W, C]
    w_q = to_q_weight.float()
    w_kv = to_kv_weight.float()
    w_out = to_out_weight.float()
    b_out = to_out_bias.float()

    # Height axis: Each sequence has a length of H, totaling B*W items
    seq_h = x_perm.permute(0, 2, 1, 3).contiguous().view(b * w, h, c)
    q_h = F.linear(seq_h, w_q)
    kv_h = F.linear(seq_h, w_kv)
    k_h, v_h = kv_h.chunk(2, dim=-1)
    q_h = q_h.view(q_h.shape[0], q_h.shape[1], effective_heads, -1).transpose(1, 2)
    k_h = k_h.view(k_h.shape[0], k_h.shape[1], effective_heads, -1).transpose(1, 2)
    v_h = v_h.view(v_h.shape[0], v_h.shape[1], effective_heads, -1).transpose(1, 2)
    attn_h = F.softmax(torch.matmul(q_h, k_h.transpose(-2, -1)) * (head_dim ** -0.5), dim=-1)
    out_h = torch.matmul(attn_h, v_h).transpose(1, 2).contiguous().view(seq_h.shape[0], seq_h.shape[1], -1)
    out_h = F.linear(out_h, w_out, b_out).view(b, w, h, c).permute(0, 2, 1, 3)

    # Width axis: Each sequence has a length of W, totaling B*H items
    seq_w = x_perm.view(b * h, w, c)
    q_w = F.linear(seq_w, w_q)
    kv_w = F.linear(seq_w, w_kv)
    k_w, v_w = kv_w.chunk(2, dim=-1)
    q_w = q_w.view(q_w.shape[0], q_w.shape[1], effective_heads, -1).transpose(1, 2)
    k_w = k_w.view(k_w.shape[0], k_w.shape[1], effective_heads, -1).transpose(1, 2)
    v_w = v_w.view(v_w.shape[0], v_w.shape[1], effective_heads, -1).transpose(1, 2)
    attn_w = F.softmax(torch.matmul(q_w, k_w.transpose(-2, -1)) * (head_dim ** -0.5), dim=-1)
    out_w = torch.matmul(attn_w, v_w).transpose(1, 2).contiguous().view(seq_w.shape[0], seq_w.shape[1], -1)
    out_w = F.linear(out_w, w_out, b_out).view(b, h, w, c)

    out = out_h + out_w
    return out.permute(0, 3, 1, 2).contiguous().to(x.dtype)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 2, 384, 11, 15
heads, dh = 12, 32
inner = heads * dh
x = torch.randn(B, C, H, W, dtype=torch.float32, device="npu")
to_q_weight = torch.randn(inner, C, dtype=torch.float32, device="npu") * 0.05
to_kv_weight = torch.randn(2 * inner, C, dtype=torch.float32, device="npu") * 0.05
to_out_weight = torch.randn(C, inner, dtype=torch.float32, device="npu") * 0.05
to_out_bias = torch.randn(C, dtype=torch.float32, device="npu") * 0.05
y = cann_bench.axial_attention(x, to_q_weight, to_kv_weight, to_out_weight, to_out_bias, C, heads, dh)
# y.shape == (2, 384, 11, 15)
```
