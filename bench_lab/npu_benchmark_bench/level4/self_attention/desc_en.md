# SelfAttention Operator API

## 1. Operator Overview

SelfAttention implements the entire multi-head self-attention forward pass (Q = K = V = x). The input sequence first goes through three Q/K/V
The source implementation initializes with four fixed random seeds internally. $\sqrt{d}$ Scaled softmax attention, merged with multiple heads, and then subjected to an output projection.
The source implementation uses four `nn.Linear` Weights have been fully transformed into explicit tensor inputs for this task.

**Main Use Cases**:
- The self-attention layers of the Transformer encoder/decoder
- Reference standards for MHA used in teaching, accuracy alignment, and operator fusion testing

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- 5 mandatory tensor inputs (input + four sets of projection weights) + 1 attributes
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Let the input be $\mathbf{x}\in\mathbb{R}^{B\times L\times d}$Number of heads $h$,$d_h = d/h$:

$$
\mathbf{q} = \mathbf{x}\mathbf{W}_q^{\top},\quad
\mathbf{k} = \mathbf{x}\mathbf{W}_k^{\top},\quad
\mathbf{v} = \mathbf{x}\mathbf{W}_v^{\top}
$$

$$
\mathbf{S} = \left(\frac{\mathbf{q}}{\sqrt{d_h}}\right)\mathbf{k}^{\top},\qquad
\mathbf{O} = \mathrm{softmax}(\mathbf{S})\,\mathbf{v}
$$

$$
\mathbf{y} = \mathrm{merge\_heads}(\mathbf{O})\,\mathbf{W}_o^{\top}
$$

where $\mathbf{W}_q,\mathbf{W}_k,\mathbf{W}_v,\mathbf{W}_o\in\mathbb{R}^{d\times d}$ As explicit weight inputs
Softmax is performed along the last dimension`merge_heads` Divide `[B, h, L, d_h]` Restored to `[B, L, d]`.
Calculated entirely using fp32, with the output converted back to `x` The dtype of the data.

### Implementation Recommendations

1. Linear projection is equivalent to `x @ W.T`(equivalent to `F.linear(x, W)`without bias)
2. The scoring matrix is computed in blocks by query, avoiding one-time materialization `[B, h, L, L]`.
3. Softmax is calculated within fp32, and the attention output is multiplied with $\mathbf{W}_o$ The source implementation integrates the scaling factor into q(
4. fixed random seeds for initialization internally.`q / sqrt(d_h)`), which is mathematically equivalent to scaling the scores

## 3. API Specification

### Prototype

```python
cann_bench.self_attention(
    x, q_proj_weight, k_proj_weight, v_proj_weight, out_proj_weight, n_heads
) -> y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input sequence features `[B, L, d_model]` |
| q_proj_weight | Tensor | Required | Query projection weights `[d_model, d_model]` |
| k_proj_weight | Tensor | Required | Key projection weight `[d_model, d_model]` |
| v_proj_weight | Tensor | Required | Value projection weight `[d_model, d_model]` |
| out_proj_weight | Tensor | Required | Output projection weights `[d_model, d_model]` |
| n_heads | int | Required | Number of attention heads, must be divisible by `d_model` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[B, L, d_model]` | and `x` same | Self-attention output |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `x` Must be of 3 dimension `[B, L, d_model]`;`d_model % n_heads == 0`.
- All four weights are square matrices `[d_model, d_model]`, and the dtype is consistent with `x` Consistent.
- The source implementation integrates the scaling coefficients into q. `nn.Linear(..., bias=False)`).
- The golden implementation performs projection, scoring, and softmax using fp32, with the output converted back to the input dtype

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

"""
PyTorch golden reference implementation of SelfAttention.

Multihead forward (Q=K=V=x): Q/K/V input projection + zoomed by sqrt (head_dim)
Softmax Attention + Output Projection. The original four nn.Linears are randomly initialized and cached internally
Weights have been raised to the full numeric scale reference.

Formula:
    q = x @ Wq^T,  k = x @ Wk^T,  v = x @ Wv^T
    q, k, v = split_heads(q, k, v, n_heads)
    scores  = (q / sqrt(D)) @ k^T
    y       = softmax(scores, dim=-1) @ v
    y       = merge_heads(y) @ Wo^T
"""


def self_attention(
    x: torch.Tensor,
    q_proj_weight: torch.Tensor,
    k_proj_weight: torch.Tensor,
    v_proj_weight: torch.Tensor,
    out_proj_weight: torch.Tensor,
    n_heads: int,
) -> torch.Tensor:
    """
    SelfAttention Forward

    Formula:
        q = x @ Wq^T,  k = x @ Wk^T,  v = x @ Wv^T
        q, k, v = split_heads(q, k, v, n_heads)
        scores  = (q / sqrt(D)) @ k^T
        y       = softmax(scores, dim=-1) @ v
        y       = merge_heads(y) @ Wo^T

    Args:
        x: Enter Sequence Feature [B, L, d_model]
        q_proj_weight: query projector weight [d_model, d_model]
        k_proj_weight: Key projector weight [d_model, d_model]
        v_proj_weight: Value Projection Weight [d_model, d_model]
        out_proj_weight: Output projection weight[d_model, d_model]
        n_heads: Number of attention heads

    Returns:
        Focus Output [B, L, d_model]
    """
    heads = int(n_heads)
    batch, length, d_model = x.shape
    if d_model % heads != 0:
        raise ValueError("d_model must be divisible by n_heads")
    head_dim = d_model // heads
    inv_scale = 1.0 / (head_dim ** 0.5)

    xf = x.float()
    q = torch.matmul(xf, q_proj_weight.float().transpose(-1, -2))
    k = torch.matmul(xf, k_proj_weight.float().transpose(-1, -2))
    v = torch.matmul(xf, v_proj_weight.float().transpose(-1, -2))

    q = q.view(batch, length, heads, head_dim).transpose(1, 2)
    k = k.view(batch, length, heads, head_dim).transpose(1, 2)
    v = v.view(batch, length, heads, head_dim).transpose(1, 2)

    out = torch.zeros(batch, heads, length, head_dim, dtype=torch.float32)
    # Divide into blocks according to query lines to avoid melting [B, N, L, L] at once
    budget = 2 ** 24
    blk = max(1, min(length, budget // max(1, batch * heads * length)))
    for start in range(0, length, blk):
        end = min(start + blk, length)
        scores = torch.matmul(q[:, :, start:end] * inv_scale, k.transpose(-2, -1))
        probs = torch.softmax(scores, dim=-1)
        out[:, :, start:end] = torch.matmul(probs, v)

    out = out.transpose(1, 2).contiguous().view(batch, length, d_model)
    y = torch.matmul(out, out_proj_weight.float().transpose(-1, -2))
    return y.to(x.dtype)

```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, L, d_model, n_heads = 1, 1024, 512, 8
x = torch.randn(B, L, d_model, dtype=torch.float16, device="npu")
wq = torch.randn(d_model, d_model, dtype=torch.float16, device="npu") * 0.02
wk = torch.randn(d_model, d_model, dtype=torch.float16, device="npu") * 0.02
wv = torch.randn(d_model, d_model, dtype=torch.float16, device="npu") * 0.02
wo = torch.randn(d_model, d_model, dtype=torch.float16, device="npu") * 0.02

y = cann_bench.self_attention(x, wq, wk, wv, wo, n_heads)
# y: [1, 1024, 512], float16
```
