# ViTAttention Operator API

## 1. Operator Overview

Vision Transformer's self-attention forward operator. The input token sequence generates query/key/value, which are linearly projected without bias and then split by head, followed by scaling dot product attention, and finally the result is obtained through an output projection.

**Main Use Cases**:
- Self-attention in the Vision Transformer encoder.
- Global modeling of image/video patch token sequences.

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention)
- Tensor input:`x` + four `[D, D]` Unbiased projection weights; attributes provide the number of heads
- Output: single output `y`, shape and `x` The output dtype must be consistent with... `[B, S, D]`

## 2. Operator Definition

### Formula

$$
\begin{aligned}
q &= Q x,\quad k = K x,\quad v = V x \\
P &= \mathrm{softmax}\!\left(\frac{q\,k^\top}{\sqrt{d_{head}}}\right) \\
y &= O\,(P\,v)
\end{aligned}
$$

where `Q, K, V, O ∈ R^{D×D}` Unbiased projection weights,`d_head = D / n_heads`The scoring and softmax operations are calculated under fp32. The attention output is cast back to the input dtype before performing the output projection.

## 3. API Specification

### Prototype

```python
cann_bench.vit_attention(Tensor x, Tensor q_proj_weight, Tensor k_proj_weight, Tensor v_proj_weight, Tensor out_proj_weight, int n_heads) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input the token sequence.`[B, S, D]` |
| q_proj_weight | Tensor | Required | Query projection weights,`[D, D]` |
| k_proj_weight | Tensor | Required | Key projection weights,`[D, D]` |
| v_proj_weight | Tensor | Required | Value projection weights,`[D, D]` |
| out_proj_weight | Tensor | Required | Output projection weights,`[D, D]` |
| n_heads | int | Required | Number of attention heads, must be divisible by `D` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[B, S, D]` | and `x` same | Attention output |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `D % n_heads == 0`,`head_dim = D // n_heads`
- All tensor inputs have the same dtype
- fp32 is used for scoring and softmax in golden, and the attention output is cast back into the input dtype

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

import math

import torch

"""
PyTorch golden reference implementation of ViTAttention.

Vison Transformer Focus Forward: input token sequence by query/key/value without bias
Projection, split by head, and re-introduce the attention, and then produce the results through the output projection.

Formula:
    q = Q x,  k = K x,  v = V x
    P = softmax(q k^T / sqrt(head_dim))
    y = O (P v)
"""


def vit_attention(
    x: torch.Tensor,
    q_proj_weight: torch.Tensor,
    k_proj_weight: torch.Tensor,
    v_proj_weight: torch.Tensor,
    out_proj_weight: torch.Tensor,
    n_heads: int,
) -> torch.Tensor:
    """
    ViT, turn your attention forward.

    Formula:
        q = Q x,  k = K x,  v = V x
        P = softmax(q k^T / sqrt(head_dim))
        y = O (P v)

    Args:
        x: Enter token Sequence[B, S, D]
        q_proj_weight: query projector weight [D, D]
        k_proj_weight: Key projector weight [D, D]
        v_proj_weight: Value Projection Weight [D, D]
        out_proj_weight: Output projection weight[D, D]
        n_heads: Number of attention heads

    Returns:
        Attention output [B, S, D]
    """
    n_heads = int(n_heads)
    batch, sequence, d_model = x.shape
    head_dim = d_model // n_heads
    dtype = x.dtype
    linear = torch.nn.functional.linear

    q = linear(x, q_proj_weight).reshape(batch, sequence, n_heads, head_dim).transpose(1, 2)
    k = linear(x, k_proj_weight).reshape(batch, sequence, n_heads, head_dim).transpose(1, 2)
    v = linear(x, v_proj_weight).reshape(batch, sequence, n_heads, head_dim).transpose(1, 2)

    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(head_dim)
    weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(weights, v.float()).to(dtype=dtype)
    output = output.transpose(1, 2).contiguous().reshape(batch, sequence, d_model)
    return linear(output, out_proj_weight)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, S, D, H = 1, 50, 896, 14
x = torch.randn(B, S, D, dtype=torch.bfloat16)
w = 1.0 / (D ** 0.5)
q_proj_weight = torch.randn(D, D) * w
k_proj_weight = torch.randn(D, D) * w
v_proj_weight = torch.randn(D, D) * w
out_proj_weight = torch.randn(D, D) * w
y = cann_bench.vit_attention(
    x, q_proj_weight, k_proj_weight, v_proj_weight, out_proj_weight, H,
)
# y.shape == (1, 50, 896)
```

### Additional Notes

Source implementation passes through `_cache` + `torch.manual_seed(42)` Internally generate 4 unbiased linear projection weights. This task has been fully transformed into an explicit proto input, with shape determined by `D` Derivation.
