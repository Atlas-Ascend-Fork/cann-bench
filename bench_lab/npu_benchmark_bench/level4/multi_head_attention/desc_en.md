# MultiHeadAttention Operator API

## 1. Operator Overview

It is a standard multi-head attention mechanism. The query, key, and value are each transformed through a unbiased linear projection, followed by attention calculation using dot products. The results are then obtained through an output projection. The sequence lengths of the query and key/value can be different.

**Main Use Cases**:
- Cross/self-attention in Transformer encoder-decoder
- Multi-head attention computation in sequence-to-sequence modeling

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- Tensor input:`query` / `key` / `value` + four `[D, D]` Unbiased projection weights; attributes provide the number of heads
- Output: single output `y`The shape is `[B, Lq, D]`

## 2. Operator Definition

### Formula

$$
\begin{aligned}
q &= Q\,\mathrm{query},\quad k = K\,\mathrm{key},\quad v = V\,\mathrm{value} \\
P &= \mathrm{softmax}\!\left(\frac{q\,k^\top}{\sqrt{d_{head}}}\right) \\
y &= O\,(P\,v)
\end{aligned}
$$

where `Q, K, V, O ∈ R^{D×D}` Unbiased projection weights,`d_head = D / n_heads`The scoring and softmax operations are calculated under fp32. The attention output is cast back to the input dtype before performing the output projection.

## 3. API Specification

### Prototype

```python
cann_bench.multi_head_attention(Tensor query, Tensor key, Tensor value, Tensor q_proj_weight, Tensor k_proj_weight, Tensor v_proj_weight, Tensor out_proj_weight, int n_heads) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| query | Tensor | Required | Query tensor,`[B, Lq, D]` |
| key | Tensor | Required | Key tensor,`[B, Lk, D]` |
| value | Tensor | Required | Value tensor,`[B, Lk, D]` |
| q_proj_weight | Tensor | Required | Query projection weights,`[D, D]` |
| k_proj_weight | Tensor | Required | Key projection weights,`[D, D]` |
| v_proj_weight | Tensor | Required | Value projection weights,`[D, D]` |
| out_proj_weight | Tensor | Required | Output projection weights,`[D, D]` |
| n_heads | int | Required | Number of attention heads, must be divisible by `D` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[B, Lq, D]` | and `query` same | Attention output |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `query.shape[2] == key.shape[2] == value.shape[2] == D`
- `key.shape[:2] == value.shape[:2]`,`key.shape[1] == Lk`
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
PyTorch golden reference implementation of MultiHeadAttention.

Standard multi-heading forward: query/key/value is projected without bias linearly, split by head, and zoom in.
Attention, output project results. Query is allowed for a different length of sequence than key/value.

Formula:
    q = Q query,  k = K key,  v = V value
    P = softmax(q k^T / sqrt(head_dim))
    y = O (P v)
"""


def multi_head_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_proj_weight: torch.Tensor,
    k_proj_weight: torch.Tensor,
    v_proj_weight: torch.Tensor,
    out_proj_weight: torch.Tensor,
    n_heads: int,
) -> torch.Tensor:
    """
    Keep your eyes on the front.

    Formula:
        q = Q query,  k = K key,  v = V value
        P = softmax(q k^T / sqrt(head_dim))
        y = O (P v)

    Args:
        query: query [B, Lq, D]
        key: Key [B, Lk, D]
        value: value Scale [B, Lk, D]
        q_proj_weight: query projector weight [D, D]
        k_proj_weight: Key projector weight [D, D]
        v_proj_weight: Value Projection Weight [D, D]
        out_proj_weight: Output projection weight[D, D]
        n_heads: Number of attention heads

    Returns:
        Attention output [B, Lq, D]
    """
    n_heads = int(n_heads)
    batch, query_length, d_model = query.shape
    key_length = key.shape[1]
    head_dim = d_model // n_heads
    dtype = query.dtype
    linear = torch.nn.functional.linear

    q = linear(query, q_proj_weight).reshape(
        batch, query_length, n_heads, head_dim).transpose(1, 2)
    k = linear(key, k_proj_weight).reshape(
        batch, key_length, n_heads, head_dim).transpose(1, 2)
    v = linear(value, v_proj_weight).reshape(
        batch, key_length, n_heads, head_dim).transpose(1, 2)

    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(head_dim)
    weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(weights, v.float()).to(dtype=dtype)
    output = output.transpose(1, 2).contiguous().reshape(batch, query_length, d_model)
    return linear(output, out_proj_weight)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, Lq, Lk, D, H = 1, 59, 89, 360, 6
query = torch.randn(B, Lq, D, dtype=torch.bfloat16)
key = torch.randn(B, Lk, D, dtype=torch.bfloat16)
value = torch.randn(B, Lk, D, dtype=torch.bfloat16)
w = 1.0 / (D ** 0.5)
q_proj_weight = torch.randn(D, D) * w
k_proj_weight = torch.randn(D, D) * w
v_proj_weight = torch.randn(D, D) * w
out_proj_weight = torch.randn(D, D) * w
y = cann_bench.multi_head_attention(
    query, key, value, q_proj_weight, k_proj_weight, v_proj_weight,
    out_proj_weight, H,
)
# y.shape == (1, 59, 360)
```

### Additional Notes

Source implementation passes through `_cache` + `torch.manual_seed(42)` Internally generate 4 unbiased linear projection weights. This task has been fully transformed into an explicit proto input, with shape determined by `D` Derivation.
