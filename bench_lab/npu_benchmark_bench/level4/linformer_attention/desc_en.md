# LinformerAttention Operator API

## 1. Operator Overview

Linformer's low-rank linear attention forward operator. The query/key/value are first linearly projected in the d_model dimension, then the key/value are low-rank projected along the sequence dimension (...), followed by standard scaling dot product attention on the low-rank key/value, and finally the result is obtained through output projection. All analysis weights are explicitly given as input.`S -> projection_dim`), then perform standard scaling dot product attention on the low-rank key/value, and finally obtain the result through output projection. All analysis weights are explicitly given as input.

**Main Use Cases**:
- Long sequence linear complexity attention modeling
- Requires an efficient Transformer that compresses the sequence dimension into a low-rank representation

**Operator Characteristics**:
- Difficulty level: L4 (LinearAttention)
- Tensor input:`x` + four `[D, D]` projection weights + two `[projection_dim, S]` sequence low-rank projection weights; the attributes provide the number of dimensions and the low-rank dimension
- Output: single output `y`, shape and `x` The output dtype must be consistent with... `[B, S, D]`

## 2. Operator Definition

### Formula

$$
\begin{aligned}
q &= Q x,\quad k = K x,\quad v = V x \\
k' &= E k,\quad v' = F v \\
P &= \mathrm{softmax}\!\left(\frac{q\,k'^\top}{\sqrt{d_{head}}}\right) \\
y &= O\,(P\,v')
\end{aligned}
$$

where `Q, K, V, O ∈ R^{D×D}` corresponding to the d_model dimension projection weights,`E, F ∈ R^{projection_dim×S}` and the low-rank projection weights along the sequence dimension (for the last dimension) `S` Performing linear transformations. Scoring is calculated under fp32, multiplied by the value after softmax, and cast back to the input dtype. Finally, an output projection is performed.

## 3. API Specification

### Prototype

```python
cann_bench.linformer_attention(Tensor x, Tensor q_proj_weight, Tensor k_proj_weight, Tensor v_proj_weight, Tensor out_proj_weight, Tensor key_reduce_weight, Tensor value_reduce_weight, int n_heads, int projection_dim) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input sequence features,`[B, S, D]` |
| q_proj_weight | Tensor | Required | Query projection weights,`[D, D]` |
| k_proj_weight | Tensor | Required | Key projection weights,`[D, D]` |
| v_proj_weight | Tensor | Required | Value projection weights,`[D, D]` |
| out_proj_weight | Tensor | Required | Output projection weights,`[D, D]` |
| key_reduce_weight | Tensor | Required | Key sequence low-rank projection weights,`[projection_dim, S]` |
| value_reduce_weight | Tensor | Required | Value sequence low-rank projection weights,`[projection_dim, S]` |
| n_heads | int | Required | Number of attention heads, must be divisible by `D` |
| projection_dim | int | Required | Dimension of sequence low-rank projection, value `[1, S]` |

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
- `1 <= projection_dim <= S`
- All tensor inputs have the same dtype
- In golden, scoring and softmax use fp32, and the input is cast back before output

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
PyTorch golden reference implementation of LinformerAttention.

Linformer Low-linear Attention: query/key/value first to make d_model dimension linear projection, key/value next
Sequence-dimensional low-silver projection (S-> projection_dim), followed by a zoom in on the key/value after the projection.
The projection layer and the low-string projection weight are all given by input.

Formula:
    q = Q x,  k = K x,  v = V x
    k' = E k,  v' = F v                      # E, F: S -> projection_dim
    P = softmax(q k'^T / sqrt(head_dim))
    y = O (P v')
"""


def linformer_attention(
    x: torch.Tensor,
    q_proj_weight: torch.Tensor,
    k_proj_weight: torch.Tensor,
    v_proj_weight: torch.Tensor,
    out_proj_weight: torch.Tensor,
    key_reduce_weight: torch.Tensor,
    value_reduce_weight: torch.Tensor,
    n_heads: int,
    projection_dim: int,
) -> torch.Tensor:
    """
    Linformer, low-linear attention forward.

    Formula:
        q = Q x,  k = K x,  v = V x
        k' = E k,  v' = F v
        P = softmax(q k'^T / sqrt(head_dim))
        y = O (P v')

    Args:
        x: Enter Sequence Feature [B, S, D]
        q_proj_weight: query projector weight [D, D]
        k_proj_weight: Key projector weight [D, D]
        v_proj_weight: Value Projection Weight [D, D]
        out_proj_weight: Output projection weight[D, D]
        key_reduce_weight: KeySequence Dilemma project weight [projection_dim, S]
        value_reduce_weight: value Sequence Dilemma projector weight [projection_dim, S]
        n_heads: Number of attention heads
        projection_dim: Sequence-dimensional low projection dimension

    Returns:
        Attention output [B, S, D]
    """
    n_heads = int(n_heads)
    projection_dim = int(projection_dim)
    batch, sequence, d_model = x.shape
    head_dim = d_model // n_heads
    dtype = x.dtype
    linear = torch.nn.functional.linear

    q = linear(x, q_proj_weight).reshape(batch, sequence, n_heads, head_dim).transpose(1, 2)
    k = linear(x, k_proj_weight).reshape(batch, sequence, n_heads, head_dim).permute(0, 2, 3, 1)
    v = linear(x, v_proj_weight).reshape(batch, sequence, n_heads, head_dim).permute(0, 2, 3, 1)
    k = linear(k, key_reduce_weight).transpose(-2, -1)
    v = linear(v, value_reduce_weight).transpose(-2, -1)

    scores = torch.matmul(q.float(), k.float().transpose(-2, -1))
    weights = torch.softmax(scores / math.sqrt(head_dim), dim=-1)
    output = torch.matmul(weights, v.float()).to(dtype=dtype)
    output = output.transpose(1, 2).contiguous().reshape(batch, sequence, d_model)
    return linear(output, out_proj_weight)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, S, D, H, P = 2, 149, 832, 13, 53
x = torch.randn(B, S, D, dtype=torch.bfloat16)
w = 1.0 / (D ** 0.5)
q_proj_weight = torch.randn(D, D) * w
k_proj_weight = torch.randn(D, D) * w
v_proj_weight = torch.randn(D, D) * w
out_proj_weight = torch.randn(D, D) * w
key_reduce_weight = torch.randn(P, S) * w
value_reduce_weight = torch.randn(P, S) * w
y = cann_bench.linformer_attention(
    x, q_proj_weight, k_proj_weight, v_proj_weight, out_proj_weight,
    key_reduce_weight, value_reduce_weight, H, P,
)
# y.shape == (2, 149, 832)
```

### Additional Notes

Source implementation passes through `_cache` + `torch.manual_seed(42)` Internally generate 6 unbiased linear projection weights. This task has been fully transformed into an explicit proto input, with shape determined by `D` / `S` / `projection_dim` Derivation. This golden version is aligned with the source `Model.forward` for each operator.
