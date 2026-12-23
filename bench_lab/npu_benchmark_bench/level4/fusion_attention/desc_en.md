# FusionAttention Operator API

## 1. Operator Overview

FusionAttention is the implementation of Transformer attention forward fusion: input query / key / value arranged in
BNSD or BSH layout, with internal layout normalization, GQA header expansion,`QK^T * scale`, row-wise softmax
and `softmax @ V`, and returning the maximum value of each row softmax and the normalized denominator while outputting the main result.

**Main Use Cases**:
- Standard Multi-head Attention (MHA) and Group Query Attention (GQA) in large model inference/training
- For scenarios where it is necessary to obtain both the attention output and the softmax statistics

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- 3 required tensors + 3 attributes
- 3 outputs: main attention output (same layout as query) and two float32 softmax statistics
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Set the input to BNSD format, with query header count $N$, key/value header count $N_{kv}$,
Group expansion factor $G = N / N_{kv}$:

$$
\mathbf{q},\mathbf{k},\mathbf{v} = \mathrm{layout\_to\_bnsd}(Q,K,V),\qquad
\mathbf{k},\mathbf{v} = \mathrm{repeat\_kv}(\mathbf{k},\mathbf{v},G)
$$

$$
\mathbf{S} = \mathbf{q}\mathbf{k}^{\top}\cdot \alpha,\qquad
\mathbf{P} = \mathrm{softmax}(\mathbf{S}),\qquad
\mathbf{O} = \mathbf{P}\mathbf{v}
$$

$$
m_i = \max_j S_{ij},\qquad \ell_i = \sum_j \exp(S_{ij} - m_i)
$$

where $\alpha$ For attributes `scale`. The attention output is $\mathbf{O}$ Converted back to the original query layout;
`softmax_max` / `softmax_sum` is $m_i$ / $\ell_i$ float32 tensors broadcasted after 8 in the last dimension.
Scoring and softmax are calculated entirely in fp32, and the main output is cast back to the dtype of query.

### Implementation Recommendations

1. First, according to `input_layout` Unify query/key/value under BNSD; under BSH, head_dim is obtained by dividing the hidden dimension by the numerator.
2. The hidden dimension of key/value under BSH layout may differ from query: if `query_hidden != key_hidden`,
   Then $N_{kv} = N \cdot \text{key\_hidden} / \text{query\_hidden}$Otherwise $N_{kv} = N$.
3. GQA expands the key/value headers, or broadcasts after `repeat_interleave` Extend the key/value header, or... $(N_{kv}, G)$ reshape, to avoid materializing the expanded K/V.
4. Calculate in blocks according to query lines $[B,N,S_q,S_{kv}]$ Scoring matrix, controls peak memory usage.
5. `softmax_max` / `softmax_sum` The shape is `[B, N, Sq, 8]`8 lanes are broadcast copies of the same value.

## 3. API Specification

### Prototype

```python
cann_bench.fusion_attention(
    query, key, value, head_num, input_layout, scale=1.0
) -> (attention_out, softmax_max, softmax_sum)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| query | Tensor | Required | Query tensor, BNSD `[B, N, Sq, D]` Or BSH `[B, Sq, N*D]` |
| key | Tensor | Required | Key tensor, BNSD `[B, Nkv, Skv, Dkv]` Or BSH `[B, Skv, Nkv*Dkv]` |
| value | Tensor | Required | Value tensor, BNSD `[B, Nkv, Skv, Dv]` Or BSH `[B, Skv, Nkv*Dv]` |
| head_num | int | Required | Number of query heads $N$ |
| input_layout | string | Required | Tensor layout, supports `"BNSD"` and `"BSH"` |
| scale | float | 1.0 | `QK^T` Scoring scaling factor |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| attention_out | BNSD `[B, N, Sq, Dv]` / BSH `[B, Sq, N*Dv]` | Same as query | Attention output |
| softmax_max | `[B, N, Sq, 8]` | float32 | Maximum value of softmax for each line, broadcast by 8 lanes |
| softmax_sum | `[B, N, Sq, 8]` | float32 | Sum of exponents of softmax for each line, broadcast by 8 lanes |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 (attention_out) / float32 (softmax statistics) |
| float32 | float32 |
| bfloat16 | bfloat16 (attention_out) / float32 (softmax statistics) |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `head_num` Must be divisible by the dimension of query channels under BNSD or the hidden dimension of query under BSH.
- The number of heads for key/value under BNSD can be less than that of query (GQA), but must be divisible `head_num`.
- Scoring and softmax are calculated using fp32;`attention_out` The dtype is consistent with query.
- `input_layout` Only supports `"BNSD"` and `"BSH"`; Other layout errors.
- `softmax_max` / `softmax_sum` Always set to float32, with the last dimension fixed at 8.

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
PyTorch golden reference implementation of FusionAttention.

Combining Attention Forward: Support BNSD / BSH layout and MHA/ GQA header extension by scale QK ^T
, and returns the maximum value of each line of softmax to the unitized denominator.

Formula:
    q, k, v = layout_to_bnsd(query, key, value)
    k, v    = repeat_kv(k, v, num_q_heads // num_kv_heads)
    scores  = (q @ k^T) * scale
    p       = softmax(scores, dim=-1)
    out     = p @ v
    attention_out = bnsd_to_layout(out)
    softmax_max[i] = max_j scores[i, j]
    softmax_sum[i] = sum_j exp(scores[i, j] - softmax_max[i])
"""


def _to_bnsd(tensor: torch.Tensor, layout: str, heads: int) -> torch.Tensor:
    if layout == "BNSD":
        return tensor
    if layout == "BSH":
        b, s, h = tensor.shape
        d = h // heads
        return tensor.view(b, s, heads, d).transpose(1, 2)
    raise ValueError(f"Unsupported layout: {layout}")


def _from_bnsd(tensor: torch.Tensor, layout: str, heads: int) -> torch.Tensor:
    if layout == "BNSD":
        return tensor
    if layout == "BSH":
        b, n, s, d = tensor.shape
        return tensor.transpose(1, 2).contiguous().view(b, s, n * d)
    raise ValueError(f"Unsupported layout: {layout}")


def fusion_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    head_num: int,
    input_layout: str,
    scale: float = 1.0,
) -> tuple:
    """
    FusionAttention Forward

    Formula:
        q, k, v = layout_to_bnsd(query, key, value)
        k, v    = repeat_kv(k, v, num_q_heads // num_kv_heads)
        scores  = (q @ k^T) * scale
        attention_out = bnsd_to_layout(softmax(scores, dim=-1) @ v)
        softmax_max[i] = max_j scores[i, j]
        softmax_sum[i] = sum_j exp(scores[i, j] - softmax_max[i])

    Args:
        query: Query Quantities, BNSD [B, N, Sq, D] or BSH [B, Sq, N*D]
        key: Key Zoom, BNSD [B, Nkv, Skv, Dkv] or BSH [B, Skv, Nkv*Dkv]
        value: Value tensor, BNSD [B, Nkv, Skv, Dv] or BSH [B, Skv, Nkv*Dv]
        head_num: query head count N
        input_layout: " BNSD " or " BSH "
        scale: QK ^T Zooming factor

    Returns:
        (attention_out, softmax_max, softmax_sum)
    """
    nq = int(head_num)
    if input_layout == "BSH":
        q_hidden = query.shape[-1]
        k_hidden = key.shape[-1]
        nkv = nq * k_hidden // q_hidden if q_hidden != k_hidden else nq
    else:
        nkv = nq

    q = _to_bnsd(query, input_layout, nq).float()
    k = _to_bnsd(key, input_layout, nkv).float()
    v = _to_bnsd(value, input_layout, nkv).float()

    b, n, sq, dk = q.shape
    skv = k.shape[2]
    dv = v.shape[-1]

    group = nq // nkv
    if group > 1:
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)

    out = torch.zeros(b, n, sq, dv, dtype=torch.float32)
    softmax_max = torch.zeros(b, n, sq, 1, dtype=torch.float32)
    softmax_sum = torch.zeros(b, n, sq, 1, dtype=torch.float32)

    # Divide into blocks according to query lines to avoid melting [B, N, Sq, Skv] at once
    budget = 2 ** 24
    blk = max(1, min(sq, budget // max(1, b * n * skv)))
    for start in range(0, sq, blk):
        end = min(start + blk, sq)
        scores = torch.matmul(q[:, :, start:end], k.transpose(-2, -1)) * float(scale)
        row_max = scores.max(dim=-1, keepdim=True).values
        exp_scores = torch.exp(scores - row_max)
        row_sum = exp_scores.sum(dim=-1, keepdim=True)
        out[:, :, start:end] = torch.matmul(exp_scores / row_sum, v)
        softmax_max[:, :, start:end] = row_max
        softmax_sum[:, :, start:end] = row_sum

    attention_out = _from_bnsd(out, input_layout, nq).to(query.dtype)
    softmax_max = softmax_max.expand(b, n, sq, 8).contiguous().to(torch.float32)
    softmax_sum = softmax_sum.expand(b, n, sq, 8).contiguous().to(torch.float32)
    return attention_out, softmax_max, softmax_sum

```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, N, Sq, Skv, D = 2, 16, 1024, 1024, 128
query = torch.randn(B, N, Sq, D, dtype=torch.float16, device="npu")
key = torch.randn(B, N, Skv, D, dtype=torch.float16, device="npu")
value = torch.randn(B, N, Skv, D, dtype=torch.float16, device="npu")
attention_out, softmax_max, softmax_sum = cann_bench.fusion_attention(
    query, key, value, N, "BNSD", 0.0625
)
# attention_out: [2, 16, 1024, 128], float16
# softmax_max / softmax_sum: [2, 16, 1024, 8], float32
```
