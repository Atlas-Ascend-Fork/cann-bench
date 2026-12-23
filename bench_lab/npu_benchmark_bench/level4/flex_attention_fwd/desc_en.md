# FlexAttentionFwd Operator API

## 1. Operator Overview

FlexAttentionFwd implements a mathematical subset of FlexAttention that is covered by benchmarks in the forward phase:`score_mod = None`, optional causal mask (`mask_mod`) and optional GQA (grouped query attention). The calculation is a standard scaled dot product attention; the causal mask is aligned to the lower right corner, allowing query and key sequences of different lengths.

**Main Use Cases**:
- Configurable attention (causal, full attention, GQA) in large model training/inferencing
- Attention calculation for variable-length queries/keys

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- Input:`query` `[B, H, S_q, D]`,`key` / `value` `[B, H_kv, S_k, D]`
- Output:`[B, H, S_q, D]`
- Supports float16 / float32 / bfloat16, and after internal fp32 calculation, the input dtype is recast

## 2. Operator Definition

### Formula

$$
\begin{aligned}
S &= \frac{Q K^{\top}}{\sqrt{D}} \\
S_{ij} &= -\infty \quad \text{if is\_causal and } j > i + (S_k - S_q) \\
P &= \exp\!\left(S - \mathrm{logsumexp}(S, \dim=-1)\right) \\
O &= P V
\end{aligned}
$$

`enable_gqa = true` First, copy the KV header ( `rep = H // H_kv` Copy (`repeat_interleave`) to the number of queries, then perform the above calculation. All calculations are performed in fp32, with the output re-cast as `query` The dtype of the data.

## 3. API Specification

### Prototype

```python
cann_bench.flex_attention_fwd(query, key, value, is_causal=false, enable_gqa=false) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| query | Tensor | Required | Query tensor `[B, H, S_q, D]` |
| key | Tensor | Required | Key tensor `[B, H_kv, S_k, D]` |
| value | Tensor | Required | Value tensor `[B, H_kv, S_k, D]` |
| is_causal | bool | false | Whether to use the bottom-right-aligned causal mask |
| enable_gqa | bool | false | Whether to enable GQA |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[B, H, S_q, D]` | and `query` same | Attention output |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `query`,`key`,`value` All dimensions are 4, and `D` Consistency;`key` and `value` of `B`,`H_kv`,`S_k` Consistent.
- `is_causal = true` When using the bottom-right-aligned mask: positions `(i, j)` Are masked if and only if `j > i + (S_k - S_q)`; recommended `S_q <= S_k`To ensure each query has at least one visible key.
- `enable_gqa = true` Time requirements `H % H_kv == 0`Copy the KV header ( `H // H_kv` ) to the number of query headers;`enable_gqa = false` Time requirements `H == H_kv`.
- Golden uses fp32 for calculation and divides by query chunks to avoid materializing the entire `[B, H, S_q, S_k]` scoring matrix at once.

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
PyTorch golden reference implementation of FlexAttentionFwd.

FlexAttention Forward Mathematical Subset (score_mod is empty, alternative causal mask and GQA):
    S = Q @ K^T * (1 / sqrt(D))
    If is_causal: S[i, j] =-inf, when j > i + (S_k - S_q)
    P = exp(S - logsumexp(S, dim=-1))
    O = P @ V
enable_gqa Time first. KV Head click H / / / H_kv Copy to the Q number of headers.
"""


def flex_attention_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    is_causal: bool = False,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """
    FlexAttention Forward

    Formula:
        S = Q @ K^T * (1 / sqrt(D))
        If is_causal: S[i, j] =-inf, when j > i + (S_k - S_q)
        P = exp(S - logsumexp(S, dim=-1))
        O = P @ V

    Args:
        query: query [B, H, S_q, D]
        key: Key [B, H_kv, S_k, D]
        value: value Scale [B, H_kv, S_k, D]
        is_causal: Whether to use the bottom-right-aligned causal mask
        enable_gqa: Whether to enable GQA

    Returns:
        Attention output [B, H, S_q, D]
    """
    batch, heads, s_q, dim = query.shape
    h_kv = key.shape[1]
    s_k = key.shape[2]
    scale = 1.0 / math.sqrt(dim)

    query_f = query.float()
    key_f = key.float()
    value_f = value.float()

    if enable_gqa and heads != h_kv:
        rep = heads // h_kv
        key_f = key_f.repeat_interleave(rep, dim=1)
        value_f = value_f.repeat_interleave(rep, dim=1)

    causal_mask = None
    if is_causal:
        causal_mask = torch.triu(
            torch.ones(s_q, s_k, dtype=torch.bool), diagonal=s_k - s_q + 1
        )

    # Divide by query chunks to avoid materializing [B, H, S_q, S_k] at once
    out = torch.empty(batch, heads, s_q, value_f.shape[-1], dtype=torch.float32)
    budget = 2 ** 24
    blk = max(1, min(s_q, budget // max(1, batch * heads * s_k)))
    for start in range(0, s_q, blk):
        end = min(start + blk, s_q)
        scores = torch.matmul(query_f[:, :, start:end], key_f.transpose(-2, -1)) * scale
        if causal_mask is not None:
            scores = scores.masked_fill(
                causal_mask[start:end].view(1, 1, end - start, s_k), float("-inf")
            )
        logsumexp = torch.logsumexp(scores, dim=-1)
        attn_probs = torch.exp(scores - logsumexp.unsqueeze(-1))
        out[:, :, start:end] = torch.matmul(attn_probs, value_f)

    return out.to(dtype=query.dtype)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, H, S_q, S_k, D = 2, 4, 8192, 8192, 64
query = torch.randn(B, H, S_q, D, dtype=torch.bfloat16, device="npu")
key = torch.randn(B, 1, S_k, D, dtype=torch.bfloat16, device="npu")
value = torch.randn(B, 1, S_k, D, dtype=torch.bfloat16, device="npu")
y = cann_bench.flex_attention_fwd(query, key, value, True, True)
# y.shape == (2, 4, 8192, 64)
```
