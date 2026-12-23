# ScaledDotProductAttentionBackward Operator API

## 1. Operator Overview

Inverse calculation of scaling dot product attention (SDPA). Utilizes the saved forward result `logsumexp` Reconstructs the softmax probability matrix `P`, It is possible to calculate the gradients for query, key, and value simultaneously without re-executing the forward softmax; optional causal masking is supported.

**Main Use Cases**:
- Attention backpropagation in Transformer training
- Reference implementation for FlashAttention backprop algorithm

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- Input:`grad_output/query/key/value/attn_output` is `[B, H, S, D]`,`logsumexp` is `[B, H, S]`
- Output:`grad_query`/`grad_key`/`grad_value` Three gradients
- Golden calculates throughout with fp32, outputting back into the input dtype
- No internal random weights, all inputs are explicit tensors

## 2. Operator Definition

### Formula

$$
\begin{aligned}
P &= \exp\left(scale \cdot Q K^\top - logsumexp\right) \quad (\text{the upper triangle is zero in causal mode: } 0) \\
dV &= P^\top dO \\
dP &= dO\, V^\top \\
D &= \mathrm{rowsum}(dO \odot O) \\
dS &= P \odot (dP - D) \\
dQ &= dS\, K \cdot scale,\qquad dK = dS^\top Q \cdot scale
\end{aligned}
$$

where `scale = 1/sqrt(D)`; Causal masking is applied before the softmax... `j > i` position is set to `-inf`Thus, the reconstructed `P` The upper triangle is set to 0.`get_input` Will be recalculated according to the forward formula `attn_output` and `logsumexp`ensures the consistency of the reverse input.

## 3. API Specification

### Prototype

```python
cann_bench.scaled_dot_product_attention_backward(Tensor grad_output, Tensor query, Tensor key, Tensor value, Tensor attn_output, Tensor logsumexp, bool is_causal=false) -> (Tensor grad_query, Tensor grad_key, Tensor grad_value)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| grad_output | Tensor | Required | Output gradient `dO` `[B, H, S_q, D]` |
| query | Tensor | Required | Forward key `[B, H, S_q, D]` |
| key | Tensor | Required | Forward value `[B, H, S_k, D]` |
| value | Tensor | Required | Forward logsumexp (saved) `[B, H, S_k, D]` |
| attn_output | Tensor | Required | Forward attention output `O` `[B, H, S_q, D]` |
| logsumexp | Tensor | Required | Logsumexp of forward softmax `[B, H, S_q]`, float32 |
| is_causal | bool | false | Whether to use causal mask |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| grad_query | `[B, H, S_q, D]` | and `query` same | Query gradient |
| grad_key | `[B, H, S_k, D]` | and `key` same | Key gradient |
| grad_value | `[B, H, S_k, D]` | and `value` same | Value gradient |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `query`,`grad_output`,`attn_output` The shape is `[B, H, S_q, D]`;`key`,`value` The shape is `[B, H, S_k, D]`
- `logsumexp` The shape is `[B, H, S_q]`The dtype is fixed to float32.
- `is_causal=True` Usually requires `S_q == S_k`Location `i` Can only be seen `j <= i`
- Calculated throughout with fp32, gradients are output back as `query`/`key`/`value` Data type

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
PyTorch golden reference implementation of ScaledDotProductAttentionBackward.

Combining the scaling point 's attention inverse: recreates softmax probabilities from a logsumext which is saved forward, calculated
query/key/value gradient to support the cause/effect mask. The entire fp32 calculation, output castback input dtype.

Formula:
    =exp (scale *QK^T - logsumexp) # causal trigonometric 0
    dV = P^T dO
    dP = dO V^T
    D  = rowsum(dO ⊙ O)
    dS = P ⊙ (dP - D)
    dQ = dS K scale
    dK = dS^T Q scale
"""


def _causal_mask(seq_q, seq_k):
    return torch.triu(torch.ones(seq_q, seq_k, dtype=torch.bool), diagonal=seq_k - seq_q + 1)


def scaled_dot_product_attention_backward(
    grad_output: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_output: torch.Tensor,
    logsumexp: torch.Tensor,
    is_causal: bool = False,
) -> tuple:
    """
    Zoom Point Inverted

    Formula:
        =exp (scale *QK^T - logsumexp) # causal trigonometric 0
        dV = P^T dO
        dP = dO V^T
        D  = rowsum(dO ⊙ O)
        dS = P ⊙ (dP - D)
        dQ = dS K scale
        dK = dS^T Q scale

    Args:
        grad_output: Output Gradient dO [B, H, S_q, D]
        query: Forward query [B, H, S_q, D]
        key: Forward Key [B, H, S_k, D]
        value: Forward Value [B, H, S_k, D]
        attn_output: Go ahead and export O [B, H, S_q, D]
        logsumexp: Logsumexp [B, H, S_q] in front of softmax
        is_causal: Whether to use causal mask

    Returns:
        (grad_query, grad_key, grad_value), Shape corresponds to Qury/key/value
    """
    batch, n_heads, seq_q, dim = query.shape
    seq_k = key.shape[2]
    scale = 1.0 / math.sqrt(dim)

    mask = _causal_mask(seq_q, seq_k) if is_causal else None

    grad_q = torch.empty(batch, n_heads, seq_q, dim, dtype=torch.float32)
    grad_k = torch.empty(batch, n_heads, seq_k, dim, dtype=torch.float32)
    grad_v = torch.empty(batch, n_heads, seq_k, dim, dtype=torch.float32)

    for b in range(batch):
        for h in range(n_heads):
            q = query[b, h].float()
            k = key[b, h].float()
            v = value[b, h].float()
            do = grad_output[b, h].float()
            o = attn_output[b, h].float()
            lse = logsumexp[b, h].float()

            scores = torch.matmul(q, k.transpose(0, 1)) * scale
            if mask is not None:
                scores = scores.masked_fill(mask, float('-inf'))
            probs = torch.exp(scores - lse.unsqueeze(-1))

            d_value = torch.matmul(probs.transpose(0, 1), do)
            d_probs = torch.matmul(do, v.transpose(0, 1))
            d_term = (do * o).sum(dim=-1, keepdim=True)
            d_scores = probs * (d_probs - d_term)

            grad_q[b, h] = torch.matmul(d_scores, k) * scale
            grad_k[b, h] = torch.matmul(d_scores.transpose(0, 1), q) * scale
            grad_v[b, h] = d_value

    return grad_q.to(query.dtype), grad_k.to(key.dtype), grad_v.to(value.dtype)


def get_input(
    grad_output: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_output: torch.Tensor,
    logsumexp: torch.Tensor,
    is_causal: bool = False,
    **kwargs,
) -> list:
    """Recalculates attn_output and logsumex with a forward formula to ensure that the reverse input is synchronised."""
    q = query.float()
    k = key.float()
    v = value.float()
    scale = 1.0 / math.sqrt(query.shape[-1])
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if is_causal:
        seq_q, seq_k = query.shape[-2], key.shape[-2]
        scores = scores.masked_fill(_causal_mask(seq_q, seq_k), float('-inf'))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    attn_output = torch.matmul(probs, v).to(attn_output.dtype)
    logsumexp = lse.to(logsumexp.dtype)
    return [grad_output, query, key, value, attn_output, logsumexp]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, H, S, D = 1, 8, 256, 64
grad_output = torch.randn(B, H, S, D, dtype=torch.float16, device="npu")
query = torch.randn(B, H, S, D, dtype=torch.float16, device="npu")
key = torch.randn(B, H, S, D, dtype=torch.float16, device="npu")
value = torch.randn(B, H, S, D, dtype=torch.float16, device="npu")
attn_output = torch.randn(B, H, S, D, dtype=torch.float16, device="npu")
logsumexp = torch.randn(B, H, S, dtype=torch.float32, device="npu")
dq, dk, dv = cann_bench.scaled_dot_product_attention_backward(grad_output, query, key, value, attn_output, logsumexp, False)
# dq.shape == dk.shape == dv.shape == (1, 8, 256, 64)
```
