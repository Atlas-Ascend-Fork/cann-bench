# FlexAttentionBwd Operator API

## 1. Operator Overview

FlexAttentionBwd is a reverse operator of FlexAttention (template-style, purely reverse logic). Forward results are provided as input, and reverse process reconstructs softmax probabilities and calculates
`attn_output` and `logsumexp` Provided as input, used to reconstruct softmax probabilities and calculate accordingly
Three-way gradient of query / key / value. Mathematical and PyTorch official Inductor backward template
 (`torch/_inductor/kernel/flex/flex_attention.py`) Consistent, supports optional causal mask and GQA.

**Main Use Cases**:
- Using `torch.nn.attention.flex_attention` Model training backward pass
- Custom masks/score_mod for attention training required (for this task, take score_mod as the standard reverse)

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- 6 tensors input (including 2 forward saved tensors) + 2 attributes
- 3 tensors output (`grad_query/grad_key/grad_value`)
- Support causal masks and GQA (summation within gradient group after head expansion of KV)
- Source cases cover float16 / bfloat16 / float32

## 2. Operator Definition

### Formula

Set $\text{scale} = 1/\sqrt{D}$,$O$ As forward output,$\text{lse}$ As forward logsumexp:

$$
P = \exp\!\left(\text{scale}\, Q K^\top - \text{lse}\right), \qquad
\delta = \operatorname{rowsum}(dO \odot O)
$$

$$
dV = P^\top dO, \qquad dP = dO V^\top, \qquad dS = P \odot (dP - \delta)
$$

$$
dQ = dS\, K \cdot \text{scale}, \qquad dK = dS^\top Q \cdot \text{scale}
$$

When using causal mask, set $S$ upper triangular matrix to $-\infty$ (`torch.triu(..., diagonal=S_k - S_q + 1)`),
At this time $P$ The corresponding position is 0. When it is GQA, KV comes first. `repeat_interleave` Expand to the number of Qs at the beginning, and vice versa.
$dK/dV$ By $G = H / H_{kv}$ Group and sum to restore the original number of KV.

### Implementation Recommendations

1. Calculate throughout using fp32:`query/key/value/grad_output/attn_output` First `.float()`.
2. `attn_weight = matmul(q, k^T) * scale`; For causal operations, use the upper triangular matrix. `masked_fill(-inf)`.
3. `P = exp(attn_weight - logsumexp.unsqueeze(-1))`Do not repeat the softmax operation.
4. `delta` Derived from… `grad_output * attn_output` Sum over the D dimension to obtain the result.
5. When using GQA, first expand K/V, and finally convert view to... `dK/dV` View becomes `[B, H_kv, G, S_k, D]` After `sum(dim=2)`.
6. Output backcasting `query/key/value` The dtype of the data.

## 3. API Specification

### Prototype

```python
cann_bench.flex_attention_bwd(
    grad_output, query, key, value, attn_output, logsumexp,
    is_causal=False, enable_gqa=False,
) -> (grad_query, grad_key, grad_value)
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `grad_output` | `[B, H, S_q, D]` | float16 / bfloat16 / float32 | Output gradient dO |
| `query` | `[B, H, S_q, D]` | Same as grad_output | Forward key |
| `key` | `[B, H_kv, S_k, D]` | Same as grad_output | Forward value |
| `value` | `[B, H_kv, S_k, D]` | Same as grad_output | Forward logsumexp (saved) |
| `attn_output` | `[B, H, S_q, D]` | Same as grad_output | Forward attention output (saved) |
| `logsumexp` | `[B, H, S_q]` | float32 | Forward logsumexp (saved) |

### Attributes

| Parameter | Type | default | Description |
|---|---|---|---|
| `is_causal` | bool | False | Whether to use causal mask |
| `enable_gqa` | bool | False | Whether to enable GQA |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `grad_query` | `[B, H, S_q, D]` | Same as query | Query gradient |
| `grad_key` | `[B, H_kv, S_k, D]` | Same as key | Key gradient |
| `grad_value` | `[B, H_kv, S_k, D]` | Same as value | Value gradient |

### Data Types

Input and output support float16 / bfloat16 / float32;`logsumexp` Fixed to float32;
`grad_output/query/key/value/attn_output` Use the same dtype.

### Constraints

- `enable_gqa=True` when `H % H_kv == 0` And `H_kv < H`; Otherwise `H_kv == H`.
- The causal mask should be aligned using the lower left triangular method (`diagonal=S_k - S_q + 1`), and support `S_q != S_k`.
- `logsumexp` Must use the natural base logsumexp (consistent with standard softmax).

## 4. Accuracy Requirements

Golden values are calculated using fp32 throughout, and the output is cast back to the input dtype; the error between the result and golden values must meet the unified accuracy threshold of bench
Recommendation. $10^{-3}$The relative error of (fp16 / bf16) is used as a reference.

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

"""
PyTorch golden reference implementation of FlexAttentionBwd.

FlexAttention Reverse (template-style, pure reverse logic). Saved from the front attn_output with
logsumextp recreates softmax probability, calculates query / key / value gradient, mathematics and official Inductor
Backward texture (torch/_inductor/kernel/flex/flex_attention.py) agrees:

    P = exp (scale *QK^T - logsumext) # causal up to 0
    dv  = P^T dO
    dP  = dO V^T
    D   = rowsum(dO ⊙ O)
    dS  = P ⊙ (dP - D)
    dq  = dS K · scale
    dk  = dS^T Q · scale

Supports GQA (KV head extpand to Q head, gradients within group to restore KV head count).
fp32 calculates, output dtype of query/key/value.
"""


def flex_attention_bwd(
    grad_output: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_output: torch.Tensor,
    logsumexp: torch.Tensor,
    is_causal: bool = False,
    enable_gqa: bool = False,
) -> tuple:
    """
    FlexAttention Reverse

    Args:
        grad_output: Output Gradient dO [B, H, S_q, D]
        query: Forward query [B, H, S_q, D]
        key: Forward to key [B, H_kv, S_k, D] (enable_gqa at H_kv < H)
        value: Forward Value [B, H_kv, S_k, D]
        attn_output: Go ahead and export O [B, H, S_q, D]
        logsumexp: Logsumexp [B, H, S_q] in front of softmax
        is_causal: Whether to use causal mask
        enable_gqa: Whether to enable GQA (KV header extension + within gradient group sum)

    Returns:
        (grad_query, grad_key, grad_value), Shape corresponds to Qury/key/value
    """
    B, H, S_q, D = query.shape
    H_kv = key.shape[1]
    S_k = key.shape[2]
    scale = 1.0 / math.sqrt(D)

    query_f = query.float()
    key_f = key.float()
    value_f = value.float()
    grad_output_f = grad_output.float()

    # GQA: expand KV heads to Q heads
    if enable_gqa and H != H_kv:
        rep = H // H_kv
        key_f = key_f.repeat_interleave(rep, dim=1)
        value_f = value_f.repeat_interleave(rep, dim=1)

    attn_weight = torch.matmul(query_f, key_f.transpose(-2, -1)) * scale
    if is_causal:
        causal_mask = torch.triu(
            torch.ones(S_q, S_k, device=query.device, dtype=torch.bool),
            diagonal=S_k - S_q + 1)
        attn_weight.masked_fill_(causal_mask, float('-inf'))

    attn_probs = torch.exp(attn_weight - logsumexp.unsqueeze(-1).float())

    grad_value = torch.matmul(attn_probs.transpose(-2, -1), grad_output_f)
    grad_attn_probs = torch.matmul(grad_output_f, value_f.transpose(-2, -1))
    D_term = (grad_output_f * attn_output.float()).sum(dim=-1, keepdim=True)
    grad_attn_weight = attn_probs * (grad_attn_probs - D_term)

    grad_query = torch.matmul(grad_attn_weight, key_f) * scale
    grad_key = torch.matmul(grad_attn_weight.transpose(-2, -1), query_f) * scale

    # GQA: sum expanded-head grads back to KV heads
    if enable_gqa and H != H_kv:
        rep = H // H_kv
        grad_key = grad_key.view(B, H_kv, rep, S_k, D).sum(dim=2)
        grad_value = grad_value.view(B, H_kv, rep, S_k, D).sum(dim=2)

    return (grad_query.to(query.dtype),
            grad_key.to(key.dtype),
            grad_value.to(value.dtype))


def get_input(
    grad_output: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_output: torch.Tensor,
    logsumexp: torch.Tensor,
    is_causal: bool = False,
    enable_gqa: bool = False,
    **kwargs,
) -> list:
    """Recalculates attn_output and logsumex with a forward formula to ensure that the reverse input is synchronised.

    value_range cannot express the restriction that "saved tensor is a q/k/v determinative function" and that "saved tensor" is a "q/k/v" function.
    Here. fp32 Replay Forward (with causal mask and GQA Head extension) returns;q/k/v/ dO Retain as received.

    Returns:
        [grad_output, query, key, value, attn_output, logsumexp]
    """
    q_f = query.float()
    k_f = key.float()
    v_f = value.float()
    B, H, S_q, D = q_f.shape
    H_kv = k_f.shape[1]
    S_k = k_f.shape[2]
    scale = 1.0 / math.sqrt(D)

    if enable_gqa and H != H_kv:
        rep = H // H_kv
        k_f = k_f.repeat_interleave(rep, dim=1)
        v_f = v_f.repeat_interleave(rep, dim=1)

    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale
    if is_causal:
        causal_mask = torch.triu(
            torch.ones(S_q, S_k, device=q_f.device, dtype=torch.bool),
            diagonal=S_k - S_q + 1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    attn_probs = torch.exp(scores - lse.unsqueeze(-1))
    new_attn_output = torch.matmul(attn_probs, v_f).to(attn_output.dtype)
    new_logsumexp = lse.to(logsumexp.dtype)
    return [grad_output, query, key, value, new_attn_output, new_logsumexp]
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, H, H_kv, S, D = 2, 8, 2, 1024, 64
q = torch.randn(B, H, S, D, dtype=torch.float16, device="npu")
k = torch.randn(B, H_kv, S, D, dtype=torch.float16, device="npu")
v = torch.randn(B, H_kv, S, D, dtype=torch.float16, device="npu")
do = torch.randn(B, H, S, D, dtype=torch.float16, device="npu")
o = torch.randn(B, H, S, D, dtype=torch.float16, device="npu")
lse = torch.rand(B, H, S, dtype=torch.float32, device="npu")

dq, dk, dv = cann_bench.flex_attention_bwd(
    do, q, k, v, o, lse, is_causal=True, enable_gqa=True,
)
# dq: [2, 8, 1024, 64], dk/dv: [2, 2, 1024, 64], float16
```
