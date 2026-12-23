# EMSA Operator API

## 1. Operator Overview

EMSA (Efficient Multi-Head Self-Attention) operator. Two efficient options are supported:
1. **Spatial reduction** (`ratio > 1`): Grouping convolution on the two-dimensional representation of the query + LayerNorm to obtain key/value inputs, reducing the computational load of attention calculations;
2. **Attention graph transformation** (`apply_transform = true`): Perform a 1x1 convolution on the attention map before softmax, and apply instance norm after softmax.

**Main Use Cases**:
- Visual Transformer / Efficient Multi-head Self-attention in Detection Networks
- Visual tasks that require spatial downsampling or multi-scale attention

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- Input `queries`:`[B, Lq, d_model]`,`keys` / `values`:`[B, Lk, d_model]`
- All linear/convolutional weights and biases are explicitly passed as inputs
- `ratio <= 1` when `sr_*` Empty tensor;`apply_transform = false` when `transform_*` Empty tensor
- Output:`[B, Lq, n_heads*d_v]`

## 2. Operator Definition

### Formula

$$
\begin{aligned}
q &= W_q\, queries^\top + b_q \\
kv_{in} &= \begin{cases}
\mathrm{LayerNorm}\big(\mathrm{Conv2d}_{groups=d\_model}(queries, W_{sr}, b_{sr}; stride=ratio)\big), & ratio > 1 \\
keys,\ values, & ratio \le 1
\end{cases} \\
k &= W_k\, kv_{in}^\top + b_k,\qquad v = W_v\, kv_{in}^\top + b_v \\
A &= \mathrm{softmax}\big(q k^\top / \sqrt{d_k}\big) \\
y &= W_{out}\,(A v)^\top + b_{out}
\end{aligned}
$$

When `apply_transform` True and `n_heads > 1` When this is true, the attention map first goes through a 1x1 convolution `A' = Conv2d(A, W_t, b_t)`, and then execute again `softmax` and `InstanceNorm`, and finally with `v` Multiplication. All calculations are performed using fp32, and the output is cast back into `queries` The dtype of the data.


## 3. API Specification

### Prototype

```python
cann_bench.emsa(Tensor queries, Tensor keys, Tensor values, Tensor q_weight, Tensor q_bias, Tensor k_weight, Tensor k_bias, Tensor v_weight, Tensor v_bias, Tensor out_weight, Tensor out_bias, Tensor sr_weight, Tensor sr_bias, Tensor sr_norm_weight, Tensor sr_norm_bias, Tensor transform_weight, Tensor transform_bias, int n_heads, int height, int width, int ratio, int d_k, int d_v, bool apply_transform) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| queries | Tensor | Required | Query tensor `[B, Lq, d_model]` |
| keys | Tensor | Required | Key tensor `[B, Lk, d_model]` (`ratio > 1` Not involved in calculations |
| values | Tensor | Required | Value tensor `[B, Lk, d_model]` (`ratio > 1` Not involved in calculations |
| q_weight | Tensor | Required | Query projection weights `[n_heads*d_k, d_model]` |
| q_bias | Tensor | Required | Query projection bias `[n_heads*d_k]` |
| k_weight | Tensor | Required | Key projection weight `[n_heads*d_k, d_model]` |
| k_bias | Tensor | Required | Key projection bias `[n_heads*d_k]` |
| v_weight | Tensor | Required | Value projection weight `[n_heads*d_v, d_model]` |
| v_bias | Tensor | Required | Value projection bias `[n_heads*d_v]` |
| out_weight | Tensor | Required | Output projection weights `[d_model, n_heads*d_v]` |
| out_bias | Tensor | Required | Output projection bias `[d_model]` |
| sr_weight | Tensor | Required | Spatial reduction group convolution weights `[d_model, 1, ratio+1, ratio+1]`;`ratio <= 1` At that time `[0]` |
| sr_bias | Tensor | Required | Spatial reduction convolution biases `[d_model]`;`ratio <= 1` At that time `[0]` |
| sr_norm_weight | Tensor | Required | Spatial reduction LayerNorm weights `[d_model]`;`ratio <= 1` At that time `[0]` |
| sr_norm_bias | Tensor | Required | Spatial reduction LayerNorm biases `[d_model]`;`ratio <= 1` At that time `[0]` |
| transform_weight | Tensor | Required | Attention map 1x1 convolution weights `[n_heads, n_heads, 1, 1]`;`apply_transform=false` At that time `[0]` |
| transform_bias | Tensor | Required | Attention map 1x1 convolution biases `[n_heads]`;`apply_transform=false` At that time `[0]` |
| n_heads | int | Required | Number of attention heads |
| height | int | Required | Query spatial height,`height * width == Lq` |
| width | int | Required | Query spatial width,`height * width == Lq` |
| ratio | int | Required | Spatial reduction factor |
| d_k | int | Required | Query/key dimension per head |
| d_v | int | Required | Value dimension per head |
| apply_transform | bool | Required | Whether to enable 1x1 convolution with attention map + instance norm (only effective when) `n_heads > 1` active) |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[B, Lq, n_heads*d_v]` | and `queries` same | Attention output |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `height * width == queries.shape[1] == Lq`
- `keys.shape[0] == values.shape[0] == queries.shape[0] == B`
- `keys.shape[-1] == values.shape[-1] == d_model == queries.shape[-1]` (`ratio <= 1` At that time)
- The shape of linear weights is derived from `n_heads`,`d_k`,`d_v`,`d_model` See input parameter table for derivation
- `ratio > 1` when `sr_*` Must be a valid tensor;`ratio <= 1` When passed `[0]` Empty tensor
- `apply_transform = true` when `transform_*` Must be a valid tensor; otherwise pass `[0]` Empty tensor
- `ratio > 1` At that time, key/value input is re-generated from query through grouped convolution with LayerNorm,`keys` / `values` Input parameters do not participate in calculation
- Golden value is calculated using fp32, output dtype is consistent with `queries` The output dtype must be consistent with...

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
import torch.nn.functional as F

"""
PyTorch golden reference implementation of EMSA.

Efficient Multi-heading (Efficient Multi-head Self-Attention).
ratio > 1 Query group space reduction (%1) Conv2d + LayerNorm) get key/value input;
apply_transform is for real to be careful before softmax to try to do 1x1 volume transformations and then to do later.
Formula:
    q = W_q @ queries^T + b_q
    ratio > 1 _Other Organiser kv_in = LayerNorm (Conv2d (queries, sr_weight, stride=ratio, groups= d_model))
    A = softmax(q @ k^T / sqrt(d_k))
    y = W_out @ (A @ v)^T + b_out
"""


def emsa(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    q_weight: torch.Tensor,
    q_bias: torch.Tensor,
    k_weight: torch.Tensor,
    k_bias: torch.Tensor,
    v_weight: torch.Tensor,
    v_bias: torch.Tensor,
    out_weight: torch.Tensor,
    out_bias: torch.Tensor,
    sr_weight: torch.Tensor,
    sr_bias: torch.Tensor,
    sr_norm_weight: torch.Tensor,
    sr_norm_bias: torch.Tensor,
    transform_weight: torch.Tensor,
    transform_bias: torch.Tensor,
    n_heads: int,
    height: int,
    width: int,
    ratio: int,
    d_k: int,
    d_v: int,
    apply_transform: bool,
) -> torch.Tensor:
    """
    Efficient Multi-Head Self-Attention

    Formula:
        q = W_q @ queries^T + b_q
        ratio > 1 _Other Organiser kv_in = LayerNorm (Conv2d (queries, sr_weight, stride=ratio, groups= d_model))
        A = softmax(q @ k^T / sqrt(d_k))
        y = W_out @ (A @ v)^T + b_out

    Args:
        queries: query [B, Lq, d_model]
        keys: Key [B, Lk, d_model]
        values: value Scale [B, Lk, d_model]
        q_weight / q_bias: query linear projection [H*d_k, d_model] / [H*d_k]
        k_weight / k_bias: key linear projection [H*d_k, d_model] / [H*d_k]
        v_weight / v_bias: value linear projection [H*d_v, d_model] / [H*d_v]
        out_weight/ out_bias: Output linear projection [d_model, H*d_v]/ [d_model]
        sr_weight / sr_bias: Space Reduction Group Volume [d_model, 1, ratio+1, ratio+1] / [d_model]
        sr_norm_weight / sr_norm_bias: When space shrinks LayerNorm [d_model]
        transform_weight / transform_bias: Pay attention to trying to 1x1 volume [H, H, 1, 1] / [H]
        n_heads: Number of attention heads
        height: query space height, meet head * Width = = Lq
        width: query Space Width
        ratio: Space reduction factor, <= 1 without reduction
        d_k: Key/query dimensions for each head
        d_v: Value dimension per head
        apply_transform: Whether or not to try to do 1x1 volume transformations + instance north

    Returns:
        [B, Lq, H*d_v], dtype is the same as quirs
    """
    n_heads = int(n_heads)
    height = int(height)
    width = int(width)
    ratio = int(ratio)
    d_k = int(d_k)
    d_v = int(d_v)

    batch, query_length, d_model = queries.shape
    key_length = keys.shape[1]
    if query_length != height * width:
        raise ValueError("height * width must match the query length")

    orig_dtype = queries.dtype
    queries_f = queries.float()
    keys_f = keys.float()
    values_f = values.float()
    q_weight_f = q_weight.float()
    q_bias_f = q_bias.float()
    k_weight_f = k_weight.float()
    k_bias_f = k_bias.float()
    v_weight_f = v_weight.float()
    v_bias_f = v_bias.float()
    out_weight_f = out_weight.float()
    out_bias_f = out_bias.float()

    q = F.linear(queries_f, q_weight_f, q_bias_f)
    q = q.view(batch, query_length, n_heads, d_k).permute(0, 2, 1, 3)

    if ratio > 1:
        reduced = queries_f.permute(0, 2, 1).reshape(batch, d_model, height, width)
        reduced = F.conv2d(
            reduced,
            sr_weight.float(),
            sr_bias.float(),
            stride=ratio,
            padding=ratio // 2,
            groups=d_model,
        )
        reduced = reduced.flatten(2).transpose(1, 2)
        reduced = F.layer_norm(
            reduced,
            (d_model,),
            sr_norm_weight.float(),
            sr_norm_bias.float(),
        )
        key_input = reduced
        value_input = reduced
        key_length = reduced.shape[1]
    else:
        key_input = keys_f
        value_input = values_f

    k = F.linear(key_input, k_weight_f, k_bias_f)
    k = k.view(batch, key_length, n_heads, d_k).permute(0, 2, 3, 1)
    v = F.linear(value_input, v_weight_f, v_bias_f)
    v = v.view(batch, key_length, n_heads, d_v).permute(0, 2, 1, 3)

    attention = torch.matmul(q, k) / math.sqrt(d_k)
    if apply_transform and n_heads > 1:
        attention = F.conv2d(attention, transform_weight.float(), transform_bias.float())
        attention = F.softmax(attention, dim=-1)
        attention = F.instance_norm(attention)
        output = torch.matmul(attention, v)
    else:
        attention = F.softmax(attention, dim=-1)
        output = torch.matmul(attention, v)

    output = output.permute(0, 2, 1, 3).contiguous()
    output = output.view(batch, query_length, n_heads * d_v)
    return F.linear(output, out_weight_f, out_bias_f).to(orig_dtype)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, Lq, Lk, d_model = 2, 1056, 1056, 1200
H, dk, dv, ratio = 15, 80, 16, 3
height, width = 32, 33
queries = torch.randn(B, Lq, d_model, dtype=torch.float32, device="npu")
keys = torch.randn(B, Lk, d_model, dtype=torch.float32, device="npu")
values = torch.randn(B, Lk, d_model, dtype=torch.float32, device="npu")
q_weight = torch.randn(H * dk, d_model, dtype=torch.float32, device="npu") * 0.05
q_bias = torch.zeros(H * dk, dtype=torch.float32, device="npu")
k_weight = torch.randn(H * dk, d_model, dtype=torch.float32, device="npu") * 0.05
k_bias = torch.zeros(H * dk, dtype=torch.float32, device="npu")
v_weight = torch.randn(H * dv, d_model, dtype=torch.float32, device="npu") * 0.05
v_bias = torch.zeros(H * dv, dtype=torch.float32, device="npu")
out_weight = torch.randn(d_model, H * dv, dtype=torch.float32, device="npu") * 0.05
out_bias = torch.zeros(d_model, dtype=torch.float32, device="npu")
sr_weight = torch.randn(d_model, 1, ratio + 1, ratio + 1, dtype=torch.float32, device="npu") * 0.05
sr_bias = torch.zeros(d_model, dtype=torch.float32, device="npu")
sr_norm_weight = torch.ones(d_model, dtype=torch.float32, device="npu")
sr_norm_bias = torch.zeros(d_model, dtype=torch.float32, device="npu")
empty = torch.empty(0, dtype=torch.float32, device="npu")
y = cann_bench.emsa(
    queries, keys, values,
    q_weight, q_bias, k_weight, k_bias, v_weight, v_bias, out_weight, out_bias,
    sr_weight, sr_bias, sr_norm_weight, sr_norm_bias,
    empty, empty,
    H, height, width, ratio, dk, dv, False,
)
# y.shape == (2, 1056, 240)
```
