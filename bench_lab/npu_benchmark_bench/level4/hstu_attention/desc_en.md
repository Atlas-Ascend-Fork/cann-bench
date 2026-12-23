# HstuAttention Operator API

## 1. Operator Overview

HSTU (Hierarchical Sequential Transduction Unit) uses a variable-length causal attention operator in generative recommendation scenarios. Unlike traditional softmax attention, it directly weights the values after applying a SiLU activation at each point, without normalization.

**Main Use Cases**:
- Sequence modeling in generative recommendation models (such as HSTU, Meta recommendation systems)
- Variable-length causal attention calculation

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- Input:`q` / `k` / `v` For sequences concatenated by varlen `[sum_L, H, D]` Tensors;`seq_offsets` Describing the boundaries of each sequence
- Output:`[sum_L, H, Dv]`
- The causal mask retains only `j <= i`(Including the diagonal)

## 2. Operator Definition

### Formula

$$
\begin{aligned}
s_{ij} &= \alpha \cdot (q_i \cdot k_j) \\
w_{ij} &= \frac{\mathrm{SiLU}(s_{ij})}{max\_seq\_len}, \quad j \le i \\
y_i &= \sum_{j \le i} w_{ij}\, v_j
\end{aligned}
$$

where `SiLU(x) = x * sigmoid(x)`.`seq_offsets` For the length `B+1` Prefix sum boundaries, the `b` Each sequence occupies a specific row interval. `[seq_offsets[b], seq_offsets[b+1])`The scoring is uniformly performed using fp32 before application; the output is then converted back to... `v` The dtype of the data.


## 3. API Specification

### Prototype

```python
cann_bench.hstu_attention(Tensor q, Tensor k, Tensor v, int[] seq_offsets, int max_seq_len, float alpha) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| q | Tensor | Required | Query tensor `[sum_L, H, D]` |
| k | Tensor | Required | Key tensor `[sum_L, H, D]` |
| v | Tensor | Required | Value tensor `[sum_L, H, Dv]` |
| seq_offsets | List[int] | Required | Length `B+1` The sequence boundaries (cumsum),`seq_offsets[0] == 0`The final value is equal to... `sum_L` |
| max_seq_len | int | Required | The maximum length of the sequence, which also serves as the denominator for scoring scaling |
| alpha | float | Required | Scoring scaling factor |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[sum_L, H, Dv]` | and `v` same | Attention output |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| bfloat16 | bfloat16 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `q.shape == k.shape`,`v.shape[:2] == q.shape[:2]`,`q.shape[-1] == k.shape[-1]`
- `seq_offsets` Length `B+1`It is strictly non-decreasing.`seq_offsets[0] == 0`,`seq_offsets[-1] == q.shape[0]`
- The length of each sequence `seq_offsets[b+1] - seq_offsets[b]` Does not exceed `max_seq_len`
- Causal mask: Position `i` Can only be seen `j <= i`
- Golden uses fp32 for accumulation, with the output dtype being the same as `v` The output dtype must be consistent with...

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
PyTorch golden reference implementation of HstuAttention.

HSTU (generated recommendation) causes and consequences attention: replaces softmax with SiLU and does not normalize.
q / k / v for varlen [sum_L, H, D] Zoom, seq_offsets Gives each series of boundaries.
Formula:
    scores[i, j] = alpha * (q[i] . k[j])
    w[i, j] = SiLU (scores[i, j]) / max_seq_len, only j < = i (causal)
    y[i]         = sum_j w[i, j] * v[j]
"""


def hstu_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets,
    max_seq_len: int,
    alpha: float,
) -> torch.Tensor:
    """
    HSTU causes and consequences to focus.

    Formula:
        scores[i, j] = alpha * (q[i] . k[j])
        w[i, j] = SiLU (scores[i, j]) / max_seq_len, only j < = i (causal)
        y[i]         = sum_j w[i, j] * v[j]

    Args:
        q: query [sum_L, H, D]
        k: Key [sum_L, H, D]
        v: value Scale [sum_L, H, Dv]
        seq_offsets: Sequence boundary (cumsum) for B+ 1 length, seq_offsets[0] == 0, end value = sum_L
        max_seq_len: Maximum length of sequence, and as the scaling denominator
        alpha: Scoring scaling factor

    Returns:
        Output tensor [sum_L, H, Dv]
    """
    if isinstance(seq_offsets, torch.Tensor):
        seq_offsets = seq_offsets.tolist()
    offsets = [int(x) for x in seq_offsets]
    total, heads, dim = q.shape
    dim_v = v.shape[-1]
    batch = len(offsets) - 1
    rows = int(max_seq_len)

    pos = torch.arange(rows, dtype=torch.long)
    lengths = torch.tensor([offsets[i + 1] - offsets[i] for i in range(batch)], dtype=torch.long)
    valid = pos.unsqueeze(0) < lengths.unsqueeze(1)
    starts = torch.tensor(offsets[:-1], dtype=torch.long)
    gidx = (starts.unsqueeze(1) + pos.unsqueeze(0)).reshape(-1).clamp(max=total - 1)

    q_pad = q.index_select(0, gidx).float().reshape(batch, rows, heads, dim)
    k_pad = k.index_select(0, gidx).float().reshape(batch, rows, heads, dim)
    v_pad = v.index_select(0, gidx).float().reshape(batch, rows, heads, dim_v)

    # Divide by query chunks to avoid materializing [B, H, L, L] at once
    out = torch.zeros(batch, rows, heads, dim_v, dtype=torch.float32)
    budget = 2 ** 24
    blk = max(1, min(rows, budget // max(1, batch * heads * rows)))
    for start in range(0, rows, blk):
        end = min(start + blk, rows)
        scores = torch.einsum("bqhd,bkhd->bhqk", q_pad[:, start:end], k_pad[:, :end]) * alpha
        weights = torch.nn.functional.silu(scores) / rows
        keep = (pos[start:end].unsqueeze(1) >= pos[:end].unsqueeze(0)).reshape(1, 1, end - start, end)
        weights = weights * keep
        weights = weights * valid[:, :end].reshape(batch, 1, 1, end)
        out[:, start:end] = torch.einsum("bhqk,bkhd->bqhd", weights, v_pad[:, :end])
    out = out.reshape(batch * rows, heads, dim_v)

    flat_idx = torch.where(valid.reshape(-1), gidx, torch.full_like(gidx, total))
    buf = torch.zeros(total + 1, heads, dim_v, dtype=torch.float32)
    buf.index_copy_(0, flat_idx, out)
    return buf[:total].to(v.dtype)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

sum_L, H, D, Dv = 455, 4, 64, 64
q = torch.randn(sum_L, H, D, dtype=torch.bfloat16, device="npu")
k = torch.randn(sum_L, H, D, dtype=torch.bfloat16, device="npu")
v = torch.rand(sum_L, H, Dv, dtype=torch.bfloat16, device="npu")
seq_offsets = [0, 109, 215, 349, 455]
y = cann_bench.hstu_attention(q, k, v, seq_offsets, 134, 0.125)
# y.shape == (455, 4, 64)
```
