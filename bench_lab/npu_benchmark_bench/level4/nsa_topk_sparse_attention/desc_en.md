# NsaTopkSparseAttention Operator API

## 1. Operator Overview

TopK selects blocks for attention forward in DeepSeek Native Sparse Attention (NSA). The sequence is divided into `block_size` KV blocks,
Each query calculates attention only with `topk_idx` The selected KV blocks, and tokens that are causally visible (key positions) `j <= i`Calculate attention for the token,
Thus reducing the attention of O(L^2) to O(L * topk * block_size). All query heads within the GQA group share the same selected blocks.

**Main Use Cases**:
- Sparse attention during the long context LLM pre-padding/decoding phase
- Native Sparse Attention pathway in DeepSeek series models

**Operator Characteristics**:
- Difficulty level: L4 (SparseAttention)
- varlen concatenated inputs,`cu_seqlens` Provides batch prefix sums
- 5 inputs (q, k, v, topk_idx, cu_seqlens) + 3 attributes
- GQA:`Hq % Hk == 0`Query heads in the same group share selected blocks
- Internal fp32 calculations and softmax, output cast to q's dtype

## 2. Operator Definition

### Formula

$$
\mathrm{allow}(i,h)=\{\,j \mid \lfloor j / \mathrm{block\_size}\rfloor \in \mathrm{topk\_idx}[h,i],\ j \le i\,\}
$$

$$
p_j=\frac{\exp(\mathrm{sm\_scale}\cdot q_i\cdot k_j)}{\sum_{t\in \mathrm{allow}(i,h)}\exp(\mathrm{sm\_scale}\cdot q_i\cdot k_t)},\qquad
y_i=\sum_{j\in \mathrm{allow}(i,h)} p_j\, v_j
$$

where `-1` Represents padding, not involved in selection; if there are no visible tokens in a row, the softmax denominator is empty (output undefined).

### Implementation Recommendations

1. Derived from… `topk_idx` Expanded into a block selection boolean table, then `j // block_size` Broadcast to a token-level mask;
2. Overlay the causal mask `j <= i`;
3. Perform numerical stable softmax on the mask, then weight-sum with v;
4. Calculate by block for each query, avoiding materializing the complete O(L^2) score tensor.

## 3. API Specification

### Prototype

```python
nsa_topk_sparse_attention(Tensor q, Tensor k, Tensor v, Tensor topk_idx, Tensor cu_seqlens,
                          int block_size, int max_seqlen, float sm_scale) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| q | Tensor | Required | Query from varlen concatenation, [total_len, Hq, D] |
| k | Tensor | Required | Key from varlen concatenation, [total_len, Hk, D] |
| v | Tensor | Required | Value from varlen concatenation, [total_len, Hk, D] |
| topk_idx | Tensor | Required | The KV block numbers selected for each query, [Hk, total_len, topk], -1 as padding |
| cu_seqlens | Tensor | Required | Sequence prefix sum, [B+1] |
| block_size | int | Required | Block size of KV (32 / 64 / 128 / 256) |
| max_seqlen | int | Required | Maximum sequence length within a batch |
| sm_scale | float | Required | Softmax scaling factor |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [total_len, Hq, D] | Same as q | Sparse attention output |

### Data Types

| Input dtype (q/kv) | topk_idx / cu_seqlens | Output dtype |
|---------------------|-----------------------|-----------|
| float16 | int32 | float16 |
| bfloat16 | int32 | bfloat16 |

### Constraints

- `Hq % Hk == 0`Share the selected blocks within the GQA group.
- `cu_seqlens` Monotonically increasing,`cu_seqlens[0] == 0`,`cu_seqlens[-1] == total_len`
- `topk_idx` The valid block number range is `[0, ceil(len / block_size))`,`-1` Represents padding
- `max_seqlen >= max(cu_seqlens[1:] - cu_seqlens[:-1])`
- Must be calculated by block for each query, not materializing the complete score tensor `[B, Hk, G, L, L]` Score tensor
- Internal fp32 calculations and softmax, output cast to q's dtype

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
PyTorch golden reference implementation of NsaTopkSparseAttention.

DeepSeek NatureSparse Attention. For each query position, only with
The topk_idx selected KV block and the result is visible (j < = i) on the key for softmax attention.

Formula:
    allow(i, h) = { j | (j // block_size) in topk_idx[h, i], j <= i }
    p = softmax_{j in allow(i, h)}(sm_scale * q_i . k_j)
    y_i = sum_{j in allow(i, h)} p_j * v_j
"""


def nsa_topk_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_idx: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_size: int,
    max_seqlen: int,
    sm_scale: float,
) -> torch.Tensor:
    """
    NSA TopK I'm not looking straight ahead.

    Formula: y_i = softmax_{j in allow(i,h)}(sm_scale * q_i . k_j) @ v

    Args:
        q: varlen's query [total_len, Hq, D]
        k: varlen's varlen-composed key [total_len, Hk, D]
        v: Value [total_len, Hk, D] for varlen
        topk_idx: KV block number [Hk, total_len, topk] for -1
        cu_seqlens: Sequence prefixes and [B + 1] int32
        block_size: KV block size
        max_seqlen: Maximum sequence length within a batch
        sm_scale: Softmax scaling factor

    Returns:
        Attention output [total_len, Hq, D]
    """
    device = q.device
    total, hq, dim = q.shape
    hk = k.shape[1]
    group = hq // hk
    batch = cu_seqlens.shape[0] - 1
    rows = int(max_seqlen)
    blocks = (rows + block_size - 1) // block_size
    topk = topk_idx.shape[-1]
    pos = torch.arange(rows, device=device)
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]

    uniform = total == batch * rows
    if uniform:
        # Equal-length batches: Each item's length equals max_seqlen, q/k/v/topk_idx itself is arranged according to [B, rows,...]
        q_pad = q.reshape(batch, rows, hk, group, dim).to(torch.float32)
        k_pad = k.reshape(batch, rows, hk, dim).to(torch.float32)
        v_pad = v.reshape(batch, rows, hk, dim).to(torch.float32)
        sel_idx = topk_idx.reshape(hk, batch, rows, topk)
        valid = None
    else:
        gidx = (cu_seqlens[:-1].reshape(batch, 1) + pos.reshape(1, rows)).reshape(-1)
        gidx = gidx.clamp(min=0, max=total - 1).to(torch.int64)
        q_pad = torch.index_select(q, 0, gidx).to(torch.float32).reshape(batch, rows, hk, group, dim)
        k_pad = torch.index_select(k, 0, gidx).to(torch.float32).reshape(batch, rows, hk, dim)
        v_pad = torch.index_select(v, 0, gidx).to(torch.float32).reshape(batch, rows, hk, dim)
        sel_idx = torch.index_select(topk_idx, 1, gidx).reshape(hk, batch, rows, topk)
        valid = pos.reshape(1, rows) < lengths.reshape(batch, 1)

    jblk = torch.arange(rows, device=device) // block_size       # [rows], Block numbers for each key position
    out = torch.empty(batch, rows, hk, group, dim, dtype=torch.float32, device=device)
    # Calculate by block for each query, avoiding materializing the complete [B, Hk, G, rows, rows] score tensor
    chunk = max(1, 16_000_000 // max(1, hk * group * rows))

    for b in range(batch):
        for h in range(hk):
            sel_h = sel_idx[h, b].long()                          # [rows, topk]
            # Selection table -> Boolean matrix [rows, blocks + 1], -1 discarded after falling into the end sentinel column
            sel_clamped = torch.where(sel_h < 0, torch.full_like(sel_h, blocks), sel_h).clamp(0, blocks)
            selmat = torch.zeros(rows, blocks + 1, dtype=torch.bool, device=device)
            selmat.scatter_(-1, sel_clamped, True)

            k_bh = k_pad[b, :, h, :]                              # [rows, D]
            v_bh = v_pad[b, :, h, :]                              # [rows, D]
            q_bh = q_pad[b, :, h, :, :]                           # [rows, G, D]

            for c0 in range(0, rows, chunk):
                c1 = min(rows, c0 + chunk)
                q_pos = torch.arange(c0, c1, device=device)
                allowed = selmat[c0:c1, :blocks].index_select(1, jblk)
                causal = q_pos.reshape(-1, 1) >= pos.reshape(1, rows)
                keep = allowed & causal
                if valid is not None:
                    keep = keep & valid[b].reshape(1, rows)

                scores = torch.einsum("qgd,kd->gqk", q_bh[c0:c1], k_bh) * sm_scale
                scores = scores.masked_fill(~keep.unsqueeze(0), float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                out[b, c0:c1, h, :, :] = torch.einsum("gqk,kd->qgd", probs, v_bh)

    if uniform:
        return out.reshape(batch * rows, hq, dim).to(q.dtype)

    flat_idx = torch.where(valid.reshape(-1), gidx, torch.full_like(gidx, total))
    buf = torch.zeros(total + 1, hq, dim, dtype=torch.float32, device=device)
    buf.index_copy_(0, flat_idx, out.reshape(batch * rows, hq, dim))
    return buf[:total].to(q.dtype)


def get_input(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_idx: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_size: int = 64,
    max_seqlen: int = 1,
    sm_scale: float = 1.0,
    **kwargs,
):
    """Rebuilds structured input to satisfy this algorithm (replaces gold with candidate input, more equitable).

    Single-spaced value_range cannot express two contracts:
      1. cu_seqlens shall be single-tangled prefix and cu_seqlens[-1] = total_len;
      Each block number of 2. topk_idx shall be placed in [0, ceil(len/ block_size) and each Qury
         Select at least one cause-and-effect visible block (ensure that the softmax denominator is not empty).
    Here you can recreate cu_seqlens with topk_idx, q/k/v as you want.

    Returns:
        [q, k, v, topk_idx, cu_seqlens] in the same order as the nsa_topk_sparse_attention signature.
    """
    total = int(q.shape[0])
    hk = int(k.shape[1])
    batch = int(cu_seqlens.numel()) - 1
    block_size = int(block_size)
    rows = int(max_seqlen)
    topk = int(topk_idx.shape[-1])

    # Uniformly distribute total to batch items, with each item not exceeding max_seqlen
    base = total // batch
    rem = total % batch
    lengths = [base + (1 if b < rem else 0) for b in range(batch)]
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    new_cu = torch.tensor(cu, dtype=cu_seqlens.dtype, device=cu_seqlens.device)

    # For each query, select the first min(visible, topk) items (sorted in ascending order) from the causal visible blocks, supplement with -1 if insufficient
    chunks = []
    for length in lengths:
        nblk = (length + block_size - 1) // block_size
        local = torch.arange(length).reshape(1, length, 1)
        idx = torch.arange(min(topk, max(nblk, 1)), dtype=torch.int32).reshape(1, 1, -1)
        idx = idx.expand(hk, length, -1).clone()
        if idx.shape[-1] < topk:
            pad = torch.full((hk, length, topk - idx.shape[-1]), -1, dtype=torch.int32)
            idx = torch.cat([idx, pad], dim=-1)
        idx = torch.where(idx > (local // block_size).to(torch.int32),
                          torch.full_like(idx, -1), idx)
        chunks.append(idx)
    new_topk = torch.cat(chunks, dim=1).contiguous() if chunks else \
        torch.full((hk, 0, topk), -1, dtype=torch.int32)
    new_topk = new_topk.to(dtype=topk_idx.dtype, device=topk_idx.device)
    if new_topk.shape[1] != total:
        pad = torch.full((hk, total - new_topk.shape[1], topk), -1, dtype=new_topk.dtype)
        new_topk = torch.cat([new_topk[:, :total], pad], dim=1)

    return [q, k, v, new_topk, new_cu]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

total, hq, hk, d = 8192, 4, 1, 32
q = torch.randn(total, hq, d, dtype=torch.float16)
k = torch.randn(total, hk, d, dtype=torch.float16)
v = torch.rand(total, hk, d, dtype=torch.float16)
topk_idx = torch.zeros(hk, total, 5, dtype=torch.int32)
cu_seqlens = torch.tensor([0, total], dtype=torch.int32)
y = cann_bench.nsa_topk_sparse_attention(
    q, k, v, topk_idx, cu_seqlens, block_size=32, max_seqlen=total, sm_scale=d ** -0.5)
```

### Test case coverage

- dtype: float16, bfloat16
- `block_size`: 32 / 64 / 128;`topk`: 5 / 8 / 16
- GQA: Hq/Hk ∈ {4/1, 8/1, 8/2, 16/2, 16/4}
- varlen batch: B = 1 / 2 / 4 / 8
- Aligning and non-aligning total_len / max_seqlen, D ∈ {32, 64, 128}
