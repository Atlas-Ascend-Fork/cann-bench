# MsaSparseAttnFwd Operator API

## 1. Operator Overview

MiniMax - M3 block-sparse attention (prefill) forward. KV is organized using paged cache.`k2q` CSR records
"Which queries have selected a certain KV block?" The operator first reverses from CSR to deduce the selected block sets for each query, and then processes the tokens expanded from the selected blocks.
(Overlay) `seqused_k` Truncation and bottom-right causal masking) for masked softmax attention. All q-heads within GQA share the same block selection.
Share the same selection.

**Main Use Cases**:
- MiniMax - M3 lightning indexer selects the top-k KV blocks for main sparse attention prefill
- Paged KV cache + block-sparse attention inference service

**Operator Characteristics**:
- Difficulty level: L4 (SparseAttention)
- 9 inputs (q, k, v, k2q, CSR, cu_seqlens, seqused_k, page_table) + 6 attributes
- Paged KV cache, page size equal to sparse block size `blk_kv`
- Output fixed as bfloat16

## 2. Operator Definition

### Formula

$$
S(g,b,i)=\{\text{KV blocks reconstructed from k2q CSR}\}
$$

$$
s_t=\mathrm{softmax\_scale}\cdot q[b,i,h]\cdot k[b,t,g],\quad
t\in S,\ t<\mathrm{seqused\_k}[b],\ t\le i+(\mathrm{seqused\_k}[b]-\mathrm{qlen}_b)
$$

$$
\mathrm{out}[b,i,h]=\mathrm{softmax}(s)\cdot v[b,:,g]
$$

Output 0 without visible tokens

### Implementation Recommendations

1. Merge on the host side `cu_seqlens_q/k` and `seqused_k` Metadata to avoid multiple synchronizations
2. By CSR row pointer `searchsorted` Rebuild the q2k selection block table after expansion and stable sorting
3. Group by batch/kv-head, split queries into blocks, expand selected blocks into token indices before gathering k/v
4. Token-level masks also cover all cases `-1` Fill in, out-of-bounds blocks,`seqused` Truncation and causality
5. Internal fp32 calculations, output bfloat16

## 3. API Specification

### Prototype

```python
msa_sparse_attn_fwd(Tensor q, Tensor k, Tensor v, Tensor k2q_row_ptr, Tensor k2q_q_indices,
                    Tensor cu_seqlens_q, Tensor cu_seqlens_k, Tensor seqused_k, Tensor page_table,
                    int topK, int max_seqlen_q, int max_seqlen_k, int blk_kv, int causal,
                    float softmax_scale) -> Tensor out
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| q | Tensor | Required | varlen query, [total_q, Hq, D] |
| k | Tensor | Required | paged KV cache key, [num_pages, Hkv, blk_kv, D] |
| v | Tensor | Required | paged KV cache value, [num_pages, Hkv, blk_kv, D] |
| k2q_row_ptr | Tensor | Required | k2q CSR row pointers, [Hkv, total_rows+1], int32 |
| k2q_q_indices | Tensor | Required | k2q CSR query indices, [Hkv, total_q*topK], int32, tail -1 |
| cu_seqlens_q | Tensor | Required | q prefix and [B+1], int32 |
| cu_seqlens_k | Tensor | Required | kv prefix and [B+1], int32 |
| seqused_k | Tensor | Required | Effective kv length per request, [B], int32 |
| page_table | Tensor | Required | Page table, [B, max_pages], int32 |
| topK | int | Required | Number of KV blocks selected per query (4/8/16/32) |
| max_seqlen_q | int | Required | Longest query length (shape hint) |
| max_seqlen_k | int | Required | Longest kv length (shape hint) |
| blk_kv | int | Required | Sparse block size (equal to page size) |
| causal | int | Required | Whether to enable bottom-right causality mask (0/1) |
| softmax_scale | float | Required | Softmax scaling factor |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| out | [total_q, Hq, D] | bfloat16 | Sparse attention output |

### Data Types

| Input dtype (q/kv) | Index dtype | Output dtype |
|---------------------|-----------|-----------|
| float16 | int32 | bfloat16 |
| bfloat16 | int32 | bfloat16 |

### Constraints

- `blk_kv` Must be equal to the page size of KV cache`k.shape[2] == blk_kv`
- `cu_seqlens_q[-1] == total_q`;`seqused_k[b] <= cu_seqlens_k[b+1] - cu_seqlens_k[b]`
- CSR Number of lines `total_rows == sum_b ceil(seqused_k[b] / blk_kv)`, with the order being "block number first, batch number second"
- `topK` and `k2q_q_indices.shape[1] == total_q * topK` The output dtype must be consistent with...
- `causal == 1` Align to bottom-right:`t <= i + (seqused_k[b] - qlen_b)`
- Internal fp32 calculations, fixed output bfloat16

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
PyTorch golden reference implementation of MsaSparseAttnFwd.

MiniMax - M3 block-sparse attention forward（prefill）。 k2q CSR Query
Selected KV block, then on the open token of the selected block (and fold seqused cut and bottom-right causal)
Do Masked Softmax Attention.

Formula:
    S(g, b, i) = by k2q CSR Reverted blocks.
    scores[t] = softmax_scale* q[b, i, h], k[b, t, g], t in S and t < seqused_k[b]
               and t< = i+ (seqused_k[b] - qlen_b)
    out[b, i, h] = softmax(scores) @ v[b, :, g]
    Output 0 for lines without visible tokens
"""


def msa_sparse_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2q_row_ptr: torch.Tensor,
    k2q_q_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    seqused_k: torch.Tensor,
    page_table: torch.Tensor,
    topK: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    blk_kv: int,
    causal: int,
    softmax_scale: float,
) -> torch.Tensor:
    """
    MSA block attention forward

    Args:
        q: varlen query [total_q, Hq, D], bf16/fp16
        k: paged KV cache [num_pages, Hkv, blk_kv, D]
        v: paged KV cache [num_pages, Hkv, blk_kv, D]
        k2q_row_ptr: k2q CSR Line pointer [Hkv, total_rows + 1] int32
        k2q_q_indices: k2q CSR query index [Hkv, total_q * topK] int32 The tail. -1 Fill
        cu_seqlens_q: q prefix and [B+1] int32
        cu_seqlens_k: kv prefix and [B+1] int32
        seqused_k: Effective kv length per request [B] int32
        page_table: Table of pages [B, max_pages] int32
        topK: Number of KV blocks per query selected
        max_seqlen_q: Longest query length (shape hint)
        max_seqlen_k: Longest kv length (shape hint)
        blk_kv: Sparse block size (equal to page size)
        causal: Whether to enable bottom-right causality mask (0/1)
        softmax_scale: Softmax scaling factor

    Returns:
        Attention output. [total_q, Hq, D] bf16
    """
    device = q.device
    total_q, Hq, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    B = cu_seqlens_q.numel() - 1
    cu_q = cu_seqlens_q.long()
    topK = int(topK)
    blk_kv = int(blk_kv)
    num_pages = k.shape[0]

    meta = torch.cat([cu_seqlens_q, cu_seqlens_k, seqused_k]).tolist()
    cuq = [int(x) for x in meta[:B + 1]]
    cuk = [int(x) for x in meta[B + 1:2 * B + 2]]
    seqused = [int(x) for x in meta[2 * B + 2:]]

    # ---- 1. CSR Global row -> (batch, block number) Inverse mapping (block number first, batch number second) ----
    kv_lens = [max(0, cuk[b + 1] - cuk[b]) for b in range(B)]
    rows_pb = [(L + blk_kv - 1) // blk_kv for L in kv_lens]
    total_rows = k2q_row_ptr.shape[1] - 1
    max_rows = max(rows_pb) if B > 0 else 0
    row_batch_l, row_block_l = [], []
    for j in range(max_rows):
        for b in range(B):
            if j < rows_pb[b]:
                row_batch_l.append(b)
                row_block_l.append(j)
    if len(row_batch_l) != total_rows:
        # Only effective for inputs that do not meet the CSR contract. For valid inputs, it is a no-op
        while len(row_batch_l) < total_rows:
            row_batch_l.append(0)
            row_block_l.append(0)
        row_batch_l = row_batch_l[:total_rows]
        row_block_l = row_block_l[:total_rows]

    q2k = torch.full((Hkv, total_q, topK), -1, dtype=torch.long, device=device)
    if total_rows > 0:
        row_batch = torch.tensor(row_batch_l, dtype=torch.long, device=device)
        row_block = torch.tensor(row_block_l, dtype=torch.long, device=device)

        # ---- 2. k2q CSR -> q2k [Hkv, total_q, topK] (Semantic restoration of set) ----
        counts = (k2q_row_ptr[:, 1:] - k2q_row_ptr[:, :-1]).long()
        cum = counts.cumsum(dim=1)
        nnz_total = cum[:, -1:]
        T = k2q_q_indices.shape[1]
        pos = torch.arange(T, device=device, dtype=torch.long)
        pos_h = pos.unsqueeze(0).expand(Hkv, T).contiguous()
        rows_h = torch.searchsorted(cum, pos_h, right=True)
        valid = pos_h < nnz_total
        rows_c = rows_h.clamp(min=0, max=total_rows - 1)
        qg = cu_q[row_batch[rows_c]] + k2q_q_indices.long()
        qg = qg.clamp(min=0, max=max(0, total_q - 1))
        jb = row_block[rows_c]
        key = torch.where(valid, qg.float(),
                          torch.full_like(qg, float("inf"), dtype=torch.float32))
        order = torch.argsort(key, dim=1, stable=True)
        qg_s = qg.gather(1, order)
        jb_s = jb.gather(1, order)
        valid_s = valid.gather(1, order)
        is_start = torch.ones(Hkv, T, dtype=torch.bool, device=device)
        is_start[:, 1:] = qg_s[:, 1:] != qg_s[:, :-1]
        first_pos = torch.where(is_start, pos_h, pos_h - pos_h - 1).cummax(dim=1).values
        rank = pos_h - first_pos
        keep = valid_s & (rank < topK)
        h_idx = torch.arange(Hkv, device=device, dtype=torch.long).unsqueeze(1).expand(Hkv, T)
        flat = (h_idx * (total_q * topK) + qg_s * topK + rank)
        flat = flat.clamp(min=0, max=max(0, q2k.numel() - 1))
        q2k.view(-1)[flat[keep]] = jb_s[keep]

    # ---- 3. Block Sparse Attention (Internal calculation of fp32, memory control by query blocks) ----
    out = torch.zeros(total_q, Hq, D, dtype=torch.float32, device=device)
    arange_blk = torch.arange(blk_kv, device=device)
    S_all = topK * blk_kv
    chunk = max(1, (1 << 27) // max(1, Hkv * S_all * D * 4))

    for b in range(B):
        q0 = max(0, min(total_q, int(cuq[b])))
        q1 = max(0, min(total_q, int(cuq[b + 1])))
        qlen = q1 - q0
        if qlen <= 0:
            continue
        L = int(seqused[b]) if b < len(seqused) else 0
        L = min(L, page_table.shape[1] * blk_kv)
        if L <= 0:
            continue
        nblocks = (L + blk_kv - 1) // blk_kv
        pages = page_table[b, :nblocks].long().clamp(min=0, max=num_pages - 1)
        k_bT = k[pages].reshape(nblocks * blk_kv, Hkv, D)[:L].float().permute(1, 0, 2)
        v_bT = v[pages].reshape(nblocks * blk_kv, Hkv, D)[:L].float().permute(1, 0, 2)
        q_pos = torch.arange(qlen, device=device) + (L - qlen)   # Bottom-right alignment
        sel = q2k[:, q0:q1]                                      # [Hkv, qlen, topK]
        q_b = q[q0:q1].float().view(qlen, Hkv, G, D) * softmax_scale

        for c0 in range(0, qlen, chunk):
            c1 = min(c0 + chunk, qlen)
            sel_c = sel[:, c0:c1]
            cq = c1 - c0
            tok4 = sel_c[..., None] * blk_kv + arange_blk          # [Hkv, cq, topK, blk]
            tok_idx = tok4.reshape(Hkv, cq, S_all)
            tok_valid = ((sel_c[..., None] >= 0) & (sel_c[..., None] < nblocks)
                         & (tok4 < L))
            if causal:
                tok_valid &= tok4 <= q_pos[c0:c1].view(1, cq, 1, 1)
            tok_valid = tok_valid.reshape(Hkv, cq, S_all)

            idx = tok_idx.clamp(0, L - 1)
            gidx = idx.reshape(Hkv, -1, 1).expand(-1, -1, D)
            k_g = k_bT.gather(1, gidx).reshape(Hkv, cq, S_all, D)
            v_g = v_bT.gather(1, gidx).reshape(Hkv, cq, S_all, D)
            scores = torch.einsum("qhgd,hqsd->hqgs", q_b[c0:c1], k_g)
            scores = scores.masked_fill(~tok_valid.unsqueeze(2), float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            attn = torch.nan_to_num(attn, nan=0.0)               # Output 0 for lines without visible tokens
            out[q0 + c0:q0 + c1] = torch.einsum(
                "hqgs,hqsd->qhgd", attn, v_g).reshape(cq, Hq, D)

    return out.to(torch.bfloat16)


def get_input(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2q_row_ptr: torch.Tensor,
    k2q_q_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    seqused_k: torch.Tensor,
    page_table: torch.Tensor,
    topK: int = 8,
    max_seqlen_q: int = 1,
    max_seqlen_k: int = 1,
    blk_kv: int = 128,
    causal: int = 1,
    softmax_scale: float = 1.0,
    **kwargs,
):
    """Rebuilds 6 individual structured input (which replaces gold with candidate input, which is more equitable).

    cu_seqlens_q /k、 seqused_k 、 k2q CSR with page_table There is a strict integer relationship.
    Equivalent randomly generated by element. Here you can recreate it by actually sape:
      - total_q is divided into B requests;
      - total_rows for k2q_row_ptr is divided into B requests, seqused_k = number of blocks * blk_kv;
      - Each query takes the premins (visible, topK) from its bottom-right kary;
      - CSR is packaged in line "Stand Number First, Batch Number Seconds", within line by q-liter, tail -1 fill;
      - page_table fills out the page number of the fixed seed after it has been broken.
    q/k/v retained as it stood.

    Returns:
        [q, k, v, k2q_row_ptr, k2q_q_indices, cu_seqlens_q, cu_seqlens_k, seqused_k, page_table]
    """
    total_q, Hq, D = q.shape
    num_pages, Hkv, blk, _ = k.shape
    B = int(cu_seqlens_q.numel()) - 1
    topK = int(topK)
    blk_kv = int(blk_kv)
    total_rows = int(k2q_row_ptr.shape[1]) - 1
    max_pages = int(page_table.shape[1])

    # Split the request length and number of blocks equally
    q_base, q_rem = divmod(total_q, max(B, 1))
    qlens = [q_base + (1 if b < q_rem else 0) for b in range(B)]
    r_base, r_rem = divmod(total_rows, max(B, 1))
    nblk = [r_base + (1 if b < r_rem else 0) for b in range(B)]
    nblk = [min(nb, max_pages) for nb in nblk]
    if sum(nblk) != total_rows:
        nblk = [min(max_pages, total_rows // max(B, 1))] * B
        nblk[0] += total_rows - sum(nblk)

    cuq = [0]
    for length in qlens:
        cuq.append(cuq[-1] + length)
    seqused = [nb * blk_kv for nb in nblk]
    cuk = [0]
    for L in seqused:
        cuk.append(cuk[-1] + L)

    # Select the first several blocks in the bottom-right causal visible blocks for each query (in ascending order)
    q2k = torch.full((Hkv, total_q, topK), -1, dtype=torch.long)
    for b in range(B):
        q0 = cuq[b]
        qlen = qlens[b]
        L = seqused[b]
        nbb = nblk[b]
        for h in range(Hkv):
            for qi in range(qlen):
                visible = min((qi + L - qlen) // blk_kv + 1, nbb)
                if visible <= 0:
                    continue
                take = min(visible, topK)
                q2k[h, q0 + qi, :take] = torch.arange(take, dtype=torch.long)

    # Linearization of rows: block number first, batch number second
    row_of = {}
    r = 0
    for j in range(max(nblk) if nblk else 0):
        for b in range(B):
            if j < nblk[b]:
                row_of[(b, j)] = r
                r += 1

    row_ptr = torch.zeros(Hkv, total_rows + 1, dtype=torch.int32)
    qidx = torch.full((Hkv, total_q * topK), -1, dtype=torch.int32)
    for h in range(Hkv):
        rows_flat, q_flat = [], []
        for b in range(B):
            q0, q1 = cuq[b], cuq[b + 1]
            sel = q2k[h, q0:q1]
            qlen = q1 - q0
            rm = torch.tensor([row_of[(b, j)] for j in range(nblk[b])], dtype=torch.long)
            valid = sel >= 0
            rows_flat.append(rm[sel.clamp(min=0)][valid])
            q_flat.append(torch.arange(qlen).unsqueeze(1).expand(qlen, topK)[valid])
        rows_cat = torch.cat(rows_flat) if rows_flat else torch.zeros(0, dtype=torch.long)
        q_cat = torch.cat(q_flat) if q_flat else torch.zeros(0, dtype=torch.long)
        counts = torch.zeros(total_rows, dtype=torch.long)
        counts.scatter_add_(0, rows_cat, torch.ones_like(rows_cat))
        row_ptr[h, 1:] = counts.cumsum(0).int()
        order = torch.argsort(rows_cat * (total_q + 1) + q_cat, stable=True)
        qidx[h, :rows_cat.numel()] = q_cat[order].int()

    # Page table: Fixed seed shuffled page numbers, allocated sequentially by batch
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(num_pages, generator=g)
    page_tab = torch.zeros(B, max_pages, dtype=torch.int32)
    cursor = 0
    for b in range(B):
        nb = nblk[b]
        page_tab[b, :nb] = perm[cursor:cursor + nb].int()
        cursor += nb

    new_cu_q = torch.tensor(cuq, dtype=cu_seqlens_q.dtype, device=cu_seqlens_q.device)
    new_cu_k = torch.tensor(cuk, dtype=cu_seqlens_k.dtype, device=cu_seqlens_k.device)
    new_seq = torch.tensor(seqused, dtype=seqused_k.dtype, device=seqused_k.device)
    return [q, k, v, row_ptr, qidx, new_cu_q, new_cu_k, new_seq,
            page_tab.to(device=page_table.device)]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

total_q, Hq, Hkv, D = 16, 64, 4, 128
num_pages, blk, topK = 16, 128, 16
q = torch.randn(total_q, Hq, D, dtype=torch.bfloat16)
k = torch.randn(num_pages, Hkv, blk, D, dtype=torch.bfloat16)
v = torch.randn(num_pages, Hkv, blk, D, dtype=torch.bfloat16)
k2q_row_ptr = torch.zeros(Hkv, 17, dtype=torch.int32)
k2q_q_indices = torch.full((Hkv, total_q * topK), -1, dtype=torch.int32)
cu_q = torch.tensor([0, total_q], dtype=torch.int32)
cu_k = torch.tensor([0, 2048], dtype=torch.int32)
seqused = torch.tensor([2048], dtype=torch.int32)
page_table = torch.arange(num_pages, dtype=torch.int32).reshape(1, -1)
out = cann_bench.msa_sparse_attn_fwd(
    q, k, v, k2q_row_ptr, k2q_q_indices, cu_q, cu_k, seqused, page_table,
    topK=topK, max_seqlen_q=total_q, max_seqlen_k=2048, blk_kv=blk, causal=1,
    softmax_scale=D ** -0.5)
```

### Test case coverage

- dtype: float16, bfloat16 (Output always bfloat16)
- Hq / Hkv: 64 / 4, 32 / 2, 64 / 8, 96 / 4, 32 / 8, etc. GQA combinations
- topK: 8 / 16 / 32; B = 1 / 2 / 4; seqused ∈ {1024, 1600, 2048, 4096}
- Alignment and non-alignment query lengths (16 ~ 1712)
