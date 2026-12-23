# BlockSparseAttnBwd Operator API

## 1. Operator Overview

BlockSparseAttnBwd is the attention reverse operator of MIT Han Lab Block-Sparse-Attention (modified based on FlashAttention - 2.4.2)
The forward softmax statistics (`softmax_max` / `softmax_sum`) Compared with the attention output
`attention_in` are provided as saved tensors by the input, with only pure gradient calculations performed in the reverse direction. The input is packaged in varlen format
 (`cu_seqlens_q` / `cu_seqlens_k`The head mask supports three modes: dense, block-sparse, and streaming.

**Main Use Cases**:
- Backpropagation for Sparse Attention Training of Long Sequences
- Requires efficient attention training with streaming (sink + local window) or block-sparse masking

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- 12 tensors input (including 3 forward saved tensors) + 3 attributes
- 3 tensors output (`dq/dk/dv`)
- Support for GQA (`H % HK == 0`), variable-length batches, and bool block masking
- Source case data type is float16 / bfloat16, saved tensors are float32

## 2. Operator Definition

### Formula

Apply a $b$ Each sequence, denoted as $S = \text{softmax\_scale} \cdot Q K^\top$, with head masking
$M_h$(dense / block-sparse / streaming) and causal masking prevent setting certain positions to $-\infty$:

$$
P = \frac{\exp(S - \text{softmax\_max})}{\text{softmax\_sum}}, \qquad
\delta = \operatorname{rowsum}(dY \odot O)
$$

$$
dV = P^\top dY, \qquad dP = dY V^\top, \qquad dS = P \odot (dP - \delta)
$$

$$
dQ = dS\, K \cdot \text{softmax\_scale}, \qquad
dK = dS^\top Q \cdot \text{softmax\_scale}
$$

When GQA, KV heads are expanded according to $G = H / HK$ extension,$dK / dV$ and restored after intra-group summation `[total_k, HK, D]`.

Block masking rules:
- `head_mask_type[h] == 1`: Take `base_blockmask[b, rank]` of $128\times128$ blocks, fully retained/fully masked within blocks;
- `head_mask_type[h] == -1`: For streaming, retain the front `sink` block and the nearest `local` block
   (`exact_streaming=True` Construct element by element according to the official exact semantics);
- `head_mask_type[h] == 0`: Dense, only constrained by causal masking.

### Implementation Recommendations

1. First, `cu_seqlens_q/k` extract the `q/k/v/dout/attention_in`, used with KV header
   expand+reshape for reuse (equivalent to `repeat_interleave`).
2. By `head_mask_type` group construction `[H, sq, sk]` bool `blocked` masking, which is OR with causal masking);
3. `P = exp(S - softmax_max) / softmax_sum`, used for fully masked rows `nan_to_num` Set 0.
4. `delta` Derived from… `attention_in` and `dout` The dot product is summed in D dimensions.
5. Output backcasting `q.dtype`.

## 3. API Specification

### Prototype

```python
cann_bench.block_sparse_attn_bwd(
    q, k, v, cu_seqlens_q, cu_seqlens_k, head_mask_type, streaming_info,
    base_blockmask, dout, softmax_max, softmax_sum, attention_in,
    softmax_scale, is_causal, exact_streaming,
) -> (dq, dk, dv)
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `q` | `[total_q, H, D]` | float16 / bfloat16 | query |
| `k` | `[total_k, HK, D]` | float16 / bfloat16 | key |
| `v` | `[total_k, HK, D]` | float16 / bfloat16 | value |
| `cu_seqlens_q` | `[B+1]` | int32 | Query sequence prefix sum |
| `cu_seqlens_k` | `[B+1]` | int32 | Key sequence prefix sum |
| `head_mask_type` | `[H]` | int32 | 0=dense / 1=blocksparse / -1=streaming |
| `streaming_info` | `[2H]` | int32 | `(sink, local)` Paired repetition |
| `base_blockmask` | `[B, H//3, nrow, ncol]` | bool | Block sparse mask |
| `dout` | `[total_q, H, D]` | float16 / bfloat16 | Output gradient |
| `softmax_max` | `[B, H, max_q]` | float32 | Forward row maximum value (saved) |
| `softmax_sum` | `[B, H, max_q]` | float32 | Forward row normalization factor (saved) |
| `attention_in` | `[total_q, H, D]` | float32 | Forward attention output (saved) |

### Attributes

| Parameter | Type | Description |
|---|---|---|
| `softmax_scale` | float | Scaling factor, usually `1/sqrt(D)` |
| `is_causal` | bool | Whether causal mask |
| `exact_streaming` | bool | Does streaming mask use exact semantics |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `dq` | `[total_q, H, D]` | Same as q | Query gradient |
| `dk` | `[total_k, HK, D]` | Same as k | Key gradient |
| `dv` | `[total_k, HK, D]` | Same as v | Value gradient |

### Data Types

`q/k/v/dout` All are float16 or bfloat16, and the data types of the four are consistent; `softmax_max / softmax_sum /`
attention_in ` is float32; the index tensor is int32, and the block mask is bool.

### Constraints

- `H % HK == 0`.
- `cu_seqlens_q/k` Monotonically increasing, the last element is equal to `total_q/total_k`.
- `head_mask_type` The number of 1 and -1 is equal to `H // 3`, the rest are 0.
- `base_blockmask` of `nrow/ncol` Must be consistent with `ceil(max_q/128)` / `ceil(max_k/128)` Match.
- `exact_streaming=True` Official support only for causal scenarios.

## 4. Accuracy Requirements

Golden is calculated using fp32 throughout, with the output type casted back to the input type; the error between the result and golden must meet the bench requirements.
A unified accuracy threshold is recommended, approximately. $10^{-3}$The relative error of (fp16 / bf16) is used as a reference.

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

import torch

"""
PyTorch golden reference implementation of BlockSparseAttnBwd.

MIT Han Lab Block-Sparse-Attention (based on FlashAttention - 2.4.2 adaptation)
`BlockSparseAttnFunc.backward '. Forward softmax_max/ softmax_sum/ attention_in
As saved tensor prepaid, the reverse calculation is pure gradient only:

    P = exp (S-softmax_max) / softmax_sum (S = scale * QK^T, head mask -info)
    dV = P^T dY
    dP = dY V^T
    delta = rowsum(dY ⊙ O)
    dS = P ⊙ (dP - delta)
    dQ = dS K scale
    dK = dS^T Q scale

The head mask is determined by head_mask_type: 0 =dense, 1 =block sparse (base_blockmask)
-1 = sink/local window of streaming_info. GQA: KV header to extend H / / / HK
Gradient within group to request and restore [total_k, HK, D]. Serial-by-sequence cycle (varlen pack-in), full fp32
Calculates after casting q.dtype.
"""

# The kernel has a fixed block granularity (both block streaming and blocksparse are in the form of 128 × 128 blocks).
BLOCK = 128


def _ceil_div(x, y):
    return (x + y - 1) // y


def _streaming_keep_blocks(sq, sk, causal, device):
    """Block streading public part: returns (jj, mr, valid_row)."""
    nrow, ncol = _ceil_div(sq, BLOCK), _ceil_div(sk, BLOCK)
    ii = torch.arange(nrow, device=device).view(1, nrow, 1)
    jj = torch.arange(ncol, device=device).view(1, 1, ncol)
    if causal:
        start = max((sq - sk) // BLOCK, 0)
        mr = _ceil_div(max(sk - sq, 0), BLOCK) + 1 + (ii - start)
        valid_row = ii >= start
    else:
        mr = torch.full_like(ii, ncol)
        valid_row = torch.ones(1, nrow, 1, dtype=torch.bool, device=device)
    return jj, mr, valid_row


def _build_blocked_all(bs_head_idx, bs_ranks, blk_mask_b,
                       st_head_idx, st_sink, st_local,
                       sq, sk, is_causal, exact_streaming, H, device):
    """Returns the blocked mask of [H, sq, sk]; returns None without any cover."""
    has_bs = bs_head_idx is not None
    has_st = st_head_idx is not None
    if not is_causal and not has_bs and not has_st:
        return None                                    # Fully dense and non-causal: The original implementation also skips this.
    blocked = torch.zeros(H, sq, sk, dtype=torch.bool, device=device)

    if has_bs:
        bm = blk_mask_b[bs_ranks]                      # [nb, nrow, ncol], gather once.
        nb_, nr_, nc_ = bm.shape
        # Expansion of 128 × 128 blocks: Expand+Reshape (consistent with repeat_interleave per element).
        bm = (bm[:, :, None, :, None]
              .expand(nb_, nr_, BLOCK, nc_, BLOCK)
              .reshape(nb_, nr_ * BLOCK, nc_ * BLOCK))
        blocked[bs_head_idx] = ~bm[:, :sq, :sk]

    if has_st:
        if exact_streaming:
            row = torch.arange(sq, device=device).view(1, sq, 1)
            col = torch.arange(sk, device=device).view(1, 1, sk)
            ns = st_head_idx.numel()
            sink = st_sink.view(ns, 1, 1)
            local = st_local.view(ns, 1, 1)
            # Consistent with the official construct_exact_streaming_mask per element.
            blocked_st = torch.logical_or(
                col > torch.minimum(row + sk - sq, torch.full_like(col, sk)),
                torch.logical_and(col < row + sk - sq - (local - 1),
                                  col >= sink))
            blocked[st_head_idx] = blocked_st
        else:
            jj, mr, valid_row = _streaming_keep_blocks(sq, sk, is_causal, device)
            ns = st_head_idx.numel()
            sink = st_sink.view(ns, 1, 1)
            local = st_local.view(ns, 1, 1)
            # Keep = valid_row & (window | sink), for blocked cases, take the opposite.
            ncol = _ceil_div(sk, BLOCK)
            win = (jj >= (mr - local).clamp(min=0)) & (jj < mr.clamp(max=ncol))
            keep_blk = valid_row & (win | (jj < sink))   # [ns, nrow, ncol]
            ns_, nr_, nc_ = keep_blk.shape
            keep_blk = (keep_blk[:, :, None, :, None]
                        .expand(ns_, nr_, BLOCK, nc_, BLOCK)
                        .reshape(ns_, nr_ * BLOCK, nc_ * BLOCK))
            blocked[st_head_idx] = ~keep_blk[:, :sq, :sk]

    if is_causal:
        row = torch.arange(sq, device=device).view(1, sq, 1)
        col = torch.arange(sk, device=device).view(1, 1, sk)
        blocked |= col > row + (sk - sq)               # The original implementation's dual of keep & causal_keep.
    return blocked


def block_sparse_attn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    head_mask_type: torch.Tensor,
    streaming_info: torch.Tensor,
    base_blockmask: torch.Tensor,
    dout: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    attention_in: torch.Tensor,
    softmax_scale: float = None,
    is_causal: bool = False,
    exact_streaming: bool = False,
) -> tuple:
    """
    BlockSparseAttnBwd Reverse (varlen pack input)

    Args:
        q: query [total_q, H, D]
        k: key [total_k, HK, D]，H % HK == 0
        v: value [total_k, HK, D]
        cu_seqlens_q: query Sequence Prefixes [B+1] int32
        cu_seqlens_k: Key Prefixes [B+1] int32
        head_mask_type: [H] int32，0=dense / 1=blocksparse / -1=streaming
        streaming_info: [2H] int32,(sink, local)
        base_blockmask: Speculate Mask [B, H//3, nrow, ncol] bool
        dout: Output gradient [total_q, H, D]
        softmax_max: Maximum value in front of line [B, H, max_q] fp32 （saved tensor）
        softmax_sum: A path-to-line homogenization factor [B, H, max_q] fp32 （saved tensor）
        attention_in: Go ahead and output. [total_q, H, D] fp32 （saved tensor）
        softmax_scale: Scale factor, None for D**-0.5
        is_causal: Whether causal mask
        exact_streaming: Whether streading mask is exact semantic

    Returns:
        (dq, dk, dv), Shape corresponds to q/ k / v (q.dtype)
    """
    total_q, H, D = q.shape
    total_k, HK, _ = k.shape
    B = cu_seqlens_q.shape[0] - 1
    dtype = q.dtype
    G = H // HK
    scale = softmax_scale if softmax_scale is not None else D ** -0.5

    # Internally unified to fp32 (source implementation standard); compatible with the fp64 golden precision of the evaluator.
    # Two paths: bf16 / fp16 native precision. The output is cast back to the original q type.
    q = q.float()
    k = k.float()
    v = v.float()
    dout = dout.float()
    softmax_max = softmax_max.float()
    softmax_sum = softmax_sum.float()
    attention_in = attention_in.float()

    dq = torch.zeros(total_q, H, D, dtype=torch.float32, device=q.device)
    dk = torch.zeros(total_k, HK, D, dtype=torch.float32, device=q.device)
    dv = torch.zeros(total_k, HK, D, dtype=torch.float32, device=q.device)

    # Metadata are retrieved synchronously at once (int32 small vectors concatenated and then tolist once).
    meta = torch.cat([cu_seqlens_q, cu_seqlens_k,
                      head_mask_type, streaming_info]).tolist()
    cuq = meta[:B + 1]
    cuk = meta[B + 1:2 * B + 2]
    hmt = meta[2 * B + 2:2 * B + 2 + H]
    si = meta[2 * B + 2 + H:]

    # Header indices (constructed on the host side and sent once).
    bs_head_l = [i for i, t in enumerate(hmt) if t == 1]
    st_head_l = [i for i, t in enumerate(hmt) if t == -1]
    bs_head_idx = torch.tensor(bs_head_l, device=q.device) if bs_head_l else None
    st_head_idx = torch.tensor(st_head_l, device=q.device) if st_head_l else None
    bs_ranks = torch.arange(len(bs_head_l), device=q.device) if bs_head_l else None
    st_sink = torch.tensor([si[2 * i] for i in st_head_l],
                           device=q.device) if st_head_l else None
    st_local = torch.tensor([si[2 * i + 1] for i in st_head_l],
                            device=q.device) if st_head_l else None

    for b in range(B):
        qs, qe = cuq[b], cuq[b + 1]
        ks, ke = cuk[b], cuk[b + 1]
        sq, sk = qe - qs, ke - ks
        q_b = q[qs:qe].float()                               # [sq, H, D]
        # GQA header reuse: Expand+Reshape (consistent with repeat_interleave (G, dim=1) per element).
        k_b = (k[ks:ke].float()[:, :, None, :]
               .expand(sk, HK, G, D).reshape(sk, H, D))      # [sk, H, D]
        v_b = (v[ks:ke].float()[:, :, None, :]
               .expand(sk, HK, G, D).reshape(sk, H, D))      # [sk, H, D]
        dy_b = dout[qs:qe].float()                           # [sq, H, D]
        o_b = attention_in[qs:qe].float()                    # Forward output, pre-given.

        S = torch.einsum('t h d, s h d -> h t s', q_b * scale, k_b)
        blocked = _build_blocked_all(
            bs_head_idx, bs_ranks,
            base_blockmask[b] if bs_head_idx is not None else None,
            st_head_idx, st_sink, st_local,
            sq, sk, is_causal, exact_streaming, H, q.device)
        if blocked is not None:
            S.masked_fill_(blocked, float('-inf'))
        m = softmax_max[b, :, :sq].unsqueeze(-1)               # [H, sq, 1] pre-given.
        l = softmax_sum[b, :, :sq].unsqueeze(-1)               # [H, sq, 1] pre-given.
        P = torch.exp(S - m) / l
        P = torch.nan_to_num(P, nan=0.0)                       # For masked rows, P = 0.
        delta = (dy_b * o_b).sum(dim=-1).transpose(0, 1).unsqueeze(-1)  # rowsum(o⊙dY) [H,sq,1]
        dP = torch.einsum('t h d, s h d -> h t s', dy_b, v_b)
        dS = P * (dP - delta)
        dv_full = torch.einsum('h t s, t h d -> s h d', P, dy_b)          # dV = Pᵀ·dY
        dq_b = torch.einsum('h t s, s h d -> t h d', dS, k_b) * scale     # dQ = dS·K·scale
        dk_full = torch.einsum('h t s, t h d -> s h d', dS, q_b) * scale  # dK = dSᵀ·Q·scale

        dq[qs:qe] = dq_b
        dk[ks:ke] = dk_full.view(sk, HK, G, D).sum(dim=2)
        dv[ks:ke] = dv_full.view(sk, HK, G, D).sum(dim=2)

    return dq.to(dtype), dk.to(dtype), dv.to(dtype)


def _gen_base_blockmask(Bsz, nblk, nrow, ncol, sparsity, causal, device):
    """Reconstruct the block mask (fixed seed) according to the line-by-line logic of the official generate_base_sparsity_mask."""
    gen = torch.Generator()
    gen.manual_seed(56)
    bm = torch.zeros(Bsz, nblk, nrow, ncol, dtype=torch.bool)
    for b in range(Bsz):
        for h in range(nblk):
            if sparsity != 0.0 and sparsity != 1.0:
                for i in range(nrow):
                    idx = nrow - i - 1
                    avail = max(0, ncol - i) if causal else ncol
                    num_one = max(1, int(sparsity * avail))
                    if avail > 0:
                        bm[b, h, idx, torch.randperm(avail, generator=gen)[:num_one]] = True
            elif sparsity == 1.0:
                bm[b, h] = True
    return bm.to(device)


def _forward_saved(q, k, v, cu_seqlens_q, cu_seqlens_k, head_mask_type,
                   streaming_info, base_blockmask, softmax_scale, is_causal,
                   exact_streaming):
    """Rebuild with leaves to saved tensor(softmax_max / softmax_sum / attention_in ）。

    get_input_groups; calculated fp32.
    """
    total_q, H, D = q.shape
    total_k, HK, _ = k.shape
    B = cu_seqlens_q.shape[0] - 1
    G = H // HK
    sc = softmax_scale if softmax_scale is not None else D ** -0.5

    cuq = cu_seqlens_q.tolist()
    cuk = cu_seqlens_k.tolist()
    hmt_l = head_mask_type.tolist()
    max_q = max(cuq[i + 1] - cuq[i] for i in range(B))
    max_k = max(cuk[i + 1] - cuk[i] for i in range(B))

    is_bs = torch.tensor([t == 1 for t in hmt_l], device=q.device)
    is_st = torch.tensor([t == -1 for t in hmt_l], device=q.device)
    bs_head_idx = is_bs.nonzero(as_tuple=True)[0]
    st_head_idx = is_st.nonzero(as_tuple=True)[0]
    bs_ranks = (is_bs.cumsum(0) - 1)[bs_head_idx] if bs_head_idx.numel() else None
    st_sink = streaming_info[2 * st_head_idx] if st_head_idx.numel() else None
    st_local = streaming_info[2 * st_head_idx + 1] if st_head_idx.numel() else None
    bs_head_idx = bs_head_idx if bs_head_idx.numel() else None
    st_head_idx = st_head_idx if st_head_idx.numel() else None

    softmax_max = torch.zeros(B, H, max_q, dtype=torch.float32, device=q.device)
    softmax_sum = torch.ones(B, H, max_q, dtype=torch.float32, device=q.device)
    attention_in = torch.zeros(total_q, H, D, dtype=torch.float32, device=q.device)

    for b in range(B):
        qs, qe = cuq[b], cuq[b + 1]
        ks, ke = cuk[b], cuk[b + 1]
        sq, sk = qe - qs, ke - ks
        q_b = q[qs:qe].float()
        k_b = k[ks:ke].float().repeat_interleave(G, dim=1)
        v_b = v[ks:ke].float().repeat_interleave(G, dim=1)
        S = torch.einsum('t h d, s h d -> h t s', q_b * sc, k_b)
        blocked = _build_blocked_all(
            bs_head_idx, bs_ranks,
            base_blockmask[b] if bs_head_idx is not None else None,
            st_head_idx, st_sink, st_local,
            sq, sk, is_causal, exact_streaming, H, q.device)
        if blocked is not None:
            S.masked_fill_(blocked, float('-inf'))
        m = S.amax(dim=-1)                          # [H, sq]
        p = torch.nan_to_num(torch.exp(S - m.unsqueeze(-1)), nan=0.0)
        l = p.sum(dim=-1)                           # [H, sq], full mask behavior is 0
        P = torch.nan_to_num(p / l.unsqueeze(-1), nan=0.0)
        row_empty = (l == 0)
        m = torch.where(row_empty, torch.zeros_like(m), m)
        l = torch.where(row_empty, torch.ones_like(l), l)
        softmax_max[b, :, :sq] = m
        softmax_sum[b, :, :sq] = l
        attention_in[qs:qe] = torch.einsum('h t s, s h d -> t h d', P, v_b)
    return softmax_max, softmax_sum, attention_in


def get_input(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    head_mask_type: torch.Tensor,
    streaming_info: torch.Tensor,
    base_blockmask: torch.Tensor,
    dout: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    attention_in: torch.Tensor,
    softmax_scale: float = None,
    is_causal: bool = False,
    exact_streaming: bool = False,
    q_lens=None,
    k_lens=None,
    hk=None,
    sparsity: float = 0.5,
    sink: int = 1,
    local: int = 1,
    **kwargs,
) -> list:
    """Rebuilds structured input to satisfy the arithmetical contract (replaces gold and candidate input, more fairly).

    The single value_range cannot express the following constraints, and the unity here is rebuilt:
      1. cu_seqlens_q/k shall be a single-tone prefix and end element equal to total_q/ total_k;
      2. head_mask_type shall be 0 / 1 / -1, and the number of 1 and -1 shall be equal to base_blockmask
         nblk w (H/// 3) is consistent;
      3. streaming_info shall be (sink, local) in pairs;
      [B, H//3, nrow, ncol] of 4. base_blockmask shall be divided into blocks 128 x 128;
      5. softmax_max / softmax_sum / attention_in must be the result of a positive forward q/k/v.

    Returns:
        12 sizes in the same order as the gold signature.
    """
    device = q.device
    total_q, H, D = q.shape
    total_k, HK, _ = k.shape
    B = int(cu_seqlens_q.numel()) - 1
    scale = softmax_scale if softmax_scale is not None else D ** -0.5

    # For 1) cu_seqlens: Prefer q_lens / k_lens from the source case; otherwise, divide equally.
    def _lens(value, total, batch):
        if value is not None:
            lens = [int(x) for x in (value.tolist() if isinstance(value, torch.Tensor) else value)]
            if len(lens) == batch and sum(lens) == total:
                return lens
        base = total // batch
        rem = total % batch
        return [base + (1 if b < rem else 0) for b in range(batch)]

    q_lens_l = _lens(q_lens, total_q, B)
    k_lens_l = _lens(k_lens, total_k, B)
    cuq = [0]
    for length in q_lens_l:
        cuq.append(cuq[-1] + length)
    cuk = [0]
    for length in k_lens_l:
        cuk.append(cuk[-1] + length)
    new_cuq = torch.tensor(cuq, dtype=torch.int32, device=device)
    new_cuk = torch.tensor(cuk, dtype=torch.int32, device=device)

    # 2) head_mask_type / streaming_info
    ns, nb = H // 3, H // 3
    new_hmt = torch.tensor([0] * (H - ns - nb) + [1] * nb + [-1] * ns,
                           dtype=torch.int32, device=device)
    new_si = torch.tensor([int(sink), int(local)] * H, dtype=torch.int32, device=device)

    # For 4) base_blockmask (matching the block division).
    nrow = (max(q_lens_l) + BLOCK - 1) // BLOCK
    ncol = (max(k_lens_l) + BLOCK - 1) // BLOCK
    new_bm = _gen_base_blockmask(B, nb, nrow, ncol, float(sparsity), bool(is_causal), device)

    # 5) Forward saved tensor
    new_smax, new_smin, new_attn = _forward_saved(
        q, k, v, new_cuq, new_cuk, new_hmt, new_si, new_bm,
        scale, bool(is_causal), bool(exact_streaming))

    return [q, k, v, new_cuq, new_cuk, new_hmt, new_si, new_bm, dout,
            new_smax, new_smin, new_attn]
```

## 6. Additional Information

### Sample generation prompt

`cases.yaml` of `attrs` Additional carry `q_lens / k_lens / hk / sparsity / sink / local`
Six fields. They are only used for `get_input` Hook reconstruction is valid `cu_seqlens_q/k`,`head_mask_type`,
`streaming_info` and `base_blockmask`(Redundant with these tensor input information), not belonging to operator ABI,
The operator implementation does not need to consume these attributes.

### Examples

```python
import torch
import cann_bench

B, H, HK, D = 1, 20, 5, 64
total_q, total_k = 121, 175
q = torch.randn(total_q, H, D, dtype=torch.bfloat16, device="npu")
k = torch.randn(total_k, HK, D, dtype=torch.bfloat16, device="npu")
v = torch.randn(total_k, HK, D, dtype=torch.bfloat16, device="npu")
dout = torch.randn(total_q, H, D, dtype=torch.bfloat16, device="npu")
cuq = torch.tensor([0, total_q], dtype=torch.int32, device="npu")
cuk = torch.tensor([0, total_k], dtype=torch.int32, device="npu")
hmt = torch.tensor([0] * 8 + [1] * 6 + [-1] * 6, dtype=torch.int32, device="npu")
si = torch.tensor([1, 4] * H, dtype=torch.int32, device="npu")
bm = torch.zeros(B, H // 3, 1, 2, dtype=torch.bool, device="npu")
smax = torch.zeros(B, H, total_q, dtype=torch.float32, device="npu")
smin = torch.ones(B, H, total_q, dtype=torch.float32, device="npu")
attn = torch.zeros(total_q, H, D, dtype=torch.float32, device="npu")

dq, dk, dv = cann_bench.block_sparse_attn_bwd(
    q, k, v, cuq, cuk, hmt, si, bm, dout, smax, smin, attn,
    0.125, True, False,
)
# dq: [121, 20, 64], dk/dv: [175, 5, 64], bfloat16
```
