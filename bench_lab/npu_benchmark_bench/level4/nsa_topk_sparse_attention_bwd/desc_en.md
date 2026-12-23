# NsaTopkSparseAttentionBwd Operator API

## 1. Operator Overview

NsaTopkSparseAttentionBwd is the reverse operator for DeepSeek Native Sparse Attention (NSA), and TopK selects blocks for attention.
The forward process is performed only for each query position. `topk_idx` Select the KV blocks that are causally visible (`j <= i`Perform log2 domain operation on the key
Use softmax; consume the attention output saved from the forward pass in reverse. `o` and **Using log2 as the base, the sparse probability is reconstructed, and the query/key/value gradients are calculated.**of `lse`Reconstruct the sparse probability and calculate it.
Gradient of query / key / value.

**Main Use Cases**:
- For large context models (DeepSeek series), the NSA sparse attention training reverse is required.
- This training scenario requires reducing the attention computation volume for long sequences by selecting top-k blocks.

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- The required tensor inputs for 8 () and varlen variable-length batches are provided.`q/k/v/topk_idx/cu_seqlens/o/lse/do`) + 3 attributes
- 3 tensors output (`dq/dk/dv`)
- Support for GQA (`Hq % Hk == 0`) and varlen variable-length batch.
- The source implementation case is float32 (fp16/bf16 under the kernel). `ds.to(q.dtype)` The reduction in accuracy error exceeds the validation threshold,
  therefore the task proto only declares float32).

## 2. Operator Definition

### Formula

The allowed set is recorded. $S(i) = \{ j \mid j /\!\!/ \text{block\_size} \in \text{topk\_idx}[h, i] \} \cap \{ j \le i \}$,
$\mathrm{log2e} = 1.44269504$, then

$$
p[i,j] = \exp_2\!\left(\mathbf{q}_i \cdot \mathbf{k}_j \cdot \text{sm\_scale} \cdot \log_2 e - \text{lse}[i]\right), \quad j \in S(i)
$$

$$
\mathbf{dv}_j = \sum_i p[i,j]\, \mathbf{do}_i, \qquad
\mathbf{dp}[i,j] = \mathbf{do}_i \cdot \mathbf{v}_j, \qquad
\delta_i = \sum_d \mathbf{o}_{i,d}\, \mathbf{do}_{i,d}
$$

$$
\mathbf{ds}[i,j] = p[i,j]\, (\mathbf{dp}[i,j] - \delta_i)
$$

$$
\mathbf{dq}_i = \text{sm\_scale} \sum_j \mathbf{ds}[i,j]\, \mathbf{k}_j, \qquad
\mathbf{dk}_j = \text{sm\_scale} \sum_i \mathbf{ds}[i,j]\, \mathbf{q}_i
$$

where $j \notin S(i)$ when $p[i,j] = 0$This is the same set of formulas as the kernel. `backward_dq` / `backward_dkdv`
The forward saved tensor is provided by the input, and the forward process is not recalculated on both sides.`o` and `lse` It is provided by the input as a forward-saved tensor, and the forward process is not rerun on both sides.

### Implementation Recommendations

1. First, `topk_idx`(-1 is considered as padding) is scattered to the boolean block table. `[B, Hk, Lq, blocks+1]` After discarding the sentinel columns, it is expanded into the block mask.
   Discard the sentinel column, then proceed as follows. `block_size` Expand into... `[B, Hk, Lq, Lk]` The block mask is then intersected with the causal mask to obtain the allowed set.
   `i >= j` Multiply to obtain the allowed set.
2. Equal-length batches () can be directly reshaped.`total_len == B * max_seqlen`It can be directly reshaped according to... `[B, Lq, Hk, G, D]`
   Organization; variable-length batch processing `cu_seqlens` Gather/scatter write-back, discard out-of-bounds rows with sentinel columns.
3. `p = exp2(qk * sm_scale * log2e - lse)`Do not replace with natural softmax.
4. `delta` Use forward output. `o` and `do` Dot product per element in `D` Dimension summation to obtain the result.
5. Output dtype is cast back to `q/k/v` The dtype of the data.

## 3. API Specification

### Prototype

```python
cann_bench.nsa_topk_sparse_attention_bwd(
    q, k, v, topk_idx, cu_seqlens, o, lse, do,
    block_size, max_seqlen, sm_scale,
) -> (dq, dk, dv)
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `q` | `[total_len, Hq, D]` | float32 | varlen concatenated query |
| `k` | `[total_len, Hk, D]` | float32 | varlen concatenated key |
| `v` | `[total_len, Hk, D]` | float32 | varlen concatenated value |
| `topk_idx` | `[Hk, total_len, topk]` | int32 | For each query, select the KV block number; -1 indicates padding. |
| `cu_seqlens` | `[B+1]` | int32 | Sequence prefix sum, last element equals `total_len` |
| `o` | `[total_len, Hq, D]` | float32 | Forward attention output (saved tensor) |
| `lse` | `[Hq, total_len]` | float32 | Forward logsumexp (base log2) |
| `do` | `[total_len, Hq, D]` | float32 | Upstream output gradient |

### Attributes

| Parameter | Type | Description |
|---|---|---|
| `block_size` | int | Block size of KV (32 / 64 / 128 / 256) |
| `max_seqlen` | int | Maximum sequence length within the batch (varlen shape hint) |
| `sm_scale` | float | Softmax scaling factor, usually `1/sqrt(D)` |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `dq` | `[total_len, Hq, D]` | float32 | Query gradient |
| `dk` | `[total_len, Hk, D]` | float32 | Key gradient |
| `dv` | `[total_len, Hk, D]` | float32 | Value gradient |

### Data Types

float32 is uniformly used for this task;`topk_idx` / `cu_seqlens` For int32, output has the same dtype as input.

### Constraints

- `Hq % Hk == 0`Shared among query heads in the same group `topk_idx`.
- `cu_seqlens` Must be monotonically increasing, and `cu_seqlens[-1] == total_len`.
- `topk_idx` Block number must fall within `[0, ceil(max_seqlen/block_size))` Range; -1 is padding.
  Each query selects at least one causal visible block (block 0) to ensure the softmax denominator is non-empty.
- `lse` It must be based on log2 (consistent with the kernel's forward dimension).

## 4. Accuracy Requirements

Golden calculation uses fp32 throughout; the error between the result and golden must meet the unified accuracy threshold of bench.
It is recommended to use $10^{-5}$ Relative error serves as a reference.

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
PyTorch golden reference implementation of NsaTopkSparseAttentionBwd.

DeepSeek Native Sparse Attention TopK block attention backwards. Forward to each query position
Only topk_idx Selected KV key on block and cause and effect (j < = i) log2 Domain softmax;
Reverse consumption to save o (regard output) and lse (** log2)** logsumext:

    S(i)     = { j | j // block_size ∈ topk_idx[h, i] } ∩ { j <= i }
    p[i, j] = exp2 (q_i · k_j * sm_scale * log2 (e) - lse[i] (j ∈ S(i), otherwise 0)
    dv[j]    = sum_i p[i, j] * do[i]
    dp[i, j] = do[i] · v[j]
    delta[i] = sum_d o[i, d] * do[i, d]
    ds[i, j] = p[i, j] * (dp[i, j] - delta[i])
    dq[i]    = sm_scale * sum_j ds[i, j] * k[j]
    dk[j]    = sm_scale * sum_i ds[i, j] * q[i]

o With lse as forward to saved tensor provided by input, gold is not recalculated. The whole fp32 calculation,
Output Castback Enter dtype. Long batch (total_len = = B*max_seqlen) is directly reshape; long batch press
cu_seqlens by serial load/ scatter
"""

_LOG2E = 1.44269504


def nsa_topk_sparse_attention_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_idx: torch.Tensor,
    cu_seqlens: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    block_size: int,
    max_seqlen: int,
    sm_scale: float,
) -> tuple:
    """
    NSA TopK Diverse attention reverses

    Args:
        q: varlen's query [total_len, Hq, D]
        k: varlen's varlen-composed key [total_len, Hk, D]
        v: Value [total_len, Hk, D] for varlen
        topk_idx: KV block number [Hk, total_len, topk] for -1
        cu_seqlens: Sequence prefixes and [B + 1] int32
        o: [total_len, Hq, D]
        lse: Forward saved logsumexp [Hq, total_len] (based on log2)
        do: Upstream output gradient[total_len, Hq, D]
        block_size: KV block size
        max_seqlen: Maximum sequence length within a batch
        sm_scale: Softmax scaling factor

    Returns:
        (dq, dk, dv) Shape corresponds to q / k / v
    """
    device = q.device
    total, hq, dim = q.shape
    hk = k.shape[1]
    group = hq // hk
    batch = cu_seqlens.shape[0] - 1
    rows = int(max_seqlen)
    topk = topk_idx.shape[-1]

    # Internally unified to fp32 (source implementation standard); compatible with the fp64 golden precision of the evaluator.
    # Two paths for bf16/fp16 native accuracy. Output is cast back to the original input dtype.
    q_dtype, k_dtype, v_dtype = q.dtype, k.dtype, v.dtype
    q = q.float()
    k = k.float()
    v = v.float()
    o = o.float()
    lse = lse.float()
    do = do.float()

    def allowed_mask(sel_idx, device):
        # Selective Blocking + Causal Relationship → [B, Hk, Lq, Lk] Boolean Allowance Set (-1 discarded after falling into the sentinel column)
        blocks = (rows + block_size - 1) // block_size
        idx = torch.where(sel_idx < 0, torch.full_like(sel_idx, blocks), sel_idx)
        idx = idx.permute(1, 0, 2, 3).to(torch.int64)
        sel = torch.zeros(batch, hk, rows, blocks + 1, device=device, dtype=torch.bool)
        sel.scatter_(-1, idx, True)
        blk_of = torch.arange(blocks, device=device).reshape(blocks, 1)
        blk_of = blk_of.expand(blocks, block_size).reshape(-1)[:rows]
        block_mask = torch.index_select(sel[..., :blocks], -1, blk_of)
        span = torch.arange(rows, device=device)
        return block_mask & (span.reshape(rows, 1) >= span.reshape(1, rows)).reshape(1, 1, rows, rows)

    uniform = total == batch * rows
    if uniform:
        # Equal-length Batch: sum(len) == B * max_seqlen and each len <= max_seqlen ⇒ Each batch has equal lengths
        gidx = None
        q_pad = q.to(torch.float32).reshape(batch, rows, hk, group, dim)
        k_pad = k.to(torch.float32).reshape(batch, rows, hk, dim)
        v_pad = v.to(torch.float32).reshape(batch, rows, hk, dim)
        o_pad = o.to(torch.float32).reshape(batch, rows, hk, group, dim)
        do_pad = do.to(torch.float32).reshape(batch, rows, hk, group, dim)
        sel_idx = topk_idx.reshape(hk, batch, rows, topk)
        lse_pad = lse.reshape(hq, batch, rows).permute(1, 0, 2).reshape(batch, hk, group, rows)
        valid = None
    else:
        pos = torch.arange(rows, device=device, dtype=torch.int32)
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        valid = pos.reshape(1, rows) < lengths.reshape(batch, 1)
        gidx = (cu_seqlens[:-1].reshape(batch, 1) + pos.reshape(1, rows))
        gidx = gidx.reshape(-1).clamp(max=total - 1).to(torch.int64)
        q_pad = torch.index_select(q, 0, gidx).to(torch.float32).reshape(batch, rows, hk, group, dim)
        k_pad = torch.index_select(k, 0, gidx).to(torch.float32).reshape(batch, rows, hk, dim)
        v_pad = torch.index_select(v, 0, gidx).to(torch.float32).reshape(batch, rows, hk, dim)
        o_pad = torch.index_select(o, 0, gidx).to(torch.float32).reshape(batch, rows, hk, group, dim)
        do_pad = torch.index_select(do, 0, gidx).to(torch.float32).reshape(batch, rows, hk, group, dim)
        sel_idx = torch.index_select(topk_idx, 1, gidx).reshape(hk, batch, rows, topk)
        lse_pad = torch.index_select(lse, 1, gidx).reshape(hq, batch, rows)
        lse_pad = lse_pad.permute(1, 0, 2).reshape(batch, hk, group, rows)
        do_pad = do_pad * valid.reshape(batch, rows, 1, 1, 1)

    keep = allowed_mask(sel_idx, device)
    if valid is not None:
        keep = keep & valid.reshape(batch, 1, 1, rows)
    keep = keep.reshape(batch, hk, 1, rows, rows)

    # p = exp2 (qk * sm_scale * log2e - lse), same set of log2 metrics as kernel forward/backward
    scores = torch.einsum("bqhgd,bkhd->bhgqk", q_pad, k_pad) * (sm_scale * _LOG2E)
    probs = torch.exp2(scores - lse_pad[..., None])
    probs = probs * keep

    delta = (o_pad * do_pad).sum(-1).permute(0, 2, 3, 1)                     # [B,Hk,g,Lq]
    grad_p = torch.einsum("bqhgd,bkhd->bhgqk", do_pad, v_pad)
    grad_s = probs * (grad_p - delta[..., None])

    grad_q = torch.einsum("bhgqk,bkhd->bqhgd", grad_s, k_pad) * sm_scale
    grad_k = torch.einsum("bhgqk,bqhgd->bkhd", grad_s, q_pad) * sm_scale
    grad_v = torch.einsum("bhgqk,bqhgd->bkhd", probs, do_pad)

    grad_q = grad_q.reshape(batch * rows, hq, dim)
    grad_k = grad_k.reshape(batch * rows, hk, dim)
    grad_v = grad_v.reshape(batch * rows, hk, dim)
    if uniform:
        return grad_q.to(q_dtype), grad_k.to(k_dtype), grad_v.to(v_dtype)

    flat_idx = torch.where(valid.reshape(-1), gidx, torch.full_like(gidx, total))
    out = []
    for grad, heads, width, ref in ((grad_q, hq, dim, q_dtype), (grad_k, hk, dim, k_dtype), (grad_v, hk, dim, v_dtype)):
        buf = torch.zeros(total + 1, heads, width, device=device, dtype=torch.float32)
        buf.index_copy_(0, flat_idx, grad)
        out.append(buf[:total].to(ref))
    return out[0], out[1], out[2]


def _build_topk_idx(lengths, hk, topk, block_size, seed):
    """Re-establish legitimacy by the upstream test block rule topk_idx (Each query at least selected blocks) 0 ）。

    The rules are consistent with the source get_input_groups: each query randomly selects the topk in its cause-and-effect visible block.
    Sorts in ascending order and replaces the smallest mandatory with a block 0, which is marked by -1, which exceeds the range of cause and effect.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    chunks = []
    for length in lengths:
        nblk = (length + block_size - 1) // block_size
        local = torch.arange(length).reshape(1, length, 1)
        score = torch.rand(hk, length, nblk, generator=generator)
        take = min(topk, nblk)
        idx = score.topk(take, dim=-1).indices.to(torch.int32)
        idx, _ = torch.sort(idx, dim=-1)
        if take < topk:
            pad = torch.full((hk, length, topk - take), nblk, dtype=torch.int32)
            idx = torch.cat([idx, pad], dim=-1)
        idx[:, :, 0] = 0
        idx = torch.where(idx > (local // block_size).to(torch.int32),
                          torch.full_like(idx, -1), idx)
        chunks.append(idx)
    return torch.cat(chunks, dim=1).contiguous()


def _saved_forward(q, k, v, topk_idx, block_size, lengths, sm_scale):
    """Forward saved tensor (o / lse) for certainty reconstruction, calibrated to source get_input_groups.

    Isse based on log2: scores first times sm_scale* log2 (e), logsumextp after natural bottom
    Again. log2 (e) Return (o: q.dtype [total, Hq, D], lse: fp32 [Hq, total])。
    """
    device = q.device
    total, hq, dim = q.shape
    hk = k.shape[1]
    group = hq // hk
    rows = max(lengths)
    batch = len(lengths)
    starts = [0]
    for length in lengths[:-1]:
        starts.append(starts[-1] + length)
    pos = torch.arange(rows, device=device)
    valid = pos.reshape(1, rows) < torch.tensor(lengths, device=device).reshape(batch, 1)
    gidx = (torch.tensor(starts, device=device).reshape(batch, 1) + pos.reshape(1, rows))
    gidx = gidx.reshape(-1).clamp(max=total - 1)

    q_pad = q[gidx].to(torch.float32).reshape(batch, rows, hk, group, dim)
    k_pad = k[gidx].to(torch.float32).reshape(batch, rows, hk, dim)
    v_pad = v[gidx].to(torch.float32).reshape(batch, rows, hk, dim)
    sel_idx = topk_idx[:, gidx].reshape(hk, batch, rows, topk_idx.shape[-1])
    blocks = (rows + block_size - 1) // block_size
    idx = torch.where(sel_idx < 0, torch.full_like(sel_idx, blocks), sel_idx)
    idx = idx.permute(1, 0, 2, 3).to(torch.int64)
    sel = torch.zeros(batch, hk, rows, blocks + 1, dtype=torch.bool, device=device)
    sel.scatter_(-1, idx, True)
    blk_of = torch.arange(blocks, device=device).reshape(blocks, 1).expand(blocks, block_size).reshape(-1)[:rows]
    keep = torch.index_select(sel[..., :blocks], -1, blk_of)
    keep = keep & (pos.reshape(rows, 1) >= pos.reshape(1, rows)).reshape(1, 1, rows, rows)
    keep = keep & valid.reshape(batch, 1, 1, rows)
    keep = keep.reshape(batch, hk, 1, rows, rows)

    scores = torch.einsum("bqhgd,bkhd->bhgqk", q_pad, k_pad) * (sm_scale * _LOG2E)
    scores = scores.masked_fill(~keep, float("-inf"))
    lse_pad = torch.logsumexp(scores * math.log(2.0), dim=-1) * _LOG2E     # [B,Hk,g,Lq]
    probs = torch.exp2(scores - lse_pad[..., None])
    out = torch.einsum("bhgqk,bkhd->bqhgd", probs, v_pad).reshape(batch * rows, hq, dim)

    o_flat = torch.zeros(total + 1, hq, dim, dtype=torch.float32, device=device)
    flat_idx = torch.where(valid.reshape(-1), gidx, torch.full_like(gidx, total))
    o_flat.index_copy_(0, flat_idx, out)
    lse_flat = torch.zeros(hq, total + 1, dtype=torch.float32, device=device)
    lse_flat.index_copy_(1, flat_idx, lse_pad.reshape(batch, hq, rows).permute(1, 0, 2).reshape(hq, -1))
    return o_flat[:total].to(q.dtype), lse_flat[:, :total].contiguous()


def get_input(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_idx: torch.Tensor,
    cu_seqlens: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    block_size: int = 64,
    max_seqlen: int = 1,
    sm_scale: float = 1.0,
    **kwargs,
) -> list:
    """Rebuilds structured input to satisfy this algorithm (replaces gold with candidate input, more equitable).

    Single-spaced value_range cannot express three contracts:
      1. cu_seqlens shall be single-tangled prefix and cu_seqlens[-1] = total_len;
      Each block number of 2. topk_idx shall be placed in [0, ceil(len/ block_size) and each Qury
         Select at least one cause-and-effect visible block (ensure that the softmax denominator is not empty);
      3. o / lse must be the positive forward result of q/k/v/ topk_idx (saved tensor for reverse consumption).
    Rebuild cu_seqlens and topk_idx by equal long-slash here and press the same set
    log2 Field Forward Recalculation o / lse; q/k/v/do retained as it is.

    Returns:
        [q, k, v, topk_idx, cu_seqlens, o, lse, do], in the same order as the gold signature.
    """
    device = q.device
    total = int(q.shape[0])
    hk = int(k.shape[1])
    batch = max(int(cu_seqlens.numel()) - 1, 1)
    block_size = int(block_size)
    topk = int(topk_idx.shape[-1])
    sm_scale = float(sm_scale)

    base = total // batch
    rem = total % batch
    lengths = [base + (1 if b < rem else 0) for b in range(batch)]
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    new_cu = torch.tensor(cu, dtype=cu_seqlens.dtype, device=device)

    new_topk = _build_topk_idx(lengths, hk, topk, block_size, 46).to(
        dtype=topk_idx.dtype, device=device)
    new_o, new_lse = _saved_forward(q, k, v, new_topk, block_size, lengths, sm_scale)
    new_lse = new_lse.to(lse.dtype)
    return [q, k, v, new_topk, new_cu, new_o, new_lse, do]
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

total, hq, hk, d, topk = 8192, 4, 1, 64, 5
block_size, max_seqlen, sm_scale = 32, 8192, 1.0 / (d ** 0.5)

q = torch.randn(total, hq, d, dtype=torch.float32, device="npu")
k = torch.randn(total, hk, d, dtype=torch.float32, device="npu")
v = torch.randn(total, hk, d, dtype=torch.float32, device="npu")
topk_idx = torch.randint(0, max_seqlen // block_size, (hk, total, topk),
                         dtype=torch.int32, device="npu")
cu_seqlens = torch.tensor([0, total], dtype=torch.int32, device="npu")
o = torch.randn(total, hq, d, dtype=torch.float32, device="npu")
lse = torch.rand(hq, total, dtype=torch.float32, device="npu")
do = torch.randn(total, hq, d, dtype=torch.float32, device="npu")

dq, dk, dv = cann_bench.nsa_topk_sparse_attention_bwd(
    q, k, v, topk_idx, cu_seqlens, o, lse, do,
    block_size, max_seqlen, sm_scale,
)
# dq: [8192, 4, 64], dk/dv: [8192, 1, 64], float32
```
