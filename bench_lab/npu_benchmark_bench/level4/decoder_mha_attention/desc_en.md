# DecoderMhaAttention Operator API

## 1. Operator Overview

DecoderMhaAttention as the multi-head attention during the decode stage in SGLang style. There is only one new query token per sequence.
The historical KV is presented in the form of global pool + `kv_indptr` / `kv_indices` variable-length indexing. The kernel uses split-KV
two-stage approach (segmented local softmax + lse merging), which is mathematically equivalent to a single global softmax.

**Main Use Cases**:
- The attention in the autoregressive decoding stage of large language models is MHA
- with batch decode using paged/KV pool, global

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- Input:`q [B, H, D]`, Global `k_buffer` / `v_buffer`KV variable-length indexing
- Output:`[B, H, Dv]`, and the dtype is consistent with `q` The output dtype must be consistent with...
- Only MHA is supported`H_q == H_kv`)

## 2. Operator Definition

### Formula

$$
\mathrm{idx}_b = \mathrm{kv\_indices}\big[\mathrm{kv\_indptr}[b] : \mathrm{kv\_indptr}[b+1]\big]
$$

$$
s[b,h,j] = \mathrm{sm\_scale}\cdot q[b,h,:]\cdot k\_buffer[\mathrm{idx}_b[j], h, :]
$$

$$
o[b,h,:] = \mathrm{softmax}_j\big(s[b,h,:]\big)\, v\_buffer[\mathrm{idx}_b, h, :]
$$

split-KV divides the sequence into several segments to calculate local softmax and lse separately, and then merges them in stage2; the result is equivalent to a single
global softmax. After the entire fp32 calculation, it is converted back to `q.dtype`.

## 3. API Specification

### Prototype

```python
cann_bench.decoder_mha_attention(Tensor q, Tensor k_buffer, Tensor v_buffer,
                                 Tensor kv_indptr, Tensor kv_indices,
                                 int max_kv_len, float sm_scale) -> Tensor o
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| q | Tensor | Required | a new query token for each sequence `[B, H, D]` |
| k_buffer | Tensor | Required | The key in the global KV pool `[P, H, D]` |
| v_buffer | Tensor | Required | The value in the global KV pool `[P, H, Dv]` |
| kv_indptr | Tensor | Required | The start and end of each sequence on `kv_indices` Start and End of the Sequence `[B + 1]`, int32 |
| kv_indices | Tensor | Required | The Number of KV Pool Tokens Hit in Each Sequence `[nnz]`, int32 |
| max_kv_len | int | Required | The maximum length of KV within a batch (shape hint) |
| sm_scale | float | Required | The scoring scaling factor, usually `1/sqrt(D)` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| o | `[B, H, Dv]` | and `q` same | Attention output |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 / bfloat16 (q, k_buffer, v_buffer), int32 (kv_indptr, kv_indices) | float16 / bfloat16 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `q.shape == [B, H, D]`,`k_buffer.shape == [P, H, D]`,`v_buffer.shape == [P, H, Dv]`
- `kv_indptr` Length `B + 1`The elements must be monotonically non-decreasing.`kv_indptr[0] == 0`,`kv_indptr[-1] == nnz`
- `kv_indices` The elements must fall within `[0, P)` Inside
- When `nnz == B * max_kv_len` When it is considered an equal-length batch,`kv_indices` it will be directly reconstructed according to the shape. `[B, max_kv_len]` Explanation
- `get_input` It will reconstruct a valid monotonic shape according to the shape. `kv_indptr` With respect to those within the pool `kv_indices`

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
PyTorch golden reference implementation of DecoderMhaAttention.

SGLang style decode phase MHA attention (split-KV-synthetic equivalent of two-part price).
Press kv_indptr/ kv_indices for each sequence to remove KV Pool token from your life, softmax
attention;split-KV merges the result with a global softmax equivalent.

Formula:
    idx[b] = kv_indices[kv_indptr[b] : kv_indptr[b+1]]
    scores[b, h, j] = sm_scale * q[b, h, :] . k_buffer[idx[b][j], h, :]
    o[b, h, :] = softmax(scores[b, h, :]) @ v_buffer[idx[b], h, :]
"""


def decoder_mha_attention(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    max_kv_len: int,
    sm_scale: float,
) -> torch.Tensor:
    """
    Decoder MHA Attention Forward (decode, Split-KV Full price softmax)

    Formula:
        scores = sm_scale * q @ k^T; apply softmax, then multiply by v

    Args:
        q: A new query [B, H, D] for each token series
        k_buffer: Key [P, H, D] in global KVpol
        v_buffer: Global KV value of the pool [P, H, Dv]
        kv_indptr: [B + 1], int32 at the start of each sequence on kv_indices
        kv_indices: KV Pool token [nnz], int32
        max_kv_len: The maximum length of KV within a batch (shape hint)
        sm_scale: Scale factor, usually 1/sqrt(D)

    Returns:
        Attention output [B, H, Dv], dtype corresponds to q
    """
    device = q.device
    batch, heads, dim = q.shape
    dim_v = v_buffer.shape[-1]
    total = kv_indices.shape[0]
    rows = int(max_kv_len)

    if total == batch * rows:
        # Equal-length Batches: kv_indices itself forms a continuous layout with [B, max_kv_len], eliminating the need for padding and masking
        token = kv_indices
        valid = None
    else:
        pos = torch.arange(rows, device=device, dtype=torch.int32)
        lengths = kv_indptr[1:] - kv_indptr[:-1]
        valid = pos.reshape(1, rows) < lengths.reshape(batch, 1)
        gather = kv_indptr[:-1].reshape(batch, 1) + pos.reshape(1, rows)
        token = torch.index_select(kv_indices, 0, gather.reshape(-1).clamp(max=total - 1))

    k = torch.index_select(k_buffer, 0, token.reshape(-1)).to(torch.float32)
    v = torch.index_select(v_buffer, 0, token.reshape(-1)).to(torch.float32)
    k = k.reshape(batch, rows, heads, dim)
    v = v.reshape(batch, rows, heads, dim_v)

    scores = torch.einsum("bhd,bkhd->bhk", q.to(torch.float32), k) * sm_scale
    if valid is not None:
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhk,bkhd->bhd", probs, v)
    return out.to(q.dtype)


def get_input(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    max_kv_len: int = 1,
    sm_scale: float = 1.0,
    **kwargs,
):
    """Rebuild the KV long index structure for meeting the algorithm Rio.

    kv_indptr It must be a one-way prefix. kv_indices It must be. KV Legitimate (dissolved) in the pool
    Token, single-spaced value_range cannot be expressed. Here you can recreate it with the actual Shape:
      - nnz is divided equally into B series (not exceeding max_kv_len per bar);
      - kv_indices uses a fixed seed to make a break before nnz.
    q / k_buffer/ v_buffer is retained as it is.

    Returns:
        [q, k_buffer, v_buffer, kv_indptr, kv_indices]
    """
    batch = int(kv_indptr.numel()) - 1
    pool = int(k_buffer.shape[0])
    total = int(kv_indices.numel())
    rows = int(max_kv_len)
    device = kv_indptr.device

    if total == batch * rows and rows > 0:
        lens = [rows] * batch
    else:
        base, rem = divmod(total, max(batch, 1))
        lens = [min(base + (1 if b < rem else 0), rows) for b in range(batch)]
        short = total - sum(lens)
        for b in range(batch):
            take = min(short, rows - lens[b])
            if take > 0:
                lens[b] += take
                short -= take

    indptr = [0]
    for length in lens:
        indptr.append(indptr[-1] + length)

    gen = torch.Generator().manual_seed(0)
    perm = torch.randperm(pool, generator=gen).to(torch.int32)
    indices = perm[:total]
    if total > 0:
        indices = indices.clamp(max=max(pool - 1, 0))

    new_indptr = torch.tensor(indptr, dtype=torch.int32, device=device)
    new_indices = indices.to(device)
    return [q, k_buffer, v_buffer, new_indptr, new_indices]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, H, D, P = 1, 4, 64, 11264
L = 8192
q = torch.randn(B, H, D, dtype=torch.float16, device="npu") * 0.1
k_buffer = torch.randn(P, H, D, dtype=torch.float16, device="npu") * 0.1
v_buffer = torch.rand(P, H, D, dtype=torch.float16, device="npu")
kv_indptr = torch.tensor([0, L], dtype=torch.int32, device="npu")
kv_indices = torch.randperm(P, device="npu")[:L].to(torch.int32)
o = cann_bench.decoder_mha_attention(q, k_buffer, v_buffer, kv_indptr, kv_indices, L, 0.125)
# o.shape == (1, 4, 64), float16
```
