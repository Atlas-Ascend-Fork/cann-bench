# SlaFwd Operator API

## 1. Operator Overview

SparseLinearAttention (SLA) forward. It fuses the block sparse attention branch with the linear attention branch. `o_s` Fuses the outputs: the former performs standard softmax attention on the key blocks selected in each query block, while the latter uses the feature map to calculate linear attention and perform output projection. `o_l`
Fusion output: The former performs standard softmax attention on the key blocks selected in each query block, while the latter uses feature maps.
`phi` Calculate linear attention and perform output projection.

**Main Use Cases**:
- Fusion of sparse + linear attention in long-sequence training/inferencing.
- Forward of SparseLinearAttention in thu-ml SLA.

**Operator Characteristics**:
- Difficulty level: L4 (SparseAttention)
- 4 inputs (q, k, v, W_l) + 4 attributes.
- Non-causal attention.
- Block selection follows the official accuracy path: block mean and block scores are cast back to bf16/fp16 for topk.
- The output dtype is consistent with q.

## 2. Operator Definition

### Formula

$$
\tilde k = k-\mathrm{mean}(k,\ dim=-2),\quad
q_m=\mathrm{block\_mean}(q,BLKQ),\quad k_m=\mathrm{block\_mean}(\tilde k,BLKK)
$$

$$
o_s=\mathrm{softmax}\big(q k^{T}\cdot D^{-0.5}\ \big|\ \text{selected key blocks}\big)\,v,
\qquad
o_l=\frac{\phi(q)\,(\phi(k)^{T}v)}{10^{-5}+\big(\phi(q)\cdot \sum \phi(k)\big)}\,W_l^{T}
$$

$$
y=o_s+o_l
$$

where `phi` Derived from… `feature_map` Selection:`softmax` / `elu+1` / `relu`.

### Implementation Recommendations

1. Calculate the pooling score by taking the block mean of q/k, and then select the key blocks. `topk_ratio` The sparse branch performs masked softmax on the tokens expanded in the selected blocks (masking of the last block's boundary columns).
2. The sparse branch performs masked softmax on the tokens expanded in the selected blocks (masking of the last block's boundary columns).
3. The linear branch performs dtype rounding and mirroring step by step according to the official torch path.
4. The two branches of fp32 are added and then cast back to q.dtype once.

## 3. API Specification

### Prototype

```python
sla_fwd(Tensor q, Tensor k, Tensor v, Tensor W_l, float topk, str feature_map,
        int BLKQ, int BLKK) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| q | Tensor | Required | query, [B, H, L, D] |
| k | Tensor | Required | key, [B, H, L, D] |
| v | Tensor | Required | value, [B, H, L, D] |
| W_l | Tensor | Required | The linear branch outputs the projection weights, [D, D]. |
| topk | float | Required | The proportion of key block selection, 0 < topk <= 1. |
| feature_map | string | Required | "elu" / "relu" / "softmax" |
| BLKQ | int | Required | Query block size |
| BLKK | int | Required | Key block size |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [B, H, L, D] | Same as q | Fusion output |

### Data Types

| Input dtype (q/k/v/W_l) | Output dtype |
|-------------------------|-----------|
| float16 | float16 |
| bfloat16 | bfloat16 |

### Constraints

- The shape of q/k/v is exactly the same as the dtype (MHA)
- `0 < topk <= 1`, And `min(NK, int(topk * NK)) >= 1`(Otherwise, the official kernel outputs NaN, which is undefined)
- `feature_map` Only supports softmax / ELU / ReLU
- `BLKQ`,`BLKK` Positive integers, the last block is averaged based on the actual number of tokens
- Block selection is done at low precision (consistent with the official kernel), discrete selection is sensitive to rounding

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
import torch.nn.functional as F

"""
PyTorch golden reference implementation of SlaFwd.

SparseLinearAttention Forward: a thin-silent branch of attention o_s The line of attention. o_l And that's training for integration.

Formula:
    arg_k = k - mean(k, dim=-2)
    qm = block average (q, BLKQ), km = block average (arg_k, BLKK)
    score = qm@ km^T, select a maximum score for Qury topk_ratio
    o_s = softmax (sparse(q@k^T*scale))@v (sort of branch)
    o_l = (phi(q) @ (phi(k)^T @ v)) / (1e-5 + (phi(q) * sum(phi(k))).sum(-1)) @ W_l ^T (linear branch)
    y = o_s + o_l
"""


def _block_mean(x: torch.Tensor, blk: int) -> torch.Tensor:
    """Averages the amount of time dimension (tail block by actual token number) in a section of time outside the last dimension."""
    device = x.device
    b, h, length, d = x.shape
    lb = (length + blk - 1) // blk
    pad = lb * blk - length
    xp = F.pad(x.float(), (0, 0, 0, pad)).view(b, h, lb, blk, d)
    cnt = torch.full((lb,), blk, dtype=torch.float32, device=device)
    if pad:
        cnt[-1] = blk - pad
    return (xp.sum(3) / cnt.view(1, 1, lb, 1)).to(x.dtype)


def sla_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    W_l: torch.Tensor,
    topk: float,
    feature_map: str,
    BLKQ: int,
    BLKK: int,
) -> torch.Tensor:
    """
    SparseLinearAttention Forward

    Args:
        q: query [B, H, L, D]
        k: key [B, H, L, D]
        v: value [B, H, L, D]
        W_l: Linear branch output projection weight [D, D]
        topk: The proportion of key block selection, 0 < topk <= 1.
        feature_map: Linear branch characterization, "elu" / "relu" / "softmax"
        BLKQ: Query block size
        BLKK: Key block size

    Returns:
        Merge Output [B, H, L, D]
    """
    device = q.device
    b, h, length, d = q.shape
    assert k.shape == v.shape == q.shape, "SLA requires q, k, and v to have the same shape (MHA)"
    assert q.dtype == k.dtype == v.dtype
    assert isinstance(feature_map, str) and feature_map in ("elu", "relu", "softmax")
    assert 0.0 < topk <= 1.0

    dtype = q.dtype

    # ---- 1. Block selection (get_block_map, accuracy path mirrors the official implementation) ----
    arg_k = k - k.float().mean(dim=-2, keepdim=True).to(dtype)
    qm = _block_mean(q, BLKQ)
    km = _block_mean(arg_k, BLKK)
    pooled = (qm.float() @ km.float().transpose(-1, -2)).to(dtype)
    NK = pooled.shape[-1]
    real_topk = min(NK, int(topk * NK))
    assert real_topk >= 1, "The official kernel returns NaN when real_topk is 0; the result is undefined"
    lut = torch.topk(pooled.float(), real_topk, dim=-1, sorted=False).indices
    lut = lut.sort(dim=-1).values                            # [B, H, MQ, real_topk]

    scale = d ** -0.5
    if feature_map == "softmax":
        fmap = lambda x: F.softmax(x, dim=-1)
    elif feature_map == "elu":
        fmap = lambda x: F.elu(x) + 1
    else:
        fmap = lambda x: F.relu(x)

    MQ = pooled.shape[2]
    kf, vf, qf = k.float(), v.float(), q.float()

    # ---- 2. Sparse branch o_s (_attn_fwd accuracy path mirror) ----
    tok_idx = lut[..., None] * BLKK + torch.arange(BLKK, device=device)
    S = real_topk * BLKK
    tok_valid = (tok_idx < length).reshape(b, h, MQ, S)
    tok_idx = tok_idx.reshape(b, h, MQ, S)

    k2 = kf.reshape(b * h, length, d)
    v2 = vf.reshape(b * h, length, d)
    idx2 = tok_idx.reshape(b * h, MQ, S).clamp(0, length - 1)
    tv2 = tok_valid.reshape(b * h, MQ, 1, S)
    qpad = F.pad(qf.reshape(b * h, length, d),
                 (0, 0, 0, MQ * BLKQ - length)).reshape(b * h, MQ, BLKQ, d) * scale

    o_s = torch.empty(b * h, MQ, BLKQ, d, dtype=torch.float32, device=device)
    mq_chunk = 16
    for s0 in range(0, MQ, mq_chunk):
        e0 = min(MQ, s0 + mq_chunk)
        gi = idx2[:, s0:e0].unsqueeze(-1).expand(b * h, e0 - s0, S, d)
        k_g = torch.gather(k2.unsqueeze(1).expand(b * h, e0 - s0, length, d), 2, gi)
        v_g = torch.gather(v2.unsqueeze(1).expand(b * h, e0 - s0, length, d), 2, gi)
        sc = torch.einsum("bmqd,bmsd->bmqs", qpad[:, s0:e0], k_g)
        sc = sc.masked_fill(~tv2[:, s0:e0], float("-inf"))
        # Kernel: p uses fp32 to calculate exp2 and denominator l_i. PV is truncated before being used with v.dtype. The result is stored and then truncated back to v.dtype.
        e = torch.exp(sc - sc.amax(dim=-1, keepdim=True))
        l_i = e.sum(-1, keepdim=True)
        acc = torch.einsum("bmqs,bmsd->bmqd", e.to(dtype).float(), v_g)
        o_s[:, s0:e0] = (acc / l_i).to(dtype).float()
    o_s = o_s.reshape(b, h, MQ * BLKQ, d)[:, :, :length]

    # ---- 3. Linear branch o_l (core.py official path, full model dtype) ----
    c_q = fmap(qf).to(dtype).float()
    c_k = fmap(kf).to(dtype).float()
    kvsum = (c_k.transpose(-1, -2) @ vf).to(dtype).float()
    ksum = c_k.sum(dim=-2, keepdim=True).to(dtype).float()
    num = (c_q @ kvsum).to(dtype).float()
    den = (c_q * ksum).to(dtype).float().sum(-1, keepdim=True).to(dtype).float()
    den = (1e-5 + den).to(dtype).float()
    o_l = (num / den).to(dtype).float()
    o_l = (o_l @ W_l.float().transpose(-1, -2)).to(dtype).float()

    # ---- 4. Fusion ----
    return (o_s + o_l).to(dtype)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, H, L, D = 1, 4, 1024, 64
q = torch.randn(B, H, L, D, dtype=torch.bfloat16)
k = torch.randn(B, H, L, D, dtype=torch.bfloat16)
v = torch.randn(B, H, L, D, dtype=torch.bfloat16)
W_l = torch.randn(D, D, dtype=torch.bfloat16) / D ** 0.5
y = cann_bench.sla_fwd(q, k, v, W_l, topk=0.125, feature_map="softmax", BLKQ=64, BLKK=64)
```

### Test case coverage

- dtype: float16, bfloat16
- feature_map: softmax / elu / relu
- topk: 1.0 / 0.5 / 0.25 / 0.166667 / 0.125
- BLKQ: 64 / 128; L ranges from 1 to 1024 (covers non-integer blocks)
- D ∈ {16, 32, 64}; H ∈ {1, 2, 4, 8}
