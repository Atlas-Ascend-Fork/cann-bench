# Gdn2Fwd Operator API

## 1. Operator Overview

Chunkwise forward processing from GDN to 2 (Gated DeltaNet, 2). Token-by-token progression includes channel-specific decay, erase gate reading of decayed state, write gate delta rules, and rank-1 state update. Implementation uses 64 as the block size, converting to block matrix operations with state propagation between blocks, with output derived from each step's reading `o` and final state `final_state`.

**Main Use Cases**:
- Long-sequence forward processing for linear attention/state space models
- Training and inference of Gated DeltaNet series models

**Operator Characteristics**:
- Difficulty level: L4 (LinearAttention)
- Input:`q/k/g/b` is `[B, T, H, K]`,`v/w` is `[B, T, H, V]`,`initial_state` is `[N, H, K, V]`
- Output:`o` is `[B, T, H, V]`,`final_state` is `[N, H, K, V]` (float32)
- Full-fp32 computation for golden cases`o` Re-cast `v` Data type
- No internal random weights, all inputs are explicit tensors

## 2. Operator Definition

### Formula

$$
\begin{aligned}
S &\leftarrow S \odot \exp(g_t) \\
erase &= (b_t \odot k_t)^\top S \\
v\_new &= w_t \odot v_t - erase \\
S &\leftarrow S + k_t \otimes v\_new \\
o_t &= (scale \cdot q_t)^\top S
\end{aligned}
$$

where `S \in \mathbb{R}^{K 	imes V}`,`g_t` Channel-specific logarithmic decay (always negative)`b_t` Erase gate`w_t` Write gate (values range from 0 to 1). Block implementation uses `C = 64` as the block size, with `cumsum(g)/ln2` constructing decay matrices and solving them via triangulation. State propagation between blocks is mathematically equivalent to token-by-token progression.

## 3. API Specification

### Prototype

```python
cann_bench.gdn2_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor b, Tensor w, Tensor initial_state, float scale, int use_qk_l2norm_in_kernel, int[] cu_seqlens=[]) -> (Tensor o, Tensor final_state)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| q | Tensor | Required | query `[B, T, H, K]` |
| k | Tensor | Required | key `[B, T, H, K]` |
| v | Tensor | Required | value `[B, T, H, V]` |
| g | Tensor | Required | Channel-specific logarithmic decay `[B, T, H, K]`float32, always negative |
| b | Tensor | Required | Erase gate `[B, T, H, K]`Values range from 0 to 1 |
| w | Tensor | Required | Write gate `[B, T, H, V]`Values range from 0 to 1 |
| initial_state | Tensor | Required | Initial state `[N, H, K, V]`, float32,`shape[0] == 0` Indicates nothing |
| scale | float | Required | Output scaling factor, typically `1/sqrt(K)` |
| use_qk_l2norm_in_kernel | int | Required | Whether q/k is normalized within the kernel using L2 (enabled for 1, disabled for 0) |
| cu_seqlens | List[int] | [] | Prefix sum of varlen, length `N+1`";" indicates equality in length `[B, T]` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| o | `[B, T, H, V]` | and `v` same | Output at each step |
| final_state | `[N, H, K, V]` | float32 | Final state |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 (o)/ float32 (final_state) |
| float32 | float32 / float32 |
| bfloat16 | bfloat16 (o)/ float32 (final_state) |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `q`,`k`,`g`,`b` The shape is `[B, T, H, K]`;`v`,`w` The shape is `[B, T, H, V]`
- `g`,`initial_state` The dtype is fixed as float32
- `initial_state.shape[0]` Equal to the number of varlen sequences `N` Or 0 (no initial state)
- Requirements under varlen mode `B == 1`, And `cu_seqlens[-1] == T`
- `g` Always negative;`b`,`w` The value ranges from (0, 1).
- `use_qk_l2norm_in_kernel=0` The caller must first perform L2 normalization on q/k.`get_input` Automatically completed)
- The internal calculations uniformly use fp32,`o` Converted back to `v` the dtype,`final_state` Maintain fp32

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
PyTorch golden reference implementation of Gdn2Fwd.

GDN - 2 （Gated DeltaNet 2)chunkwise forward. Token-by-token (S ∈R{KxV},* for channel-by-channel
Hadamard Jack:
    S <- S * exp(g_t)
    erase = (b_t * k_t)^T S
    v_new = w_t * v_t - erase
    S <- S + k_t ⊗ v_new
    o_t = (scale * q_t)^T S
Renumber the block increment (C = 64) as "Inline Matrix + Inter-Branch State Transmission" and equals the step-by-step mathematical price.
Full fp32, output o returns v.dtype, final_state maintains fp32.

Formula:
    S <-S *exp(g_t) #K Axis-Axis-Ledial Decline
    erase = (b_t * k_t)^T S
    v_new = w_t * v_t - erase
    S <- S + k_t ⊗ v_new
    o_t = (scale * q_t)^T S
"""

_LN2 = math.log(2.0)
_CHUNK = 64


def _chunk_segment(qf, kf, vf, gf, bf, wf, state0, scale):
    """Part of the sequence is divided by block, returns (o) [B,T,H,V] fp32), S([B,H,K,V] fp32))。"""
    batch, seq_len, heads, key_dim = qf.shape
    val_dim = vf.shape[-1]
    dev = qf.device
    chunk = _CHUNK
    pad_len = ((seq_len + chunk - 1) // chunk) * chunk
    pad = pad_len - seq_len
    qp = torch.nn.functional.pad(qf.transpose(1, 2), (0, 0, 0, pad))
    kp = torch.nn.functional.pad(kf.transpose(1, 2), (0, 0, 0, pad))
    gp = torch.nn.functional.pad(gf.transpose(1, 2), (0, 0, 0, pad))
    bp = torch.nn.functional.pad(bf.transpose(1, 2), (0, 0, 0, pad))
    vp = torch.nn.functional.pad(vf.transpose(1, 2), (0, 0, 0, pad))
    wp = torch.nn.functional.pad(wf.transpose(1, 2), (0, 0, 0, pad))

    state = state0.contiguous()
    out = torch.zeros(batch, heads, pad_len, val_dim, device=dev, dtype=torch.float32)
    eye = torch.eye(chunk, device=dev, dtype=torch.float32)
    num_chunks = pad_len // chunk
    for c in range(num_chunks):
        qc = qp[:, :, c * chunk:(c + 1) * chunk]
        kc = kp[:, :, c * chunk:(c + 1) * chunk]
        gc = gp[:, :, c * chunk:(c + 1) * chunk]
        bc = bp[:, :, c * chunk:(c + 1) * chunk]
        vc = vp[:, :, c * chunk:(c + 1) * chunk]
        wc = wp[:, :, c * chunk:(c + 1) * chunk]

        gk = gc.cumsum(2) / _LN2
        kr = bc * kc
        qs = qc * scale

        decay = torch.exp2(torch.clamp(gk.unsqueeze(3) - gk.unsqueeze(2), max=0.0))

        aqk = torch.tril(torch.einsum('bhik,bhjk,bhijk->bhij', qs, kc, decay), diagonal=0)
        lower = torch.tril(torch.einsum('bhik,bhjk,bhijk->bhij', kr, kc, decay), diagonal=-1)
        a_plus_l = eye + lower

        w_sol = torch.linalg.solve_triangular(
            a_plus_l, kr * torch.exp2(gk), upper=False, unitriangular=True)
        u_sol = torch.linalg.solve_triangular(
            a_plus_l, wc * vc, upper=False, unitriangular=True)

        v_new = u_sol - torch.einsum('bhik,bhkv->bhiv', w_sol, state)

        qg = qs * torch.exp2(gk)
        out[:, :, c * chunk:(c + 1) * chunk] = torch.einsum('bhik,bhkv->bhiv', qg, state) \
            + torch.einsum('bhij,bhjv->bhiv', aqk, v_new)
        kg = kc * torch.exp2(gk[:, :, -1:, :] - gk)
        state = torch.exp2(gk[:, :, -1:, :]).transpose(-1, -2) * state \
            + torch.einsum('bhik,bhiv->bhkv', kg, v_new)

    return out[:, :, :seq_len].transpose(1, 2).contiguous(), state


def gdn2_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    initial_state: torch.Tensor,
    scale: float,
    use_qk_l2norm_in_kernel: int,
    cu_seqlens=None,
) -> tuple:
    """
    GDN - 2 chunkwise Forward

    Formula:
        S <-S *exp(g_t) #K Axis-Axis-Ledial Decline
        erase = (b_t * k_t)^T S
        v_new = w_t * v_t - erase
        S <- S + k_t ⊗ v_new
        o_t = (scale * q_t)^T S

    Args:
        q: query [B, T, H, K]
        k: key [B, T, H, K]
        v: value [B, T, H, V]
        g: A logarithmic channel-by-channel decay [B, T, H, K]
        b: Erase the door. [B, T, H, K]
        w: Writing door [B, T, H, V]
        initial_state: Initial state [N, H, K, V], shape[0] = 0 means none
        scale: Output scaling factor
        use_qk_l2norm_in_kernel: Whether to q/k do L2 integration in the core
        cu_seqlens: varlen prefix, empty list indicates equal length[B, T]

    Returns:
        (o, final_state), with shapes [B, T, H, V] and [N, H, K, V], respectively
    """
    device = q.device
    batch, seq_len, heads, _ = q.shape
    qf, kf = q.float(), k.float()
    if int(use_qk_l2norm_in_kernel):
        qf = qf * torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6)
        kf = kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)
    vf, gf, bf, wf = v.float(), g.float(), b.float(), w.float()

    has_init = initial_state is not None and initial_state.shape[0] > 0
    if cu_seqlens is not None and len(cu_seqlens) > 0:
        if isinstance(cu_seqlens, torch.Tensor):
            cu_seqlens = cu_seqlens.tolist()
        num_seq = len(cu_seqlens) - 1
        out = torch.empty(1, seq_len, heads, v.shape[-1], dtype=torch.float32, device=device)
        final = torch.empty(num_seq, heads, q.shape[-1], v.shape[-1], dtype=torch.float32, device=device)
        for n in range(num_seq):
            start, end = int(cu_seqlens[n]), int(cu_seqlens[n + 1])
            state0 = (initial_state[n:n + 1].float() if has_init
                      else torch.zeros(1, heads, q.shape[-1], v.shape[-1], device=device))
            out_n, state_n = _chunk_segment(
                qf[:, start:end], kf[:, start:end], vf[:, start:end],
                gf[:, start:end], bf[:, start:end], wf[:, start:end], state0, scale)
            out[:, start:end] = out_n
            final[n] = state_n[0]
    else:
        state0 = initial_state.float() if has_init else torch.zeros(
            batch, heads, q.shape[-1], v.shape[-1], device=device)
        out, final = _chunk_segment(qf, kf, vf, gf, bf, wf, state0, scale)

    return out.to(v.dtype), final


def get_input(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    initial_state: torch.Tensor,
    scale: float,
    use_qk_l2norm_in_kernel: int,
    cu_seqlens=None,
    **kwargs,
) -> list:
    """Ensures that the GDN - 2 definition constraints are satisfied: g < = 0, b/w in (0, 1), and q/k pre-harmonized when the nuclear internal integration is closed."""
    if not int(use_qk_l2norm_in_kernel):
        q = torch.nn.functional.normalize(q.float(), p=2, dim=-1).to(q.dtype)
        k = torch.nn.functional.normalize(k.float(), p=2, dim=-1).to(k.dtype)
    g = torch.clamp(g.float(), max=-1e-3).to(g.dtype)
    b = torch.clamp(b.float(), min=1e-4, max=1.0 - 1e-4).to(b.dtype)
    w = torch.clamp(w.float(), min=1e-4, max=1.0 - 1e-4).to(w.dtype)
    return [q, k, v, g, b, w, initial_state]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, T, H, K, V = 1, 26, 16, 37, 46
q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device="npu")
k = torch.randn(B, T, H, K, dtype=torch.bfloat16, device="npu")
v = torch.randn(B, T, H, V, dtype=torch.bfloat16, device="npu")
g = -torch.rand(B, T, H, K, dtype=torch.float32, device="npu") * 5.0
b = torch.rand(B, T, H, K, dtype=torch.bfloat16, device="npu")
w = torch.rand(B, T, H, V, dtype=torch.bfloat16, device="npu")
initial_state = torch.zeros(0, H, K, V, dtype=torch.float32, device="npu")
o, final_state = cann_bench.gdn2_fwd(q, k, v, g, b, w, initial_state, 0.164399, 1, [0, 6, 13, 26])
# o.shape == (1, 26, 16, 46), final_state.shape == (3, 16, 37, 46)
```
