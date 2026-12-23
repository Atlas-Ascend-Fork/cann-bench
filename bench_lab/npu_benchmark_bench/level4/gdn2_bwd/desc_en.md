# Gdn2Bwd Operator API

## 1. Operator Overview

Gdn2Bwd is the inverse operator of GDN - 2 (Gated DeltaNet 2) for linear attention (explicit dual recursion). Forward recursion is performed per token
to maintain the state $S\in\mathbb{R}^{K\times V}$Export the state of each step of decay `S_dec_stack` and the newly written vector
`v_new_stack`; reverse from the initial state gradient `dht` Initialization $dS$Propagate the accompanying state token by token in reverse order, and obtain the result.
`dq / dk / dv / dg / db / dw / dh0`.

**Main Use Cases**:
- Training of the Gated DeltaNet series of linear attention models in reverse
- Chunkwise / Token-by-token accurate performance baseline of operators

**Operator Characteristics**:
- Difficulty level: L4 (LinearAttention)
- 11 tensors input (including forward intermediate quantities) `S_dec_stack` / `v_new_stack`) + 3 attributes
- 7 tensors output; Accumulate throughout the process with fp32, cast the gradient input to the correct data type,`dh0` Constant fp32
- Support for equal length `[B, T]` and varlen (`cu_seqlens`, at this time `B == 1`) Two layouts
- q/k supports kernel-level L2 normalization, and returns the gradient through the chain rule at the output

## 2. Operator Definition

### Formula

Forward (token-by-token,$S\in\mathbb{R}^{K\times V}$):

$$
\begin{aligned}
S^{dec}_t &= \mathrm{Diag}(\exp(g_t))\,S_{t-1}\\
e_t &= (b_t\cdot k_t)^\top S^{dec}_t\\
v^{new}_t &= w_t\cdot v_t - e_t\\
S_t &= S^{dec}_t + k_t\otimes v^{new}_t\\
o_t &= (\mathrm{scale}\cdot q_t)^\top S_t
\end{aligned}
$$

Reverse direction$dS$ from `dht` initialization, inverse propagation):

$$
\begin{aligned}
dq_t &= \mathrm{scale}\cdot (S_t\,do_t)\\
dS &\mathrel{+}= (\mathrm{scale}\cdot q_t)\otimes do_t\\
dk_t &= dS\,v^{new}_t,\qquad dv^{new}_t = dS^\top k_t\\
dw_t &= dv^{new}_t\cdot v_t,\qquad dv_t = dv^{new}_t\cdot w_t\\
d e_t &= -dv^{new}_t,\qquad dbk_t = S^{dec}_t\,d e_t\\
dS^{dec} &= dS + (b_t\cdot k_t)\otimes d e_t\\
db_t &= dbk_t\cdot k_t,\qquad dk_t \mathrel{+}= dbk_t\cdot b_t\\
dg_t &= \sum_V \left(dS^{dec}\cdot S^{dec}_t\right)\\
dS &\leftarrow dS^{dec}\cdot \exp(g_t)
\end{aligned}
$$

`dh0` For the end of the recursion $dS$. When `use_qk_l2norm_in_kernel == 1` time, first normalize q/k with L2
$q_n = q / \sqrt{\sum q^2 + 10^{-6}}$ Then proceed with the recursion, transform according to the normalized chain rule during reverse output `dq/dk`.

## 3. API Specification

### Prototype

```python
cann_bench.gdn2_bwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor b, Tensor w,
                    Tensor initial_state, Tensor do, Tensor dht,
                    Tensor S_dec_stack, Tensor v_new_stack,
                    float scale, int use_qk_l2norm_in_kernel, int[] cu_seqlens=[])
    -> (Tensor dq, Tensor dk, Tensor dv, Tensor dg, Tensor db, Tensor dw, Tensor dh0)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| q | Tensor | Required | query `[B, T, H, K]`, bf16 |
| k | Tensor | Required | key `[B, T, H, K]`, bf16 |
| v | Tensor | Required | value `[B, T, H, V]`, bf16 |
| g | Tensor | Required | Logarithmic decay `[B, T, H, K]`, fp32, take a negative value |
| b | Tensor | Required | Erase gate `[B, T, H, K]`, bf16 |
| w | Tensor | Required | Write gate `[B, T, H, V]`, bf16 |
| initial_state | Tensor | Required | Initial state `[N, H, K, V]`, fp32;`shape[0] == 0` Indicates nothing |
| do | Tensor | Required | Output gradient `[B, T, H, V]`, bf16 |
| dht | Tensor | Required | Final state gradient `[N, H, K, V]`, fp32;`shape[0] == 0` Indicates nothing |
| S_dec_stack | Tensor | Required | Forward step-by-step state decay `[T, B, H, K, V]`, fp32 |
| v_new_stack | Tensor | Required | Forward step-by-step newly written vector `[T, B, H, V]`, fp32 |
| scale | float | Required | Output scaling factor |
| use_qk_l2norm_in_kernel | int | Required | Whether to perform L2 normalization on q/k within the kernel (1 / 0) |
| cu_seqlens | List[int] | `[]` | Prefix sum of varlen, length `N+1`";" indicates equality in length `[B, T]` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| dq | `[B, T, H, K]` | and `q` same | Query gradient |
| dk | `[B, T, H, K]` | and `k` same | Key gradient |
| dv | `[B, T, H, V]` | and `v` same | Value gradient |
| dg | `[B, T, H, K]` | and `g` Same (fp32) | Logarithmic decay gradient |
| db | `[B, T, H, K]` | and `b` same | Erase gate gradient |
| dw | `[B, T, H, V]` | and `w` same | Write gate gradient |
| dh0 | `[N, H, K, V]` | float32 | Initial state gradient |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| bfloat16 (q, k, v, b, w, do, S_dec_stack / v_new_stack is fp32), float32 (g, initial_state, dht) | dq/dk/dv/db/dw is bfloat16, dg/dh0 is float32 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `q/k/g/b` Shape consistency`v/w/do` Shape consistency;`v.shape[-1] == w.shape[-1] == do.shape[-1]`
- `S_dec_stack.shape == [T, B, H, K, V]`,`v_new_stack.shape == [T, B, H, V]`
- Under equal-length layout `N == B`Under varlen layout `B == 1` And `N == len(cu_seqlens) - 1`
- `initial_state` / `dht` First dimension is `N`When the first dimension is 0, it is equivalent to no initial state/no final state gradient
- `S_dec_stack` / `v_new_stack` Intermediate quantity derived from forward determinacy`get_input` Will be obtained by
  `q/k/v/g/b/w/initial_state` Replay of forward recursion with fp32, consistent with reverse usage values
- fp32 accumulation throughout the process; output casting input dtype (`dh0` Constant fp32)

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
PyTorch golden reference implementation of Gdn2Bwd.

GDN - 2 （Gated DeltaNet 2) Inverse (obvious-to-prototype). Pre-calculated and carried-in per-step decline
Status S_dec_stack with new written vector v_new_stack, initialize dS from dht reverse order token dissemination.

Forward (token, S ∈R{KXV}):
    S_dec = Diag(exp(g_t)) · S_{t-1}
    erase = (b_t · k_t)^T · S_dec
    v_new = w_t · v_t − erase
    S_t   = S_dec + k_t ⊗ v_new
    o_t   = (scale · q_t)^T · S_t
Inverse (dS initialized from dht, reverse-transmission):
    dqs_t = S_t @ do_t ; dq_t = scale · dqs_t
    dS    += (scale · q_t) ⊗ do_t
    dk_t   = dS @ v_new_t ; dv_new = dS^T @ k_t
    dw_t   = dv_new · v_t ; dv_t = dv_new · w_t
    derase = −dv_new ; dbk = S_dec_t @ derase
    dS_dec = dS + (b_t · k_t) ⊗ derase
    db_t   = dbk · k_t ; dk_t += dbk · b_t
    dg_t   = Σ_V(dS_dec · S_dec_t)
    dS    <- dS_dec · exp(g_t)
    dh0 = dS at the end of the rollover
The L2 integration of q/k is applied prior to entry and returns the q/k gradient by chain law at the time of output.
"""


def _segment_bwd(qn, kn, vf, gf, bf, wf, dof,
                 S_dec_stack, v_new_stack, s, e, dS0, scale):
    """Execute a reverse inversion (dS initializes from dS0) to the token interval [s, e)."""
    dq = torch.zeros_like(qn)
    dk = torch.zeros_like(kn)
    dv = torch.zeros_like(vf)
    dg = torch.zeros_like(gf)
    db = torch.zeros_like(bf)
    dw = torch.zeros_like(wf)
    dS = dS0
    for t in range(e - 1, s - 1, -1):
        S_dec = S_dec_stack[t]
        v_new = v_new_stack[t]
        rel = t - s

        # S_t = S_dec + k_t ⊗ v_new
        S_t = S_dec + kn[:, rel].unsqueeze(-1) * v_new.unsqueeze(-2)
        # Output path
        dq[:, rel] = scale * (S_t * dof[:, rel].unsqueeze(-2)).sum(-1)
        dS = dS + (scale * qn[:, rel]).unsqueeze(-1) * dof[:, rel].unsqueeze(-2)
        # Update path
        dk_t = (dS * v_new.unsqueeze(-2)).sum(-1)
        dv_new = (dS * kn[:, rel].unsqueeze(-1)).sum(-2)
        dw[:, rel] = dv_new * vf[:, rel]
        dv[:, rel] = dv_new * wf[:, rel]
        # Erase gate read path
        derase = -dv_new
        dbk = (S_dec * derase.unsqueeze(-2)).sum(-1)
        dS_dec = dS + (bf[:, rel] * kn[:, rel]).unsqueeze(-1) * derase.unsqueeze(-2)
        db[:, rel] = dbk * kn[:, rel]
        dk_t = dk_t + dbk * bf[:, rel]
        # Decaying Path
        dg[:, rel] = (dS_dec * S_dec).sum(-1)
        dS = dS_dec * gf[:, rel].unsqueeze(-1).exp()
        dk[:, rel] = dk_t
    return dq, dk, dv, dg, db, dw, dS


def gdn2_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    initial_state: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    S_dec_stack: torch.Tensor,
    v_new_stack: torch.Tensor,
    scale: float,
    use_qk_l2norm_in_kernel: int = 1,
    cu_seqlens=None,
) -> tuple:
    """
    GDN - 2 Reverse (Integration Visible Extrosion)

    Args:
        q: query [B, T, H, K]
        k: key [B, T, H, K]
        v: value [B, T, H, V]
        g: logarithmic decay [B, T, H, K] (fp32)
        b: Erase the door. [B, T, H, K]
        w: Writing door [B, T, H, V]
        initial_state: Initial state [N, H, K, V] (fp32), shape[0] = 0 means none
        do: Output gradient [B, T, H, V]
        dht: End-state gradient [N, H, K, V] (fp32), shape[0] = 0 means none
        S_dec_stack: [T, B, H, K, V] (fp32)
        v_new_stack: New written vector [T, B, H, V] (fp32) per step
        scale: Output scaling factor
        use_qk_l2norm_in_kernel: Whether to perform L2 normalization on q/k within the kernel (0 / 1)
        cu_seqlens: varlen prefix, None / Empty [B, T]

    Returns:
        (dq, dk, dv, dg, db, dw, dh0), first six dtype, dh0 constant fp32
    """
    if isinstance(cu_seqlens, torch.Tensor):
        cu_seqlens = cu_seqlens.tolist()
    B, T, H, K = q.shape
    V = v.shape[-1]

    qf, kf, vf = q.float(), k.float(), v.float()
    gf, bf, wf = g.float(), b.float(), w.float()
    dof = do.float()

    if use_qk_l2norm_in_kernel:
        q_rstd = torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6)
        k_rstd = torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)
        qn = qf * q_rstd
        kn = kf * k_rstd
    else:
        qn, kn = qf, kf
        q_rstd = k_rstd = None

    dq = torch.zeros_like(qf)
    dk = torch.zeros_like(kf)
    dv = torch.zeros_like(vf)
    dg = torch.zeros_like(gf)
    db = torch.zeros_like(bf)
    dw = torch.zeros_like(wf)

    has_init = initial_state is not None and initial_state.shape[0] > 0
    has_dht = dht is not None and dht.shape[0] > 0

    if cu_seqlens is not None and len(cu_seqlens) > 0:
        # varlen: B must be 1, independent reverse processing per segment
        N = len(cu_seqlens) - 1
        dh0 = torch.zeros(N, H, K, V, dtype=torch.float32, device=q.device)
        for n in range(N):
            s, e = int(cu_seqlens[n]), int(cu_seqlens[n + 1])
            dS0 = dht[n:n + 1].float() if has_dht else \
                torch.zeros(1, H, K, V, device=q.device)
            r = _segment_bwd(
                qn[:, s:e], kn[:, s:e], vf[:, s:e],
                gf[:, s:e], bf[:, s:e], wf[:, s:e],
                dof[:, s:e], S_dec_stack, v_new_stack,
                s, e, dS0, scale)
            dq[:, s:e], dk[:, s:e], dv[:, s:e] = r[0], r[1], r[2]
            dg[:, s:e], db[:, s:e], dw[:, s:e] = r[3], r[4], r[5]
            dh0[n] = r[6][0]
    else:
        dS0 = dht.float() if has_dht else \
            torch.zeros(B, H, K, V, device=q.device)
        dq, dk, dv, dg, db, dw, dh0 = _segment_bwd(
            qn, kn, vf, gf, bf, wf, dof,
            S_dec_stack, v_new_stack, 0, T, dS0, scale)

    if use_qk_l2norm_in_kernel:
        dq = q_rstd * (dq - qn * (dq * qn).sum(-1, keepdim=True))
        dk = k_rstd * (dk - kn * (dk * kn).sum(-1, keepdim=True))

    return (dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype),
            dg.to(g.dtype), db.to(b.dtype), dw.to(w.dtype), dh0)


def get_input(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    initial_state: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    S_dec_stack: torch.Tensor,
    v_new_stack: torch.Tensor,
    scale: float = 1.0,
    use_qk_l2norm_in_kernel: int = 1,
    cu_seqlens=None,
    **kwargs,
):
    """Recalculating pre-resumed vector S_dec_stack / v_new_stack by leaf.

    The two sheets correspond to the step-by-step intermediate state of the kelnel forward wizard, which is q/k/v/g/b/w/initial_state
    . value_range can not be expressed. Here you can replay fp32 in its entirety and push it back.
    returns, ensuring consistency with the middle used in the gold reverse. The rest of the text is kept as it is.

    Returns:
        [q, k, v, g, b, w, initial_state, do, dht, S_dec_stack, v_new_stack]
    """
    if isinstance(cu_seqlens, torch.Tensor):
        cu_seqlens = cu_seqlens.tolist()
    B, T, H, K = q.shape
    V = v.shape[-1]
    device = q.device

    qf, kf, vf = q.float(), k.float(), v.float()
    gf, bf, wf = g.float(), b.float(), w.float()
    if use_qk_l2norm_in_kernel:
        q_rstd = torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6)
        k_rstd = torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)
        qn = qf * q_rstd
        kn = kf * k_rstd
    else:
        qn, kn = qf, kf

    has_init = initial_state is not None and initial_state.shape[0] > 0
    S_dec_all = []
    v_new_all = []
    if cu_seqlens is not None and len(cu_seqlens) > 0:
        N = len(cu_seqlens) - 1
        for n in range(N):
            s, e = int(cu_seqlens[n]), int(cu_seqlens[n + 1])
            S = qf.new_zeros(1, H, K, V)
            if has_init:
                S = S + initial_state[n:n + 1].float()
            for t in range(s, e):
                S_dec = S * gf[:, t].unsqueeze(-1).exp()
                erase = ((bf[:, t].unsqueeze(-1) * kn[:, t].unsqueeze(-1)) * S_dec).sum(-2)
                v_new = wf[:, t] * vf[:, t] - erase
                S = S_dec + kn[:, t].unsqueeze(-1) * v_new.unsqueeze(-2)
                S_dec_all.append(S_dec)
                v_new_all.append(v_new)
    else:
        S = qf.new_zeros(B, H, K, V)
        if has_init:
            S = S + initial_state.float()
        for t in range(T):
            S_dec = S * gf[:, t].unsqueeze(-1).exp()
            erase = ((bf[:, t].unsqueeze(-1) * kn[:, t].unsqueeze(-1)) * S_dec).sum(-2)
            v_new = wf[:, t] * vf[:, t] - erase
            S = S_dec + kn[:, t].unsqueeze(-1) * v_new.unsqueeze(-2)
            S_dec_all.append(S_dec)
            v_new_all.append(v_new)

    new_S_dec = torch.stack(S_dec_all, dim=0).to(device)
    new_v_new = torch.stack(v_new_all, dim=0).to(device)
    return [q, k, v, g, b, w, initial_state, do, dht, new_S_dec, new_v_new]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, T, H, K, V = 1, 26, 16, 37, 46
q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device="npu") * 0.1
k = torch.randn(B, T, H, K, dtype=torch.bfloat16, device="npu") * 0.1
v = torch.randn(B, T, H, V, dtype=torch.bfloat16, device="npu") * 0.1
g = torch.empty(B, T, H, K, dtype=torch.float32, device="npu").uniform_(-1.0, -0.02)
b = torch.rand(B, T, H, K, dtype=torch.bfloat16, device="npu")
w = torch.rand(B, T, H, V, dtype=torch.bfloat16, device="npu")
initial_state = torch.empty(0, H, K, V, dtype=torch.float32, device="npu")
do = torch.randn(B, T, H, V, dtype=torch.bfloat16, device="npu") * 0.1
dht = torch.empty(0, H, K, V, dtype=torch.float32, device="npu")
S_dec_stack = torch.randn(T, B, H, K, V, dtype=torch.float32, device="npu")
v_new_stack = torch.randn(T, B, H, V, dtype=torch.float32, device="npu")
dq, dk, dv, dg, db, dw, dh0 = cann_bench.gdn2_bwd(
    q, k, v, g, b, w, initial_state, do, dht, S_dec_stack, v_new_stack,
    0.164399, 1, [0, 6, 13, 26])
# dq: [1, 26, 16, 37] bfloat16, dh0: [3, 16, 37, 46] float32
```
