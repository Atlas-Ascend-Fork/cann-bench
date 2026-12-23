# Mamba2Bwd Operator API

## 1. Operator Overview

Mamba2Bwd is the reverse operator of Mamba-2 and SSD (state-space duality) chunk-scan. Forward propagation is done token by token
State $S_t = a_t \odot S_{t-1} + dt'_t\, x_t \otimes B_t$, this operator starts from `dfinal_states` Initialization
Associated state $dS$, propagate in reverse order for each token, yielding `x/dt/A/B/C/D/z/dt_bias/initial_states` gradient,
and the inverse of the dt preprocessing chain (softplus + clamp).

**Main Use Cases**:
- Training inverse of Mamba-2/SSD linear attention model
- Requires a cyclic state space model that precisely associates tokens (not approximate chunk-wise)

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- 19 tensor inputs (including 8 forward saved intermediate values) + 4 attributes
- 9 tensor outputs
- Support for GQA (`H % G == 0`), optional z-gating / initial state / D jump connection (represented by 0 length tensor as "none")
- The data type of the source case is bfloat16 (x/dt/B/C/z/dout) and float32 (A/D/ dt_bias /saved intermediate values)

## 2. Operator Definition

### Formula

Forward direction $a_t = \exp(A_h \cdot dt'_t)$,$dt'_t = \mathrm{clamp}(\mathrm{softplus}(dt_t + b_h), lo, hi)$):

$$
S_t = a_t \odot S_{t-1} + dt'_t\, x_t \otimes B_t, \qquad
y_t = C_t^\top S_t + D \odot x_t
$$

Reverse direction$dS$ Derived from… `dfinal_states` Initialization,$t = T-1 \dots 0$ Reverse order):

$$
dy = dout_t \odot \mathrm{silu}(z_t), \qquad
dz_t = dout_t \odot y_t \odot \mathrm{silu}'(z_t)
$$

$$
dC_t = S_t^\top dy, \qquad dS \mathrel{+}= dy \otimes C_t, \qquad
dD \mathrel{+}= dy \odot x_t, \qquad dx_t = D \odot dy
$$

$$
dx_t \mathrel{+}= dt'_t (dS \cdot B_t), \qquad
dB_t = dt'_t (dS^\top x_t), \qquad
ddt'_t \mathrel{+}= \sum dS \cdot (x_t \otimes B_t)
$$

$$
ddA_t = a_t \sum (dS \odot S_{t-1}), \qquad
dA_h \mathrel{+}= ddA_t\, dt'_t, \qquad
ddt'_t \mathrel{+}= ddA_t\, A_h, \qquad
dS \leftarrow a_t \odot dS
$$

dt preprocessing chain feedback:

$$
d(raw) = ddt' \cdot [lo \le sp \le hi] \cdot
\begin{cases}\sigma(raw) & raw \le 20 \\ 1 & \text{otherwise}\end{cases},
\qquad ddt_bias_h = \sum_{b,t} d(raw)
$$

GQA:$dB/dC$ Summation at each head within the group `[B,T,G,N]`.

### Implementation Recommendations

1. If z / initial_states / D / dfinal_states is `shape[0]`(Or) `numel()`) equal to 0, consider it as "none",
   Return an empty tensor for the corresponding output (`dinitial_states` Return `[0,H,P,N]`).
2. The reverse direction must be calculated in reverse order for each token (data dependency), and cannot be vectorized.
3. `a/dtr/raw/sp/sil/dsil/S_all/y_all` All are forward-saved values, consumed directly without re-calculation.
4. Output dtype:`dx` Same as above `x`,`ddt` Same as above `dt`,`dB/dC` Same as above `B/C`,`dz` Same as above `z`;
   `dA/dD/ddt_bias/dinitial_states` It is float32.

## 3. API Specification

### Prototype

```python
cann_bench.mamba2_bwd(
    x, dt, A, B, C, D, z, dt_bias, initial_states, dout, dfinal_states,
    S_all, y_all, a, dtr, raw, sp, sil, dsil,
    chunk_size, dt_softplus, dt_limit_lo, dt_limit_hi,
) -> (dx, ddt, dA, dB, dC, dD, dz, ddt_bias, dinitial_states)
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `x` | `[B,T,H,P]` | bfloat16 | Input |
| `dt` | `[B,T,H]` | bfloat16 | Original step size |
| `A` | `[H]` | float32 | Decay parameter |
| `B` | `[B,T,G,N]` | bfloat16 | SSM B |
| `C` | `[B,T,G,N]` | bfloat16 | SSM C |
| `D` | `[H]` or `[B,H,P]` | float32 | Jump connection parameter; numel() == 0 indicates none |
| `z` | `[B,T,H,P]` | bfloat16 | Gating silu input; shape[0] == 0 indicates none |
| `dt_bias` | `[H]` | float32 | Step size offset |
| `initial_states` | `[B,H,P,N]` | float32 | Initial state; shape[0] == 0 indicates none |
| `dout` | `[B,T,H,P]` | bfloat16 | Output gradient |
| `dfinal_states` | `[B,H,P,N]` | float32 | Final state gradient; shape[0] == 0 indicates none |
| `S_all` | `[T,B,H,P,N]` | float32 | Forward state at each step |
| `y_all` | `[B,T,H,P]` | float32 | Forward output at each step (including D jump connection) |
| `a` | `[B,T,H]` | float32 | Decay at each step |
| `dtr` | `[B,T,H]` | float32 | Clamp after dt' |
| `raw` | `[B,T,H]` | float32 | dt + dt_bias |
| `sp` | `[B,T,H]` | float32 | Softplus(raw) or raw |
| `sil` | `[B,T,H,P]` | float32 | Silu(z); shape[0] == 0 indicates none |
| `dsil` | `[B,T,H,P]` | float32 | Silu'(z); shape[0] == 0 indicates none |

### Attributes

| Parameter | Type | Description |
|---|---|---|
| `chunk_size` | int | Chunk size (only recorded, does not participate in reverse recursion) |
| `dt_softplus` | int | 1 indicates using softplus for dt preprocessing |
| `dt_limit_lo` | float | Lower bound of dt' |
| `dt_limit_hi` | float | Upper bound of dt' |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `dx` | `[B,T,H,P]` | Same as x | x Gradient |
| `ddt` | `[B,T,H]` | Same as dt' | Gradient of dt |
| `dA` | `[H]` | float32 | Gradient of A |
| `dB` | `[B,T,G,N]` | Same as B | Gradient of B |
| `dC` | `[B,T,G,N]` | Same as C | Gradient of C |
| `dD` | `[H]` or `[B,H,P]` | float32 | Gradient of D; when there is no D `[0]` |
| `dz` | `[B,T,H,P]` | Same as z | Gradient of z; when there is no z `[0]` |
| `ddt_bias` | `[H]` | float32 | Gradient of dt_bias |
| `dinitial_states` | `[B,H,P,N]` | float32 | Gradient of initial state; when there is no initial state `[0,H,P,N]` |

### Data Types

`x/dt/B/C/z/dout` It is bfloat16;`A/D/dt_bias/initial_states/dfinal_states` Compared with all saved values
The intermediate value is float32. The output is cast back to the corresponding input dtype.

### Constraints

- `H % G == 0` (`R = H // G`KV / The state header is reused within the group.
- Length of 0`shape[0]==0` / `numel()==0`Indicates that the corresponding optional tensor does not exist.
- `dt_limit_lo <= dt' <= dt_limit_hi`;`sp` Before softplus`dt_softplus=0`Or after softplus
- Reverse recursion is strictly token-by-token in reverse order.`dS` Multiply by a decay at the end of each step. `a_t`.

## 4. Accuracy Requirements

Golden is calculated using fp32 throughout the process. The output is cast back to the input dtype. The error between the result and golden must meet the bench requirements.
Recommendation. $10^{-3}$The relative error of bf16 is used as a reference.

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
import torch.nn.functional as F

"""
PyTorch golden reference implementation of Mamba2Bwd.

Mamba- 2 SSD cunk-scan Reverse (token-by-token) with exactness. Forward (telegram) a_t = exp(A_h ·dt'_t)）：

    S_t = a_t ⊙ S_{t-1} + dt'_t·x_t ⊗ B_t
    y_t = C_t ^T S_t (+D x_t); z door control silu(z) y_t

Reverse (dS initialized from dfinal_states, reverse-serialized):

    dy    = dout_t·silu(z_t)
    dz_t  = dout_t·y_t·silu'(z_t)
    dC_t  = S_t^T·dy ; dS += dy ⊗ C_t
    dD   += dy ⊙ x_t ; dx_t = D ⊙ dy
    dx_t += dt'_t·(dS·B_t)
    dB_t  = dt'_t·(dS^T·x_t)
    ddt'_t += Σ dS·(x_t⊗B_t)
    ddA_t = a_t·Σ(dS ⊙ S_{t-1})
    dA_h += ddA_t·dt'_t ; ddt'_t += ddA_t·A_h
    dS   <- a_t ⊙ dS

dt Preprocessor chain backshow (same as _chunk_cumsum_bwd):

    d(raw) = ddt' [lo≤sp≤hi] (raw) if 20 otherwise 1)
    ddt = d(raw) ; ddt_bias[h] = Σ_{b,t} d(raw)

Forward intermediate (S_all / y_all/a/dtr/raw/sp/sil/dsil) is prepaid by input, and gold is used only inversely.
GQA: dB/ dC group headers request and restore [B,T,G,N]. The full fp32 calculation is calculated, and the output is recast by input dtype.
"""


def mamba2_bwd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    z: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_states: torch.Tensor,
    dout: torch.Tensor,
    dfinal_states: torch.Tensor,
    S_all: torch.Tensor,
    y_all: torch.Tensor,
    a: torch.Tensor,
    dtr: torch.Tensor,
    raw: torch.Tensor,
    sp: torch.Tensor,
    sil: torch.Tensor,
    dsil: torch.Tensor,
    chunk_size: int = 64,
    dt_softplus: int = 1,
    dt_limit_lo: float = 0.0,
    dt_limit_hi: float = 1.0,
) -> tuple:
    """
    Mamba- 2 SSD chunk-scan Reverse (Integration Visible Extrosion)

    Args:
        x: Enter [B, T, H, P]
        dt: Step long original value[B, T, H]
        A: Decay Parameter [H]
        B: SSM B [B, T, G, N]
        C: SSM C [B, T, G, N]
        D: [H] or [B, H, P]; Numel()== 0 indicates none
        z: [B, T, H, P]; shape[0] == 0
        dt_bias: Step bias [H]
        initial_states: Initial state [B, H, P, N]; shape[0] = 0 means none
        dout: Output gradient [B, T, H, P]
        dfinal_states: End-state gradient [B, H, P, N]; shape[0] = 0 = none
        S_all: Forward to every step state [T, B, H, P, N] fp32
        y_all: Forward output per step (with D-cropping) [B, T, H, P] fp32
        a: Exp (dt'.A) [B, T, H] fp32
        dtr: After clamp dt' [B, T, H] fp32
        raw: dt + dt_bias [B, T, H] fp32
        sp: softplus(raw) or raw [B, T, H] fp32
        sil: silu(z) [B, T, H, P] fp32 ； shape[0] == 0 Does not mean none
        dsil: silu'(z) [B, T, H, P] fp32 ； shape[0] == 0 Does not mean none
        chunk_size: chunk size (without inverse inverse)
        dt_softplus: 1 for softplus preprocession
        dt_limit_lo: Lower bound of dt'
        dt_limit_hi: Upper bound of dt'

    Returns:
        (dx, ddt, dA, dB, dC, dD, dz, ddt_bias, dinitial_states)
    """
    device = x.device
    Bsz, T, H, P = x.shape
    G, N = B.shape[2], B.shape[3]
    R = H // G

    # Internally unified to fp32 (source implementation standard); compatible with the fp64 golden precision of the evaluator.
    # bf16 has two paths for native precision. The output is cast back to the original input dtype.
    x_dtype, dt_dtype = x.dtype, dt.dtype
    B_dtype, C_dtype, z_dtype = B.dtype, C.dtype, z.dtype
    x = x.float()
    dt = dt.float()
    A = A.float()
    B = B.float()
    C = C.float()
    D = D.float()
    z = z.float()
    dt_bias = dt_bias.float()
    initial_states = initial_states.float()
    dout = dout.float()
    dfinal_states = dfinal_states.float()
    S_all = S_all.float()
    y_all = y_all.float()
    a = a.float()
    dtr = dtr.float()
    raw = raw.float()
    sp = sp.float()
    sil = sil.float()
    dsil = dsil.float()

    xf = x.float()
    Bh = B.float().repeat_interleave(R, dim=2)   # [B,T,H,N]
    Ch = C.float().repeat_interleave(R, dim=2)
    has_z = z.shape[0] > 0
    has_init = initial_states.shape[0] > 0
    has_dD = D.numel() > 0
    Af = A.float()
    Df = D.float() if has_dD else None
    Dv = (Df.view(1, H, 1) if Df.dim() == 1
          else Df.view(1, H, P)) if has_dD else None

    S0 = (initial_states.float() if has_init
          else torch.zeros(Bsz, H, P, N, device=device))

    dof = dout.float()
    dxf = torch.zeros_like(xf)
    dBh = torch.zeros_like(Bh)
    dCh = torch.zeros_like(Ch)
    ddtp = torch.zeros_like(dtr)
    dAf = torch.zeros_like(Af)
    dDf = torch.zeros_like(Df) if has_dD else None
    dzf = (torch.zeros(Bsz, T, H, P, device=device)
           if has_z else None)
    dS = (dfinal_states.float().clone() if dfinal_states.shape[0] > 0
          else torch.zeros(Bsz, H, P, N, device=device))

    for t in reversed(range(T)):
        dy = dof[:, t] * sil[:, t] if has_z else dof[:, t]
        if has_z:
            dzf[:, t] = dof[:, t] * y_all[:, t] * dsil[:, t]
        S_t = S_all[t]
        dCh[:, t] = (S_t * dy.unsqueeze(-1)).sum(-2)          # [B,H,N]
        dS = dS + dy.unsqueeze(-1) * Ch[:, t].unsqueeze(-2)   # dy ⊗ C_t
        if has_dD:
            acc = dy * xf[:, t]                               # [B,H,P]
            dDf += acc.sum((0, 2)) if Df.dim() == 1 else acc.sum(0)
            dxf[:, t] = Dv * dy
        # S_t = a⊙S_{t-1} + dt'·x⊗B
        dxf[:, t] += dtr[:, t].unsqueeze(-1) * (dS * Bh[:, t].unsqueeze(-2)).sum(-1)
        dBh[:, t] = dtr[:, t].unsqueeze(-1) * (dS * xf[:, t].unsqueeze(-1)).sum(-2)
        ddtp[:, t] += (dS * (xf[:, t].unsqueeze(-1)
                             * Bh[:, t].unsqueeze(-2))).sum((-1, -2))
        S_prev = S_all[t - 1] if t > 0 else S0
        ddA = a[:, t] * (dS * S_prev).sum((-1, -2))           # [B,H]
        dAf += (ddA * dtr[:, t]).sum(0)
        ddtp[:, t] += ddA * Af
        dS = a[:, t].unsqueeze(-1).unsqueeze(-1) * dS
    dinitial = dS

    # dt preprocessing chain reverse propagation
    unclamped = (sp >= dt_limit_lo) & (sp <= dt_limit_hi)
    draw = ddtp * unclamped
    if dt_softplus:
        draw = draw * torch.where(raw <= 20.0, torch.sigmoid(raw),
                                  torch.ones_like(raw))
    ddt_bias = draw.sum((0, 1))                               # [H]

    # GQA: Summation of gradients within the group, restoring [B,T,G,N]
    dB = dBh.view(Bsz, T, G, R, N).sum(3).to(B_dtype)
    dC = dCh.view(Bsz, T, G, R, N).sum(3).to(C_dtype)

    # An empty tensor also carries the output dtype stated in the proto document (the same dtype as z),
    # Otherwise, the output dtype contract of the evaluator will penalize the float32 empty tensor.
    dz_out = dzf.to(z_dtype) if has_z else torch.empty(0, dtype=z_dtype, device=device)
    dinit_out = dinitial if has_init else torch.empty(0, H, P, N, device=device)
    return (dxf.to(x_dtype), draw.to(dt_dtype), dAf, dB, dC,
            dDf if has_dD else torch.empty(0, device=device),
            dz_out, ddt_bias, dinit_out)


def _forward_intermediates(x, dt, A, B, C, D, z, dt_bias, initial_states,
                           dt_softplus, dt_limit_lo, dt_limit_hi):
    """Recalculate the saved mid-point (all fp32) by the source front.

    returns (S_all [T,B,H,P,N], y_all [B,T,H,P], a [B,T,H], dtr [B,T,H],
    raw [B,T,H], sp [B,T,H], sil [B,T,H,P] or [0] Ibid.
    """
    device = x.device
    Bsz, T, H, P = x.shape
    G, N = B.shape[2], B.shape[3]
    R = H // G

    xf = x.float()
    Bh = B.float().repeat_interleave(R, dim=2)
    Ch = C.float().repeat_interleave(R, dim=2)
    has_z = z.shape[0] > 0
    has_init = initial_states.shape[0] > 0
    has_dD = D.numel() > 0

    raw = dt.float() + dt_bias.float()
    sp = F.softplus(raw) if dt_softplus else raw
    dtr = sp.clamp(dt_limit_lo, dt_limit_hi)
    a = (dtr * A.float()).exp()
    Dv = None
    if has_dD:
        Df = D.float()
        Dv = Df.view(1, H, 1) if Df.dim() == 1 else Df.view(1, H, P)

    S = (initial_states.float().clone() if has_init
         else torch.zeros(Bsz, H, P, N, device=device))
    S_all = torch.empty(T, Bsz, H, P, N, device=device)
    y_all = torch.empty(Bsz, T, H, P, device=device)
    for t in range(T):
        S = (a[:, t].unsqueeze(-1).unsqueeze(-1) * S
             + (dtr[:, t].unsqueeze(-1).unsqueeze(-1)
                * xf[:, t].unsqueeze(-1)) * Bh[:, t].unsqueeze(-2))
        S_all[t] = S
        y_all[:, t] = (S * Ch[:, t].unsqueeze(-2)).sum(-1)
    if has_dD:
        y_all = y_all + xf * Dv.unsqueeze(0)

    if has_z:
        zf = z.float()
        sig = torch.sigmoid(zf)
        sil = zf * sig
        dsil = sig * (1.0 + zf * (1.0 - sig))
    else:
        sil = torch.empty(0, device=device)
        dsil = torch.empty(0, device=device)

    return S_all, y_all, a, dtr, raw, sp, sil, dsil


def get_input(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    z: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_states: torch.Tensor,
    dout: torch.Tensor,
    dfinal_states: torch.Tensor,
    S_all: torch.Tensor,
    y_all: torch.Tensor,
    a: torch.Tensor,
    dtr: torch.Tensor,
    raw: torch.Tensor,
    sp: torch.Tensor,
    sil: torch.Tensor,
    dsil: torch.Tensor,
    chunk_size: int = 64,
    dt_softplus: int = 1,
    dt_limit_lo: float = 0.0,
    dt_limit_hi: float = 1.0,
    **kwargs,
) -> list:
    """Recalculates the pre-varication intermediate by leaf (S_all / y_all/a/dtr/raw/sp/sil/dsil).

    These sheets are a certain function of x/dt/A/B/C/D/z/dt_bias, which cannot be expressed in single-space value_range;
    Here you can reset the source in full by fp32 and return with a push-back to ensure that the forward vector used for the reverse push is consistent.
    Leaf input (x/dt/A/B/C/D/z/dt_bias/initial_states/dout/dfinal_states) remains as it is.

    Returns:
        19 sizes in the same order as the gold signature.
    """
    new_S_all, new_y_all, new_a, new_dtr, new_raw, new_sp, new_sil, new_dsil = \
        _forward_intermediates(x, dt, A, B, C, D, z, dt_bias, initial_states,
                               bool(dt_softplus), float(dt_limit_lo), float(dt_limit_hi))
    return [x, dt, A, B, C, D, z, dt_bias, initial_states, dout, dfinal_states,
            new_S_all, new_y_all, new_a, new_dtr, new_raw, new_sp, new_sil, new_dsil]
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

Bsz, T, H, P, G, N = 1, 64, 8, 32, 1, 48
x = torch.randn(Bsz, T, H, P, dtype=torch.bfloat16, device="npu")
dt = torch.randn(Bsz, T, H, dtype=torch.bfloat16, device="npu")
A = -torch.rand(H, dtype=torch.float32, device="npu") * 8
B = torch.randn(Bsz, T, G, N, dtype=torch.bfloat16, device="npu")
C = torch.randn(Bsz, T, G, N, dtype=torch.bfloat16, device="npu")
D = torch.randn(H, dtype=torch.float32, device="npu")
z = torch.randn(Bsz, T, H, P, dtype=torch.bfloat16, device="npu")
dt_bias = torch.randn(H, dtype=torch.float32, device="npu") - 3
initial_states = torch.empty(0, H, P, N, dtype=torch.float32, device="npu")
dout = torch.randn(Bsz, T, H, P, dtype=torch.bfloat16, device="npu")
dfinal_states = torch.empty(0, H, P, N, dtype=torch.float32, device="npu")
# It is sufficient if the shape of the intermediate quantities is correct (actually determined by the forward pass).
S_all = torch.randn(T, Bsz, H, P, N, dtype=torch.float32, device="npu")
y_all = torch.randn(Bsz, T, H, P, dtype=torch.float32, device="npu")
a = torch.rand(Bsz, T, H, dtype=torch.float32, device="npu")
dtr = torch.rand(Bsz, T, H, dtype=torch.float32, device="npu")
raw = torch.randn(Bsz, T, H, dtype=torch.float32, device="npu")
sp = torch.rand(Bsz, T, H, dtype=torch.float32, device="npu")
sil = torch.randn(Bsz, T, H, P, dtype=torch.float32, device="npu")
dsil = torch.rand(Bsz, T, H, P, dtype=torch.float32, device="npu")

dx, ddt, dA, dB, dC, dD, dz, ddt_bias, dh0 = cann_bench.mamba2_bwd(
    x, dt, A, B, C, D, z, dt_bias, initial_states, dout, dfinal_states,
    S_all, y_all, a, dtr, raw, sp, sil, dsil,
    128, 1, 0.0, 1.0,
)
```
