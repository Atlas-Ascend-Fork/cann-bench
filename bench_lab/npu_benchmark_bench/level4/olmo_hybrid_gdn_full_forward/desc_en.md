# OlmoHybridGdnFullForward Operator API

## 1. Operator Overview

OLMo hybrid Gated Delta Net (GDN) full forward: First, the hidden state completes QKV and gating projection, then causal depthwise one-dimensional convolution with SiLU to obtain query/key/value; then expand according to GQA, and execute the gating delta rule in a chunkwise manner, finally perform per-head gating RMSNorm and output projection

**Main Use Cases**:
- Forward inference of OLMo hybrid linear attention model
- Need linear attention layer for long-sequence modeling with gating delta rule

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Input:`hidden_states`/`output_buffer` is `[T, C]`Projection weights and each gating parameter are explicit inputs
- Output:`[T, C]`, and the dtype is consistent with `hidden_states` The output dtype must be consistent with...
- Golden internal fp32 computation, output backcast input dtype
- Source implementation `Model.forward` of `projected_qkvg/proj_b/proj_a` Calculated within golden using explicit projection weights, all weights are proto input

## 2. Operator Definition

### Formula

$$
\begin{aligned}
qkv\_gate &= X W_{qkvg}^\top,\quad b = X W_b^\top,\quad a = X W_a^\top \\
mixed &= \mathrm{SiLU}(\mathrm{causal\_depthwise\_conv1d}(qkv\_gate)) \\
g &= -\exp(A\_log) \odot \mathrm{softplus}(a + dt\_bias),\quad \beta = 2\sigma(b) \\
o &= \mathrm{ChunkGatedDeltaRule}(q, k, v, g, \beta) \\
y &= \left(\mathrm{RMSNorm}(o) \odot \mathrm{SiLU}(gate)\right) W_o
\end{aligned}
$$

`ChunkGatedDeltaRule` Using 64 as block length, processing is done token by token `S <- S * exp(g_t); v_new = w_t*v_t - (b_t*k_t)^T S; S <- S + k_t⊗v_new; o_t = (scale*q_t)^T S` Rewritten as block-level matrix operations with state propagation between blocks, equivalent to token-by-token recursion

## 3. API Specification

### Prototype

```python
cann_bench.olmo_hybrid_gdn_full_forward(Tensor hidden_states, Tensor output_buffer, Tensor w_qkvg, Tensor w_b, Tensor w_a, Tensor w_conv1d, Tensor dt_bias, Tensor A_log, Tensor w_o_norm, Tensor w_o_proj, int num_heads_k, int num_heads_v, int head_k_dim, int head_v_dim, int conv_kernel_size) -> Tensor output
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| hidden_states | Tensor | Required | Input hidden state `[T, C]` |
| output_buffer | Tensor | Required | Output buffer `[T, C]`Content is overwritten by the result |
| w_qkvg | Tensor | Required | QKV integrated with gating for projection weights `[2*nk*hk + 2*nv*hv, C]` |
| w_b | Tensor | Required | Erase gate projection weights `[nv, C]` |
| w_a | Tensor | Required | Decay projection weights `[nv, C]` |
| w_conv1d | Tensor | Required | Causal depthwise convolution weights `[2*nk*hk + nv*hv, conv_kernel_size]` |
| dt_bias | Tensor | Required | Time step offset `[nv]`, float32 |
| A_log | Tensor | Required | Decay parameter numerical value `[nv]`, float32 |
| w_o_norm | Tensor | Required | Output RMSNorm weights `[hv]`, float32 |
| w_o_proj | Tensor | Required | Output projection weights `[C, nv*hv]` |
| num_heads_k | int | Required | Number of key/query heads |
| num_heads_v | int | Required | Number of value heads |
| head_k_dim | int | Required | Dimension of key/query heads |
| head_v_dim | int | Required | Dimension of value heads |
| conv_kernel_size | int | Required | Length of causal convolution kernel |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| output | `[T, C]` | and `hidden_states` same | Full forward output |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `hidden_states`,`output_buffer` All shapes are `[T, C]`
- `num_heads_v` It must be a permutation of `num_heads_k` Integer multiples of (GQA)
- `w_qkvg` Number of rows is `2*num_heads_k*head_k_dim + 2*num_heads_v*head_v_dim`
- `w_conv1d` Number of rows is `2*num_heads_k*head_k_dim + num_heads_v*head_v_dim`
- `w_o_proj` The shape is `[C, num_heads_v*head_v_dim]`;`dt_bias`/`A_log` Length `num_heads_v`
- `A_log`,`dt_bias` Pinned to before calculation `[-3, 3]`Consistent with source implementation
- Uniformly used fp32 internally during calculation, output backcast as `hidden_states` Data type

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
PyTorch golden reference implementation of OlmoHybridGdnFullForward.

OLMo Mixed Gated Delta Net (GDN) All Forwards: QKV/ Door Control Projection, Cause and effect depthwise volume,
Door control delta rule branch push, per-head door control RMSNorm and output projection. fp32 calculates,
Output Castback Enter dtype.

Formula:
    qkv_gate = X W_qkvg^T,  b = X W_b^T,  a = X W_a^T
    mixed = SiLU(causal_depthwise_conv1d(qkv_gate))
    g = -exp(A_log) * softplus(a + dt_bias),  beta = sigmoid(b) * 2
    chunkwise gated delta rule over (q, k, v, g, beta) -> o
    o = RMSNorm(o) * SiLU(gate) ,  y = o W_o
"""

_LN2 = math.log(2.0)
_CHUNK = 64


def _rms_norm(x, normalized_shape, weight=None, eps=1e-5):
    dims = tuple(range(-len(normalized_shape), 0))
    variance = x.pow(2).mean(dims, keepdim=True)
    out = x * torch.rsqrt(variance + eps)
    if weight is not None:
        out = out * weight
    return out


def _silu(x):
    return x * torch.sigmoid(x)


def _chunk_all(qf, kf, vf, gf, bf):
    """The whole sequence is being pushed in a block (each header gate control)."""
    batch, seq_len, heads, key_dim = qf.shape
    val_dim = vf.shape[-1]
    dev = qf.device
    chunk = _CHUNK
    pad_len = ((seq_len + chunk - 1) // chunk) * chunk
    pad = pad_len - seq_len
    qp = torch.nn.functional.pad(qf.transpose(1, 2), (0, 0, 0, pad))
    kp = torch.nn.functional.pad(kf.transpose(1, 2), (0, 0, 0, pad))
    vp = torch.nn.functional.pad(vf.transpose(1, 2), (0, 0, 0, pad))
    gp = torch.nn.functional.pad(gf.transpose(1, 2), (0, pad))
    bp = torch.nn.functional.pad(bf.transpose(1, 2), (0, pad))

    state = torch.zeros(batch, heads, key_dim, val_dim, device=dev, dtype=torch.float32)
    out = torch.zeros(batch, heads, pad_len, val_dim, device=dev, dtype=torch.float32)
    eye = torch.eye(chunk, device=dev, dtype=torch.float32).expand(batch, heads, chunk, chunk).clone()
    num_chunks = pad_len // chunk
    for c in range(num_chunks):
        qc = qp[:, :, c * chunk:(c + 1) * chunk]
        kc = kp[:, :, c * chunk:(c + 1) * chunk]
        vc = vp[:, :, c * chunk:(c + 1) * chunk]
        gc = gp[:, :, c * chunk:(c + 1) * chunk]
        bc = bp[:, :, c * chunk:(c + 1) * chunk]

        gk = gc.cumsum(2) / _LN2
        gl = torch.exp2(gk[:, :, -1:])
        decay = torch.exp2(torch.clamp(gk.unsqueeze(3) - gk.unsqueeze(2), max=0.0))

        qg = qc * torch.exp2(gk).unsqueeze(-1)
        kg = kc * torch.exp2(gk[:, :, -1:] - gk).unsqueeze(-1)

        aqk = torch.tril(torch.einsum(
            'bhik,bhjk,bhijk->bhij', qc, kc, decay.unsqueeze(-1)), diagonal=0)
        lower = torch.tril(torch.einsum(
            'bhik,bhjk,bhijk->bhij', kc, kc, decay.unsqueeze(-1))
            * bc.unsqueeze(-1), diagonal=-1)
        a_plus_l = eye + lower

        w = torch.linalg.solve_triangular(
            a_plus_l, bc.unsqueeze(-1) * kc * torch.exp2(gk).unsqueeze(-1),
            upper=False, unitriangular=True)
        u = torch.linalg.solve_triangular(
            a_plus_l, bc.unsqueeze(-1) * vc, upper=False, unitriangular=True)

        v_new = u - torch.einsum('bhik,bhkv->bhiv', w, state)
        out[:, :, c * chunk:(c + 1) * chunk] = torch.einsum('bhik,bhkv->bhiv', qg, state) \
            + torch.einsum('bhij,bhjv->bhiv', aqk, v_new)
        state = gl.unsqueeze(-1) * state + torch.einsum('bhik,bhiv->bhkv', kg, v_new)

    return out[:, :, :seq_len].transpose(1, 2).contiguous(), state


def olmo_hybrid_gdn_full_forward(
    hidden_states: torch.Tensor,
    output_buffer: torch.Tensor,
    w_qkvg: torch.Tensor,
    w_b: torch.Tensor,
    w_a: torch.Tensor,
    w_conv1d: torch.Tensor,
    dt_bias: torch.Tensor,
    A_log: torch.Tensor,
    w_o_norm: torch.Tensor,
    w_o_proj: torch.Tensor,
    num_heads_k: int,
    num_heads_v: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_kernel_size: int,
) -> torch.Tensor:
    """
    OLMo Mixed GDN Full Forward

    Formula:
        qkv_gate = X W_qkvg^T,  b = X W_b^T,  a = X W_a^T
        mixed = SiLU(causal_depthwise_conv1d(qkv_gate))
        g = -exp(A_log) * softplus(a + dt_bias),  beta = sigmoid(b) * 2
        chunkwise gated delta rule over (q, k, v, g, beta) -> o
        o = RMSNorm(o) * SiLU(gate) ,  y = o W_o

    Args:
        hidden_states: Enter hidden status[T, C]
        output_buffer: Output Buffer [T, C]
        w_qkvg: QKV merges the projection weight with the door control [2*nk*hk + 2*nv*hv, C]
        w_b: Erase door projection weight[nv, C]
        w_a: Decline projection weight [nv, C]
        w_conv1d: Causal depthwise volume weight[2*nk*hk + nv*hv, conv_kernel_size]
        dt_bias: Timestep bias [nv]
        A_log: Dialog for decay parameters [nv]
        w_o_norm: Output RMSNorm Weights[hv]
        w_o_proj: Output projection weight[C, nv*hv]
        num_heads_k: Number of key/query heads
        num_heads_v: Number of value heads
        head_k_dim: Dimension of key/query heads
        head_v_dim: Dimension of value heads
        conv_kernel_size: Length of causal convolution kernel

    Returns:
        Full Forward Output [T, C]
    """
    num_tokens = hidden_states.shape[0]
    dtype = hidden_states.dtype

    a_log = A_log.clamp(-3.0, 3.0)
    dt_bias = dt_bias.clamp(-3.0, 3.0)

    key_dim = num_heads_k * head_k_dim
    value_dim = num_heads_v * head_v_dim
    conv_dim = key_dim * 2 + value_dim

    # QKV integrated with gating projection (improved explicit weights)
    x = hidden_states.float()
    projected = torch.nn.functional.linear(x, w_qkvg.float())
    proj_b = torch.nn.functional.linear(x, w_b.float())
    proj_a = torch.nn.functional.linear(x, w_a.float())

    mixed_qkv = projected[:, :conv_dim]
    gate = projected[:, conv_dim:]

    # Causal depthwise conv1d + SiLU
    mixed_t = mixed_qkv.unsqueeze(0).transpose(1, 2)
    conv_w = w_conv1d.float().reshape(conv_dim, 1, conv_kernel_size)
    mixed_padded = torch.nn.functional.pad(mixed_t, (conv_kernel_size - 1, 0))
    mixed_conv = torch.nn.functional.conv1d(mixed_padded, conv_w, groups=conv_dim)
    mixed_conv = mixed_conv.squeeze(0).transpose(0, 1)
    mixed_conv = _silu(mixed_conv)

    query = mixed_conv[:, :key_dim].reshape(num_tokens, num_heads_k, head_k_dim)
    key = mixed_conv[:, key_dim:2 * key_dim].reshape(num_tokens, num_heads_k, head_k_dim)
    value = mixed_conv[:, 2 * key_dim:].reshape(num_tokens, num_heads_v, head_v_dim)

    # Expand GQA
    if num_heads_v > num_heads_k:
        ratio = num_heads_v // num_heads_k
        query = query.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(num_tokens, num_heads_v, head_k_dim)
        key = key.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(num_tokens, num_heads_v, head_k_dim)

    # Gating (fp32)
    g = -a_log.float().exp().unsqueeze(0) * torch.nn.functional.softplus(
        proj_a.float() + dt_bias.unsqueeze(0))
    beta = torch.sigmoid(proj_b.float()) * 2.0

    q_f = query.float().unsqueeze(0)
    k_f = key.float().unsqueeze(0)
    v_f = value.float().unsqueeze(0)
    g_f = g.float().unsqueeze(0)
    b_f = beta.float().unsqueeze(0)
    scale = 1.0 / math.sqrt(head_k_dim)

    k_f = k_f / (torch.norm(k_f, dim=-1, keepdim=True) + 1e-6)
    q_f = q_f / (torch.norm(q_f, dim=-1, keepdim=True) + 1e-6) * scale

    core_out, _ = _chunk_all(q_f, k_f, v_f, g_f, b_f)
    core_out = core_out[0].to(dtype)

    # Per-head gating RMSNorm + SiLU
    gate = gate.reshape(num_tokens, num_heads_v, head_v_dim).clamp(-10.0, 10.0)
    core_flat = core_out.reshape(-1, head_v_dim)
    gate_flat = gate.reshape(-1, head_v_dim)
    normed = _rms_norm(core_flat.float(), (head_v_dim,), weight=w_o_norm.float())
    core_normed = normed * gate_flat.float() * torch.sigmoid(gate_flat.float())

    core_reshaped = core_normed.reshape(num_tokens, value_dim)
    output = torch.nn.functional.linear(core_reshaped, w_o_proj.float())
    return output.to(dtype)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

T, C = 1, 3840
nk, nv, hk, hv, ksz = 30, 30, 96, 128, 4
key_dim, value_dim = nk * hk, nv * hv
hidden_states = torch.randn(T, C, dtype=torch.bfloat16, device="npu")
output_buffer = torch.empty(T, C, dtype=torch.bfloat16, device="npu")
w_qkvg = torch.randn(2 * key_dim + 2 * value_dim, C, dtype=torch.bfloat16, device="npu") * 0.05
w_b = torch.randn(nv, C, dtype=torch.bfloat16, device="npu") * 0.05
w_a = torch.randn(nv, C, dtype=torch.bfloat16, device="npu") * 0.05
w_conv1d = torch.randn(2 * key_dim + value_dim, ksz, dtype=torch.bfloat16, device="npu") * 0.1
dt_bias = torch.randn(nv, dtype=torch.float32, device="npu")
A_log = torch.randn(nv, dtype=torch.float32, device="npu")
w_o_norm = torch.ones(hv, dtype=torch.float32, device="npu")
w_o_proj = torch.randn(C, value_dim, dtype=torch.bfloat16, device="npu") * 0.05
y = cann_bench.olmo_hybrid_gdn_full_forward(hidden_states, output_buffer, w_qkvg, w_b, w_a, w_conv1d, dt_bias, A_log, w_o_norm, w_o_proj, nk, nv, hk, hv, ksz)
# y.shape == (1, 3840)
```
