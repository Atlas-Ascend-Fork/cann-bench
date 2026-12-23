# kimi_delta_attention Operator API

Versions: 2026 - 09 - 15 v0. 2. Included in the next version's new topic preview (Issue # 177). The author declares that L4 is used for loader classification, formal Level recording, and NPU verification will be completed separately.

## 1. Operator Overview

Core of Kimi Delta Attention's gating state recursion; optional QK normalization; output sequence and final state.

Reference calculation process: Q/K L2 normalization (optional) → Channel-wise Exp decay → State reading and residual → Rank-1 state update → Q reads output + final state.

### Evaluation boundary of this evaluation

Includes QK normalization switch, channel-wise log gate, Delta residual update, cross-token state dependency, and final state output.
Does not include QKV linear projection, short convolution, gating parameter generation, output gating/RMSNorm, output projection, reverse or variable-length cu_seqlens.
This task freezes the KDA core of Kimi Linear, but does not claim to be exactly the same as the entire parameterization of Kimi K3.

## 2. Operator Definition


Let the normalized query and key be $q_t,k_t$(Directly use input when attributes are turned off).
\[
\bar H_t=\operatorname{diag}(e^{g_t})H_{t-1},\quad
r_t=v_t-k_t^T\bar H_t,\quad
H_t=\bar H_t+\beta_t k_t r_t^T,\quad
y_t=\mathrm{scale}\,q_t^T H_t.
\]
Normalization strictly uses $x/\sqrt{\sum x^2+10^{-6}}$First, decay the values, then calculate the residuals. The output is generated using the updated state.
Blocking the sequence is a choice of implementation, not a semantic attribute; any block transfer of the final state must be equivalent to processing the entire segment at once.


## 3. API Specification

```text
kimi_delta_attention(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor initial_state, bool use_qk_l2norm=True, float scaleValue=-1.0) -> (Tensor y, Tensor final_state)
```

### Input

| Parameter | Shape | dtype | Meaning |
|---|---|---|---|
| `q` | `[B,T,H,Dk]` | float16 / bfloat16 / float32 | Unnormalized or directly used query |
| `k` | `[B,T,H,Dk]` | float16 / bfloat16 / float32 | Key; normalization is part of the evaluated calculation. |
| `v` | `[B,T,H,Dv]` | float16 / bfloat16 / float32 | Value |
| `g` | `[B,T,H,Dk]` | float32 | Channel-wise natural logarithm decay per token/key; not cumulative gate. |
| `beta` | `[B,T,H]` | float32 | Directly given the writing intensity [0,1]; no longer sigmoid. |
| `initial_state` | `[B,H,Dk,Dv]` | float32 | Final state is required; zero tensor when there is no history; cannot be modified in place. |

### Output

| Parameter | Shape | dtype | Meaning |
|---|---|---|---|
| `y` | `[B,T,H,Dv]` | float16 / bfloat16 / float32 | dtype is consistent with q. |
| `final_state` | `[B,H,Dk,Dv]` | float32 | Final state; must be included in the accuracy comparison. |

### Supports range and constraints

B∈ [1,4], T∈ [1,512], H∈ [1,16], Dk/Dv∈ [1,128]; rectangular states and misaligned dimensions are allowed.
q/k/v have the same dtype; g, beta, and initial_state are equivalent to FP32; all inputs are finite, g∈ [-5,0], beta∈ [0,1].
When normalization is enabled, q/k∈ [-1,1]; when normalization is disabled, q/k∈ [-0.05,0.05] to maintain the numerical range of finite sequences; v/state∈ [-0.5,0.5].
scaleValue has a finite number of values, positive values≤ 1; negative values represent automatic scaling. initial_state is required and read-only; it cannot be verified without considering the final state of y.

The API only defines a limited number of valid inputs, and does not mix expected exceptions into the 20 scoring cases. This version does not make NaN/Inf semantic commitments. The shape checks in the code do not mean that all valid domains have been exhaustively checked.

## 4. Accuracy Requirements

Golden/bench uses the core calculation of FP32, y is converted back to the input dtype; the final state remains FP32. The oracle provides FP64 input to the evaluator, and the output remains FP64; false FP64 falls back is not allowed.
Independent CPU self-test uses: FP32 `rtol=1e-4, atol=1e-5`; FP16 `rtol=3e-3, atol=3e-4`; BF16 `rtol=2e-2, atol=2e-3`; final state `rtol=2e-4, atol=2e-5`.
These are the verification thresholds for this package, and do not cover the official accuracy checker of the repository. For official launch, it is still necessary to use the repository checker and the same accuracy reference to verify the NPU candidates. Thresholds at the operator level that have not been calibrated on real machines are not written down.
This implementation does not promise to be identical bit by bit with publicly available low-precision kernels, and cannot use the speed of the serial/block PyTorch Golden as a competitive performance baseline.

## 5. Standard Golden Code

The content below is word-for-word consistent with the golden.py in the same directory, with the same entry points, oracle, and bench signatures.

```python
#!/usr/bin/python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
# See the repository LICENSE for the full text.

"""KDA forward core: normalized queries/keys and fine-grained delta recurrence.

The equations follow Kimi Linear, arXiv:2510.26692v1, Eq. (1).
The benchmark contract deliberately fixes equal query/key/value head counts,
key-first states, preactivated log decay/beta, and always returns the final state.
This is an independently written reference, not a model layer or FLA wrapper.
"""

import math
from typing import Tuple

import numpy as np
import torch


def _check_inputs(q, k, v, g, beta, initial_state, use_qk_l2norm, scaleValue):
    """Check metadata only; finite/value-domain checks belong to case validation."""
    if q.ndim != 4 or min(q.shape) <= 0:
        raise ValueError("q must have nonempty shape [B,T,H,Dk]")
    batch, length, heads, key_dim = q.shape
    if k.shape != q.shape or g.shape != q.shape:
        raise ValueError("k and g must have the same shape as q")
    if v.ndim != 4 or v.shape[:3] != q.shape[:3] or v.shape[3] <= 0:
        raise ValueError("v must have shape [B,T,H,Dv]")
    if beta.shape != (batch, length, heads):
        raise ValueError("beta must have shape [B,T,H]")
    if initial_state.shape != (batch, heads, key_dim, v.shape[3]):
        raise ValueError("initial_state must have shape [B,H,Dk,Dv]")
    allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    if q.dtype not in allowed_dtypes or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("q, k and v must share a supported floating-point dtype")
    if any(t.dtype not in (torch.float32, torch.float64) for t in (g, beta, initial_state)):
        raise TypeError("g, beta and initial_state must be FP32 (or FP64 for oracle checks)")
    if any(t.device != q.device for t in (k, v, g, beta, initial_state)):
        raise ValueError("all tensor inputs must be on the same device")
    if not isinstance(use_qk_l2norm, bool):
        raise TypeError("use_qk_l2norm must be bool")
    if isinstance(scaleValue, bool) or not isinstance(scaleValue, (int, float)):
        raise TypeError("scaleValue must be a finite number")
    if not math.isfinite(scaleValue):
        raise ValueError("scaleValue must be finite")
    return key_dim ** -0.5 if scaleValue <= 0 else float(scaleValue)


def kimi_delta_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    use_qk_l2norm: bool = True,
    scaleValue: float = -1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (y [B,T,H,Dv], final_state [B,H,Dk,Dv]).

    g is per-token natural-log decay, not a cumulative log gate or raw logit.
    beta is an already activated update strength in [0,1]. Neither is activated
    again. Normalization uses sqrt(sum(x*x)+1e-6), and scale multiplies q only.
    scaleValue <= 0 selects 1/sqrt(Dk); a positive value selects an explicit scale.
    FP16/BF16/FP32 inputs accumulate in FP32. FP64 input is supported solely for
    developer precision checking and accumulates in FP64.
    """
    scale = _check_inputs(q, k, v, g, beta, initial_state, use_qk_l2norm, scaleValue)
    accumulation_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    query = q.to(accumulation_dtype)
    key = k.to(accumulation_dtype)
    value = v.to(accumulation_dtype)
    decay = g.to(accumulation_dtype).exp()
    update_strength = beta.to(accumulation_dtype)
    if use_qk_l2norm:
        query = query * torch.rsqrt(query.square().sum(dim=-1, keepdim=True) + 1e-6)
        key = key * torch.rsqrt(key.square().sum(dim=-1, keepdim=True) + 1e-6)
    query = query * scale

    memory = initial_state.to(accumulation_dtype).clone()
    output = torch.empty(value.shape, dtype=accumulation_dtype, device=q.device)
    for token in range(q.shape[1]):
        faded_memory = memory * decay[:, token].unsqueeze(-1)
        token_key = key[:, token]
        predicted_value = torch.sum(faded_memory * token_key.unsqueeze(-1), dim=-2)
        correction = (value[:, token] - predicted_value) * update_strength[:, token].unsqueeze(-1)
        memory = faded_memory + token_key.unsqueeze(-1) * correction.unsqueeze(-2)
        output[:, token] = torch.sum(memory * query[:, token].unsqueeze(-1), dim=-2)

    state_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    return output.to(q.dtype), memory.to(state_dtype)


def kimi_delta_attention_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    use_qk_l2norm: bool = True,
    scaleValue: float = -1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Independent CPU/NumPy FP64 oracle, using value-first recurrent states.

    The evaluator's FP64 inputs and outputs stay FP64 throughout. This path
    uses independent contractions, a transposed state layout and a different
    array library. It is validation-only, not a performance baseline.
    Work is O(B*T*H*Dk*Dv), with no quadratic-in-sequence intermediate.
    """
    scale = _check_inputs(q, k, v, g, beta, initial_state, use_qk_l2norm, scaleValue)

    def as_array(tensor):
        return tensor.detach().to(device="cpu", dtype=torch.float64).numpy().copy()

    query, key, value = (as_array(tensor) for tensor in (q, k, v))
    log_decay, strength = as_array(g), as_array(beta)
    memory_vk = np.swapaxes(as_array(initial_state), -1, -2)
    if use_qk_l2norm:
        query = query / np.sqrt(np.sum(query * query, axis=-1, keepdims=True) + 1e-6)
        key = key / np.sqrt(np.sum(key * key, axis=-1, keepdims=True) + 1e-6)
    output = np.empty(value.shape, dtype=np.float64)
    for token in range(q.shape[1]):
        kt = key[:, token]
        vt = value[:, token]
        memory_vk = memory_vk * np.exp(log_decay[:, token])[..., None, :]
        projected = np.squeeze(memory_vk @ kt[..., None], axis=-1)
        residual = (vt - projected) * strength[:, token, :, None]
        memory_vk = memory_vk + residual[..., :, None] @ kt[..., None, :]
        output[:, token] = np.squeeze(memory_vk @ (query[:, token] * scale)[..., None], axis=-1)

    y = torch.from_numpy(output.copy()).to(device=q.device, dtype=q.dtype)
    state_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    final_state = torch.from_numpy(np.swapaxes(memory_vk, -1, -2).copy()).to(
        device=q.device, dtype=state_dtype
    )
    return y, final_state


def kimi_delta_attention_bench(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    use_qk_l2norm: bool = True,
    scaleValue: float = -1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Functional placeholder only; not an optimized or NPU-validated baseline."""
    return kimi_delta_attention(q, k, v, g, beta, initial_state, use_qk_l2norm, scaleValue)
```

## 6. Test cases and acceptance

There are exactly 20 publicly available Core candidate examples. Smoke is a subset of ID, 1, 9, 15, and 18; it cannot be repeated in the scoring denominator. These examples have not been created, nor are they claimed to be Hidden examples.
Usage quotas include 4 hotspots, 4 morphologies, 3 tail blocks, 3 accuracy, 3 attributes, 2 boundaries, and 1 performance. Hotspots are the core dimensions of the model or representative scenarios, not the actual rankings of hotspots measured by the platform.

| ID | Main purpose | Summary of input dimensions | dtype | Key design considerations |
|---:|---|---|---|---|
| 1 | hotspot | [1, 64, 8, 128]; state=[1, 8, 128, 128] | float16 | typical-prefill-zero-state |
| 2 | hotspot | [1, 128, 16, 128]; state=[1, 16, 128, 128] | bfloat16 | typical-prefill-bf16 |
| 3 | hotspot | [4, 1, 16, 128]; state=[4, 16, 128, 128] | bfloat16 | batched-decode-state |
| 4 | hotspot | [2, 64, 8, 128]; state=[2, 8, 128, 128] | float16 | continuation-chunk |
| 5 | shape | [1, 1, 1, 4]; state=[1, 1, 4, 3] | float32 | tiny-rectangular-state |
| 6 | shape | [4, 32, 4, 64]; state=[4, 4, 64, 96] | float16 | batch-head-independence |
| 7 | shape | [1, 512, 4, 64]; state=[1, 4, 64, 64] | bfloat16 | long-recurrence |
| 8 | shape | [1, 128, 8, 64]; state=[1, 8, 64, 128] | float16 | rectangular-value-width |
| 9 | tail | [1, 63, 3, 63]; state=[1, 3, 63, 65] | float16 | tail-T63-D63x65 |
| 10 | tail | [1, 65, 5, 64]; state=[1, 5, 64, 96] | bfloat16 | tail-T65-H5 |
| 11 | tail | [2, 129, 2, 33]; state=[2, 2, 33, 31] | float32 | tail-T129-D33x31 |
| 12 | dtype | [1, 96, 4, 64]; state=[1, 4, 64, 64] | float32 | fp32-reference-path |
| 13 | dtype | [1, 17, 2, 32]; state=[1, 2, 32, 48] | float16 | near-zero-qk-epsilon |
| 14 | dtype | [1, 127, 4, 64]; state=[1, 4, 64, 64] | bfloat16 | strong-decay-bf16 |
| 15 | attr | [1, 31, 2, 16]; state=[1, 2, 16, 24] | float32 | no-normalization-explicit-scale |
| 16 | attr | [1, 32, 4, 64]; state=[1, 4, 64, 64] | float16 | no-decay-explicit-scale |
| 17 | attr | [1, 8, 2, 16]; state=[1, 2, 16, 24] | bfloat16 | read-only-initial-state |
| 18 | boundary | [1, 7, 2, 16]; state=[1, 2, 16, 24] | float32 | zero-query-key-state-output |
| 19 | boundary | [1, 17, 3, 32]; state=[1, 3, 32, 48] | float16 | channel-decay-no-write |
| 20 | perf | [1, 256, 16, 128]; state=[1, 16, 128, 128] | bfloat16 | bounded-recurrence-throughput |

### Input generation and fairness

KDA does not require get_input; the general DataGenerator is generated based on each input range, and normalization must remain within the operator.
Testing with fixed seeds ensures reproducibility, and non-structured values are re-tested with different seeds. CSV and YAML are strictly aligned, without baseline_perf_us or t_hw_us fields.

### Cost boundaries

The maximum total input-output for 20 examples is approximately 8.094 MiB, all of which are less than 1GB. This version does not force an expansion of attention/recursive tasks to achieve large tensor proportions. S/M/L are ranked according to the workload of this operator; this is a bounded Core design, not indicating that the execution cost has passed review.
Million tokens, extremely large batches, complete model layers, and the integration of compressors/indexers are reserved for the Extended solution; NPU still requires manual review of time and peak memory usage.

### Current release conditions

This delivery includes operator definitions, reference implementations, and 20 public examples. The accuracy, performance baseline, and hardware lower bounds of NPU have not been verified; this PR does not include Ascend C implementation and does not change the existing main line scoring set.
Existing public implementations will not disappear due to name or shape changes. The scope of this task and example design do not constitute a commitment to non-reusable public code.

### References

- [Kimi Linear, v2, formula 1](https://arxiv.org/html/2510.26692v2#S3)
- [FLA is referenced for the first KDA, with fixed submissions](https://github.com/fla-org/flash-linear-attention/blob/b5d48b7d2376b7c9b344d603591cb06d93c13aea/fla/ops/kda/naive.py)
- [FLA v0. 4.0 normalization epsilon convention](https://raw.githubusercontent.com/fla-org/flash-linear-attention/v0.4.0/fla/ops/gated_delta_rule/fused_recurrent.py)
