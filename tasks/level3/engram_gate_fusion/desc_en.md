# EngramGateFusion Operator API

## 1. Operator Overview

EngramGateFusion comes from the DeepSeek Engram module (arXiv: 2601.07372). This module provides information to Transformer through N-gram hashing lookup tables.**Conditional memory.**The key path of Engram forward includes seven sub-steps: dual RMSNorm, scaling dot product gating, Sigmoid non-linearity, gating broadcast multiplication, causal expansion deep separable convolution (ShortConv), SiLU, and residual addition.

**Fusion target.**: Combine the seven sub-steps into one Ascend custom operator, eliminating the repeated read and write of the intermediate tensor represented by HBM, thereby reducing the overhead of kernel launch.

**Main Use Cases**:
- Conditional memory calculation for DeepSeek Engram module.
- N-gram conditional gating in LLM inference.
- Both Prefill and Decode stages are required (Decode is achieved through caching historical convolutional context). `conv_state` Cache of historical convolutional context)

**Operator Characteristics**:
- Difficulty level: L3 (VVFusion)
- 7 requires a tensor input, 1 requires optional state input, and 5 requires hyperparameters.
- Dual outputs: fused features + ShortConv state required for the next Decode step.

## 2. Operator Definition

### Formula

Hyperparameters set:$HC$(Number of hyper-connection channels),$D$ (hidden size),$K$(Convolutional kernel size),$\text{dil}$(Expansion rate),$\varepsilon$ (RMSNorm epsilon).

**Step 1 & 2: Dual RMSNorm**

$$
\hat{k}_{b,l,hc,d} = \text{RMSNorm}(\mathbf{keys}_{b,l,hc,:},\; \mathbf{w}^{(1)}_{hc,:},\; \varepsilon)_d
\qquad
\hat{q}_{b,l,hc,d} = \text{RMSNorm}(\mathbf{hidden}_{b,l,hc,:},\; \mathbf{w}^{(2)}_{hc,:},\; \varepsilon)_d
$$

$$
\text{RMSNorm}(\mathbf{x}, \mathbf{w}, \varepsilon) = \frac{\mathbf{x}}{\sqrt{\frac{1}{D}\sum_{d} x_d^2 + \varepsilon}} \odot \mathbf{w}
$$

**Step 3: Scaling dot product gating**

$$
r_{b,l,hc} = \frac{\sum_{d=0}^{D-1}\hat{k}_{b,l,hc,d} \cdot \hat{q}_{b,l,hc,d}}{\sqrt{D}}
$$

**Step 4: Non-linear transformation + Sigmoid**

$$
g_{b,l,hc} = \sigma\!\left(\sqrt{\max(|r_{b,l,hc}|,\;10^{-6})} \cdot \text{sign}(r_{b,l,hc})\right)
$$

**Step 5: Gating Broadcast Multiplication**

$$
V^{g}_{b,l,hc,d} = g_{b,l,hc} \cdot \mathbf{value}_{b,l,d}
$$

**Step 6: ShortConv (Causal Expansion Deep Separable Convolution + SiLU)**

$$
\mathbf{y}_{b,c,l} = \text{SiLU}\!\left(\sum_{k=0}^{K-1} W^{(\text{conv})}_{c,k} \cdot \tilde{V}^g_{b,c,\;l-k\cdot\text{dil}}\right), \quad \tilde{V}^g = \text{RMSNorm}(V^g, \mathbf{w}^{(c)}, \varepsilon)
$$

**Step 7: Residual Addition**

$$
\mathbf{output}_{b,l,hc,d} = V^{g}_{b,l,hc,d} + \text{conv\_out}_{b,l,hc,d}
$$

### Key Properties

- **Causal Nature**: ShortConv only performs left-side padding, position $l$ The output depends only on $l$ and the positions before it
- **Decode state cache**: Single-step Decode is required `conv_state`(History cache of length $(K-1)\cdot\text{dil}$ to preserve historical context
- **No bias**: All RMSNorm and Conv1d have no bias parameter.
- **Gating Protection**:`clamp_min(1e-6)` Used to avoid instability near minima and maintain consistency with reference implementations

## 3. API Specification

### Prototype

```python
cann_bench.engram_gate_fusion(
    Tensor keys,
    Tensor hidden_states,
    Tensor value,
    Tensor norm1_weight,
    Tensor norm2_weight,
    Tensor conv_norm_weight,
    Tensor conv_weight,
    Tensor? conv_state=None,
    int hc_mult=4,
    int hidden_size=1024,
    int kernel_size=4,
    int dilation=3,
    float norm_eps=1e-5
) -> (Tensor output, Tensor conv_state_out)
```

### Input Parameters

| Parameter | Type | Required | Shape | dtype | Description |
|------|------|------|-------|-------|------|
| keys | Tensor | Yes | [B, L, HC, D] | bfloat16 | Output of key_proj |
| hidden_states | Tensor | Yes | [B, L, HC, D] | bfloat16 | Transformer Hidden Layer (Query) |
| value | Tensor | Yes | [B, L, D] | bfloat16 | Output of value_proj |
| norm1_weight | Tensor | Yes | [HC, D] | float32 | γ Weight of key-RMSNorm |
| norm2_weight | Tensor | Yes | [HC, D] | float32 | γ Weight of query-RMSNorm |
| conv_norm_weight | Tensor | Yes | [HC, D] | float32 | γ Weight of RMSNorm within ShortConv |
| conv_weight | Tensor | Yes | [HC·D, 1, K] | float32 | Weight of Deep Separable Conv1d (no bias) |
| conv_state | Tensor | No | [B, HC·D, (K-1)·dil] | bfloat16 | Historical cache of ShortConv during the Decode phase; Prefill can be None |

### Hyperparameter Description

| Parameter | Type | Default | Constraints |
|------|------|--------|------|
| hc_mult | int | 4 | Number of hyper-connection channels in HC must equal `keys.shape[2]` |
| hidden_size | int | 1024 | Hidden layer dimension per channel must equal `keys.shape[3]` |
| kernel_size | int | 4 | Convolution kernel size in ShortConv must equal `conv_weight.shape[2]` |
| dilation | int | 3 | ShortConv Expansion Rate = max_ngram_size |
| norm_eps | float | 1e-5 | ε for all RMSNorm |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| output | [B, L, HC, D] | bfloat16 | Fusion-Result Engram Output |
| conv_state_out | [B, HC·D, (K-1)·dil] | bfloat16 | Updated ShortConv cache for use in the next step of Decode |

### Data Types

| Input | dtype |
|------|-------|
| Activation (keys / hidden_states / value / conv_state) | bfloat16 |
| Weights (norm1_weight / norm2_weight / conv_norm_weight / conv_weight) | float32 (can be cast to activation type during calculation) |
| Output (output / conv_state_out) | bfloat16 (consistent with value) |

### Constraints

- `keys`, `hidden_states` Must be a 4D tensor with shape [B, L, HC, D]
- `value` Must be a 3D tensor with shape [B, L, D]
- Dimension alignment:`HC == hc_mult`,`D == hidden_size`
- `keys` / `hidden_states` / `value` B, L, D must be consistent
- `conv_weight` Shape must be [HC ·D, 1, K], and K == kernel_size
- L is a dynamic dimension; operators must support variable sequence lengths
- In Decode single-step mode (L = 1), this must be provided `conv_state`In Prefill mode `conv_state` Can be None (internal left padding processing)
- `raw_gate` Middle `clamp_min(1e-6)` Cannot be omitted
- All RMSNorm and Conv1d have no bias parameters

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch,`keys` / `hidden_states` / `value` / `conv_state` Shared) | 1 ~ 256 | cases.csv measured for 1 to 8 |
| `L`(Sequence length,`keys` / `hidden_states` / `value` Shared) | 1 ~ 4096 | cases.csv measured 1 ~ 2048; Decode single-step `L=1` Must be provided `conv_state` |
| `HC` (hyper-connection,`keys` / `hidden_states` / `norm1_weight` / `norm2_weight` / `conv_norm_weight` Shared) | 1 ~ 16 | cases.csv measured 2 / 4 / 8; Must equal `hc_mult` |
| `D` (hidden size,`keys` / `hidden_states` / `value` / `norm*_weight` Shared) | 64 ~ 2048 | cases.csv measured 256 / 512 / 769 / 1024; Must equal `hidden_size`; No requirement for 2 power (measured with prime number 769) |
| `conv_weight.shape[0]`(Deep separable Conv1d channels) | = `HC * D` | cases.csv measured against 1024 / 2048 / 3076 / 4096 / 8192 |
| `conv_weight.shape[1]` | Fixed 1 | depthwise,`groups = HC*D` |
| `K` (`conv_weight.shape[2]`, convolutional kernel | 1 ~ 16 | cases.csv measured against 4 / 8; must equal `kernel_size` |
| `conv_state.shape[2]` | = `(K-1) * dilation` | cases.csv measured against 9 (K= 4, dil= 3) |
| `hc_mult` | 1 ~ 16 | cases.csv measured against 2/4/8 |
| `hidden_size` | 64 ~ 2048 | cases.csv measured against 256 / 512 / 769 / 1024 |
| `kernel_size` | 1 ~ 16 | Measured values of cases.csv are 4 / 8 |
| `dilation` | 1 ~ 16 | Measured values of cases.csv are 1 / 3 |
| `norm_eps` | (0, 1) | cases.csv measured against 1e-5 |
| Activation range (`keys` / `hidden_states` / `value` / `conv_state`) | bfloat16 can represent a range | Measured values of cases.csv are [-0.1, 0.1] / [-0.01, 0.01] |
| Weight range (`norm*_weight` / `conv_weight`) | float32 can represent a range | Measured values of cases.csv are [-0.1, 0.1] / [-0.01, 0.01] |

Constraints:`HC == hc_mult`,`D == hidden_size`,`conv_weight.shape == [HC*D, 1, kernel_size]`; Decode mode (`L=1`) must have a shape of `[B, HC*D, (K-1)*dilation]` of `conv_state`, Prefill mode `conv_state` can be None (internal left padding).

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**:

1. Mean relative error (MERE): The mean relative error across the sampling points.

   $$
   \text{MERE} = \text{avg}(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

2. Maximum relative error (MARE): The maximum relative error across the sampling points.

   $$
   \text{MARE} = \max(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

**Pass Criteria**:

| Data Types | FLOAT16 | BFLOAT16 | FLOAT32 | HiFLOAT32 | FLOAT8 E4M3 | FLOAT8 E5M2 |
|----------|---------|----------|---------|-----------|-------------|-------------|
| **Pass Threshold** | 2^-10 | 2^-7 | 2^-13 | 2^-11 | 2^-3 | 2^-2 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

### Key accuracy strategy

- Dot product gating (`raw_gate`) performs multiplication and accumulation in FP32
- `sqrt`,`sigmoid` Calculated in FP32 and then converted to activation dtype
- Convolution input and `conv_weight` must have the same dtype (it is recommended to `conv_weight` cast to activation dtype)

## 5. Standard Golden Code

```python
import math
import torch
import torch.nn.functional as F


def engram_gate_fusion(
    keys: torch.Tensor,
    hidden_states: torch.Tensor,
    value: torch.Tensor,
    norm1_weight: torch.Tensor,
    norm2_weight: torch.Tensor,
    conv_norm_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor = None,
    hc_mult: int = 4,
    hidden_size: int = 1024,
    kernel_size: int = 4,
    dilation: int = 3,
    norm_eps: float = 1e-5,
):
    """EngramGateFusion: dual RMSNorm gate + broadcast multiply + ShortConv + residual.

    Returns (output, conv_state_out)."""
    B, L, HC, D = keys.shape
    state_len = (kernel_size - 1) * dilation

    assert HC == hc_mult and D == hidden_size
    assert hidden_states.shape == (B, L, HC, D)
    assert value.shape == (B, L, D)
    assert norm1_weight.shape == (HC, D)
    assert norm2_weight.shape == (HC, D)
    assert conv_norm_weight.shape == (HC, D)
    assert conv_weight.shape == (HC * D, 1, kernel_size)
    if conv_state is not None:
        assert conv_state.shape == (B, HC * D, state_len)

    input_dtype = keys.dtype
    output_dtype = input_dtype
    compute_dtype = torch.float32

    def rms_norm(x, w, eps):
        x_hp = x.to(compute_dtype)
        w_view = w.view(1, 1, HC, D).to(compute_dtype)
        rms = x_hp.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
        return x_hp / rms * w_view

    # Step 1 & 2: dual RMSNorm
    normed_keys = rms_norm(keys, norm1_weight, norm_eps)
    normed_qs = rms_norm(hidden_states, norm2_weight, norm_eps)

    # Step 3: scaled dot-product gate
    raw_gate = (normed_keys * normed_qs).sum(dim=-1) / math.sqrt(D)

    # Step 4: nonlinear + sigmoid gate
    safe_abs = raw_gate.abs().clamp_min(1e-6)
    gate = torch.sigmoid(safe_abs.sqrt() * raw_gate.sign()).unsqueeze(-1)

    # Step 5: broadcast gating
    value_hp = value.to(compute_dtype)
    value_gated = gate * value_hp.unsqueeze(2)

    # Step 6: ShortConv
    normed_vg = rms_norm(value_gated, conv_norm_weight, norm_eps)
    x = normed_vg.permute(0, 2, 3, 1).reshape(B, HC * D, L)

    if conv_state is None:
        x_cat = F.pad(x, (state_len, 0))
    else:
        x_cat = torch.cat([conv_state.to(compute_dtype), x], dim=-1)

    conv_state_out_hp = x_cat[:, :, -state_len:].contiguous() if state_len > 0 else x_cat[:, :, :0]

    y = F.conv1d(
        x_cat,
        conv_weight.to(compute_dtype),
        dilation=dilation,
        groups=HC * D,
    )
    y = F.silu(y)
    conv_out = y.reshape(B, HC, D, L).permute(0, 3, 1, 2)

    # Step 7: residual
    output_hp = value_gated + conv_out

    output = output_hp.to(output_dtype)
    conv_state_out = conv_state_out_hp.to(output_dtype)
    return output, conv_state_out
```

## 6. Additional Information

### Examples

```python
import torch
import torch_npu

B, L, HC, D, K, dil = 1, 13, 4, 1024, 4, 3
state_len = (K - 1) * dil  # = 9

keys           = torch.randn(B, L, HC, D, dtype=torch.bfloat16, device="npu")
hidden_states  = torch.randn(B, L, HC, D, dtype=torch.bfloat16, device="npu")
value          = torch.randn(B, L, D,     dtype=torch.bfloat16, device="npu")
norm1_weight   = torch.randn(HC, D,        dtype=torch.float32,  device="npu")
norm2_weight   = torch.randn(HC, D,        dtype=torch.float32,  device="npu")
conv_norm_w    = torch.randn(HC, D,        dtype=torch.float32,  device="npu")
conv_weight    = torch.randn(HC * D, 1, K, dtype=torch.float32,  device="npu")

# Prefill (no state)
output, conv_state = torch_npu.npu_engram_gate_fusion(
    keys, hidden_states, value,
    norm1_weight, norm2_weight, conv_norm_w, conv_weight,
    conv_state=None,
    hc_mult=HC, hidden_size=D, kernel_size=K, dilation=dil, norm_eps=1e-5,
)

# Decode (single token, with state from previous step)
out_dec, conv_state = torch_npu.npu_engram_gate_fusion(
    keys[:, :1], hidden_states[:, :1], value[:, :1],
    norm1_weight, norm2_weight, conv_norm_w, conv_weight,
    conv_state=conv_state,
    hc_mult=HC, hidden_size=D, kernel_size=K, dilation=dil, norm_eps=1e-5,
)
```

## 7. Reference

- DeepSeek-AI (2025). "Engram: A Framework for Conditional Memory in Large Language Models". arXiv:2601.07372.
- Related operators:`torch_npu.npu_rms_norm`,`torch.nn.functional.conv1d`
