# DecoderLayerMegakernel Operator API

## 1. Operator Overview

Single token decoding for entire layer fusion operators (megakernel/superkernel form, operators from Mirage MPK and Hazy Research megakernel): Standard pre-norm decoder layer's one-step decoding$S_q = 1$—— RMSNorm → QKV Projection → RoPE → KV Cache Addition → Variable-length GQA Attention → Output Projection → Residual → RMSNorm → SwiGLU MLP → Residual——**Within one kernel** Each batch sample $b$ Carries its own historical length `cache_len[b]`In this step, the key/value pair of the new token is written into the slot. `cache_len[b]` And perform causal attention on the first `cache_len[b]+1` positions.

Single-token decoding is the delayed dominant path of LLM inference: for each generated token, the entire layer of weights needs to be read from main memory once, along with the KV cache. The computational intensity is extremely low (matrix-vector multiplication), and performance is determined by bandwidth and kernel startup/synchronization overhead. The megakernel approach (Mirage MPK, Hazy Research low-latency Llama) demonstrates that by integrating the entire layer (or even the entire network) into a single persistent kernel and overlapping memory and computational stages with fine-grained task graphs, decoding latency can be reduced close to the hardware's lower bound.

**Main Use Cases**:
- LLaMA / Qwen lineage decoder-only LLM single-token decoding (latency-bound online inference)
- Low-latency agent / interactive service (B small, token latency-sensitive) integrated layer-based inference engine
- Megakernel compilation/run-time system (Mirage MPK, Hazy Research megakernel) corresponds to the operator level in NPU

**Operator Characteristics**:
- Difficulty level: L5 (FusedComposite)
- Fifteen inputs (hidden, 2 ×γ, 7 weight matrices, 2 caches, cache_len, RoPE cos/sin) and three outputs (y + two updated caches)
- Integrated 2 × RMSNorm, 7 matrix multiplications, RoPE, KV caches appended in place, variable-length GQA softmax attention, SwiGLU, 2 residuals, totaling 9 heterogeneous stages
- GQA head sharing (Nkv=Nq degradation MHA, Nkv= 1 degradation MQA), variable-length attention per sample (cache_len data-dependent)
- k_cache_out / v_cache_out - Except for writing slots**Each bit matches the input**(Can be compared element by element)

**Why L5**(About 2 times more difficult than L4/FusedComposite):
- **Long-term engineering consistency**: The mathematics are fully standard components (as stated in this document § 2, with no new identities to derive). The challenge lies in integrating 9-like heterogeneous stages into a single kernel—RMSNorm's regularization, 7's various matmul operations, RoPE's element-wise rotation, in-place cache writing, sample-based softmax attention, SwiGLU—shared on-chip residency and pipelining: Any change in tiling/layout/synchronization will disrupt the residency assumptions of the other stages. Correctness and performance must be ensured throughout the entire chain.
- **Performance barriers, not mathematical barriers**:$S_q = 1$ Decoding is a bandwidth-limited matrix-vector workload. A direct operator-by-operator implementation of section 2 (about 11 kernel launches: 2 × RMSNorm, 7 matmuls, RoPE, cache write, attention, SwiGLU, and residual) is correct and passes all accuracy cases. Launch and synchronization costs and memory round trips for intermediates limit it to the naive baseline (expected score around 0.5). To approach t_hw, fuse into a single kernel: overlap weight and K/V cache transfers with the previous stage's computation, keep intermediate data on chip, and chain stages with fine-grained dependencies instead of global synchronization.
- **Uneven length of the load**: The attention length of each sample $L_b = \text{cache\_len}[b]+1$ It is known at runtime and can vary significantly from sample to sample (Evaluation includes both uniform and skewed distributions). Static uniform partitioning will inevitably cause some cores to idle, and scheduling must be based on the load that depends on data dependencies.
- **Implement specifications rather than overly visible tests**: Hide the specification dimensions that cover public use cases outside of the evaluation set (MHA / MQA, D = 64 / 256, non-2 powers and prime numbers H/F/Smax, cache_len boundaries, 1 and Smax−1, γ/RoPE extreme values, special value inputs, etc.). Each item will be checked separately (eps position, header mapping, RoPE semi-dimensional rotation, unwritten slots maintaining each bit).

## 2. Operator Definition

### Operators (for physically symmetric inputs, it is an identity transformation), ensuring that any random input is valid:

$B$ is for batch processing,$H$ is for the hidden dimension,$N_q$ / $N_{kv}$ is for the number of headers in the query / KV ($N_q \bmod N_{kv} = 0$, group size $\text{grp} = N_q / N_{kv}$),$D$ is for the header dimension (even number),$F$ is for the intermediate dimension of MLP,$S_{max}$ is for the cache capacity. Query header $n$ ($0 \le n < N_q$) shares KV header

$$
g(n) = \lfloor n / \text{grp} \rfloor .
$$

each sample $b$ is calculated independently. All vectors below are row vectors,$x_b \in \mathbb{R}^{H}$ is for the sample $b$ input hidden ($x$ of $[b, 0, :]$).

### mathematical definition

**(1) attention before RMSNorm**(along $H$, added to the mean square):

$$
h_b = \frac{x_b}{\sqrt{\tfrac{1}{H}\sum_{i=1}^{H} x_{b,i}^2 + \varepsilon}} \odot \gamma_1
$$

**(2) QKV projection**(weight columns concatenated by header: header $n$ occupies `wq` columns, $nD .. (n{+}1)D{-}1$same principle as KV header):

$$
q_b = h_b\, W_q \in \mathbb{R}^{N_q D}, \qquad
k^{new}_b = h_b\, W_k \in \mathbb{R}^{N_{kv} D}, \qquad
v^{new}_b = h_b\, W_v \in \mathbb{R}^{N_{kv} D}
$$

divided by header $q_{b,n}, k^{new}_{b,g}, v^{new}_{b,g} \in \mathbb{R}^{D}$.

**(3) RoPE**(semi-dimensional rotation, applied to $q$ and $k^{new}$ each header, not applied to $v^{new}$). For vectors $t \in \mathbb{R}^{D}$, denote $t = [t^{(1)}, t^{(2)}]$(before and after) $D/2$ Dimension), Rotation Vector $\mathrm{rot}(t) = [-t^{(2)}, t^{(1)}]$:

$$
\mathrm{RoPE}(t) = t \odot \cos_b + \mathrm{rot}(t) \odot \sin_b
$$

where $\cos_b, \sin_b \in \mathbb{R}^{D}$ As Input `rope_cos[b]` / `rope_sin[b]`(Already indexed according to the sample current position; all heads of the same sample share the same index.) $b$ The current position index is correct, which means all heads of the same sample are shared.

**(4) KV cache addition**(Write to slots) $p_b = \text{cache\_len}[b]$):

$$
\text{k\_cache\_out}[b, g, t, :] =
\begin{cases}
\mathrm{RoPE}(k^{new}_{b,g}) & t = p_b \\
\text{k\_cache}[b, g, t, :] & t \neq p_b
\end{cases}
\qquad (\text{same for } v\text{: write } v^{new}_{b,g}\text{ without applying RoPE})
$$

**Slots not written to yet$t \neq p_b$Maintain the input value bit by bit $t > p_b$ Ensure that the output cache can be compared element by element with the input.**Ensure that the output cache can be compared element by element with the input.

**(5) Variable-length GQA attention**(Effective length, scaling) $L_b = p_b + 1$For each query head $D^{-1/2}$Combine all heads and perform output projection: $n$,

$$
s_{n,t} = \frac{\mathrm{RoPE}(q_{b,n}) \cdot \text{k\_cache\_out}[b, g(n), t, :]}{\sqrt{D}}, \quad t = 0, \dots, L_b - 1
$$

$$
p_{n,t} = \frac{e^{s_{n,t}}}{\sum_{t'=0}^{L_b-1} e^{s_{n,t'}}}, \qquad
o_{b,n} = \sum_{t=0}^{L_b-1} p_{n,t}\; \text{v\_cache\_out}[b, g(n), t, :] \in \mathbb{R}^{D}
$$

Merge all heads and perform output projection:

$$
\text{attn}_b = [\,o_{b,0}, o_{b,1}, \dots, o_{b,N_q-1}\,]\; W_o \in \mathbb{R}^{H}
$$

**(6) Attention Residual**:

$$
x^{(2)}_b = x_b + \text{attn}_b
$$

**(7) MLP = RMSNorm + SwiGLU + Residual** ($\mathrm{SiLU}(z) = z \cdot \sigma(z)$,$\sigma$ For Sigmoid function:

$$
h^{(2)}_b = \frac{x^{(2)}_b}{\sqrt{\tfrac{1}{H}\sum_i (x^{(2)}_{b,i})^2 + \varepsilon}} \odot \gamma_2, \qquad
y_b = x^{(2)}_b + \Big( \mathrm{SiLU}\big(h^{(2)}_b W_{gate}\big) \odot \big(h^{(2)}_b W_{up}\big) \Big) W_{down}
$$

**Exact convention for this operator**:
- The eps values in RMSNorm are added to both locations.**Within the mean square operation:** ($x / \sqrt{\mathrm{mean}(x^2) + \varepsilon}$It is a regular input tensor
- RoPE only acts on the read-only positions. $q$ and $k^{new}$;`rope_cos` / `rope_sin` Head mapping is fixed as**Not required**Satisfy $\cos^2 + \sin^2 = 1$The attention read-only position
- The slots involved in attention neither participate in calculations nor are modified $g(n) = \lfloor n / (N_q / N_{kv}) \rfloor$;$N_{kv} = N_q$ Degenerates to MHA$N_{kv} = 1$ Degenerates to MQA
- The slots of attention are neither involved in calculations nor modified. $0 .. L_b - 1$;$t > p_b$ The slot neither participates in calculations nor is it modified.
- The denominator of softmax must contain at least one term from 1.$L_b \ge 2$Determined by $\text{cache\_len} \ge 1$ Ensure), no blank lines
- `epsilon` Compilation phase scalar attributes, default $10^{-6}$

## 3. API Specification

### Prototype

```python
decoder_layer_megakernel(Tensor x, Tensor gamma1, Tensor wq, Tensor wk, Tensor wv, Tensor wo, Tensor gamma2, Tensor w_gate, Tensor w_up, Tensor w_down, Tensor k_cache, Tensor v_cache, Tensor cache_len, Tensor rope_cos, Tensor rope_sin, float epsilon=1e-6) -> (Tensor y, Tensor k_cache_out, Tensor v_cache_out)
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| x | Tensor | Yes | float32/float16/bfloat16 | [B, 1, H] | Input hidden states in this step (single token decoding) |
| gamma1 | Tensor | Yes | Consistent with x | [H] | γ of RMSNorm before attention |
| wq | Tensor | Yes | Consistent with x | [H, Nq*D] | Query projection weights, concatenated by column headers |
| wk | Tensor | Yes | Consistent with x | [H, Nkv*D] | Key projection weights, concatenated by KV header |
| wv | Tensor | Yes | Consistent with x | [H, Nkv*D] | Value projection weights, concatenated by KV header |
| wo | Tensor | Yes | Consistent with x | [Nq*D, H] | Attention output projection weights |
| gamma2 | Tensor | Yes | Consistent with x | [H] | γ of RMSNorm before MLP |
| w_gate | Tensor | Yes | Consistent with x | [H, F] | Gate projection weights of SwiGLU |
| w_up | Tensor | Yes | Consistent with x | [H, F] | Up projection weights of SwiGLU |
| w_down | Tensor | Yes | Consistent with x | [F, H] | Down projection weights of SwiGLU |
| k_cache | Tensor | Yes | Consistent with x | [B, Nkv, Smax, D] | Key cache, valid range: 0.. cache_len[b], -1 |
| v_cache | Tensor | Yes | Consistent with x | [B, Nkv, Smax, D] | Value cache (same as above) |
| cache_len | Tensor | Yes | int32 | [B] | Length of valid caches for each sample ∈ [1, Smax-1] (guaranteed by evaluation value_range) |
| rope_cos | Tensor | Yes | Consistent with x | [B, D] | Cosine of RoPE (indexed by sample position) |
| rope_sin | Tensor | Yes | Consistent with x | [B, D] | Sine of RoPE (same as above) |
| epsilon | float | No | - | Scalar | Two instances of epsilon for RMSNorm, default is 1e-6 |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| y | Consistent with x | [B, 1, H] | Output hidden states for this layer |
| k_cache_out | Consistent with k_cache. | [B, Nkv, Smax, D] | After addition, key cache: except for slot writing, each bit equals input |
| v_cache_out | Consistent with v_cache. | [B, Nkv, Smax, D] | After addition, value cache: except for slot writing, each bit equals input |

### Data Types

| x / Weight / Cache / Rope dtype | cache_len dtype | Output dtype | Internal calculations. |
|-------------------------------|-----------------|-----------|----------|
| bfloat16 | int32 | bfloat16 | fp32 |
| float16 | int32 | float16 | fp32 |
| float32 | int32 | float32 | fp32 |

### Constraints

- Except for cache_len (always int32), all Tensor inputs must have the same dtype
- Dimension consistency: wq/wk/wv share the same number of rows H; wq column count = Nq*D, wk/wv column count = Nkv*D; wo is [Nq*D, H]; w_gate/w_up are [H, F], w_down is [F, H]; k_cache and v_cache have the same shape
- $N_q \bmod N_{kv} = 0$ (GQA;$N_{kv} = N_q$ That is, MHA,$N_{kv} = 1$ That is, MQA);$D$ Even number (RoPE half-dimensional rotation)
- cache_len ∈ [1, Smax-1] is guaranteed by value_range (ensures consistent slot writing, no empty lines in softmax); the operator is not responsible for inputs that violate this agreement.
- rope_cos / rope_sin can be any value as a regular input (no requirement that cos²+sin² = 1).
- The output must be a contiguous tensor; k_cache_out / v_cache_out must have slots that match the input exactly.
- Intermediate calculations should be accumulated using fp32 (this is a prerequisite for achieving accuracy in low-precision input scenarios, see § 4).

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 64 | cases.csv measured for 1 to 64 |
| `H`(Hidden dimension) | 8 ~ 8192 | cases.csv has been tested to produce outputs ranging from 8 to 4096 (LLaMA / Qwen level, 2048 / 4096), including non-2 powers and primes. |
| `Nq`(Number of heads of query) | 1 ~ 64 | cases.csv measured for 1 to 32 |
| `Nkv`(Number of heads of KV) | 1 ~ Nq | cases.csv has been tested to produce outputs ranging from 1 to 32 (MQA / GQA / MHA are all covered), with Nq% Nkv == 0. |
| `D`(First dimension, even numbers) | 8 ~ 256 | cases.csv has been tested to produce outputs ranging from 8 to 256, including non-2 powers. |
| `F`(Intermediate dimensions of MLP) | 16 ~ 32768 | cases.csv has been tested to produce outputs ranging from 16 to 14336, including primes. |
| `Smax`(Cache capacity) | 2 ~ 65536 | cases.csv has been tested to produce outputs ranging from 2 to 16384, including primes and non-2 powers. |
| `cache_len` Value range. | [1, Smax-1] | Randomization per sample; boundaries (all 1, all Smax-1, all identical, skewed) are all covered. |
| dtype | bfloat16 / float16 / float32 | cases.csv measures coverage of all three types |
| `x` / Cache value | [-1, 1] | Regular random range (except for special value cases) |
| `gamma1` / `gamma2` Value range. | [0.5, 1.5] | Extreme value cases include [0.001, 0.01] and [50, 100] |
| Weight values | [-0.02, 0.02] | Approximately 1 /√H level, ensuring matmul output is O(1) |
| `rope_cos` / `rope_sin` Value range. | [-1, 1] | Any value is valid (including [-2, 2] and all 0 cases) |
| `epsilon` | > 0 | cases.csv measured against 1e-6/1e-5/1e-3 |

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

**Pass Criteria**(This operator relaxes the threshold):

The threshold is determined through measurement by the evaluation framework checker: The lower error limit of plain golden (fp32 data path) for the true value of fp64, under the public case scale (H= 4096 /F= 14336 /Smax= 4096 and H= 2048 /F= 5504 /Smax= 2048), is bf16, y.MERE ≈ 1e-6 ~ 3e-6 / y.MARE ≈ 4.7e-3 ~ 7.6e-3, fp16, MERE ≈ 9e-7 ~ 7e-6 / MARE ≈ 2.5e-3 ~ 4.2e-3, fp32, MERE ≈ 3e-7 ~ 5e-6 / MARE ≈ 2.5e-5 ~ 6.0e-4. The peak value of MARE occurs at the cancellation position between the residual and softmax weighted sum: The measured lower limit of MARE in fp16 / fp32 is only about 2 times the upper limit of the default threshold MARE. The correct implementation without any margin when changing the summation order is not possible, so it is broadened to the following table (the upper limit of MARE is 12 ~ 16 times the measured lower limit), which is consistent with similar precedents like flash_attention_backward (bf16, 0.01 / fp32, 0.001):

| Data Types | FLOAT32 | FLOAT16 | BFLOAT16 |
|----------|---------|---------|----------|
| **Pass Threshold** | 0.001 | 0.005 | 0.01 |

When the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed. The small value range and cancellation scenarios are handled by the evaluation framework's default standards.

**Structural requirements**:
- The unwritten slots of k_cache_out / v_cache_out$t \neq \text{cache\_len}[b]$)**Should be equal to the input bit by bit**(Actual measurement shows that the two outputs MERE ≤ 2.3e-9; if a slot is changed without writing it down, it will be directly failed by the MARE upper limit. This has been verified through negative testing). Special value cases containing NaN are compared according to the evaluation framework standards at the NaN position (the NaN position must be consistent, and the payload position is not required).
- **Requirements for compliance:**Intermediate calculations are accumulated using fp32. The golden fp32 data path participates in the attention process with fp32 values before writing to the slots, and is finally stored with rounding according to the output dtype. If the kernel reads back the rounded slot values, the difference will be within the threshold shown in the above table.

## 5. Standard Golden Code

```python
import torch
from typing import Tuple


def _decoder_layer_megakernel_core(x, gamma1, wq, wk, wv, wo, gamma2, w_gate, w_up, w_down,
                                   k_cache, v_cache, cache_len, rope_cos, rope_sin,
                                   epsilon, compute_dtype):
    """Core computation: Execute entire decoding process with compute_dtype accuracy, return (y, k_cache_out, v_cache_out)"""
    Bsz, _, H = x.shape
    Nkv, Smax, D = k_cache.shape[1], k_cache.shape[2], k_cache.shape[3]
    Nq = wq.shape[1] // D

    x_f = x.to(compute_dtype)
    g1_f = gamma1.to(compute_dtype)
    g2_f = gamma2.to(compute_dtype)
    wq_f = wq.to(compute_dtype)
    wk_f = wk.to(compute_dtype)
    wv_f = wv.to(compute_dtype)
    wo_f = wo.to(compute_dtype)
    wg_f = w_gate.to(compute_dtype)
    wu_f = w_up.to(compute_dtype)
    wd_f = w_down.to(compute_dtype)
    cos_f = rope_cos.to(compute_dtype)
    sin_f = rope_sin.to(compute_dtype)
    kc = k_cache.to(compute_dtype).clone()                          # [B, Nkv, Smax, D]
    vc = v_cache.to(compute_dtype).clone()

    # 1. RMSNorm (applying H, eps to the mean square)
    h = x_f / torch.sqrt((x_f * x_f).mean(dim=-1, keepdim=True) + epsilon) * g1_f

    # 2. QKV projection
    q = torch.matmul(h, wq_f).reshape(Bsz, 1, Nq, D)                # [B, 1, Nq, D]
    k_new = torch.matmul(h, wk_f).reshape(Bsz, 1, Nkv, D)           # [B, 1, Nkv, D]
    v_new = torch.matmul(h, wv_f).reshape(Bsz, 1, Nkv, D)           # [B, 1, Nkv, D]

    # 3. q / k_new applied with RoPE (semi-dimensional rotation, cos/sin indexed according to the current position of each sample)
    def _rope(t):
        t1, t2 = t.chunk(2, dim=-1)
        rot = torch.cat([-t2, t1], dim=-1)
        return t * cos_f[:, None, None, :] + rot * sin_f[:, None, None, :]

    q = _rope(q)
    k_new = _rope(k_new)

    # 4 + 5. Cache addition + variable-length GQA attention (per sample, effective length varies)
    grp = Nq // Nkv
    scale = 1.0 / float(D) ** 0.5
    attn = torch.empty(Bsz, 1, Nq * D, dtype=compute_dtype, device=x.device)
    for b in range(Bsz):
        pos = int(cache_len[b])
        kc[b, :, pos, :] = k_new[b, 0]                              # Write slot cache_len[b]
        vc[b, :, pos, :] = v_new[b, 0]
        lb = pos + 1                                                # Effective length L_b
        k_act = kc[b, :, :lb, :]                                    # [Nkv, L_b, D]
        v_act = vc[b, :, :lb, :]
        q_b = q[b, 0].reshape(Nkv, grp, D)                          # The KV for head n is g = n // grp
        scores = torch.matmul(q_b, k_act.transpose(-1, -2)) * scale  # [Nkv, grp, L_b]
        probs = torch.softmax(scores, dim=-1)
        attn[b, 0] = torch.matmul(probs, v_act).reshape(Nq * D)     # [Nkv, grp, D] → [Nq*D]
    attn_proj = torch.matmul(attn, wo_f)                            # [B, 1, H]

    # 6. residual
    x2 = x_f + attn_proj

    # 7. RMSNorm + SwiGLU MLP + residual
    h2 = x2 / torch.sqrt((x2 * x2).mean(dim=-1, keepdim=True) + epsilon) * g2_f
    gate = torch.matmul(h2, wg_f)
    mlp = torch.matmul(gate * torch.sigmoid(gate) * torch.matmul(h2, wu_f), wd_f)
    y = x2 + mlp
    return y, kc, vc


def decoder_layer_megakernel(
    x: torch.Tensor,
    gamma1: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo: torch.Tensor,
    gamma2: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    epsilon: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    DecoderLayerMegakernel golden reference (plain golden = bench: internal fp32 calculation)

    Args:
        x: [B, 1, H] inputs hidden states for this step
        gamma1: [H] applies γ to RMSNorm before attention
        wq: [H, Nq*D] applies query projection weights
        wk: [H, Nkv*D] applies key projection weights
        wv: [H, Nkv*D] applies value projection weights
        wo: [Nq*D, H] applies attention output projection weights
        gamma2: [H] applies γ to RMSNorm before MLP
        w_gate: [H, F] applies gate projection weights to SwiGLU
        w_up: [H, F] applies up projection weights to SwiGLU
        w_down: [F, H] applies down projection weights to SwiGLU
        k_cache: [B, Nkv, Smax, D] Key cache (Write to slot cache_len[b] in this step, other slots remain unchanged)
        v_cache: [B, Nkv, Smax, D] value cache (same as above)
        cache_len: [B] int32, the effective cache length for each sample ∈ [1, Smax-1] (guaranteed by value_range)
        rope_cos: [B, D] applies cosine to RoPE (indexed according to current sample position)
        rope_sin: [B, D] applies sine to RoPE (indexed according to current sample position)
        epsilon: Two instances of RMSNorm have epsilon; default is 1e-6

    Returns:
        y: [B, 1, H] outputs hidden states for this layer, dtype consistent with x
        k_cache_out: [B, Nkv, Smax, D] Added Key Cache, Shape/dtype Consistent with k_cache
        v_cache_out: [B, Nkv, Smax, D] Added Value Cache, Shape/dtype Consistent with v_cache
    """
    y, kc, vc = _decoder_layer_megakernel_core(
        x, gamma1, wq, wk, wv, wo, gamma2, w_gate, w_up, w_down,
        k_cache, v_cache, cache_len, rope_cos, rope_sin, epsilon, torch.float32)
    return y.to(x.dtype), kc.to(k_cache.dtype), vc.to(v_cache.dtype)


def decoder_layer_megakernel_oracle(
    x: torch.Tensor,
    gamma1: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo: torch.Tensor,
    gamma2: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    epsilon: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _decoder_layer_megakernel_core(
        x, gamma1, wq, wk, wv, wo, gamma2, w_gate, w_up, w_down,
        k_cache, v_cache, cache_len, rope_cos, rope_sin, epsilon, x.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

B, H, Nq, Nkv, D, F, Smax = 4, 4096, 32, 8, 128, 14336, 2048
dt = torch.bfloat16

x = torch.randn(B, 1, H, dtype=dt, device="npu")
gamma1 = torch.ones(H, dtype=dt, device="npu")
gamma2 = torch.ones(H, dtype=dt, device="npu")
wq = torch.randn(H, Nq * D, dtype=dt, device="npu") * 0.02
wk = torch.randn(H, Nkv * D, dtype=dt, device="npu") * 0.02
wv = torch.randn(H, Nkv * D, dtype=dt, device="npu") * 0.02
wo = torch.randn(Nq * D, H, dtype=dt, device="npu") * 0.02
w_gate = torch.randn(H, F, dtype=dt, device="npu") * 0.02
w_up = torch.randn(H, F, dtype=dt, device="npu") * 0.02
w_down = torch.randn(F, H, dtype=dt, device="npu") * 0.02
k_cache = torch.randn(B, Nkv, Smax, D, dtype=dt, device="npu")
v_cache = torch.randn(B, Nkv, Smax, D, dtype=dt, device="npu")
cache_len = torch.randint(1, Smax, (B,), dtype=torch.int32, device="npu")
rope_cos = torch.randn(B, D, dtype=dt, device="npu").clamp(-1, 1)
rope_sin = torch.randn(B, D, dtype=dt, device="npu").clamp(-1, 1)

y, k_cache_out, v_cache_out = decoder_layer_megakernel(
    x, gamma1, wq, wk, wv, wo, gamma2, w_gate, w_up, w_down,
    k_cache, v_cache, cache_len, rope_cos, rope_sin, epsilon=1e-6)
# y.shape: [B, 1, H]；k_cache_out/v_cache_out: [B, Nkv, Smax, D]
```

### Degradation and combination relationships

- $N_{kv} = N_q$ In time, attention degrades to MHA;$N_{kv} = 1$ which degenerates to MQA.
- `rope_cos` When 1 is fully applied,`rope_sin` when 0 is fully applied, RoPE degrades to an identity map (the evaluation includes cases where this degradation is not valid for any cos/sin)
- This operator is equivalent to a one-step decoding of the LLaMA /Qwen lineage decoder layer; stacked L times along the layer and combined with embedding / lm_head constitutes the complete decoder-only LLM single-token forward (this calculation is exactly what Mirage MPK and Hazy Research megakernel integrate).

### References

- Mirage Team (2025). "Mirage Persistent Kernel: Compiling LLMs into a MegaKernel for Low-Latency Inference". arXiv: 2512.22219 (Megakernel form origin: Compiling the entire network into a single persistent kernel, fine-grained task graph overlapping at each stage).
- Hazy Research (2025). "Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B". Stanford Hazy Research blog (Megakernel form origin: Consolidating the entire layer/network into a single kernel to eliminate launch bubbles).
- Ainslie, J. et al. (2023). "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints". EMNLP, 2023, arXiv: 2305.13245 (GQA head sharing).
- Su, J. et al. (2021). "RoFormer: Enhanced Transformer with Rotary Position Embedding". arXiv:2104.09864 (RoPE)
- Shazeer, N. (2020). "GLU Variants Improve Transformer". arXiv:2002.05202 (SwiGLU)
- Zhang, B., Sennrich, R. (2019). "Root Mean Square Layer Normalization". NeurIPS 2019 (RMSNorm)
