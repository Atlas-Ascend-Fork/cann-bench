# ColocatedPrefillDecode Operator API

## 1. Operator Overview

Dual model co-located serving fusion operator: executes two tasks at once with one call**Independent of each other**The load—Load A is a complete pre-norm decoder layer of the prefill model (causal self-attention + SwiGLU, MLP, GEMM dense), and Load B is a single-token decoding layer of the decode model (KV cache addition + variable-length GQA attention, bandwidth/vector density). This configuration corresponds to the mainstream practice in LLM inference systems, where prefill requests and decode requests are mixed onto the same device (chunked prefill/hybrid batching/prefill-decode fusion kernel).

The CUBE cores of the Ascend AI Core (AIC) and VECTOR cores (AIV) are physically separated, each having its own independent instruction stream (910B on AIC: AIV = 1: 2). The two load resources of this operator complement each other perfectly: the time taken by Load A is determined by matrix multiplication throughput (CUBE peak), while the time taken by Load B is determined by the transfer volume of the KV cache (HBM bandwidth) and vector calculations. Naively, if we calculate A first and then B, the total time would be the sum of the two periods; however, if both loads reside simultaneously and fill each other's idle resources, the total time can approach the longer of the two periods. This operator assesses precisely this kind of**inter-core scheduling and shared resources**capability.

Real-world prototypes: POD - Attention (prefill+decode fusion attention kernel), NanoFlow (overlapping scheduling of heterogeneous resources within the device), Sarathi-Serve (chunked prefill mixing); the opposite reference is DistServe/Splitwise, which separates prefill and decode onto different devices—separate deployment avoids the shared resources issue assessed by this operator, but the cost is the cross-device transfer of the KV cache.

**Main Use Cases**:
- In prefill/decode chunked reasoning services (hybrid batching), two types of heterogeneous workloads are executed concurrently on the same die.
- Scenario with shared models (e.g., main model decoding and speculative draft model prefilling, online service and background summarization tasks sharing resources).
- Operator-level assessment for in-device resource overlapping scheduling in reasoning engines (NanoFlow form).

**Operator Characteristics**:
- Difficulty level: L5 (FusedComposite)
- 27 input (A-side 10 + B-side 13 + both sides RoPE 4) with four outputs (y_a, y_b, k_cache_out, v_cache_out).
- Both workloads consist of standard decoder components: RMSNorm, QKV projection, RoPE, GQA attention, output projection, residual, SwiGLU, MLP.
- **Independence contract:**y_a is determined solely by the input from side A; y_b, k_cache_out, and v_cache_out are determined solely by the input from side B. Co-location is not allowed to introduce any interference.

**Why L5**(About 2 times harder than L4 FusedComposite, performance barrier, not mathematical barrier):
- **Correctness is achievable by everyone.**Both loads are composed entirely of standard components. § 2 provides all formulas and specifications, which can be directly translated to pass all accuracy tests. Correctness is not a distinguishing factor.**All distinctions lie in performance scores.**
- **Performance barrier.**The naive serial implementation (A first, then B) takes approximately t_A + t_B. It can only be anchored at the baseline level (expected score ~ 0.5). Load A is compute-intensive, while load B is bandwidth-intensive. Resource profiling shows complementarity. Ideal co-location scheduling can reduce the total time to max(t_A, t_B). This precisely defines the calibration criterion for this operator t_hw (see § 6) – without true load overlap, performance barriers cannot be overcome.
- **Scheduling must adapt to the load ratio.**The evaluation cases cover a full spectrum from t_A ≈ t_B (most public cases are balanced in this manner) to a tenfold imbalance (hidden cases). Any solution that statically divides core resources in a fixed ratio will degrade to a level comparable to serial processing in cases of imbalance—where one side of the core remains idle after the other side is completed.
- **Implement specifications rather than overly visible tests**: Hide the specification dimensions that do not cover public use cases (extreme imbalance, B_b = 1, cache_len: full similarity and variation, MHA on side A and MQA on side B, prime numbers S_a, misaligned F_a, H_a ≠ H_b, etc.). Each item will be checked separately (eps position, RoPE: half-dimensional rotation, GQA: head mapping, cache unwritten slots maintaining each bit, independence contract).

## 2. Operator Definition

### Markings and independence contract

Load A: x_a ∈ R^{B_a × S_a × H_a}, GQA has a number of heads equal to Nq_a / Nkv_a (Nq_a% Nkv_a == 0), head dimension D_a (even number), intermediate dimension MLP, F_a.
Load B: x_b ∈ R^{B_b × 1 × H_b}, number of heads Nq_b / Nkv_b (Nq_b% Nkv_b == 0), head dimension D_b (even number), intermediate dimension of MLP F_b, cache capacity Smax.
Neither load shares any input tensors or intermediate quantities:

$$
y_a = f_A(x_a, \gamma_{1a}, W_{*a}, \cos_a, \sin_a, \varepsilon), \qquad
(y_b, K_{\mathrm{out}}, V_{\mathrm{out}}) = f_B(x_b, \gamma_{*b}, W_{*b}, K, V, \mathrm{len}, \cos_b, \sin_b, \varepsilon)
$$

Perturbing any input on side A does not change any bit of y_b / k_cache_out / v_cache_out, and vice versa (this condition is included in the evaluation).

### Common components

**RMSNorm**(eps added within the mean square, along the last dimension H):

$$
\mathrm{RMSNorm}(x, \gamma, \varepsilon) = \frac{x}{\sqrt{\mathrm{mean}(x^2) + \varepsilon}} \odot \gamma
$$

**RoPE half-dimensional rotation**(For vectors t in the head dimension D, cos/sin ∈ R^D has been indexed by position):

$$
t_1, t_2 = \mathrm{chunk}(t, 2, -1), \qquad
\mathrm{rot} = \mathrm{cat}(-t_2, t_1), \qquad
\mathrm{RoPE}(t) = t \odot \cos + \mathrm{rot} \odot \sin
$$

**GQA Header Mapping**: For the query header n (starting from 0), the KV header is used with g = ⌊n / (Nq/Nkv)⌋.

**SwiGLU MLP**: mlp(h) = (SiLU(h @ w_gate) ⊙ (h @ w_up)) @ w_down, SiLU(z) = z·σ(z).

### Load A (prefill layer, causal self-attention)

For each sample b (independent among samples):

$$
h = \mathrm{RMSNorm}(x_a, \gamma_{1a}, \varepsilon)
$$

$$
q = \mathrm{reshape}(h W_{qa}) \in \mathbb{R}^{S_a \times N_{qa} \times D_a}, \quad
k = \mathrm{reshape}(h W_{ka}),\ v = \mathrm{reshape}(h W_{va}) \in \mathbb{R}^{S_a \times N_{kva} \times D_a}
$$

(Reshape by header: Take column n from header n· D_a.. (n+ 1)· D_a − 1.) Apply RoPE to positions q and k one by one (use rope_cos_a[b, s] and rope_sin_a[b, s] for position (b, s), broadcast to all headers at that position; v is not applied.) Causal attention, query position i only looks at j ≤ i:

$$
\mathrm{score}^{(n)}_{ij} = \frac{q^{(n)}_i \cdot k^{(g)}_j}{\sqrt{D_a}} \ (j \le i), \qquad
\mathrm{attn}^{(n)}_i = \sum_{j \le i} \mathrm{softmax}_j\big(\mathrm{score}^{(n)}_{i\cdot}\big)\, v^{(g)}_j,
\qquad g = \lfloor n / (N_{qa}/N_{kva}) \rfloor
$$

After merging headers (concatenated back to [S_a, Nq_a · D_a]):

$$
x_2 = x_a + \mathrm{attn}\, W_{oa}, \qquad
h_2 = \mathrm{RMSNorm}(x_2, \gamma_{2a}, \varepsilon), \qquad
y_a = x_2 + \mathrm{mlp}(h_2)
$$

### Load B (decode layer, additional single token + KV cache)

For each sample b (independent among samples, effective cache length len_b = cache_len[b]):

$$
h = \mathrm{RMSNorm}(x_b, \gamma_{1b}, \varepsilon), \qquad
q = \mathrm{RoPE}(\mathrm{reshape}(h W_{qb})), \quad
k_{\mathrm{new}} = \mathrm{RoPE}(\mathrm{reshape}(h W_{kb})), \quad
v_{\mathrm{new}} = \mathrm{reshape}(h W_{vb})
$$

(Use cos/sin with rope_cos_b[b] and rope_sin_b[b], already indexed according to the current position of the sample.)**Additional cache**:

$$
K_{\mathrm{out}}[b, :, \mathrm{len}_b, :] = k_{\mathrm{new}}[b], \qquad
V_{\mathrm{out}}[b, :, \mathrm{len}_b, :] = v_{\mathrm{new}}[b]
$$

Remaining slots (including unused areas after len_b)**Maintain input values bit by bit**The variable-length GQA attention is calculated for the additional first L_b = len_b + 1 positions (scale = D_b ^{ -1 / 2 }), with the head mapping remaining the same. After merging the heads:

$$
x_2 = x_b + \mathrm{attn}\, W_{ob}, \qquad
h_2 = \mathrm{RMSNorm}(x_2, \gamma_{2b}, \varepsilon), \qquad
y_b = x_2 + \mathrm{mlp}(h_2)
$$

### Exact convention for this operator

- Add the eps of RMSNorm to the mean square (x / sqrt(mean(x²) + ε) · γ), not to the rms
- RoPE represents a semi-dimensional rotation (as shown in the formula), requiring D_a and D_b to be even numbers; on side A, the cos/sin values are calculated position by position ([B_a, S_a, D_a]), while on side B, the cos/sin values are calculated per sample ([B_b, D_b]). Both have been indexed, and tables are no longer queried by position within the operators.
- The head mapping for GQA is g = ⌊n / (Nq/Nkv)⌋; when Nkv = Nq, it degenerates to MHA, and when Nkv = 1, it degenerates to MQA (both sides support independently).
- On side A, the causal mask: position i is only considered if j ≤ i (including itself); on side B, the effective length of L_b is cache_len[b] + 1, and it varies per sample.
- The cache writing slots are always cache_len[b] (∈ [1, Smax - 1] is guaranteed by the evaluation value_range, always valid); except for writing slots, k_cache_out / v_cache_out correspond to the input.**Equal bit by bit.**(Including dtype precision remains unchanged, evaluation checks directly based on output precision thresholds).
- Independence contract (see above): Any data flow across loads is considered an incorrect implementation.
- The softmax of attention is calculated along the key position dimension; each row must contain at least one valid position (diagonal line on side A, newly written slots on side B), no fully masked rows exist.

## 3. API Specification

### Prototype

```python
colocated_prefill_decode(Tensor x_a, Tensor gamma1_a, Tensor wq_a, Tensor wk_a, Tensor wv_a, Tensor wo_a, Tensor gamma2_a, Tensor w_gate_a, Tensor w_up_a, Tensor w_down_a, Tensor x_b, Tensor gamma1_b, Tensor wq_b, Tensor wk_b, Tensor wv_b, Tensor wo_b, Tensor gamma2_b, Tensor w_gate_b, Tensor w_up_b, Tensor w_down_b, Tensor k_cache, Tensor v_cache, Tensor cache_len, Tensor rope_cos_a, Tensor rope_sin_a, Tensor rope_cos_b, Tensor rope_sin_b, float epsilon=1e-6) -> (Tensor y_a, Tensor y_b, Tensor k_cache_out, Tensor v_cache_out)
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| x_a | Tensor | Yes | float32/float16/bfloat16 | [B_a, S_a, H_a] | Load A (prefill layer) inputs hidden states, with evaluation range [-1, 1]. |
| gamma1_a | Tensor | Yes | float32/float16/bfloat16 | [H_a] | The γ 1 before RMSNorm on side A, with evaluation range [0.5, 1.5]. |
| wq_a | Tensor | Yes | float32/float16/bfloat16 | [H_a, Nq_a*D_a] | The query projection weights on side A, columns are concatenated by the head, with evaluation range [-0.05, 0.05]. |
| wk_a | Tensor | Yes | float32/float16/bfloat16 | [H_a, Nkv_a*D_a] | The key projection weights on side A, columns are concatenated by the KV head. |
| wv_a | Tensor | Yes | float32/float16/bfloat16 | [H_a, Nkv_a*D_a] | The value projection weights on side A. |
| wo_a | Tensor | Yes | float32/float16/bfloat16 | [Nq_a*D_a, H_a] | The attention output projection weights on side A. |
| gamma2_a | Tensor | Yes | float32/float16/bfloat16 | [H_a] | The γ 2 before RMSNorm of MLP on side A. |
| w_gate_a | Tensor | Yes | float32/float16/bfloat16 | [H_a, F_a] | The gate projection weights of SwiGLU on side A. |
| w_up_a | Tensor | Yes | float32/float16/bfloat16 | [H_a, F_a] | The up projection weights of SwiGLU on side A. |
| w_down_a | Tensor | Yes | float32/float16/bfloat16 | [F_a, H_a] | Side A SwiGLU down projection weights |
| x_b | Tensor | Yes | float32/float16/bfloat16 | [B_b, 1, H_b] | Load B (decode layer) inputs hidden states (single token) |
| gamma1_b | Tensor | Yes | float32/float16/bfloat16 | [H_b] | RMSNorm of B side attention, γ 1 |
| wq_b | Tensor | Yes | float32/float16/bfloat16 | [H_b, Nq_b*D_b] | B side query projection weights |
| wk_b | Tensor | Yes | float32/float16/bfloat16 | [H_b, Nkv_b*D_b] | B side key projection weights |
| wv_b | Tensor | Yes | float32/float16/bfloat16 | [H_b, Nkv_b*D_b] | B side value projection weights |
| wo_b | Tensor | Yes | float32/float16/bfloat16 | [Nq_b*D_b, H_b] | B side attention output projection weights |
| gamma2_b | Tensor | Yes | float32/float16/bfloat16 | [H_b] | B side MLP and RMSNorm, γ 2 |
| w_gate_b | Tensor | Yes | float32/float16/bfloat16 | [H_b, F_b] | B side SwiGLU gate projection weights |
| w_up_b | Tensor | Yes | float32/float16/bfloat16 | [H_b, F_b] | B side SwiGLU up projection weights |
| w_down_b | Tensor | Yes | float32/float16/bfloat16 | [F_b, H_b] | B side SwiGLU down projection weights |
| k_cache | Tensor | Yes | float32/float16/bfloat16 | [B_b, Nkv_b, Smax, D_b] | Key cache: This step writes into slot cache_len[b], other slots remain unchanged |
| v_cache | Tensor | Yes | float32/float16/bfloat16 | [B_b, Nkv_b, Smax, D_b] | Value cache (semantic equivalent to k_cache) |
| cache_len | Tensor | Yes | int32 | [B_b] | Length of valid caches for each sample ∈ [1, Smax-1] (guaranteed by evaluation value_range) |
| rope_cos_a | Tensor | Yes | float32/float16/bfloat16 | [B_a, S_a, D_a] | Side A RoPE cosine (indexed per position) |
| rope_sin_a | Tensor | Yes | float32/float16/bfloat16 | [B_a, S_a, D_a] | Side A RoPE sine (indexed per position) |
| rope_cos_b | Tensor | Yes | float32/float16/bfloat16 | [B_b, D_b] | B side RoPE cosine (indexed per sample position) |
| rope_sin_b | Tensor | Yes | float32/float16/bfloat16 | [B_b, D_b] | B side RoPE sine (indexed per sample position) |
| epsilon | float | No | - | Scalar | Epsilon for all four RMSNorm (added within mean square), default 1e-6 |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| y_a | Consistent with x_a. | [B_a, S_a, H_a] | Output of Load A, determined only by Side A input |
| y_b | Consistent with x_b. | [B_b, 1, H_b] | Output of Load B, determined only by Side B input |
| k_cache_out | Consistent with k_cache. | [B_b, Nkv_b, Smax, D_b] | After addition, key cache: except for slot writing, each bit equals input |
| v_cache_out | Consistent with v_cache. | [B_b, Nkv_b, Smax, D_b] | After addition, value cache: except for slot writing, each bit equals input |

### Data Types

| Floating-point input dtype (consistent for both A/B sides) | cache_len | Output dtype | Internal calculations. |
|-------------------------------|-----------|-----------|----------|
| bfloat16 | int32 | bfloat16 | fp32 |
| float16 | int32 | float16 | fp32 |
| float32 | int32 | float32 | fp32 |

### Constraints

- Dtypes of 26 floating-point inputs must be consistent (A/B same dtype); cache_len always equals int32
- Dimension consistency: Nq_a · D_a are determined by the number of columns in wq_a; Nkv_a · D_a are determined by the number of columns in wk_a / wv_a (D_a is taken from the last dimension of rope_cos_a); the same applies to B side (D_b, Nkv_b, Smax is taken from k_cache); Nq% Nkv == 0 holds on both sides.
- D_a and D_b are even numbers (RoPE has a half-dimensional rotation); H_a can be different from H_b, D_a from D_b, and F_a from F_b; Nq·D does not have to be equal to H.
- cache_len ∈ [1, Smax-1] is guaranteed by the evaluation of value_range; the operator is not responsible for inputs that violate this agreement.
- k_cache_out / v_cache_out must maintain the input values bit by bit, except for writing to slots (no overall weighting/rewriting is allowed).
- Independence contract: There should be no data dependencies across loads.
- Output must be contiguous tensors

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B_a` | 1 ~ 8 | cases.csv measured for 1 to 4 |
| `S_a` | 8 ~ 8192 | cases.csv is measured from 512 to 2048 (hidden examples include 4096 and prime numbers). |
| `H_a` / `H_b` | 32 ~ 4096 | Measured values of cases.csv are 1024 / 2048 |
| `Nq_a` / `Nq_b` | 2 ~ 32 | Measured values of cases.csv are 8 / 16 |
| `Nkv_a` / `Nkv_b` | 1 ~ Nq | cases.csv is measured from 1 to 8 (MQA / GQA / MHA are all covered). |
| `D_a` / `D_b` | 8 ~ 128 (even numbers). | Measured values of cases.csv are 64 / 128 |
| `F_a` / `F_b` | 64 ~ 14336 | cases.csv is measured from 2752 / 5504 (≈ 2.7 ×H), hidden examples include non-aligned values. |
| `B_b` | 1 ~ 64 | cases.csv measured for 8 to 64 |
| `Smax` | 8 ~ 8192 | cases.csv measured for 2048 to 8192 |
| `cache_len` Value range. | [1, Smax-1] | Hidden examples include identical values and narrow-band distributions. |
| dtype | bfloat16 / float16 / float32 | cases.csv measures coverage of all three types |
| `x_a` / `x_b` / cache / rope values | [-1, 1] | Regular random range |
| `gamma*` Value range. | [0.5, 1.5] | Positive scaling |
| Projection weight values | [-0.05, 0.05] | ≈ 1 /√H initial magnitude, maintains activation at all levels O(1) |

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

The threshold is determined through measurement by the evaluation framework checker (the error lower limit between the fp32 data path of plain golden and the fp64 oracle, in public case terms: for side A, H_a = 1024 / 2048, S_a = 512 / 1024; for side B, H_b = 1024 / 2048, Smax = 1024 / 2048, B_b = 8 / 16). Thus: bf16, MERE ≈ 5.6e-7 ~ 1.3e-6 / MARE ≈ 7.8e-3. fp16, MERE ≈ 8.6e-7 ~ 2.8e-6 / MARE ≈ 9.8e-4 ~ 3.0e-3. fp32, MERE ≈ 1.3e-6 ~ 2.5e-6 / MARE ≈ 1.1e-4 ~ 1.2e-3. MARE has peaks at two positions where the residuals and softmax weights cancel each other out; the handling of small value scenarios and cancellation situations is done by the evaluation framework's default standards. To leave room for a correct implementation of the summation order, the following values are taken:

| Data Types | FLOAT32 | FLOAT16 | BFLOAT16 |
|----------|---------|---------|----------|
| **Pass Threshold** | 0.001 | 0.005 | 0.01 |

When the average relative error MERE is less than Threshold, and the maximum relative error MARE is less than 10 * Threshold, it is considered passed (consistent with previous examples decoder_layer_megakernel). The four outputs (y_a, y_b, k_cache_out, v_cache_out) are checked individually according to the above criteria: k_cache_out / v_cache_out must be equal to the input bit by bit except for the written slots; if a slot that has not been written is changed, it will be directly rejected by the MARE upper limit; y_a and y_b are judged independently, and if any load fails, the entire process fails. Internal calculations must be performed with fp32 (or higher) precision. In scenarios with low-precision inputs, directly using bf16 / fp16 for accumulation and long-term reduction (S_a dimension softmax weighted sum, F dimension down projection) will not meet the standards.

## 5. Standard Golden Code

```python
import torch
from typing import Tuple


def _colocated_prefill_decode_core(x_a, gamma1_a, wq_a, wk_a, wv_a, wo_a, gamma2_a,
                                   w_gate_a, w_up_a, w_down_a,
                                   x_b, gamma1_b, wq_b, wk_b, wv_b, wo_b, gamma2_b,
                                   w_gate_b, w_up_b, w_down_b,
                                   k_cache, v_cache, cache_len,
                                   rope_cos_a, rope_sin_a, rope_cos_b, rope_sin_b,
                                   epsilon, compute_dtype):
    """Core calculation: Independently execute load A and load B with compute_dtype accuracy, returning (y_a, y_b, k_cache_out, v_cache_out)."""

    def _rms_norm(t, gamma):
        return t / torch.sqrt((t * t).mean(dim=-1, keepdim=True) + epsilon) * gamma

    def _rope(t, cos, sin):
        t1, t2 = t.chunk(2, dim=-1)
        rot = torch.cat([-t2, t1], dim=-1)
        return t * cos + rot * sin

    # ===== Load A: Prefill layer (Causal Self-Attention, GQA, consuming only input from side A)=====
    b_a, s_a, _ = x_a.shape
    d_a = rope_cos_a.shape[-1]
    nq_a = wq_a.shape[1] // d_a
    nkv_a = wk_a.shape[1] // d_a

    xa = x_a.to(compute_dtype)
    g1a = gamma1_a.to(compute_dtype)
    g2a = gamma2_a.to(compute_dtype)
    cos_a = rope_cos_a.to(compute_dtype)[:, :, None, :]              # [B_a, S_a, 1, D_a]
    sin_a = rope_sin_a.to(compute_dtype)[:, :, None, :]

    # 1. RMSNorm (along H_a, eps added to the mean square)
    h = _rms_norm(xa, g1a)

    # 2 + 3. QKV projection + q/k applied to RoPE (cos/sin at each position, broadcast to all heads)
    q = _rope(torch.matmul(h, wq_a.to(compute_dtype)).reshape(b_a, s_a, nq_a, d_a), cos_a, sin_a)
    k = _rope(torch.matmul(h, wk_a.to(compute_dtype)).reshape(b_a, s_a, nkv_a, d_a), cos_a, sin_a)
    v = torch.matmul(h, wv_a.to(compute_dtype)).reshape(b_a, s_a, nkv_a, d_a)

    # 4. Causal GQA attention (per b: controlling peak memory, independent between samples)
    grp_a = nq_a // nkv_a
    scale_a = 1.0 / float(d_a) ** 0.5
    causal = torch.triu(torch.ones(s_a, s_a, dtype=torch.bool, device=x_a.device), diagonal=1)
    attn_a = torch.empty(b_a, s_a, nq_a * d_a, dtype=compute_dtype, device=x_a.device)
    for b in range(b_a):
        qh = q[b].reshape(s_a, nkv_a, grp_a, d_a).permute(1, 2, 0, 3)     # The KV for head n is g = n // grp
        kh = k[b].permute(1, 0, 2)                                        # [Nkv_a, S_a, D_a]
        vh = v[b].permute(1, 0, 2)
        scores = torch.matmul(qh, kh.unsqueeze(1).transpose(-1, -2)) * scale_a   # [Nkv_a, grp, S_a, S_a]
        scores = scores.masked_fill(causal, float('-inf'))                # Position i only considers j ≤ i
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, vh.unsqueeze(1))                        # [Nkv_a, grp, S_a, D_a]
        attn_a[b] = ctx.permute(2, 0, 1, 3).reshape(s_a, nq_a * d_a)

    # 5. Output projection + residual
    x2 = xa + torch.matmul(attn_a, wo_a.to(compute_dtype))

    # 6. RMSNorm + SwiGLU MLP + residual
    h2 = _rms_norm(x2, g2a)
    gate = torch.matmul(h2, w_gate_a.to(compute_dtype))
    y_a = x2 + torch.matmul(gate * torch.sigmoid(gate) * torch.matmul(h2, w_up_a.to(compute_dtype)),
                            w_down_a.to(compute_dtype))

    # ===== Load B: Single token decode layer (KV cache added + variable-length GQA, consuming only input from side B)=====
    b_b = x_b.shape[0]
    nkv_b, _, d_b = k_cache.shape[1], k_cache.shape[2], k_cache.shape[3]
    nq_b = wq_b.shape[1] // d_b

    xb = x_b.to(compute_dtype)
    g1b = gamma1_b.to(compute_dtype)
    g2b = gamma2_b.to(compute_dtype)
    cos_b = rope_cos_b.to(compute_dtype)[:, None, None, :]               # [B_b, 1, 1, D_b]
    sin_b = rope_sin_b.to(compute_dtype)[:, None, None, :]
    kc = k_cache.to(compute_dtype).clone()                               # [B_b, Nkv_b, Smax, D_b]
    vc = v_cache.to(compute_dtype).clone()

    # 1. RMSNorm + QKV projection + q/k_new applied to RoPE
    hb = _rms_norm(xb, g1b)
    qb = _rope(torch.matmul(hb, wq_b.to(compute_dtype)).reshape(b_b, 1, nq_b, d_b), cos_b, sin_b)
    k_new = _rope(torch.matmul(hb, wk_b.to(compute_dtype)).reshape(b_b, 1, nkv_b, d_b), cos_b, sin_b)
    v_new = torch.matmul(hb, wv_b.to(compute_dtype)).reshape(b_b, 1, nkv_b, d_b)

    # 2 + 3. Cache addition + variable-length GQA attention (per sample, effective length varies)
    grp_b = nq_b // nkv_b
    scale_b = 1.0 / float(d_b) ** 0.5
    attn_b = torch.empty(b_b, 1, nq_b * d_b, dtype=compute_dtype, device=x_b.device)
    for b in range(b_b):
        pos = int(cache_len[b])
        kc[b, :, pos, :] = k_new[b, 0]                                   # Write slot cache_len[b]
        vc[b, :, pos, :] = v_new[b, 0]
        lb = pos + 1                                                     # Effective length L_b
        k_act = kc[b, :, :lb, :]                                         # [Nkv_b, L_b, D_b]
        v_act = vc[b, :, :lb, :]
        q_b = qb[b, 0].reshape(nkv_b, grp_b, d_b)                        # The KV for head n is g = n // grp
        scores = torch.matmul(q_b, k_act.transpose(-1, -2)) * scale_b    # [Nkv_b, grp, L_b]
        probs = torch.softmax(scores, dim=-1)
        attn_b[b, 0] = torch.matmul(probs, v_act).reshape(nq_b * d_b)
    x2b = xb + torch.matmul(attn_b, wo_b.to(compute_dtype))

    # 4. RMSNorm + SwiGLU MLP + residual
    h2b = _rms_norm(x2b, g2b)
    gate_b = torch.matmul(h2b, w_gate_b.to(compute_dtype))
    y_b = x2b + torch.matmul(gate_b * torch.sigmoid(gate_b) * torch.matmul(h2b, w_up_b.to(compute_dtype)),
                             w_down_b.to(compute_dtype))
    return y_a, y_b, kc, vc


def colocated_prefill_decode(
    x_a: torch.Tensor,
    gamma1_a: torch.Tensor,
    wq_a: torch.Tensor,
    wk_a: torch.Tensor,
    wv_a: torch.Tensor,
    wo_a: torch.Tensor,
    gamma2_a: torch.Tensor,
    w_gate_a: torch.Tensor,
    w_up_a: torch.Tensor,
    w_down_a: torch.Tensor,
    x_b: torch.Tensor,
    gamma1_b: torch.Tensor,
    wq_b: torch.Tensor,
    wk_b: torch.Tensor,
    wv_b: torch.Tensor,
    wo_b: torch.Tensor,
    gamma2_b: torch.Tensor,
    w_gate_b: torch.Tensor,
    w_up_b: torch.Tensor,
    w_down_b: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    rope_cos_a: torch.Tensor,
    rope_sin_a: torch.Tensor,
    rope_cos_b: torch.Tensor,
    rope_sin_b: torch.Tensor,
    epsilon: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    ColocatedPrefillDecode golden reference (plain golden = bench: internal fp32 calculation)

    Args:
        x_a: [B_a, S_a, H_a] load A (prefill layer) inputs hidden states
        gamma1_a: [H_a] A-side attention before RMSNorm's γ
        wq_a: [H_a, Nq_a*D_a] A-side query projection weights (columns concatenated with the header, header n occupies columns n* D_a..(n+ 1)* D_a - 1)
        wk_a: [H_a, Nkv_a*D_a] A-side key projection weights (columns concatenated with the KV header, Nq_a% Nkv_a == 0)
        wv_a: [H_a, Nkv_a*D_a] A-side value projection weights
        wo_a: [Nq_a*D_a, H_a] A-side attention output projection weights
        gamma2_a: [H_a] A-side γ for the first MLP to RMSNorm
        w_gate_a: [H_a, F_a] A-side gate projection weights for SwiGLU
        w_up_a: [H_a, F_a] A-side up projection weights for SwiGLU
        w_down_a: [F_a, H_a] A-side down projection weights for SwiGLU
        x_b: [B_b, 1, H_b] Load B (decode layer) input hidden states (single token, S_q = 1)
        gamma1_b: [H_b] B-side γ for the attention part of RMSNorm
        wq_b: [H_b, Nq_b*D_b] B-side query projection weights
        wk_b: [H_b, Nkv_b*D_b] B-side key projection weights (Nq_b% Nkv_b == 0)
        wv_b: [H_b, Nkv_b*D_b] B-side value projection weights
        wo_b: [Nq_b*D_b, H_b] B-side attention output projection weights
        gamma2_b: [H_b] B-side γ for the first MLP to RMSNorm
        w_gate_b: [H_b, F_b] B-side gate projection weights for SwiGLU
        w_up_b: [H_b, F_b] B-side up projection weights for SwiGLU
        w_down_b: [F_b, H_b] B-side down projection weights for SwiGLU
        k_cache: [B_b, Nkv_b, Smax, D_b] Key cache (Write to slot cache_len[b] in this step, other slots remain unchanged)
        v_cache: [B_b, Nkv_b, Smax, D_b] value cache (same as above)
        cache_len: [B_b] int32, the effective cache length for each sample ∈ [1, Smax-1] (guaranteed by value_range)
        rope_cos_a: [B_a, S_a, D_a] Cosine on side A of RoPE (indexed at each position)
        rope_sin_a: [B_a, S_a, D_a] Sine on side A of RoPE (indexed at each position)
        rope_cos_b: [B_b, D_b] Cosine on side B of RoPE (indexed according to the current position of each sample)
        rope_sin_b: [B_b, D_b] Sine on side B of RoPE (indexed according to the current position of each sample)
        epsilon: Epsilon for all four sides of RMSNorm (added within the mean square), default is 1e-6

    Returns:
        y_a: Output of [B_a, S_a, H_a] load A, dtype consistent with x_a, determined only by input from side A
        y_b: Output of [B_b, 1, H_b] load B, dtype consistent with x_b, determined only by input from side B
        k_cache_out: [B_b, Nkv_b, Smax, D_b] Added Key Cache, Shape/dtype Consistent with k_cache
        v_cache_out: [B_b, Nkv_b, Smax, D_b] Added Value Cache, Shape/dtype Consistent with v_cache
    """
    y_a, y_b, kc, vc = _colocated_prefill_decode_core(
        x_a, gamma1_a, wq_a, wk_a, wv_a, wo_a, gamma2_a, w_gate_a, w_up_a, w_down_a,
        x_b, gamma1_b, wq_b, wk_b, wv_b, wo_b, gamma2_b, w_gate_b, w_up_b, w_down_b,
        k_cache, v_cache, cache_len, rope_cos_a, rope_sin_a, rope_cos_b, rope_sin_b,
        epsilon, torch.float32)
    return y_a.to(x_a.dtype), y_b.to(x_b.dtype), kc.to(k_cache.dtype), vc.to(v_cache.dtype)


def colocated_prefill_decode_oracle(
    x_a: torch.Tensor,
    gamma1_a: torch.Tensor,
    wq_a: torch.Tensor,
    wk_a: torch.Tensor,
    wv_a: torch.Tensor,
    wo_a: torch.Tensor,
    gamma2_a: torch.Tensor,
    w_gate_a: torch.Tensor,
    w_up_a: torch.Tensor,
    w_down_a: torch.Tensor,
    x_b: torch.Tensor,
    gamma1_b: torch.Tensor,
    wq_b: torch.Tensor,
    wk_b: torch.Tensor,
    wv_b: torch.Tensor,
    wo_b: torch.Tensor,
    gamma2_b: torch.Tensor,
    w_gate_b: torch.Tensor,
    w_up_b: torch.Tensor,
    w_down_b: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    rope_cos_a: torch.Tensor,
    rope_sin_a: torch.Tensor,
    rope_cos_b: torch.Tensor,
    rope_sin_b: torch.Tensor,
    epsilon: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _colocated_prefill_decode_core(
        x_a, gamma1_a, wq_a, wk_a, wv_a, wo_a, gamma2_a, w_gate_a, w_up_a, w_down_a,
        x_b, gamma1_b, wq_b, wk_b, wv_b, wo_b, gamma2_b, w_gate_b, w_up_b, w_down_b,
        k_cache, v_cache, cache_len, rope_cos_a, rope_sin_a, rope_cos_b, rope_sin_b,
        epsilon, x_a.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

# Load A: Prefill layer (2 × 1024 tokens)
B_a, S_a, H_a, Nq_a, Nkv_a, D_a, F_a = 2, 1024, 1024, 8, 2, 128, 2752
# Load B: Decode layer (32 paths, cache capacity 4096)
B_b, H_b, Nq_b, Nkv_b, D_b, F_b, Smax = 32, 1024, 8, 2, 128, 2752, 4096

dt = torch.bfloat16
x_a = torch.rand(B_a, S_a, H_a, dtype=dt) * 2 - 1
gamma1_a = torch.rand(H_a, dtype=dt) + 0.5
wq_a = (torch.rand(H_a, Nq_a * D_a, dtype=dt) - 0.5) * 0.1
wk_a = (torch.rand(H_a, Nkv_a * D_a, dtype=dt) - 0.5) * 0.1
wv_a = (torch.rand(H_a, Nkv_a * D_a, dtype=dt) - 0.5) * 0.1
wo_a = (torch.rand(Nq_a * D_a, H_a, dtype=dt) - 0.5) * 0.1
gamma2_a = torch.rand(H_a, dtype=dt) + 0.5
w_gate_a = (torch.rand(H_a, F_a, dtype=dt) - 0.5) * 0.1
w_up_a = (torch.rand(H_a, F_a, dtype=dt) - 0.5) * 0.1
w_down_a = (torch.rand(F_a, H_a, dtype=dt) - 0.5) * 0.1
x_b = torch.rand(B_b, 1, H_b, dtype=dt) * 2 - 1
gamma1_b = torch.rand(H_b, dtype=dt) + 0.5
wq_b = (torch.rand(H_b, Nq_b * D_b, dtype=dt) - 0.5) * 0.1
wk_b = (torch.rand(H_b, Nkv_b * D_b, dtype=dt) - 0.5) * 0.1
wv_b = (torch.rand(H_b, Nkv_b * D_b, dtype=dt) - 0.5) * 0.1
wo_b = (torch.rand(Nq_b * D_b, H_b, dtype=dt) - 0.5) * 0.1
gamma2_b = torch.rand(H_b, dtype=dt) + 0.5
w_gate_b = (torch.rand(H_b, F_b, dtype=dt) - 0.5) * 0.1
w_up_b = (torch.rand(H_b, F_b, dtype=dt) - 0.5) * 0.1
w_down_b = (torch.rand(F_b, H_b, dtype=dt) - 0.5) * 0.1
k_cache = torch.rand(B_b, Nkv_b, Smax, D_b, dtype=dt) * 2 - 1
v_cache = torch.rand(B_b, Nkv_b, Smax, D_b, dtype=dt) * 2 - 1
cache_len = torch.randint(1, Smax, (B_b,), dtype=torch.int32)
rope_cos_a = torch.rand(B_a, S_a, D_a, dtype=dt) * 2 - 1
rope_sin_a = torch.rand(B_a, S_a, D_a, dtype=dt) * 2 - 1
rope_cos_b = torch.rand(B_b, D_b, dtype=dt) * 2 - 1
rope_sin_b = torch.rand(B_b, D_b, dtype=dt) * 2 - 1

y_a, y_b, k_cache_out, v_cache_out = colocated_prefill_decode(
    x_a, gamma1_a, wq_a, wk_a, wv_a, wo_a, gamma2_a, w_gate_a, w_up_a, w_down_a,
    x_b, gamma1_b, wq_b, wk_b, wv_b, wo_b, gamma2_b, w_gate_b, w_up_b, w_down_b,
    k_cache, v_cache, cache_len, rope_cos_a, rope_sin_a, rope_cos_b, rope_sin_b)
# y_a: [B_a, S_a, H_a]，y_b: [B_b, 1, H_b]，cache_out: [B_b, Nkv_b, Smax, D_b]
```

### Load balancing and t_hw calibration

**Balancing principles**The maximum overlapping benefits of co-location occur when t_A ≈ t_B (ideal scheduling can reduce the total time to half of the serial time). Most public cases are roughly balanced according to "total FLOPs of load A / total number of bytes handled by load B" (peak value of CUBE ÷ HBM bandwidth). Hidden cases cover a complete spectrum from balanced to tenfold imbalance.

**Notes on t_hw calibration (for hardware calibration personnel)**: The t_hw of this operator must be calibrated according to the merged roofline——

$$
t_{\mathrm{hw}} = \max\left(\frac{\text{total FLOPs for A+B}}{\text{peak CUBE throughput}},\ \frac{\text{total bytes moved for A+B}}{\text{HBM bandwidth}}\right)
$$

**Not calibrated as the sum of two separate rooflines (t_A + t_B)**: By setting the time taken for naive serial implementation as the hardware lower bound, the gain space of shared memory overlap is erased, and the performance barrier is no longer effective (in the balanced case, the two calibers differ by nearly a factor of two).

### Real-world prototypes and negative references

- **POD-Attention**(ASPLOS 2025): Combining prefill and decode attention into a single kernel, allocating resources based on the resource profiles of both types of loads, improving throughput per card by ~20%
- **NanoFlow**(2024): Overlapping scheduling of computationally intensive, bandwidth-intensive, and network-intensive operations within the device, demonstrating that parallelism within a single device is the main bottleneck for throughput
- **Sarathi-Serve**(OSDI 2024): Chunked prefill divides prefill into chunks and processes them in parallel with decode. This is the system background of this operator, where both loads are stored on the same device.
- **Negative references**DistServe (OSDI, 2024) / Splitwise (ISCA, 2024) separates the prefill and decode processes into different devices, thereby avoiding the problem of shared memory scheduling. However, this comes at the cost of KV in terms of cache transfer across devices and a decrease in device utilization. This operator evaluates precisely the ability to avoid the issues associated with separate deployment.

### References

- Kamath, A. K. et al. (2025). "POD-Attention: Unlocking Full Prefill-Decode Overlap for Faster LLM Inference". ASPLOS 2025, arXiv:2410.18038
- Zhu, K. et al. (2024). "NanoFlow: Towards Optimal Large Language Model Serving Throughput". arXiv:2408.12757
- Agrawal, A. et al. (2024). "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve". OSDI 2024, arXiv:2403.02310
- Zhong, Y. et al. (2024). "DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized Large Language Model Serving". OSDI, 2024, arXiv: 2401.09670 (negative reference)
- Patel, P. et al. (2024). "Splitwise: Efficient Generative LLM Inference Using Phase Splitting". ISCA, 2024, arXiv: 2311.18677 (negative reference)
