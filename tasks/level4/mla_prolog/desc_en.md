# MlaProlog Operator API

## 1. Background and motivation

`MlaProlog` It is a preprocessing split operator for Multi-Head Latent Attention (MLA). It corresponds to the Query/Key projection and position encoding stages in MLA of DeepSeek - V2. Currently, only the non-quantized path of bfloat16 is considered, excluding configurations such as quantization parameters, PagedAttention cache format, and data format conversion (FRACTAL_NZ).

The full MLA operator has 13 computational steps (projection + RoPE + Attention + Value aggregation) and is relatively complex. MlaProlog separates the first half (Query/Key projection and positional encoding, totaling 8 steps) into a standalone operator. It covers 4 CUBE matrix multiplications, 2 RMSNorm normalizations, and 2 RoPE rotary position encodings.

**Main Use Cases**:
- DeepSeek - V2 / V3 use MLA mechanism for LLM preprocessing
- MLA preprocessing and post-processing (Attention calculation) are optimized separately
- Query/Key preparation in the inference stage (including W_UK absorption optimization)

**Advantages of splitting compared to the complete MLA**:
- Independent optimization: The preprocessing of CUBE + VEC can be independently computed and tuned, independent of Attention
- API simplification: Unified input as token_x, weight merging reduces the number of parameters
- Absorption of W_UK: Absorbing the upper projection weights of Key onto the Query side, reducing subsequent online computation

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

**Query path**(Three-step projection + RMSNorm + RoPE):
- $c^Q = \text{RMSNorm}(x \cdot W^{DQ},\, \gamma_{cq},\, \epsilon_{cq})$ — Query compressed representation (lower projection + normalization)
- $q^C,\, q^R_{\text{raw}} = \text{split}(c^Q \cdot W^{UQ\_QR})$ — Query content component + original component of RoPE
- $q^N = q^C \cdot W^{UK}$ — Absorbed query (per-head matrix multiplication)
- $q^R = \text{RoPE}(q^R_{\text{raw}},\, \cos,\, \sin)$ — Query position encoding

**Key path**(Lower projection + RMSNorm + RoPE):
- $c_{kv\_raw},\, k^R_{\text{raw}} = \text{split}(x \cdot W^{DKV\_KR})$ — Compressed representation of KV + original component of Key RoPE
- $c_{kv} = \text{RMSNorm}(c_{kv\_raw},\, \gamma_{ckv},\, \epsilon_{ckv})$ — Normalized compressed KV
- $k^R = \text{RoPE}(k^R_{\text{raw}},\, \cos,\, \sin)$ — Key position encoding

**Formula for RMSNorm**:
$$
\text{RMSNorm}(x, \gamma, \epsilon) = \gamma \cdot \frac{x}{\sqrt{\frac{1}{N}\sum_{i=1}^{N} x_i^2 + \epsilon}}
$$

**Rotated position encoding of RoPE**:
$$
\text{RoPE}(\mathbf{x}, \cos, \sin) = \mathbf{x} \odot \cos + \text{rotate\_half}(\mathbf{x}) \odot \sin
$$

where $\text{rotate\_half}(\mathbf{x}) = [-\mathbf{x}_{d/2:},\, \mathbf{x}_{:d/2}]$.

### Computational steps (including data flow)

```text
=== Query Path ===
1. c_q_raw = token_x @ W_DQ                           # Reference: BF16 is inputted into FP32, with the result retained as FP32.
2. c_q = RMSNorm(c_q_raw, γ_cq, ε_cq)                 # Reference: FP32 → FP32
3. qr = c_q @ W_UQ_QR → split + reshape                # Reference: BF16 is inputted into FP32, with the result retained as FP32; VEC: split
   → q_c [B, S, N, D] (fp32), q_r_raw [B, S, N, Dr] (fp32)
4. q_n = q_c @ W_UK (per-head batched matmul)           # Reference: BF16 is inputted into FP32, with the result retained as FP32.
5. q_r = RoPE(q_r_raw, cos, sin)                        # Reference: FP32 → FP32

=== Key Path ===
6. dkv_kr = token_x @ W_DKV_KR → split                 # Reference: BF16 is inputted into FP32, with the result retained as FP32; VEC: split
   → ckv_raw [B, S, Hckv] (fp32), kr_raw [B, S, Dr] (fp32)
7. c_kv = RMSNorm(ckv_raw, γ_ckv, ε_ckv)               # Reference: FP32 → FP32
8. k_r = RoPE(kr_raw, cos, sin)                          # Reference: FP32 → FP32
```

### Characteristics of fusion optimization

- **Step fusion of 8**: 4, CUBE, MatMul + 2, RMSNorm, 2, RoPE are all fused together
- **Weight merging**: W_UQ + W_QR → W_UQ_QR, W_DKV + W_KR → W_DKV_KR, reducing the number of independent matrix multiplications
- **Absorption of W_UK**: Pre-fusing the upper projection weights of Key onto the Query side (q^N = q^C · W^ UK), reducing subsequent online computation
- **Pre-indexing of RoPE**: The sin/cos values are pre-indexed by position before being passed in ([B,S,Dr]), to avoid overhead from online lookups.

## 3. API Specification

### Prototype

```python
cann_bench.mla_prolog(Tensor token_x, Tensor w_dq, Tensor w_uq_qr, Tensor w_uk, Tensor w_dkv_kr, Tensor rmsnorm_gamma_cq, Tensor rmsnorm_gamma_ckv, Tensor rope_sin, Tensor rope_cos, int n_heads, float rmsnorm_epsilon_cq=1e-5, float rmsnorm_epsilon_ckv=1e-5) -> (Tensor query, Tensor query_rope, Tensor c_kv, Tensor k_rope)
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| token_x | Tensor | Yes | bfloat16 | [B, S, He] | Input hidden states. |
| w_dq | Tensor | Yes | bfloat16 | [He, Hcq] | Projection weights for query W^DQ. |
| w_uq_qr | Tensor | Yes | bfloat16 | [Hcq, N\*(D+Dr)] | Projection weights for query + RoPE (combined with W^UQ and W^QR). |
| w_uk | Tensor | Yes | bfloat16 | [N, D, Hckv] | Projection weights for key W^UK (absorbed into the query side). |
| w_dkv_kr | Tensor | Yes | bfloat16 | [He, Hckv+Dr] | Projection of KV + Weight of Key RoPE (combined with W^DKV and W^KR). |
| rmsnorm_gamma_cq | Tensor | Yes | bfloat16 | [Hcq] | Scaling parameter γ for c_q based on RMSNorm. |
| rmsnorm_gamma_ckv | Tensor | Yes | bfloat16 | [Hckv] | Scaling parameter γ for c_kv based on RMSNorm. |
| rope_sin | Tensor | Yes | bfloat16 | [B, S, Dr] | Sine value of RoPE (pre-indexed by position). |
| rope_cos | Tensor | Yes | bfloat16 | [B, S, Dr] | Cosine value of RoPE (pre-indexed by position). |
| n_heads | int | Yes | - | Scalar | Number of attention heads N. |
| rmsnorm_epsilon_cq | float | No | - | Scalar | c_q, RMSNorm epsilon, default 1e-5 |
| rmsnorm_epsilon_ckv | float | No | - | Scalar | c_kv, RMSNorm epsilon, default 1e-5 |

### Output

| Name | Type | dtype | shape | Description |
|------|------|-------|-------|------|
| query | Tensor | bfloat16 | [B, S, N, Hckv] | q^N — Query after absorbing W_UK. |
| query_rope | Tensor | bfloat16 | [B, S, N, Dr] | q^R — Query position encoding. |
| c_kv | Tensor | bfloat16 | [B, S, Hckv] | k^C — Normalized compressed KV. |
| k_rope | Tensor | bfloat16 | [B, S, Dr] | k^R — Key position encoding. |

### Data Types

- **Input**: bfloat16 (All Tensor parameters)
- **Output**: bfloat16 (4 output tensors)
- **Internal calculations.**BF16 is inputted along with weights, which are first transformed into FP32. The intermediate values of matrix multiplication, RMSNorm, and RoPE are all retained as FP32. Only the four final outputs are converted back to BF16.

### Supported Scope

The following is the specification range selected for this task. It does not equate to the API support domain for all CANN versions; when comparing with official implementations, it is necessary to fix the component version and complete the layout and cache adaptation as follows:

| Dimension / Parameter | Supported values: | Remarks |
|---|---|---|
| `B` (batch, token_x[0]) | 1 ~ 128 | The upper limit of CANN is 65536; the measured values of cases.csv range from 1 to 128. |
| `S`(Sequence length, token_x[1]) | **1 ~ 16** | This task restricts S to be within the [1, 16] range to control the evaluation cost; it does not claim to be the upper limit for all CANN versions. |
| `He` (hidden, token_x[2] / w_dq[0] / w_dkv_kr[0]) | **{6144, 7168, 7680}** | CANN document enumeration values; cases.csv measured as 6144 (compact), 7168 (DSv3), 7680 |
| `Hcq`(Query compression dimension, w_dq[1] / w_uq_qr[0] / γ_cq) | **Fixed 1536** | CANN document fixed value |
| `N`(Number of attention heads, n_heads / w_uk[0]) | **{1, 2, 4, 8, 16, 32, 64, 128}** | CANN document enumeration values; cases.csv measured as 64/128 |
| `D`(Content dimension per head of query/key, w_uk[1]) | **Fixed 128** | CANN document fixed value |
| `Hckv`(KV compression dimension, w_uk[2] / γ_ckv) | **Fixed 512** | CANN document fixed value |
| `Dr`(Dimension of RoPE, rope_sin[2] / rope_cos[2]) | **Fixed 64** | CANN document fixed value |
| `w_uq_qr[1]` | = N \* (D + Dr) | Measured 24576 of cases.csv = 128 \* (128 + 64) |
| `w_dkv_kr[1]` | = Hckv + Dr | Measured 576 of cases.csv = 512 + 64 |
| `rmsnorm_epsilon_cq` | 1e-8 ~ 1e-3 | Measured 1e-8 of cases.csv ~ 1e-3 (default 1e-5), must be > 0 |
| `rmsnorm_epsilon_ckv` | 1e-8 ~ 1e-3 | Measured 1e-8 of cases.csv ~ 1e-3 (default 1e-5), must be > 0 |
| Input value range | Typical [-1, 1] | Measured [-1, 1] of cases.csv (19 case) and [0, 1] (asymmetric 1 case) |

Public examples cover typical configurations and boundary dimensions, avoiding the simultaneous superposition of multiple dimensional upper bounds; the supported range is defined by the above table.

Constraints:
- All 9 tensors must have the same dtype `bfloat16`
- Dimension consistency:`w_dq[0] == w_dkv_kr[0] == He`,`w_dq[1] == w_uq_qr[0] == len(γ_cq) == Hcq`,`w_uk[2] == len(γ_ckv) == Hckv`,`rope_sin.shape == rope_cos.shape == [B, S, Dr]`
- `w_uq_qr[1]` Must be divisible by `N * (D + Dr)`, guaranteed by the caller (operator based on) `n_heads` and `w_uk` Inferred D, Dr)

> Note: The cache dimensions of CANN within KV (Nkv is fixed, 1, BlockSize ∈ {16, 128}) are managed by the caller at the engineering level and do not belong to the input of this operator. This operator's constraints only cover the 9 tensors and parameters required for forward computation. `n_heads` / `epsilon` Parameters.

## 4. Calculation process

```text
*Input: token_x, [B, S, He], weight matrix, RMSNorm parameters, RoPE sin/cos table*

*=== Phase 1 — Projection and normalization of Query ===*
  *1. Projection: c_q_raw = token_x @ W_DQ [B, S, Hcq], fp32*
  2. RMSNorm: c_q = RMSNorm(c_q_raw, γ_cq, ε_cq) [B, S, Hcq], fp32

*=== Phase 2 — Projection and separation of Query ===*
  *3. Projection: qr = c_q @ W_UQ_QR [B, S, N*(D+Dr)], fp32*
     → reshape: [B, S, N, D+Dr]
     → split: q_c [B, S, N, D], q_r_raw [B, S, N, Dr]

*=== Phase 3 — Absorption of Query W_UK and RoPE ===*
  *4. Absorption: q_n = q_c @ W_UK (per-head batched) [B, S, N, Hckv], fp32*
  5. RoPE: q_r = RoPE(q_r_raw, cos, sin)           [B, S, N, Dr], fp32

*=== Phase 4 — Projection and separation of Key ===*
  *6. Projection: dkv_kr = token_x @ W_DKV_KR [B, S, Hckv+Dr], fp32*
     → split: ckv_raw [B, S, Hckv], kr_raw [B, S, Dr]

*=== Phase 5 — Normalization of Key and RoPE ===*
  7. RMSNorm: c_kv = RMSNorm(ckv_raw, γ_ckv, ε_ckv) [B, S, Hckv], fp32
  8. RoPE: k_r = RoPE(kr_raw, cos, sin)               [B, S, Dr], fp32

*Output: query [B, S, N, Hckv], query_rope, [B, S, N, Dr],*
      c_kv [B, S, Hckv], k_rope [B, S, Dr]
      *All of bfloat16*
```

**Complexity**: $O(B \cdot S \cdot (He \cdot Hcq + Hcq \cdot N \cdot (D + Dr) + N \cdot D \cdot Hckv + He \cdot (Hckv + Dr)))$The first two items are the main contributions of the Query path CUBE.

## 5. Numerical characteristics

### Accuracy characteristics of BF16

- bfloat16: ~ 3 contains significant digits, with the same dynamic range as float32 (8 is the exponent). It is commonly used in inference scenarios.
- Low-precision inputs are first transformed into FP32, and the results of matrix multiplication are retained as FP32
- RMSNorm and RoPE use the intermediate values of FP32, with only the four final outputs being converted back to the input dtype

### Numerical stability of RMSNorm

- RMSNorm eliminates mean centering compared to LayerNorm, relying only on root mean square normalization (RMS).
- The epsilon parameter (default is 1e-5) prevents division by zero and ensures numerical stability.
- The gamma scaling parameter uses bf16, and the normalization calculation is performed in fp32.
- The epsilon values for RMSNorm (c_q and c_kv) can be configured independently.

### Numerical characteristics of RoPE

- The sin/cos values of RoPE are pre-indexed by position and passed in bf16.
- rotate_half operations do not introduce numerical errors; they only involve rearrangement and negation.
- RoPE acts on the low-dimensional Dr component of Query and the Dr component of Key respectively.
- RoPE of Query is applied after per-head reshape ([B, S, N, Dr]).

## Constraints and limitations of 6

### Input constraints

- All Tensor input dtypes are bfloat16.
- **S ∈ [1, 16]**(This task covers/resource range; S ≥ 1 excludes empty sequences)
- **He ∈ {6144, 7168, 7680}**(Enumeration values of CANN in the document)
- **D fixes 128, Dr fixes 64, Hcq fixes 1536, Hckv fixes 512**(The values in CANN are fixed constants; the weight shape must be strictly consistent)
- N ∈ {1, 2, 4, 8, 16, 32, 64, 128}, and N \* (D + Dr) must be consistent with the second dimension of w_uq_qr

### Dimension consistency

- w_dq: First dimension == Third dimension of token_x (He), Second dimension == Hcq
- w_uq_qr: First dimension == Hcq, Second dimension == N \* (D + Dr)
- w_uk: Shape is [N, D, Hckv]
- w_dkv_kr: First dimension == He, Second dimension == Hckv + Dr
- rmsnorm_gamma_cq: Length == Hcq
- rmsnorm_gamma_ckv: Length == Hckv
- rope_sin/rope_cos: Shape is [B, S, Dr], Dr == Dr inferred from w_uq_qr

### Special value handling

- rmsnorm_epsilon_cq and rmsnorm_epsilon_ckv default to 1e-5; can be configured separately
- W_UK is absorbed as per-head batched matmul: Matrix multiplication of [D, Hckv] is performed on N heads

## Definition of 7.Golden

The reference calculation converts inputs and weights to FP32. Matrix multiplications, RMSNorm, and RoPE maintain their intermediate values as FP32. Only the four final outputs are converted back to the input dtype.

```python

import torch
from typing import Tuple

"""
PyTorch golden reference implementation of MlaProlog.

Multi-Head LateAttention, integration of Query/Key projection, RMSNorm and RoPE
"""


def rms_norm(x, gamma, epsilon):
    """
    RMSNorm: gamma * x / sqrt(mean(x^2) + epsilon).
    """
    x_f = x.float()
    rms = torch.sqrt(torch.mean(x_f**2, dim=-1, keepdim=True) + epsilon)
    return (gamma.float() * x_f / rms).to(x.dtype)


def apply_rope(x, rope_cos, rope_sin):
    """
    Apply RoPE with pre-indexed sin/cos.
    """
    cos = rope_cos.float()
    sin = rope_sin.float()
    xf = x.float()
    x1, x2 = xf.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return (xf * cos + rotated * sin).to(x.dtype)


def mla_prolog(
    token_x: torch.Tensor,
    w_dq: torch.Tensor,
    w_uq_qr: torch.Tensor,
    w_uk: torch.Tensor,
    w_dkv_kr: torch.Tensor,
    rmsnorm_gamma_cq: torch.Tensor,
    rmsnorm_gamma_ckv: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    n_heads: int,
    rmsnorm_epsilon_cq: float = 1e-5,
    rmsnorm_epsilon_ckv: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Preprocessing for Multi-Head Latent Attention

    Args:
        token_x: Input hidden states of [B, S, He], bfloat16
        w_dq: Lower projection weights of [He, Hcq], bfloat16
        w_uq_qr: Upper projection of [Hcq, N*(D+Dr)] + weights of RoPE (combined), bfloat16
        w_uk: [N, D, Hckv] Key: Up projection weights (absorbed to the query side), bfloat16
        w_dkv_kr: [He, Hckv+Dr], KV: Down projection + Key RoPE weights (merged), bfloat16
        rmsnorm_gamma_cq: [Hcq], c_q: RMSNorm gamma, bfloat16
        rmsnorm_gamma_ckv: [Hckv], c_kv: RMSNorm gamma, bfloat16
        rope_sin: [B, S, Dr], RoPE: Sine (indexed by position), bfloat16
        rope_cos: [B, S, Dr], RoPE: Cosine (indexed by position), bfloat16
        n_heads: Number of attention heads N
        rmsnorm_epsilon_cq: c_q RMSNorm epsilon
        rmsnorm_epsilon_ckv: c_kv RMSNorm epsilon

    Returns:
        query: [B, S, N, Hckv]: Query after absorbing W_UK, bfloat16
        query_rope: [B, S, N, Dr]: Query position encoding, bfloat16
        c_kv: [B, S, Hckv]: Normalized compressed KV, bfloat16
        k_rope: [B, S, Dr]: Key position encoding, bfloat16
    """
    original_dtype = token_x.dtype
    _low_prec = original_dtype in (torch.float16, torch.bfloat16)
    if _low_prec:
        token_x = token_x.float()
        w_dq = w_dq.float()
        w_uq_qr = w_uq_qr.float()
        w_uk = w_uk.float()
        w_dkv_kr = w_dkv_kr.float()
        rmsnorm_gamma_cq = rmsnorm_gamma_cq.float()
        rmsnorm_gamma_ckv = rmsnorm_gamma_ckv.float()
        rope_sin = rope_sin.float()
        rope_cos = rope_cos.float()

    B, S, He = token_x.shape
    N = n_heads
    Hckv = w_uk.shape[2]
    D = w_uk.shape[1]
    Dr = rope_sin.shape[-1]

    # === Query Path ===
    c_q_raw = torch.matmul(token_x, w_dq)
    c_q = rms_norm(c_q_raw, rmsnorm_gamma_cq, rmsnorm_epsilon_cq)
    qr = torch.matmul(c_q, w_uq_qr)
    qr = qr.reshape(B, S, N, D + Dr)
    q_c = qr[..., :D]
    q_r_raw = qr[..., D:]
    query = torch.einsum("bsnd,ndh->bsnh", q_c, w_uk)
    cos_exp = rope_cos.unsqueeze(2).expand(-1, -1, N, -1)
    sin_exp = rope_sin.unsqueeze(2).expand(-1, -1, N, -1)
    query_rope = apply_rope(q_r_raw, cos_exp, sin_exp)

    # === Key Path ===
    dkv_kr = torch.matmul(token_x, w_dkv_kr)
    ckv_raw = dkv_kr[..., :Hckv]
    kr_raw = dkv_kr[..., Hckv:]
    c_kv = rms_norm(ckv_raw, rmsnorm_gamma_ckv, rmsnorm_epsilon_ckv)
    k_rope = apply_rope(kr_raw, rope_cos, rope_sin)

    if _low_prec:
        query = query.to(original_dtype)
        query_rope = query_rope.to(original_dtype)
        c_kv = c_kv.to(original_dtype)
        k_rope = k_rope.to(original_dtype)

    # Einsum/slice may leave behind views, while the output contract requires contiguous (issue #146);
    # When contiguous,.contiguous() returns the original value without additional copying
    return (
        query.contiguous(),
        query_rope.contiguous(),
        c_kv.contiguous(),
        k_rope.contiguous(),
    )


def get_input(
    token_x: torch.Tensor,
    w_dq: torch.Tensor,
    w_uq_qr: torch.Tensor,
    w_uk: torch.Tensor,
    w_dkv_kr: torch.Tensor,
    rmsnorm_gamma_cq: torch.Tensor,
    rmsnorm_gamma_ckv: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    n_heads: int = 1,
    rmsnorm_epsilon_cq: float = 1e-5,
    rmsnorm_epsilon_ckv: float = 1e-5,
    **kwargs,
):
    """Rebuild rope_sin / rope_cos into a sine and cosine of the same angle to meet the sin^ 2 + cos^ 2 = 1.

    The same question as level2/ apply_rotary_pos_emb: sin / cos of RoPE is the same angle of theta
    Sine and cosine (proto also indicates "place-to-place indexed") rotates the plane of the guaranteed number. The General Generator turns them
    As two separate random scales, (cos, sin) drops on squares instead of a unit circle and does not correspond to any position angle.

    The consequences are also two-tiered: the candidate (reverted by cos, multiplication of integration) achieved using the constant equation is on the real RoPE
    Correctly, it splits with gold; and the precision threshold is rotated to the protection standard and is randomly lost on its own.

    ** Key differences with level2: rope_cos / rope_sin of this algorithm is full-wide Dr, not half-wide.**
    level2 Cos shape (S, D/ 2, its golden internal will ` cos.repeat (1, 1, 1, 2) `Completion to full width,
    So take an angle by element on the input grid. The apply_rope of this algorithm (see L33 - 42 in this document) is the one that gets it.
    Full-wide Dr. Multiply directly by element, ** without internal recapate**:

        x1, x2 = xf.chunk(2, dim=-1);  rotated = cat([-x2, x1])
        y = xf * cos + rotated * sin

    After expansion (h = Dr/ 2, j in [0, h)]:

        y[j]   = x[j]   * cos[j]   - x[j+h] * sin[j]
        y[j+h] = x[j+h] * cos[j+h] + x[j]   * sin[j+h]

    This pair (x[j], x[j+h]) constitutes a guaranteed rotation,** and only ** cos[j] = cos[j+h] and
    sin[j] == sin[j+h] - that is, the back and back of the full width must be copied at the same angle as RoPE
    `emb = agreement `cat ([freqs, freqs]) ' (consistent with apply_rope embedded in desc § 7).

    So here's the half-wide (... Dr. 2) Up angle**, replicated to the full width; if level2 That's the way it's gonna be.
    Element-by-Elemental Angle, although set up in the sin^ 2 + cos^ 2 = 1, the whole body is not rotated (the ratio of measured pairs to model)
    0.023 ~ 1.996) is contrary to the objective of this PR.

    t(-pi, pi). Use a random angle instead of a real frequency structure to prevent data from being submitted side-projected
    Write dead;kernel to sin / cos only multiply by element, the frequency structure does not affect the algorithm path.
    The remaining 7 inputs are kept as they are.

    kernel_eval to call this function as a keyword and to return value (signed by gold)
    Tensor Order) replaces gold with candidate input, so it is more equitable.

    Returns:
        [token_x, w_dq, w_uq_qr, w_uk, w_dkv_kr, rmsnorm_gamma_cq, rmsnorm_gamma_ckv,
         rope_sin, rope_cos], in the same order as the mla_prolog signature.
    """
    unchanged = [
        token_x,
        w_dq,
        w_uq_qr,
        w_uk,
        w_dkv_kr,
        rmsnorm_gamma_cq,
        rmsnorm_gamma_ckv,
        rope_sin,
        rope_cos,
    ]
    if not isinstance(rope_sin, torch.Tensor) or not isinstance(rope_cos, torch.Tensor):
        return unchanged
    if rope_sin.shape != rope_cos.shape:
        return unchanged

    # Special value stress cases are allowed as they are: when containing NaN/Inf or being a constant (c20 = value_range = [0,0]), they remain as they are.
    # These special values are not "sines/cosines of certain positions"; their purpose is to cover the boundary between special values and zero values, and they should not be reconstructed or erased.
    if not bool(torch.isfinite(rope_sin).all()) or not bool(
        torch.isfinite(rope_cos).all()
    ):
        return unchanged
    if bool((rope_sin == rope_sin.reshape(-1)[0]).all()) and bool(
        (rope_cos == rope_cos.reshape(-1)[0]).all()
    ):
        return unchanged

    dr = int(rope_sin.shape[-1])
    if dr < 2 or dr % 2 != 0:
        # The chunk of apply_rope (2, dim=-1) requires Dr to be even; if it is odd, the pairing convention does not apply.
        # No speculation is allowed; keep it as it is.
        return unchanged

    g = torch.Generator().manual_seed(0)  # Fixed seeds: Must be reproducible across evaluations
    half_shape = list(rope_sin.shape[:-1]) + [dr // 2]
    theta = (
        torch.rand(half_shape, generator=g, dtype=torch.float64) * 2 - 1
    ) * torch.pi
    # The first and second halves copy the same angle: apply_rope has no internal repeat, and the pairing convention is satisfied by the input itself.
    sin_full = torch.cat([torch.sin(theta), torch.sin(theta)], dim=-1)
    cos_full = torch.cat([torch.cos(theta), torch.cos(theta)], dim=-1)
    new_sin = sin_full.to(dtype=rope_sin.dtype, device=rope_sin.device)
    new_cos = cos_full.to(dtype=rope_cos.dtype, device=rope_cos.device)
    return [
        token_x,
        w_dq,
        w_uq_qr,
        w_uk,
        w_dkv_kr,
        rmsnorm_gamma_cq,
        rmsnorm_gamma_ckv,
        new_sin,
        new_cos,
    ]
```

## 8. References

**Academic reference**:
- DeepSeek-AI (2024). "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model". arXiv:2405.04434.
  - Mechanism proposed for MLA, MlaProlog covers its Query/Key projection and position encoding stages
- Su, J. et al. (2024). "RoFormer: Enhanced Transformer with Rotary Position Embedding". Neurocomputation 568.
  - Rotary Position Embedding (RoPE) Mathematical Definition

**Official Documentation**:
- `torch_npu.npu_mla_prolog` — Ascend NPU MLA Preprocessing Fusion Operator (Reference for the design of this operator)

**Related CakeBench Cases**:
- `level_4_vector_cube_fused/MultiHeadLatentAttention` — Complete MLA Operator (MlaProlog is a split of its first half)
