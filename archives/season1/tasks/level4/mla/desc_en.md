# MLA Operator API

## 1. Operator Overview

Multi-Head Latent Attention operator, only includes the attention calculation part (does not include the decompression of KV), is the core attention mechanism for models like DeepSeek - V2 / V3

**Main Use Cases**:
- In the reasoning of large language models, the attention calculation for MLA (such as DeepSeek - V2, DeepSeek - V3) is performed.
- Long-sequence inference scenarios
- Large-scale Transformer architecture that needs to balance inference efficiency and model quality

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Multiple inputs (q_nope, q_rope, k_nope, k_rope, v) single output
- Q and K are divided into nope and rope parts, which are concatenated internally before attention calculation
- V has the same shape as K_nope (`[B, S_kv, N_kv, d_nope]`),**Also has exactly the same values**——In production environments, V is the K_nope segment read from the latent KV cache, sharing the same data; the operator API is compatible with the general attention API, retained as an independent input parameter
- The output head dim is d_nope
- Supports GQA mode (N_q query heads share N_kv KV heads), typical configuration for MLA is N_kv = 1
- Supports both BSND and BNSD input/output layouts
- Supported `is_causal` Causal mask: Only the part of the attention matrix [S, S_kv] that extends from the bottom right corner to the upper left corner (45 ° diagonal) and below it is considered. The rest of the positions are set to -inf before the softmax operation.

## 2. Operator Definition

### Formula

$$
Q = \text{concat}(Q_{nope}, Q_{rope}) \quad \text{dim: } d_{nope} + d_{rope}
$$

$$
K = \text{concat}(K_{nope}, K_{rope}) \quad \text{dim: } d_{nope} + d_{rope}
$$

$$
y = \text{softmax}\left(Q \times K^T \times \text{scaleValue}\right) \times V
$$

where:
- $Q_{nope}$,$K_{nope}$ For the nope part, the dimension $d_{nope}$
- $Q_{rope}$,$K_{rope}$ For the rope part (encoded by RoPE), the dimension $d_{rope}$
- $V$ The head dim is $d_{nope}$Therefore, the output head dim is also $d_{nope}$
- $\text{scaleValue}$ Scaling factor (automatically used when <= 0) $1/\sqrt{d_{nope} + d_{rope}}$)
- When $N_q > N_{kv}$ Expand to GQA, each KV head is $N_q / N_{kv}$ query heads

Specific substeps:
1. **concatenated with Q**:$Q = \text{concat}(Q_{nope}, Q_{rope})$
2. **concatenated with K**:$K = \text{concat}(K_{nope}, K_{rope})$
3. **Expand GQA**: Copy KV head $N_q / N_{kv}$ Number of matching query heads
4. **Scale dot product**:$\text{scores} = Q \times K^T \times \text{scaleValue}$
5. **Causal mask (optional)**: When `is_causal=True` at that time `scores[..., i, j]` Satisfy $j > i + (S_{kv} - S)$ position is set to $-\infty$(i.e., only the diagonal extending from the bottom right corner to the upper left, 45 ° and the part below it are retained)$S=S_{kv}$ degenerates into a standard lower triangular mask
6. **Softmax normalization**:$\text{attn\_weights} = \text{softmax}(\text{scores}, \text{dim}=-1)$
7. **Weighted summation**:$y = \text{attn\_weights} \times V$

## 3. API Specification

### Prototype

```python
cann_bench.mla(Tensor q_nope, Tensor q_rope, Tensor k_nope, Tensor k_rope, Tensor v, int numKVHeads=1, float scaleValue=-1.0, str inputLayout="BSND", bool is_causal=False) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| q_nope | Tensor | Required | Nope part of the query, BSND: [B, S, N_q, d_nope], BNSD: [B, N_q, S, d_nope] |
| q_rope | Tensor | Required | Rope part of the query, BSND: [B, S, N_q, d_rope], BNSD: [B, N_q, S, d_rope] |
| k_nope | Tensor | Required | Nope part of the key, BSND: [B, S_kv, N_kv, d_nope], BNSD: [B, N_kv, S_kv, d_nope] |
| k_rope | Tensor | Required | Rope part of the key, BSND: [B, S_kv, N_kv, d_rope], BNSD: [B, N_kv, S_kv, d_rope] |
| v | Tensor | Required | Value tensor, BSND: [B, S_kv, N_kv, d_nope], BNSD: [B, N_kv, S_kv, d_nope]. Semantically required `v == k_nope`(Exact numerical values, sharing latent KV cache) |
| numKVHeads | int | 1 | Number of KV heads |
| scaleValue | float | -1.0 | Scaling factor, automatically use 1 /sqrt(d_nope + d_rope) when <= 0 |
| inputLayout | str | "BSND" | Input-output layout, "BSND" or "BNSD" |
| is_causal | bool | False | Whether to enable causal masking. With False, compute all entries. With True, compute only the diagonal of the [S, S_kv] attention matrix that extends from the bottom right toward the top left at 45 degrees, and the entries below it (those satisfying $j \le i + (S_{kv} - S)$ The position), the upper part is preposed with softmax and -inf |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | BSND: [B, S, N_q, d_nope]; BNSD: [B, N_q, S, d_nope] | Same as input | Attention output tensor, head dim is d_nope |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| bfloat16 | bfloat16 |

### Constraints

- The dtype of all input tensors must be consistent
- N_q must be divisible by N_kv
- Head dim of q_nope and k_nope is the same (d_nope), head dim of q_rope and k_rope is the same (d_rope)
- Head dim of v = d_nope, output head dim is also d_nope
- **Semantic constraints `v == k_nope`**:v must be numerically identical to k_nope (share the same latent KV cache). The operator API retains independent input parameters to be compatible with the standard attention API, but the caller is responsible for ensuring consistency between the two. The Golden implementation of this specification does not enforce checks.
- All inputs and outputs follow the same layout (BSND or BNSD).
- `is_causal=True` Time requirements $S \le S_{kv}$(Otherwise, the mask will mask some query rows completely, causing softmax to have NaN)

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 128 | cases.csv measured for 1 to 128 |
| `S`(Query sequence length) | 1 ~ 512 | Measured BSND of cases.csv: 1 / 2 / 128 / 256; BNSD: 1 / 2 / 128 / 512. |
| `S_kv`(Length of KV sequence) | 128 ~ 2048 | cases.csv measured against 128 / 256 / 512 / 1024 / 2048;`is_causal=True` Time requirements $S \le S_{kv}$ |
| `N_q`(Number of query heads) | 32 ~ 128 | Measured 64 / 128 of cases.csv; must be able to be `N_kv` Spatial dimensions |
| `N_kv`(Number of KV heads = `numKVHeads`) | 1 | Typical configuration of MLA, fixed at 1 |
| `d_nope` (nope head dim) | 128 ~ 512, aligned with 64 | Measured 448 / 512 of cases.csv; consistent with `v`output head dim |
| `d_rope` (rope head dim) | 32 ~ 128, aligned with 64 | All measured 64 of cases.csv |
| `scaleValue` | float (`<=0` Automatically selected $1/\sqrt{d_{nope}+d_{rope}}$) | All measured -1.0 of cases.csv (default scaling applied) |
| `inputLayout` | `"BSND"` / `"BNSD"` | Both layout types of cases.csv are covered in the measured results |
| `is_causal` | `True` / `False` | Both values of cases.csv are covered in the measured results |

Constraints:`N_q` It must be divisible by `N_kv` Integer division;`q_nope`,`k_nope`,`v` The last dimension must be the same (both are `d_nope`),`q_rope`,`k_rope` The last dimension must be the same (both are `d_rope`); all input dtype must be consistent;`is_causal=True` Must meet the requirements $S \le S_{kv}$.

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


## 5. Standard Golden Code

```python
import torch

"""
PyTorch golden reference implementation of MLA.

Multi-head latent attention (MLA), covering only the attention computation.
Q and K each arrive as separate nope and rope parts, which are concatenated internally.
Supports both BSND and BNSD input layouts.

Semantic constraints:
    v and k_nope must have identical values because they share the latent KV cache.
    The operator retains separate inputs for compatibility with the general attention API.
    The caller must ensure equality; this golden implementation does not enforce it.

Formula:
    Q = concat(Q_nope, Q_rope)   dim: d_nope + d_rope
    K = concat(K_nope, K_rope)   dim: d_nope + d_rope
    V = K_nope                  dim: d_nope     (semantically equivalent)
    y = softmax(Q @ K^T * scaleValue) @ V
"""


def mla(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    v: torch.Tensor,
    numKVHeads: int = 1,
    scaleValue: float = -1.0,
    inputLayout: str = "BSND",
    is_causal: bool = False,
) -> torch.Tensor:
    """
    Multi-Head Latent Attention

    Args:
        q_nope: Nope part of query, BSND: [B, S, N_q, d_nope], BNSD: [B, N_q, S, d_nope]
        q_rope: Rope part of query, BSND: [B, S, N_q, d_rope], BNSD: [B, N_q, S, d_rope]
        k_nope: Nope part of key, BSND: [B, S_kv, N_kv, d_nope], BNSD: [B, N_kv, S_kv, d_nope]
        k_rope: Rope part of key, BSND: [B, S_kv, N_kv, d_rope], BNSD: [B, N_kv, S_kv, d_rope]
        v: Value tensor, BSND: [B, S_kv, N_kv, d_nope], BNSD: [B, N_kv, S_kv, d_nope]
        numKVHeads: Number of heads in KV
        scaleValue: Scaling factor, automatically use 1 /sqrt(d_nope + d_rope) when <= 0
        inputLayout: Input layout, "BSND" or "BNSD"
        is_causal: Whether to apply a bottom-right-aligned causal mask.
            If True, set scores[..., i, j] to -inf before softmax when j > i + (S_kv - S). Requires S <= S_kv.

    Returns:
        Output tensor, same as input layout, with head dimension of d_nope
    """
    # Unified conversion to BSND for internal calculations
    if inputLayout == "BNSD":
        q_nope = q_nope.permute(0, 2, 1, 3)
        q_rope = q_rope.permute(0, 2, 1, 3)
        k_nope = k_nope.permute(0, 2, 1, 3)
        k_rope = k_rope.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

    B, S, N_q, d_nope = q_nope.shape
    d_rope = q_rope.shape[-1]
    D_qk = d_nope + d_rope
    S_kv = k_nope.shape[1]
    N_kv = numKVHeads

    if scaleValue <= 0:
        scaleValue = 1.0 / (D_qk ** 0.5)

    # Concatenation Q = [Q_nope, Q_rope]: [B, S, N_q, d_nope + d_rope]
    q = torch.cat([q_nope, q_rope], dim=-1)

    # Concatenation K = [K_nope, K_rope]: [B, S_kv, N_kv, d_nope + d_rope]
    k = torch.cat([k_nope, k_rope], dim=-1)

    # GQA: Each KV head is shared by G = N_q // N_kv Q heads. K/V data is not materialized in the N_q head.
    # (Under the oracle of fp64, large batch cases will materialize hundreds of GiB → OOM), but fold the group dimension into it
    # Dimension M of matmul: Q -> [B, N_kv, G*S, D], K/V remains in the N_kv header, reused with batched matmul
    # Numerically equivalent to expansion, peak memory is determined by scores rather than the materialized K/V
    G = N_q // N_kv
    q = q.reshape(B, S, N_kv, G, D_qk).permute(0, 2, 3, 1, 4).reshape(B, N_kv, G * S, D_qk)
    k = k.permute(0, 2, 1, 3)  # [B, N_kv, S_kv, D_qk]
    v = v.permute(0, 2, 1, 3)  # [B, N_kv, S_kv, d_nope]

    # Scaling dot product attention: scores [B, N_kv, G*S, S_kv], restore G/S dimensions for masking and softmax
    scores = torch.matmul(q, k.transpose(-2, -1)) * scaleValue
    scores = scores.reshape(B, N_kv, G, S, S_kv)
    if is_causal:
        i = torch.arange(S, device=scores.device).unsqueeze(-1)
        j = torch.arange(S_kv, device=scores.device).unsqueeze(0)
        causal_mask = j > (i + (S_kv - S))  # Align to the lower right corner: upper triangle set to -inf; broadcast [S, S_kv] to each group
        scores = scores.masked_fill(causal_mask, float('-inf'))
    # F217: All masked rows (entire row = -inf) result in 0 / 0 = NaN during softmax, aligned
    # sparse_flash_attention with explicit protection → All masked row weights set to 0
    scores_max = scores.max(dim=-1, keepdim=True).values
    all_masked = torch.isinf(scores_max) & (scores_max < 0)
    attn_weights = torch.nn.functional.softmax(scores, dim=-1)
    attn_weights = torch.where(all_masked, torch.zeros_like(attn_weights), attn_weights)
    attn_weights = attn_weights.reshape(B, N_kv, G * S, S_kv)
    out = torch.matmul(attn_weights, v)  # [B, N_kv, G*S, d_nope]

    # Restored to BSND: [B, S, N_q, d_nope] (N_q head order = n_kv * G + g, consistent with the expansion path)
    out = out.reshape(B, N_kv, G, S, d_nope).permute(0, 3, 1, 2, 4).reshape(B, S, N_q, d_nope)

    # Output according to the input layout
    if inputLayout == "BNSD":
        out = out.permute(0, 2, 1, 3)

    # The reshape/permute chain above leaves view, while the output contract requires contiguous (issue # 146)
    return out.contiguous()
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, S, S_kv = 2, 128, 256
N_q, N_kv = 128, 1
d_nope, d_rope = 512, 64

# BSND layout
q_nope = torch.randn(B, S, N_q, d_nope, dtype=torch.float16, device="npu")
q_rope = torch.randn(B, S, N_q, d_rope, dtype=torch.float16, device="npu")
k_nope = torch.randn(B, S_kv, N_kv, d_nope, dtype=torch.float16, device="npu")
k_rope = torch.randn(B, S_kv, N_kv, d_rope, dtype=torch.float16, device="npu")
v = torch.randn(B, S_kv, N_kv, d_nope, dtype=torch.float16, device="npu")
y = cann_bench.mla(q_nope, q_rope, k_nope, k_rope, v,
                      numKVHeads=N_kv, scaleValue=-1.0, inputLayout="BSND", is_causal=False)
# y shape: [B, S, N_q, d_nope] = [2, 128, 128, 512]
```
