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
- **Semantic constraints `v == k_nope`**v must be numerically identical to k_nope (share the same latent KV cache). The operator API retains independent inputs to be compatible with the standard attention API; during evaluation `get_input` v will be normalized to a copy of k_nope, and the same combination will be input to both the Golden and the measured operator
- All inputs and outputs follow the same layout (BSND or BNSD).
- `is_causal=True` Time requirements $S \le S_{kv}$(Otherwise, the mask will mask some query rows completely, causing softmax to have NaN)

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 128 | Typical values and independent boundaries within the test coverage |
| `S`(Query sequence length) | 1 ~ 512 | Typical values and independent boundaries within the test coverage |
| `S_kv`(Length of KV sequence) | 128 ~ 2048 | Typical values and independent boundaries within the test coverage |
| `N_q`(Number of query heads) | 32 ~ 128 | Typical values and independent boundaries within the test coverage |
| `N_kv`(Number of KV heads = `numKVHeads`) | 1 | Typical configuration of MLA, fixed at 1 |
| `d_nope` (nope head dim) | 128 ~ 512, aligned with 64 | Typical values and independent boundaries within the test coverage |
| `d_rope` (rope head dim) | {64, 128} (intersection with the original range aligned with 64 constraint) | Typical values and independent boundaries within the test coverage |
| `scaleValue` | float (`<=0` Automatically selected $1/\sqrt{d_{nope}+d_{rope}}$) | Typical values and independent boundaries within the test coverage |
| `inputLayout` | `"BSND"` / `"BNSD"` | Typical values and independent boundaries within the test coverage |
| `is_causal` | `True` / `False` | Typical values and independent boundaries within the test coverage |

Constraints:`N_q` It must be divisible by `N_kv` Integer division;`q_nope`,`k_nope`,`v` The last dimension must be the same (both are `d_nope`),`q_rope`,`k_rope` The last dimension must be the same (both are `d_rope`); all input dtype must be consistent;`is_causal=True` Must meet the requirements $S \le S_{kv}$.

## Reference calculations and test budgets

CPU retains the quantized inputs of fp16/bf16, completes matmul/softmax with FP32, and converts the output back to the input dtype; when the evaluator sends FP64, it maintains the FP64 oracle. Reference to divide by query lines, each softmax always covers all KV. Each block of scores does not exceed 4, 194, 304 elements (when the KV axis exceeds this budget, at least one line is required); the total score for each test case does not exceed 8, 388, 608 elements, and a single input does not exceed 8, 388, 608 elements. Large batches, long sequences, and large number of heads are handled by independent test cases. The existing get_input maintains v=k_nope.clone(), which should be performed both for the first time and for re-verification. Score inputs use limited values; control parameters scaleValue must also be limited.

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


def get_input(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    v: torch.Tensor,
    **kwargs,
) -> list:
    """Preserve the shared-latent contract for both first and fresh-input attempts."""
    return [q_nope, q_rope, k_nope, k_rope, k_nope.clone()]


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
    """Attention-only MLA; bounded score storage and full-KV-axis softmax.

    Input quantization is retained. FP16/BF16 CPU arithmetic uses FP32; a
    FP64 input remains FP64 for the judge oracle. Only the final output is
    converted back to the input dtype. Query tiling does not approximate or
    truncate the attention matrix, and KV heads are never expanded to N_q.
    """
    if inputLayout not in ("BSND", "BNSD"):
        raise ValueError("inputLayout must be BSND or BNSD")
    output_dtype = q_nope.dtype
    compute_dtype = torch.float64 if output_dtype == torch.float64 else torch.float32
    tensors = (q_nope, q_rope, k_nope, k_rope, v)
    qn, qr, kn, kr, vv = [x.to(compute_dtype) for x in tensors]
    if inputLayout == "BNSD":
        qn, qr, kn, kr, vv = [x.permute(0, 2, 1, 3) for x in (qn, qr, kn, kr, vv)]
    B, S, Nq, Dv = qn.shape
    Sk, Nkv = kn.shape[1:3]
    if numKVHeads != Nkv or Nq % Nkv:
        raise ValueError("numKVHeads must match KV shape and divide query heads")
    if is_causal and S > Sk:
        raise ValueError("right-bottom causal attention requires S <= S_kv")
    G = Nq // Nkv
    Dqk = Dv + qr.shape[-1]
    scale = Dqk**-0.5 if scaleValue <= 0 else scaleValue
    q = torch.cat((qn, qr), -1)
    k = torch.cat((kn, kr), -1)
    out = torch.empty((B, S, Nq, Dv), dtype=compute_dtype, device=q.device)
    # A tile stores at most 4M logits, independent of B, Nq and query length.
    row_tile = max(1, min(G * S, 4194304 // Sk))
    keys = torch.arange(Sk, device=q.device)
    for b in range(B):
        for h in range(Nkv):
            rows = q[b, :, h * G : (h + 1) * G].transpose(0, 1).reshape(G * S, Dqk)
            key = k[b, :, h]
            value = vv[b, :, h]
            dest = torch.empty((G * S, Dv), dtype=compute_dtype, device=q.device)
            for start in range(0, G * S, row_tile):
                end = min(G * S, start + row_tile)
                scores = torch.matmul(rows[start:end], key.transpose(-2, -1)) * scale
                if is_causal:
                    query_rows = torch.arange(start, end, device=q.device) % S
                    scores = scores.masked_fill(
                        keys[None] > query_rows[:, None] + Sk - S, -torch.inf
                    )
                probs = torch.nn.functional.softmax(scores, dim=-1)
                dest[start:end] = torch.matmul(probs, value)
            out[b, :, h * G : (h + 1) * G] = dest.reshape(G, S, Dv).transpose(0, 1)
    if inputLayout == "BNSD":
        out = out.permute(0, 2, 1, 3)
    return out.to(output_dtype).contiguous()


# Native reference only: round stage outputs to the input dtype, as in the
# published Torch reference. The public Golden above remains FP32/FP64.
_NATIVE_SCORE_ELEMENTS = 4 * 1024**2


def _native_attention(q, k, v, scale, is_causal):
    """BSND grouped attention; full KV softmax, bounded query-row workspace."""
    batch, query_length, query_heads, width = q.shape
    key_length, kv_heads = k.shape[1:3]
    if query_heads % kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    if is_causal and query_length > key_length:
        raise ValueError("right-bottom causal attention requires S <= S_kv")
    group = query_heads // kv_heads
    value_width = v.shape[-1]
    out = torch.empty(
        (batch, query_length, query_heads, value_width), dtype=q.dtype, device=q.device
    )
    row_tile = max(1, min(group * query_length, _NATIVE_SCORE_ELEMENTS // key_length))
    keys = torch.arange(key_length, device=q.device)
    for b in range(batch):
        for h in range(kv_heads):
            rows = (
                q[b, :, h * group : (h + 1) * group].transpose(0, 1).reshape(-1, width)
            )
            destination = torch.empty(
                (group * query_length, value_width), dtype=q.dtype, device=q.device
            )
            for start in range(0, group * query_length, row_tile):
                end = min(group * query_length, start + row_tile)
                # Each operation stores an input-dtype result; do not replace
                # this path with the promoted public Golden.
                scores = torch.matmul(rows[start:end], k[b, :, h].transpose(0, 1))
                scores = scores * scale
                if is_causal:
                    query_rows = (
                        torch.arange(start, end, device=q.device) % query_length
                    )
                    scores = scores.masked_fill(
                        keys[None] > query_rows[:, None] + key_length - query_length,
                        -torch.inf,
                    )
                probabilities = torch.nn.functional.softmax(scores, dim=-1)
                destination[start:end] = torch.matmul(probabilities, v[b, :, h])
            out[b, :, h * group : (h + 1) * group] = destination.reshape(
                group, query_length, value_width
            ).transpose(0, 1)
    return out


def mla_bench(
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
    """Independent native-stage reference; preserves the shared-latent inputs."""
    if inputLayout not in ("BSND", "BNSD"):
        raise ValueError("inputLayout must be BSND or BNSD")
    tensors = (q_nope, q_rope, k_nope, k_rope, v)
    if inputLayout == "BNSD":
        tensors = tuple(t.permute(0, 2, 1, 3) for t in tensors)
    qn, qr, kn, kr, value = tensors
    if numKVHeads != kn.shape[2]:
        raise ValueError("numKVHeads must match KV shape")
    q, k = torch.cat((qn, qr), -1), torch.cat((kn, kr), -1)
    scale = q.shape[-1] ** -0.5 if scaleValue <= 0 else scaleValue
    out = _native_attention(q, k, value, scale, is_causal)
    if inputLayout == "BNSD":
        out = out.permute(0, 2, 1, 3)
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
v = k_nope.clone()
y = cann_bench.mla(q_nope, q_rope, k_nope, k_rope, v,
                      numKVHeads=N_kv, scaleValue=-1.0, inputLayout="BSND", is_causal=False)
# y shape: [B, S, N_q, d_nope] = [2, 128, 128, 512]
```
