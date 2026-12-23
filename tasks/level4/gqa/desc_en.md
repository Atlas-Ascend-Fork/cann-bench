# GQA Operator API

## 1. Operator Overview

Grouped Query Attention operator: Multiple query heads share one set of key/value heads. Attention calculations are performed on the divided Q/K/V, significantly reducing the cache memory usage and inference computation of KV while maintaining model quality.

**Main Use Cases**:
- Efficient attention calculations in large language model inference (e.g., LLaMA - 2 70B, Mistral)
- Reducing the memory overhead of KV cache in long-sequence inference scenarios
- Transformer architecture that needs to balance model quality and inference efficiency

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Multi-input (query, key, value) single-output, performing grouped scaled dot product attention
- Inputs are divided tensors, without including QKV projection and output projection steps
- N_q must be divisible by N_kv, with each KV head shared by N_q / N_kv query heads
- Supported `is_causal` Causal mask: Only the part of the attention matrix [S, S_kv] that extends from the bottom right corner to the upper left corner (45 ° diagonal) and below it is considered. The rest of the positions are set to -inf before the softmax operation.

## 2. Operator Definition

### Formula

For the $i$ Query heads: Use the $\lfloor i \times N_{kv} / N_q \rfloor$ KV head:

$$
\text{head}_i = \text{softmax}\left(Q_i \times K_{g(i)}^T \times \text{scaleValue}\right) \times V_{g(i)}
$$

where:
- $N_q$ For the number of query heads,$N_{kv}$ For the number of KV heads,$N_q$ It must be divisible by $N_{kv}$ Spatial dimensions
- $g(i) = \lfloor i \times N_{kv} / N_q \rfloor$ For the $i$ The index of the KV head corresponding to the
- $D$ For the dimension of each head
- $\text{scaleValue}$ Scaling factor (automatically used when <= 0) $1/\sqrt{D}$)
- Each KV head is shared by $N_q / N_{kv}$ query heads

Calculation steps (for each batch) $b$ With the query head index $h_q \in [0, N_q)$, let $g = g(h_q)$):

1. **Scale dot product**:$\text{scores}[i, j] = (Q[b, i, h_q, :] \cdot K[b, j, g, :]) \times \text{scaleValue}$, shape $[S, S_{kv}]$
2. **Causal mask (optional)**: When `is_causal=True` at that time `scores[i, j]` Satisfy $j > i + (S_{kv} - S)$ position is set to $-\infty$(i.e., only the diagonal extending from the bottom right corner to the upper left corner of the $[S, S_{kv}]$ matrix extending from the bottom right corner to the top left corner of 45 °, including the diagonal line and the part below it),$S = S_{kv}$ degenerates into a standard lower triangular mask
3. **Softmax normalization**:$\text{attn\_weights} = \text{softmax}(\text{scores}, \text{dim}=-1)$
4. **Weighted summation**:$y[b, :, h_q, :] = \text{attn\_weights} \times V[b, :, g, :]$, shape $[S, D]$

### Reference calculations and resource budgeting

The CPU reference generator quantizes the input values of fp16/bf16, then performs matmul and softmax operations on fp32, and finally converts the results back to the input dtype. When the evaluator sends fp64, the fp64 oracle is retained. It is noted that each batch/query is processed in blocks, and each block's softmax operation always traverses the entire KV axis without altering the mathematical results. The number of elements in each block's scores should not exceed approximately 4M elements (at least one row for extremely high-dimensional cases). The test set can handle large batches, long sequences, high numbers of heads, and large D values, avoiding unnecessary combination of all upper bounds. The test cases still cover prefill, decode, MTP, MQA/MHA, grouping ratios, causal masks for the right-bottom corner of rectangles, and explicit scaling.

### Implementation Recommendations

> This section is a reference suggestion,**and is not a semantic constraint for operators**Any implementation that is equivalent to the above mathematical formula and meets the accuracy requirements of § 4 meets the benchmark requirements. This section only provides tips on common performance pitfalls and the risks of misreading the risks of § 5 Golden code.

- § 5 Golden code accumulates the grouping dimension within each query block. `G = N_q / N_kv` into the M-dimensional of matmul`Q` into `[B, N_kv, G*S, D]`),`K`/`V` maintains `N_kv` the header is reused with batched matmul and is not materialized into `N_q` the header; this approach is the implementation suggested below and can be directly referenced.
- It is recommended to follow the header index `g(h_q)` directly reuse the N_kv KV heads. Materializing G copies of K/V along the head dimension inside the operator or before calling it to expand to N_q eliminates the KV cache memory savings of GQA over MHA (the footprint becomes $N_q \cdot S_{kv} \cdot D$ instead of $N_{kv} \cdot S_{kv} \cdot D$), and introduce redundant memory accesses.
- CANN native operator and GQA operator (such as `FusedInferAttentionScore`,`npu_fusion_attention`) are processed through `num_key_value_heads` and reuse the KV headers by index internally, which can be used as a reference implementation path.

## 3. API Specification

### Prototype

```python
cann_bench.gqa(Tensor query, Tensor key, Tensor value, float scaleValue=-1.0, bool is_causal=False) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| query | Tensor | Required | The query tensor (already divided into headers), shape is [B, S, N_q, D] |
| key | Tensor | Required | The key tensor (already divided into headers), shape is [B, S_kv, N_kv, D] |
| value | Tensor | Required | The value tensor (already divided into headers), shape is [B, S_kv, N_kv, D] |
| scaleValue | float | -1.0 | Scaling factor, automatically uses 1 /sqrt(D) when <= 0 |
| is_causal | bool | False | Whether to enable causal masking. With False, compute all entries. With True, compute only the diagonal of the [S, S_kv] attention matrix that extends from the bottom right toward the top left at 45 degrees, and the entries below it (those satisfying $j \le i + (S_{kv} - S)$ The position), the upper part is preposed with softmax and -inf |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [B, S, N_q, D] | Same as input query | Grouped query attention output tensor |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| bfloat16 | bfloat16 |

### Constraints

- The dtype of all input Tensors (query, key, value) must be consistent
- `query` Shape is [B, S, N_q, D]`key` and `value` Shape is [B, S_kv, N_kv, D]
- N_q must be divisible by N_kv; grouping ratio G = N_q / N_kv
- When N_kv == N_q, this reduces to standard multi-head attention (MHA).
- When N_kv == 1, it degenerates to multi-query attention (MQA)
- `scaleValue` Usually set to $1/\sqrt{D}$Automatically use this value when <= 0
- `is_causal=True` Time requirements $S \le S_{kv}$(Otherwise, the mask will mask some query rows completely, causing softmax to have NaN)

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 256 | Public use cases measure 2 ~ 128. |
| `S`(Query sequence length) | 1 ~ 4096 | Public use cases measure 1 ~ 512; S= 1 / 2 / 4 corresponding to decode / MTP scenarios. |
| `S_kv`(Key/value sequence length) | 1 ~ 8192 | Public use cases measure 64 ~ 512;`is_causal=True` Requirements $S \le S_{kv}$ |
| `N_q`(Number of heads of query) | 1 ~ 256 | cases.csv measured value of 32 to 128; must meet the requirements `N_q % N_kv == 0` |
| `N_kv`(Number of heads of KV) | 1 ~ 256 | Measured 1 / 4 / 8 / 32 for cases.csv;`N_kv==N_q` Degenerates to MHA`N_kv==1` Degenerates to MQA |
| `D`(Dimension per head) | 64 ~ 512, aligned with 64 | Measured values of cases.csv are 128 / 256 |
| `scaleValue` | Limited float | Measured -1.0 for cases.csv (automatically) $1/\sqrt{D}$And 0.08838 (explicitly) $1/\sqrt{128}$); automatically used when <= 0 $1/\sqrt{D}$ |
| `is_causal` | {False, True} | Both cases.csv cover all cases; when True, generate [S, S_kv] causal mask by aligning to the lower right corner |
| Input dtype | float16 / bfloat16 | Both cases.csv cover all cases; the data types of query / key / value must be consistent |

Constraints:
- `N_q % N_kv == 0`Group ratio `G = N_q / N_kv`
- `is_causal=True` Time requirements `S <= S_kv`Otherwise, some query rows will be completely masked, resulting in NaN
- The data types of query / key / value must be consistent, and the last dimension must also be consistent `D` All three are the same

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


def gqa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaleValue: float = -1.0,
    is_causal: bool = False,
) -> torch.Tensor:
    """BSND GQA; bottom-right causal alignment; output has query dtype.

    Half/bfloat16 values are already quantized by the generator. Promote them to
    FP32 for CPU matmul/softmax; preserve FP64 input for the judge's oracle path.
    Query tiling changes workspace, never the softmax/key reduction domain.
    """
    dtype = query.dtype
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    q, k, v = (t.to(work_dtype) for t in (query, key, value))
    B, S, Nq, D = q.shape
    Sk, Nk = k.shape[1:3]
    if Nq % Nk:
        raise ValueError("N_q must be divisible by N_kv")
    if is_causal and S > Sk:
        raise ValueError("causal GQA requires S <= S_kv")
    scale = 1.0 / D**0.5 if scaleValue <= 0 else scaleValue
    G = Nq // Nk
    out = torch.empty((B, S, Nq, D), dtype=work_dtype, device=q.device)
    # No expanded K/V. Bound scores to ~4M entries even for large batches.
    batch_tile = min(B, max(1, (4 * 1024**2) // max(1, Nq * Sk)))
    for b0 in range(0, B, batch_tile):
        b1 = min(B, b0 + batch_tile)
        nb = b1 - b0
        q_step = max(1, min(S, (4 * 1024**2) // (nb * Nq * Sk)))
        kb = k[b0:b1].permute(0, 2, 1, 3)
        vb = v[b0:b1].permute(0, 2, 1, 3)
        for i0 in range(0, S, q_step):
            i1 = min(S, i0 + q_step)
            si = i1 - i0
            qb = (
                q[b0:b1, i0:i1]
                .reshape(nb, si, Nk, G, D)
                .permute(0, 2, 3, 1, 4)
                .reshape(nb, Nk, G * si, D)
            )
            scores = torch.matmul(qb, kb.transpose(-1, -2))
            scores.mul_(scale)
            scores = scores.reshape(nb, Nk, G, si, Sk)
            if is_causal:
                rows = torch.arange(i0, i1, device=q.device).unsqueeze(-1)
                cols = torch.arange(Sk, device=q.device).unsqueeze(0)
                scores.masked_fill_(cols > rows + (Sk - S), float("-inf"))
            weights = torch.nn.functional.softmax(scores, dim=-1).reshape(
                nb, Nk, G * si, Sk
            )
            block = torch.matmul(weights, vb)
            out[b0:b1, i0:i1] = (
                block.reshape(nb, Nk, G, si, D)
                .permute(0, 3, 1, 2, 4)
                .reshape(nb, si, Nq, D)
            )
    return out.to(dtype)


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


def gqa_bench(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaleValue: float = -1.0,
    is_causal: bool = False,
) -> torch.Tensor:
    """Independent input-dtype reference; not the high-precision oracle."""
    scale = query.shape[-1] ** -0.5 if scaleValue <= 0 else scaleValue
    return _native_attention(query, key, value, scale, is_causal)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, S, S_kv, D = 2, 128, 128, 128
N_q, N_kv = 32, 8
query = torch.randn(B, S, N_q, D, dtype=torch.float16, device="npu")
key = torch.randn(B, S_kv, N_kv, D, dtype=torch.float16, device="npu")
value = torch.randn(B, S_kv, N_kv, D, dtype=torch.float16, device="npu")
y = cann_bench.gqa(query, key, value, scaleValue=-1.0, is_causal=False)
```
