# MHA Operator API

## 1. Operator Overview

Multi-Head Attention operator performs scale dot product attention calculations on the divided Q/K/V; widely used in Transformer architecture.

**Main Use Cases**:
- Self-attention and cross-attention in Transformer encoders and decoders
- Core attention modules in large language models and visual Transformers
- Cross-modal attention fusion in multimodal models

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Multi-input (query, key, value) single-output, execution-scale dot product attention
- Inputs are divided tensors, without including QKV projection and output projection steps
- Support for configurable scaling factors
- Supported `is_causal` Causal mask: Only the part of the attention matrix [S, S_kv] that extends from the bottom right corner to the upper left corner (45 ° diagonal) and below it is considered. The rest of the positions are set to -inf before the softmax operation.

## 2. Operator Definition

### Formula

$$
y = \text{softmax}\left(Q \times K^T \times \text{scaleValue}\right) \times V
$$

where:
- $Q$,$K$,$V$ For separately divided query, key, value tensors
- $\text{scaleValue}$ Scaling factor (automatically used when <= 0) $1/\sqrt{D}$,$D$ For each head dimension)
- Softmax calculated along the last dimension

Specific substeps:
1. **Scale dot product**:$\text{scores} = Q \times K^T \times \text{scaleValue}$
2. **Causal mask (optional)**: When `is_causal=True` at that time `scores[..., i, j]` Satisfy $j > i + (S_{kv} - S)$ position is set to $-\infty$(i.e., only the diagonal extending from the bottom right corner to the upper left, 45 ° and the part below it are retained)$S=S_{kv}$ degenerates into a standard lower triangular mask
3. **Softmax normalization**:$\text{attn\_weights} = \text{softmax}(\text{scores}, \text{dim}=-1)$
4. **Weighted summation**:$y = \text{attn\_weights} \times V$

## 3. API Specification

### Prototype

```python
cann_bench.mha(Tensor query, Tensor key, Tensor value, float scaleValue=-1.0, bool is_causal=False) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| query | Tensor | Required | The query tensor (already divided into headers), shape is [B, S, N, D] |
| key | Tensor | Required | The key tensor (already divided into headers), shape is [B, S_kv, N, D] |
| value | Tensor | Required | The value tensor (already divided into headers), shape is [B, S_kv, N, D] |
| scaleValue | float | -1.0 | Scaling factor, automatically uses 1 /sqrt(D) when <= 0 |
| is_causal | bool | False | Whether to enable causal masking. With False, compute all entries. With True, compute only the diagonal of the [S, S_kv] attention matrix that extends from the bottom right toward the top left at 45 degrees, and the entries below it (those satisfying $j \le i + (S_{kv} - S)$ The position), the upper part is preposed with softmax and -inf |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [B, S, N, D] | Same as input query | Multi-head attention output tensor |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| bfloat16 | bfloat16 |

### Constraints

- The dtype of all input Tensors (query, key, value) must be consistent
- `query` Shape is [B, S, N, D]`key` and `value` Shape is [B, S_kv, N, D]
- N is the number of attention heads, D is the dimension of each head, both inferred from the input shape
- `scaleValue` Usually set to $1/\sqrt{D}$Automatically use this value when <= 0
- `is_causal=True` Time requirements $S \le S_{kv}$(Otherwise, the mask will mask some query rows completely, causing softmax to have NaN)

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 128 | cases.csv measured for 1 to 128 |
| `S`(Query sequence length) | 1 ~ 2048 | cases.csv measured against 1 ~ 1024; decode scenario S= 1 or 2, prefill scenario S and S_kv are of the same order |
| `S_kv`(Key/value sequence length) | 1 ~ 4096 | cases.csv is measured against 128 ~ 2048.`is_causal=True` Requires S ≤ S_kv at all times |
| `N`(Number of attention heads) | 1 ~ 64 | cases.csv measured for 8 to 32 |
| `D`(Dimension per head) | 64 ~ 256, aligned with 64 | cases.csv measured against 64/128/256 |
| `scaleValue` | Any float value | cases.csv measured against -1.0 (auto = 1 /sqrt(D)) and 0.08838 (explicitly ≈ 1 /sqrt(128)); when <= 0, revert to 1 /sqrt(D) |
| `is_causal` | {False, True} | cases.csv measured to cover both values (True uses causal masking from the bottom right, False is fully calculated) |
| Input value range | Any finite real number | cases.csv measured against [-1, 1] (normal Gaussian sampling) and [0, 0] (fully zero degenerate input) |
| Input dtype | float16, bfloat16 | The three tensor datatypes Q/K/V must be consistent |

Constraints:`query.shape = [B, S, N, D]`,`key.shape = value.shape = [B, S_kv, N, D]`The four shared dimensions B/N/D must be strictly equal to each other.`is_causal=True` Time requirements `S ≤ S_kv`Otherwise, some query rows will be completely masked, resulting in NaN appearing in the softmax function.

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
PyTorch golden reference implementation of MHA.

Multi-heading (Multi-head Attention), execute the split Q/K/V focus
Formula: y = softmax(Q @ K^T * scaleValue) @ V
"""


def mha(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaleValue: float = -1.0,
    is_causal: bool = False,
) -> torch.Tensor:
    """
    Multi-Head Attention

    Args:
        query: Query tensor [B, S, N, D] (already split)
        key: Key tensor [B, S_kv, N, D] (already split)
        value: Value tensor [B, S_kv, N, D] (already split)
        scaleValue: Scaling factor, automatically uses 1 /sqrt(D) when <= 0
        is_causal: Whether to enable causal mask (aligned in the lower right corner), scores[..., i, j] is required when True
            Positions where j > i + (S_kv - S) are set to -inf before softmax. Require S <= S_kv.

    Returns:
        Output tensor [B, S, N, D]
    """
    B, S, N, D = query.shape
    S_kv = key.shape[1]

    if scaleValue <= 0:
        scaleValue = 1.0 / (D ** 0.5)

    # Transposed to [B, N, S, D]
    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)

    # Scale dot product attention
    scores = torch.matmul(q, k.transpose(-2, -1)) * scaleValue
    if is_causal:
        i = torch.arange(S, device=scores.device).unsqueeze(-1)
        j = torch.arange(S_kv, device=scores.device).unsqueeze(0)
        causal_mask = j > (i + (S_kv - S))  # Align in the lower right corner: Set the upper triangle to -inf
        scores = scores.masked_fill(causal_mask, float('-inf'))
    # F217: All masked rows (entire row = -inf) result in 0 / 0 = NaN during softmax, aligned
    # sparse_flash_attention with explicit protection → All masked row weights set to 0
    scores_max = scores.max(dim=-1, keepdim=True).values
    all_masked = torch.isinf(scores_max) & (scores_max < 0)
    attn_weights = torch.nn.functional.softmax(scores, dim=-1)
    attn_weights = torch.where(all_masked, torch.zeros_like(attn_weights), attn_weights)
    attn_output = torch.matmul(attn_weights, v)

    # Switch back to [B, S, N, D]; transpose only changes stride, while the output contract requires contiguous (issue # 146)
    return attn_output.transpose(1, 2).contiguous()
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, S, S_kv, N, D = 2, 128, 128, 8, 64
query = torch.randn(B, S, N, D, dtype=torch.float16, device="npu")
key = torch.randn(B, S_kv, N, D, dtype=torch.float16, device="npu")
value = torch.randn(B, S_kv, N, D, dtype=torch.float16, device="npu")
y = cann_bench.mha(query, key, value, scaleValue=-1.0, is_causal=False)
```
