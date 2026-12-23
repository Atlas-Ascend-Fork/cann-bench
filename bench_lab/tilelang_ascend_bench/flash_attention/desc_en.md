# FlashAttention Operator API

## 1. Operator Overview

Standard Flash Attention (scaled dot product attention) operator, applied to split Q/K/V `softmax(Q @ K^T * scale) @ V`It is a core component of the Transformer architecture.

**Main Use Cases**:
- Self-attention and cross-attention in Transformer encoder/decoder
- Attention calculation during the prefill/decode phase of large language models
- Attention module in visual Transformer

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Multi-input (query, key, value) single-output
- Input is the split tensor [B, S, N, D]
- Supports configurable scaling factors and causal masks

## 2. Operator Definition

### Formula

$$
y = \text{softmax}\left(Q \times K^T \times \text{scaleValue}\right) \times V
$$

Automatically used when scaleValue <= 0 $1/\sqrt{D}$.

## 3. API Specification

```python
cann_bench.flash_attention(Tensor query, Tensor key, Tensor value, float scaleValue=-1.0, bool is_causal=False) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| query | Tensor | Required | Query tensor: [B, S, N, D] |
| key | Tensor | Required | Key tensor: [B, S_kv, N, D] |
| value | Tensor | Required | Value tensor: [B, S_kv, N, D] |
| scaleValue | float | -1.0 | Scaling factor, automatically set to 1 /sqrt(D) when <= 0 |
| is_causal | bool | False | Causal mask |

### Output

| Parameter | Shape | dtype |
|------|-------|-------|
| y | [B, S, N, D] | Consistent with input |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| bfloat16 | bfloat16 |

## 4. Accuracy Requirements

Uses Accuracy Evaluation Standard for Open-Source Ecosystem Operators: MERE < Threshold and MARE < 10 ×Threshold

| Data Types | Threshold |
|----------|-----------|
| FLOAT16 | 2^-10 |
| BFLOAT16 | 2^-7 |
