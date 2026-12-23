# ApplyRotaryPosEmb Operator API

## 1. Operator Overview

Rotational position encoding (RoPE) performed on query and key

**Main Use Cases**:
- Position encoding in large language models (LLaMA, GPT - NeoX, etc.)
- Injection of position information of query and key in Transformer self-attention mechanism
- Support for relative position encoding schemes for long-sequence extrapolation

**Operator Characteristics**:
- Difficulty level: L2 (FusedComposite)
- Four-input (query, key, cos, sin) with dual outputs (query_out, key_out)
- Supports two layouts: BSND and BNSD, as well as two rotation modes: half and interleaved

## 2. Operator Definition

### Formula

$$
rotate\_half(x) = concat(-x[head\_dim/2:], x[:head\_dim/2])
$$

$$
y = x \cdot cos + rotate\_half(x) \cdot sin
$$

where:
- In half (continuous half-split) mode, the last dimension is split into two halves for rotation
- In interleaved mode, even/odd index positions are rotated alternately
- Cos and sin are pre-computed position encodings that need to be broadcasted to a shape matching query/key

## 3. API Specification

### Prototype

```python
cann_bench.apply_rotary_pos_emb(Tensor query, Tensor key, Tensor cos, Tensor sin, int layout=0, str rotaryMode="half") -> (Tensor query_out, Tensor key_out)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| query | Tensor | Required | Query tensor |
| key | Tensor | Required | Key Tensor |
| cos | Tensor | Required | Cosine Position Encoding |
| sin | Tensor | Required | Sine Position Encoding |
| layout | int | 0 | Input Layout (0: [B,S,N,D], 1: [B,N,S,D]) |
| rotaryMode | string | "half" | Rotation Mode ("half": split the last dimension into two contiguous halves, "interleaved": interleaved) |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| query_out | Same as input query | Same as input query | Rotated query tensor |
| key_out | Same as input key | Same as input key | Rotated key tensor |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float32 | float32 |
| float16 | float16 |
| bfloat16 | bfloat16 |

### Constraints

- The shape of query and key must be the same
- If query/key is a 4D tensor: for layout=0, it should be (batch_size, seq_len, num_heads, head_dim); for layout=1, it should be (batch_size, num_heads, seq_len, head_dim)
- cos/sin can be (seq_len, head_dim / 2) or (batch_size, seq_len, head_dim / 2)
- head_dim must be even (needs to be split in half for rotation)
- The dtype of all input tensors must be the same
- Special value behavior (consistent with the golden reference implementation): NaN /±Inf in q/k/cos/sin is propagated according to IEEE through rotation multiplication and addition (combinations like 0 ×Inf= NaN apply); comparisons are based on NaN == NaN, with Inf matching signs.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch_size) | 1 ~ 8192 | cases.csv measured for 3 to 4001 |
| `S` (seq_len) | 1 ~ 1048576 | cases.csv measured for 3 to 500001 |
| `N` (num_heads) | 1 ~ 128 | cases.csv measured for 3 to 31 |
| `D` (head_dim) | 2 ~ 2048 | cases.csv is measured as 4 ~ 2048; it must be even (rotation requires half-split) |
| `cos`/`sin` shape | (S, D/2) or (B, S, D/2) | cases.csv uses 2D form entirely (S, D/2) |
| `layout` | 0 / 1 | cases.csv covers two values: 0 = [B,S,N,D], 1 = [B,N,S,D] |
| `rotaryMode` | `"half"` / `"interleaved"` | cases.csv covers two modes |

Constraints:`query` and `key` The shape must be the same; all four input tensors have the same dtype`D` It must be even.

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
PyTorch golden reference implementation of ApplyRotaryPosEmb.

Perform rotation position encoding on query and key (RoPE) calculation
Formula:
    rotate_half(x) = concat(-x[head_dim/2:], x[:head_dim/2])
    y = (x * cos) + (rotate_half(x) * sin)

References:
    - RoFormer: https://arxiv.org/abs/2104.09864
    - LLaMA: https://github.com/meta-llama/llama
    - HuggingFace transformers: https://huggingface.co/docs/transformers/internal/rope_utils
"""
def apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: int = 0,
    rotaryMode: str = 'half'
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Perform rotation position encoding on query and key (RoPE) calculation

    Args:
        query: Query tensor, shape (B, S, N, D) or (B, N, S, D)
        key: Key tensor, same shape as query
        cos: Cosine position encoding, shape (S, D/2) or (B, S, D/2)
        sin: Sine position encoding, same shape as cos
        layout: Input layout (0: [B,S,N,D], 1: [B,N,S,D])
        rotaryMode: Rotation mode ("half": split the last dimension into two contiguous halves, "interleaved": interleaved)

    Returns:
        query_out: Rotated query tensor
        key_out: Rotated key tensor

    Examples:
        >>> B, S, N, D = 2, 4, 8, 128
        >>> query = torch.randn(B, S, N, D)
        >>> key = torch.randn(B, S, N, D)
        >>> cos = torch.randn(S, D // 2)
        >>> sin = torch.randn(S, D // 2)
        >>> q_out, k_out = apply_rotary_pos_emb(query, key, cos, sin)
    """

    # Detect input dtype
    input_dtype = query.dtype

    # FP16/BF16 inputs need to be upgraded to FP32 for accuracy
    # FP32/FP64 inputs remain unchanged
    if input_dtype in (torch.float16, torch.bfloat16):
        compute_dtype = torch.float32
    else:
        compute_dtype = input_dtype

    # Convert to calculation accuracy
    query_compute = query.to(compute_dtype)
    key_compute = key.to(compute_dtype)
    cos_compute = cos.to(compute_dtype)
    sin_compute = sin.to(compute_dtype)

    def rotate_half(x: torch.Tensor, mode: str) -> torch.Tensor:
        """
        Half-dimensional rotation of input tensor

        Args:
            x: Input tensor
            mode: Rotation mode

        Returns:
            Rotated tensor
        """
        if mode == 'interleaved':
            # GPT -J style interleaved rotation
            x1 = x[..., ::2]       # Take even indices
            x2 = x[..., 1::2]      # Take odd indices
            rotated = torch.stack([-x2, x1], dim=-1).flatten(-2)
        else:
            # LLaMA / Meta-style continuous half-fraction rotation
            half_dim = x.shape[-1] // 2
            x1 = x[..., :half_dim]
            x2 = x[..., half_dim:]
            rotated = torch.cat([-x2, x1], dim=-1)
        return rotated

    def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mode: str) -> torch.Tensor:
        """
        Apply RoPE to a single tensor

        Args:
            x: Input tensor
            cos: Cosine encoding
            sin: Sine encoding
            mode: Rotation mode

        Returns:
            Rotated tensor
        """
        # Adjust the shape of cos/sin to match the input
        # cos/sin: (S, D/2) or (B, S, D/2)
        # Need to extend to (B, S, N, D) or (B, N, S, D)

        if cos.dim() == 2:
            # cos: (S, D/2) -> needs to be extended to (B, S, 1, D)
            cos = cos.unsqueeze(0).unsqueeze(2)  # (1, S, 1, D/2)
            sin = sin.unsqueeze(0).unsqueeze(2)
        elif cos.dim() == 3:
            # cos: (B, S, D/2) -> needs to be extended to (B, S, 1, D)
            cos = cos.unsqueeze(2)  # (B, S, 1, D/2)
            sin = sin.unsqueeze(2)

        # If layout = 1(B,N,S,D), adjustments are required
        if layout == 1:
            cos = cos.transpose(1, 2)  # (B, 1, S, D/2)
            sin = sin.transpose(1, 2)

        # Repeat cos/sin until the complete head_dim
        # Interleaved mode requires cos/sin to be in interleaved format
        if mode == 'interleaved':
            # Interleaved format: [c1, c1, c2, c2,...]
            cos_full = torch.zeros_like(cos.repeat(1, 1, 1, 2))
            sin_full = torch.zeros_like(sin.repeat(1, 1, 1, 2))
            cos_full[..., ::2] = cos  # Even positions
            cos_full[..., 1::2] = cos  # Odd positions
            sin_full[..., ::2] = sin
            sin_full[..., 1::2] = sin
            cos = cos_full
            sin = sin_full
        else:
            # Half format: [c1, c2,..., c1, c2,...]
            cos = cos.repeat(1, 1, 1, 2)
            sin = sin.repeat(1, 1, 1, 2)

        # Apply RoPE formula
        x_rotate = rotate_half(x, mode)
        return (x * cos) + (x_rotate * sin)

    # Apply RoPE to query and key respectively
    query_out = apply_rotary(query_compute, cos_compute, sin_compute, rotaryMode)
    key_out = apply_rotary(key_compute, cos_compute, sin_compute, rotaryMode)

    # Return to original dtype
    if input_dtype in (torch.float16, torch.bfloat16):
        return query_out.to(input_dtype), key_out.to(input_dtype)
    return query_out, key_out
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, S, N, D = 2, 128, 32, 128
query = torch.randn(B, S, N, D, dtype=torch.float16, device="npu")
key = torch.randn(B, S, N, D, dtype=torch.float16, device="npu")
cos = torch.randn(S, D // 2, dtype=torch.float16, device="npu")
sin = torch.randn(S, D // 2, dtype=torch.float16, device="npu")

# BSND layout, half mode
q_out, k_out = cann_bench.apply_rotary_pos_emb(query, key, cos, sin, layout=0, rotaryMode="half")

# BNSD layout, interleaved mode
query_bnsd = query.transpose(1, 2)
key_bnsd = key.transpose(1, 2)
q_out, k_out = cann_bench.apply_rotary_pos_emb(query_bnsd, key_bnsd, cos, sin, layout=1, rotaryMode="interleaved")
```
