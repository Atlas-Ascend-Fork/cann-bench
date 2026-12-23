# RotaryEmbeddingDecode Operator API

## 1. Operator Overview

`RotaryEmbeddingDecode` For LLM decode/prefill scenarios, apply Q/K tensor rotation according to `position_ids` Apply RoPE rotation position encoding. This task focuses on partial rotary dim, discontinuous position id, and interleaved/non-interleaved layouts.

**Operator Characteristics**:

- Difficulty level: L2 (FusedComposite)
- Input is `q`,`k`,`cos`,`sin`,`position_ids`
- The output is `(q_out, k_out)`
- Supports only rotation of the first dimension; the remaining head dim remains unchanged. `rotary_dim` Non-interleaved layout:

## 2. Operator Definition

Set `rotary_dim = R`,`half = R / 2`.

Non-interleaved layout:

```text
x1 = x[..., :half]
x2 = x[..., half:R]
out[..., :half] = x1 * cos - x2 * sin
out[..., half:R] = x2 * cos + x1 * sin
out[..., R:] = x[..., R:]
```

Interleaved layout:

```text
even = x[..., :R:2]
odd  = x[..., 1:R:2]
out_even = even * cos - odd * sin
out_odd  = odd  * cos + even * sin
```

`cos` / `sin` Through `position_ids` Gather by position dimension and broadcast to head dimension.

## 3. API Specification

```python
cann_bench.rotary_embedding_decode(
    Tensor q,
    Tensor k,
    Tensor cos,
    Tensor sin,
    Tensor position_ids,
    int rotary_dim=-1,
    bool interleaved=False,
) -> (Tensor q_out, Tensor k_out)
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `q` | `[B, S, Hq, D]` | float16 / bfloat16 / float32 | Query tensor |
| `k` | `[B, S, Hk, D]` | float16 / bfloat16 / float32 | Key tensor |
| `cos` | `[MaxPos, R/2]` | float16 / bfloat16 / float32 | cos table |
| `sin` | `[MaxPos, R/2]` | float16 / bfloat16 / float32 | sin table |
| `position_ids` | `[B, S]` | int32 / int64 | Position of each token |
| `rotary_dim` | Scalar | int | Rotation dimension;`-1` Representation `D` |
| `interleaved` | Scalar | bool | Whether to use even/odd interleaved layout |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `q_out` | and `q` same | and `q` same | Query after applying RoPE |
| `k_out` | and `k` same | and `k` same | Key after applying RoPE |

### Constraints

- `q` and `k` Must be 4D, and the last dimension `D` Consistent.
- `rotary_dim=-1` Take when `D`; otherwise, it must be satisfied `0 < rotary_dim <= D` And be even.
- `cos.shape == sin.shape == [MaxPos, rotary_dim / 2]`.
- `position_ids` must satisfy `0 <= position_ids < MaxPos`.
- `position_ids.shape == [B, S]`, where `B/S` and `q`,`k` The first two dimensions are consistent.
- The first version does not cover dynamic generation of cos/sin tables; only evaluates the existing cos/sin table gather + rotate.

### Data Types

| q/k dtype | cos/sin dtype | Output dtype |
|---|---|---|
| float16 | float16 / float32 | float16 |
| bfloat16 | bfloat16 / float32 | bfloat16 |
| float32 | float32 | float32 |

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
#!/usr/bin/python3
# coding=utf-8

import torch


def _rotate(
    x: torch.Tensor,
    cos_pos: torch.Tensor,
    sin_pos: torch.Tensor,
    rotary_dim: int,
    interleaved: bool,
) -> torch.Tensor:
    out_dtype = x.dtype
    x_f = x.float()
    cos_f = cos_pos.float()
    sin_f = sin_pos.float()

    while cos_f.dim() < x_f.dim():
        cos_f = cos_f.unsqueeze(-2)
        sin_f = sin_f.unsqueeze(-2)

    x_rot = x_f[..., :rotary_dim]
    x_pass = x_f[..., rotary_dim:]
    half = rotary_dim // 2

    if interleaved:
        x_even = x_rot[..., 0::2]
        x_odd = x_rot[..., 1::2]
        y_even = x_even * cos_f - x_odd * sin_f
        y_odd = x_odd * cos_f + x_even * sin_f
        y_rot = torch.empty_like(x_rot)
        y_rot[..., 0::2] = y_even
        y_rot[..., 1::2] = y_odd
    else:
        x1 = x_rot[..., :half]
        x2 = x_rot[..., half:]
        y1 = x1 * cos_f - x2 * sin_f
        y2 = x2 * cos_f + x1 * sin_f
        y_rot = torch.cat([y1, y2], dim=-1)

    y = torch.cat([y_rot, x_pass], dim=-1)
    return y.to(out_dtype)


def rotary_embedding_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    rotary_dim: int = -1,
    interleaved: bool = False,
):
    """Apply rotary embedding to q/k according to position_ids."""
    if q.dim() != 4 or k.dim() != 4:
        raise ValueError("q and k must be 4D [B,S,H,D]")
    if q.shape[0] != k.shape[0] or q.shape[1] != k.shape[1] or q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k must have same B, S and D")
    if position_ids.shape != q.shape[:2]:
        raise ValueError(f"position_ids shape must be {q.shape[:2]}, got {tuple(position_ids.shape)}")

    head_dim = q.shape[-1]
    if rotary_dim == -1:
        rotary_dim = head_dim
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be positive, even and <= head_dim, got {rotary_dim}")
    if cos.shape != sin.shape or cos.shape[-1] != rotary_dim // 2:
        raise ValueError("cos/sin must have shape [MaxPos, rotary_dim/2]")

    pos = position_ids.to(torch.long)
    if pos.numel() and (pos.min() < 0 or pos.max() >= cos.shape[0]):
        raise ValueError("position_ids out of cos/sin table range")

    cos_pos = cos.index_select(0, pos.reshape(-1)).reshape(*pos.shape, rotary_dim // 2)
    sin_pos = sin.index_select(0, pos.reshape(-1)).reshape(*pos.shape, rotary_dim // 2)

    q_out = _rotate(q, cos_pos, sin_pos, rotary_dim, interleaved)
    k_out = _rotate(k, cos_pos, sin_pos, rotary_dim, interleaved)
    return q_out, k_out
```
