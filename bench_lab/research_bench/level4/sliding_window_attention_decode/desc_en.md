# SlidingWindowAttentionDecode Operator API

## 1. Operator Overview

`SlidingWindowAttentionDecode` Sliding window attention during the decode phase, retaining only the recent window_size KV tokens, used to supplement attention variants in the decode path of popular large models.

**Operator Characteristics**:

- Difficulty level: L4 (FusedComposite)
- q: [B,Sq,H,D], k/v: [B,Skv,H,D]
- Output is an attention context tensor
- Reference implementation uses intermediate calculations of float32, then casts back to the input dtype

## 2. Operator Definition

```text
output = softmax(q @ k^T / sqrt(D) + sliding_window_causal_mask) @ v
```

## 3. API Specification

```python
cann_bench.sliding_window_attention_decode(Tensor q, Tensor k, Tensor v, int window_size=128, bool causal=True) -> Tensor output
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `q` | `[B, Sq, H, D]` | float16 / bfloat16 / float32 | Query tensor |
| `k` | `[B, Skv, H, D]` | float16 / bfloat16 / float32 | Key cache tensor |
| `v` | `[B, Skv, H, D]` | float16 / bfloat16 / float32 | Value cache tensor |
| `window_size` | Scalar | int | Number of nearest KV tokens visible for each query |
| `causal` | Scalar | bool | Whether to prohibit viewing future tokens |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | `[B, Sq, H, D]` | and `q` same | Attention output |

### Data Types

| Input dtype | Output dtype |
|---|---|
| float16 | float16 |
| bfloat16 | bfloat16 |
| float32 | float32 |

### Constraints

- Input batch, head, and head_dim dimensions must meet constraints `proto.yaml` Shape constraints
- `Sq` and `Skv` All must be greater than 0
- Attention score uses the last dimension `D` of `D ** -0.5` Scaling
- Output shape aligned with query

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**: MERE / MARE.

**Pass Criteria**: It is considered passed when the average relative error MERE is less than Threshold, and the maximum relative error MARE is less than 10 * Threshold.

## 5. Standard Golden Code

```python
#!/usr/bin/python3
# coding=utf-8

import torch


def _window_mask(sq: int, skv: int, window_size: int, causal: bool, device) -> torch.Tensor:
    q_pos = torch.arange(sq, device=device).unsqueeze(1) + skv - sq
    k_pos = torch.arange(skv, device=device).unsqueeze(0)
    too_old = k_pos <= (q_pos - window_size)
    if causal:
        too_new = k_pos > q_pos
        return too_old | too_new
    return too_old


def sliding_window_attention_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: int = 128,
    causal: bool = True,
) -> torch.Tensor:
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q/k/v must be [B,S,H,D]")
    if k.shape != v.shape:
        raise ValueError("k and v must have the same shape")
    batch, seqlen_q, heads, headdim = q.shape
    if k.shape[0] != batch or k.shape[2:] != (heads, headdim):
        raise ValueError("k/v batch/head dimensions must match q")

    out_dtype = q.dtype
    q_f = q.float().transpose(1, 2)
    k_f = k.float().transpose(1, 2)
    v_f = v.float().transpose(1, 2)
    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * (headdim ** -0.5)
    mask = _window_mask(seqlen_q, k.shape[1], window_size, causal, scores.device)
    scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v_f).transpose(1, 2).contiguous()
    return out.to(out_dtype)
```
