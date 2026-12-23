# MultiQueryAttentionDecode Operator API

## 1. Operator Overview

`MultiQueryAttentionDecode` Multi-Query Attention in decode stage, single K/V shared across multiple query heads, used to supplement attention variants in popular large model decode paths

**Operator Characteristics**:

- Difficulty level: L4 (FusedComposite)
- q: [B,Sq,Hq,D], k/v: [B,Skv,D]
- Output is an attention context tensor
- Reference implementation uses intermediate calculations of float32, then casts back to the input dtype

## 2. Operator Definition

```text
output = softmax(q @ k^T / sqrt(D) + causal_mask) @ v, where k/v use one shared KV head
```

## 3. API Specification

```python
cann_bench.multi_query_attention_decode(Tensor q, Tensor k, Tensor v, bool causal=True) -> Tensor output
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `q` | `[B, Sq, Hq, D]` | float16 / bfloat16 / float32 | Query tensor |
| `k` | `[B, Skv, D]` | float16 / bfloat16 / float32 | Shared key cache tensor |
| `v` | `[B, Skv, D]` | float16 / bfloat16 / float32 | Shared value cache tensor |
| `causal` | Scalar | bool | Whether right-aligned causal mask is applied |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | `[B, Sq, Hq, D]` | and `q` same | Attention output |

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


def _causal_mask(sq: int, skv: int, device) -> torch.Tensor:
    q_pos = torch.arange(sq, device=device).unsqueeze(1)
    k_pos = torch.arange(skv, device=device).unsqueeze(0)
    return k_pos > (q_pos + skv - sq)


def multi_query_attention_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    if q.dim() != 4 or k.dim() != 3 or v.dim() != 3:
        raise ValueError("q must be [B,Sq,Hq,D], k/v must be [B,Skv,D]")
    if k.shape != v.shape:
        raise ValueError("k and v must have the same shape")
    batch, seqlen_q, _, headdim = q.shape
    if k.shape[0] != batch or k.shape[2] != headdim:
        raise ValueError("k/v batch and head dimension must match q")

    out_dtype = q.dtype
    q_f = q.float().transpose(1, 2)
    k_f = k.float().unsqueeze(1)
    v_f = v.float().unsqueeze(1)
    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * (headdim ** -0.5)
    if causal:
        mask = _causal_mask(seqlen_q, k.shape[1], scores.device)
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v_f).transpose(1, 2).contiguous()
    return out.to(out_dtype)
```
