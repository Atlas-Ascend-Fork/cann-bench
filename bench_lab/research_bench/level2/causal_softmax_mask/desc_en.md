# CausalSoftmaxMask Operator API

## 1. Operator Overview

`CausalSoftmaxMask` Includes post-processing of scores in decoder attention: scaling, causal mask, padding/additive mask, and softmax fusion. This operator reduces the need to write attention scores back multiple times and read masks multiple times

**Operator Characteristics**:

- Difficulty level: L2 (FusedComposite)
- Input consists of attention score and optional mask
- Supports causal / non-causal modes
- Uses float32 for intermediate softmax calculation, output casted back to input dtype

## 2. Operator Definition

Given `scores`First execute:

```text
x = scores * scale
```

If `causal=True`, for the last two dimensions `[Sq, Skv]` Apply right-alignment to the causal mask. For the decode scenario `Sq < Skv`, the `i` query tokens can access `j <= Skv - Sq + i` key tokens.

If `attention_mask` Non-empty:

- bool mask: `False` Indicates masked, set to `-inf`
- Floating-point additive mask: directly added to `x` above

Finally, perform softmax along the last dimension

## 3. API Specification

```python
cann_bench.causal_softmax_mask(
    Tensor scores,
    Tensor? attention_mask=None,
    float scale=1.0,
    bool causal=True,
) -> Tensor y
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `scores` | `[B, H, Sq, Skv]` | float16 / bfloat16 / float32 | attention score |
| `attention_mask` | Can be broadcasted to `[B, H, Sq, Skv]` | bool / float16 / bfloat16 / float32 | Optional mask |
| `scale` | Scalar | float | Score scaling factor |
| `causal` | Scalar | bool | Whether to apply causal mask |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `y` | and `scores` same | and `scores` same | Softmax output |

### Data Types

| `scores` dtype | `attention_mask` dtype | Output dtype |
|---|---|---|
| float16 | bool / float16 / float32 | float16 |
| bfloat16 | bool / bfloat16 / float32 | bfloat16 |
| float32 | bool / float32 | float32 |

### Constraints

- `scores` Must be a 4D tensor `[B, H, Sq, Skv]`.
- `attention_mask=None` Only apply causal mask or direct softmax at this time.
- In bool mask `True` Indicates retention`False` Indicates mask
- Additive mask is directly added to score. It is recommended that mask values be within the range of fp16 / bf16.
- First public case control `B*H*Sq*Skv`To avoid the attention score intermediate tensors exceeding the NPU execution range.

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


def _right_aligned_causal_mask(sq: int, skv: int, device) -> torch.Tensor:
    q_pos = torch.arange(sq, device=device).unsqueeze(-1)
    k_pos = torch.arange(skv, device=device).unsqueeze(0)
    offset = skv - sq
    return k_pos <= (q_pos + offset)


def causal_softmax_mask(
    scores: torch.Tensor,
    attention_mask: torch.Tensor = None,
    scale: float = 1.0,
    causal: bool = True,
) -> torch.Tensor:
    """Scale + mask + softmax reference for decoder attention scores."""
    if scores.dim() != 4:
        raise ValueError(f"scores must be 4D [B,H,Sq,Skv], got rank {scores.dim()}")

    out_dtype = scores.dtype
    x = scores.float() * float(scale)
    sq, skv = scores.shape[-2], scores.shape[-1]

    if causal:
        keep = _right_aligned_causal_mask(sq, skv, scores.device)
        x = x.masked_fill(~keep.view(1, 1, sq, skv), float("-inf"))

    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            x = x.masked_fill(~attention_mask, float("-inf"))
        else:
            x = x + attention_mask.float()

    y = torch.softmax(x, dim=-1)
    return y.to(out_dtype)
```
