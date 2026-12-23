# WindowAttention2D Operator API

## 1. Operator Overview

`WindowAttention2D` For OCR, Detection, and ViT/Swin type visual models, `[B,H,W,C]` Partition the 2D tokens into windows, apply multi-head attention within each window, and restore the original 2D layout.

**Main Use Cases**:
- Swin Transformer window attention
- Mixing of local window tokens from OCR/Detection backbone
- Fusion of window partitioning + attention + reverse window in visual models

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Input is NHWC 2D tokens
- Supports zero-padding on the right/lower side for non-integer window sizes
- Supports optional QKV bias and position bias

## 2. Operator Definition

### Formula

```text
windows = partition(x, window_h, window_w)
q, k, v = linear(windows, qkv_weight, qkv_bias).split(3)
y_window = softmax(q @ k.T / sqrt(head_dim) + position_bias) @ v
y = reverse_windows(y_window)
```

## 3. API Specification

### Prototype

```python
cann_bench.window_attention_2d(
    Tensor x,
    Tensor qkv_weight,
    Tensor? qkv_bias=None,
    Tensor? position_bias=None,
    int window_h=7,
    int window_w=7,
    int num_heads=4,
) -> Tensor y
```

### Input Parameters

| Parameter | Type | Shape | dtype | Description |
|------|------|-------|-------|------|
| `x` | Tensor | `[B, H, W, C]` | float16 / bfloat16 / float32 | Input of NHWC 2D tokens |
| `qkv_weight` | Tensor | `[3C, C]` | and `x` same | Projection weights for QKV |
| `qkv_bias` | Tensor / None | `[3C]` | and `x` same | Optional QKV bias |
| `position_bias` | Tensor / None | `[num_heads, N, N]` | and `x` same | Relative position bias within the optional window`N=window_h*window_w` |
| `window_h/window_w` | int | - | - | Window size |
| `num_heads` | int | - | - | Number of attention heads |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| `y` | `[B, H, W, C]` | and `x` same | Output of window attention |

### Constraints

- `x` Must be a 4D NHWC.
- `C % num_heads == 0`.
- `qkv_weight.shape == [3C, C]`.
- `qkv_bias` For None or `[3C]`.
- `position_bias` For None or `[num_heads, window_h*window_w, window_h*window_w]`.
- `window_h/window_w/num_heads > 0`.

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` | 1 ~ 4 | Small batch visual features |
| `H/W` | 7 ~ 64 | Covers both integer and non-integer window sizes |
| `C` | 32 ~ 256 | It must be divisible by `num_heads` Spatial dimensions |
| `window_h/window_w` | 4 / 7 / 8 | Coverage of first public case |
| `num_heads` | 1 / 2 / 4 / 8 | Coverage of first public case |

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


def _partition_windows(x: torch.Tensor, window_h: int, window_w: int):
    batch, height, width, channels = x.shape
    pad_h = (window_h - height % window_h) % window_h
    pad_w = (window_w - width % window_w) % window_w
    x_pad = torch.nn.functional.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    hp, wp = height + pad_h, width + pad_w
    windows = x_pad.reshape(batch, hp // window_h, window_h, wp // window_w, window_w, channels)
    windows = windows.permute(0, 1, 3, 2, 4, 5).contiguous()
    return windows.reshape(-1, window_h * window_w, channels), hp, wp


def _reverse_windows(windows: torch.Tensor, batch: int, height: int, width: int, hp: int, wp: int,
                     window_h: int, window_w: int) -> torch.Tensor:
    channels = windows.shape[-1]
    x = windows.reshape(batch, hp // window_h, wp // window_w, window_h, window_w, channels)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().reshape(batch, hp, wp, channels)
    return x[:, :height, :width, :].contiguous()


def window_attention_2d(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    qkv_bias: torch.Tensor = None,
    position_bias: torch.Tensor = None,
    window_h: int = 7,
    window_w: int = 7,
    num_heads: int = 4,
) -> torch.Tensor:
    if x.dim() != 4:
        raise ValueError("x must be [B, H, W, C]")
    if window_h <= 0 or window_w <= 0 or num_heads <= 0:
        raise ValueError("window_h/window_w/num_heads must be positive")
    batch, height, width, channels = x.shape
    if channels % num_heads != 0:
        raise ValueError("channels must be divisible by num_heads")
    if qkv_weight.shape != (3 * channels, channels):
        raise ValueError("qkv_weight must be [3C, C]")
    if qkv_bias is not None and qkv_bias.shape != (3 * channels,):
        raise ValueError("qkv_bias must be [3C]")

    out_dtype = x.dtype
    windows, hp, wp = _partition_windows(x, window_h, window_w)
    qkv = torch.nn.functional.linear(windows.float(), qkv_weight.float(), None if qkv_bias is None else qkv_bias.float())
    num_windows, tokens, _ = qkv.shape
    head_dim = channels // num_heads
    qkv = qkv.reshape(num_windows, tokens, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]

    scores = torch.matmul(q, k.transpose(-2, -1)) * (head_dim ** -0.5)
    if position_bias is not None:
        if position_bias.shape != (num_heads, tokens, tokens):
            raise ValueError("position_bias must be [num_heads, window_h*window_w, window_h*window_w]")
        scores = scores + position_bias.float().unsqueeze(0)
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v).transpose(1, 2).reshape(num_windows, tokens, channels)
    return _reverse_windows(out.to(out_dtype), batch, height, width, hp, wp, window_h, window_w)
```
