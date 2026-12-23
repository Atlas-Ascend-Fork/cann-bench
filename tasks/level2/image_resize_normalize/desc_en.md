# ImageResizeNormalize Operator API

## 1. Operator Overview

`ImageResizeNormalize` Bilinear resize the NCHW image tensor to a fixed size, then normalize by channel to complement the model preprocessing and table feature path coverage in the research benchmark.

**Operator Characteristics**:

- Difficulty level: L2 (FusedComposite)
- x: [B,C,H,W], mean/std: [C], y: [B,C,out_h,out_w]
- Fixed output shape for accuracy comparison

## 2. Operator Definition

```text
y = (resize_bilinear(x, [out_h, out_w]) - mean) / std
```

## 3. API Specification

```python
cann_bench.image_resize_normalize(Tensor x, Tensor mean, Tensor std, int out_h=224, int out_w=224, bool align_corners=False) -> Tensor y
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `x` | `[B,C,H,W]` | float16 / bfloat16 / float32 | Input image tensor |
| `mean` | `[C]` | float16 / bfloat16 / float32 | channel mean |
| `std` | `[C]` | float16 / bfloat16 / float32 | channel std |
| `out_h` | Scalar | int | Output height |
| `out_w` | Scalar | int | Output width |
| `align_corners` | Scalar | bool | Whether bilinear interpolation aligns the corners |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `y` | `[B,C,out_h,out_w]` | Same as the main floating-point input | Output of resize + normalize |

### Data Types

| Input dtype | Output dtype |
|---|---|
| float16 | float16 |
| bfloat16 | bfloat16 |
| float32 | float32 |

### Constraints

- `x` Must be `[B,C,H,W]`,`mean` and `std` Must be `[C]`.
- `x`,`mean`,`std` Elements must be finite values`std` Must be strictly greater than 0
- `out_h` and `out_w` Must be a positive integer.
- Output dtype is consistent with `x` Consistent.

### Supported Scope

Support range for each dimension of the input tensor and parameters (score cases do not exceed this table):

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` | 1 ~ 64 | |
| `C` | 1 ~ 16 | `mean`/`std` is `[C]` |
| `H`, `W` | 16 ~ 8192 | |
| `out_h`, `out_w` | 16 ~ 4096 | |
| Total number of input pixels `B·C·H·W` | ≤ 268435456 (2^28) | |
| Total number of output pixels `B·C·out_h·out_w` | ≤ 67108864 (2^26) | One of the key factors in large case scale |
| `align_corners` | true / false | Both modes are within the scoring range |

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**: MERE / MARE; bool output is processed by exact matching.

## 5. Standard Golden Code

```python

import torch


def image_resize_normalize(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    out_h: int = 224,
    out_w: int = 224,
    align_corners: bool = False,
) -> torch.Tensor:
    if x.dim() != 4:
        raise ValueError("x must be [B,C,H,W]")
    if out_h <= 0 or out_w <= 0:
        raise ValueError("out_h/out_w must be positive")
    channels = x.shape[1]
    if mean.shape != (channels,) or std.shape != (channels,):
        raise ValueError("mean/std must be [C]")
    if (
        not torch.isfinite(x).all()
        or not torch.isfinite(mean).all()
        or not torch.isfinite(std).all()
    ):
        raise ValueError("x/mean/std must contain finite values")
    if torch.any(std <= 0):
        raise ValueError("std must be strictly positive")
    out_dtype = x.dtype
    # The FP64 oracle must preserve feature, mean and scale precision.
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    resized = torch.nn.functional.interpolate(
        x.to(calc_dtype),
        size=(out_h, out_w),
        mode="bilinear",
        align_corners=align_corners,
    )
    denom = std.to(calc_dtype).reshape(1, channels, 1, 1)
    y = (resized - mean.to(calc_dtype).reshape(1, channels, 1, 1)) / denom
    return y.to(out_dtype)
```
