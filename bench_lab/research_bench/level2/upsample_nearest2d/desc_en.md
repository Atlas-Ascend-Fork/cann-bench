# UpsampleNearest2D Operator API

## 1. Operator Overview

`UpsampleNearest2D` applies 2D nearest-neighbor upsampling to an NCHW feature map. It extends research benchmark coverage for model preprocessing, postprocessing, and tabular feature paths.

**Operator Characteristics**:

- Difficulty: L2 (Transform)
- x: [B,C,H,W], y: [B,C,out_h,out_w]
- A fixed output shape simplifies accuracy comparison.

## 2. Operator Definition

```text
y[b,c,oh,ow] = x[b,c,floor(oh/scale_h),floor(ow/scale_w)]
```

## 3. API Specification

```python
cann_bench.upsample_nearest2d(Tensor x, int scale_h=2, int scale_w=2) -> Tensor y
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `x` | `[B,C,H,W]` | float16 / bfloat16 / float32 | Input feature map |
| `scale_h` | Scalar | int | Integer height scale factor |
| `scale_w` | Scalar | int | Integer width scale factor |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `y` | `[B,C,H*scale_h,W*scale_w]` | Same as the main floating-point input | Nearest-neighbor upsampled output |

### Data Types

| Input dtype | Output dtype |
|---|---|
| float16 | float16 |
| bfloat16 | bfloat16 |
| float32 | float32 |

### Constraints

- The input shape must satisfy the dimension relations in `proto.yaml`.
- All integer attributes must be within their valid ranges.
- The reference implementation depends only on PyTorch. Its output dtype matches the operator definition.

## 4. Accuracy Requirements

Validate accuracy against the [ecosystem operator accuracy standard](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md).

**Error Metrics**: MERE / MARE. Boolean outputs must match exactly.

## 5. Standard Golden Code

```python
#!/usr/bin/python3
# coding=utf-8

import torch


def upsample_nearest2d(x: torch.Tensor, scale_h: int = 2, scale_w: int = 2) -> torch.Tensor:
    if x.dim() != 4:
        raise ValueError("x must be [B,C,H,W]")
    if scale_h <= 0 or scale_w <= 0:
        raise ValueError("scale_h/scale_w must be positive")
    y = x.repeat_interleave(scale_h, dim=2).repeat_interleave(scale_w, dim=3)
    return y.contiguous()
```
