# Downsample2D Operator API

## 1. Operator Overview

`Downsample2D` Perform 2D average pooling downsampling on the NCHW feature map to complement the model preprocessing and table feature path coverage in the research benchmark.

**Operator Characteristics**:

- Difficulty level: L2 (FusedComposite)
- x: [B,C,H,W], y: pooled NCHW
- Fixed output shape for accuracy comparison

## 2. Operator Definition

```text
y = avg_pool2d(x, kernel_size, stride, padding)
```

## 3. API Specification

```python
cann_bench.downsample_2d(Tensor x, int kernel_h=2, int kernel_w=2, int stride_h=2, int stride_w=2, int pad_h=0, int pad_w=0) -> Tensor y
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `x` | `[B,C,H,W]` | float16 / bfloat16 / float32 | Input feature map |
| `kernel_h` | Scalar | int | Height of pooling window |
| `kernel_w` | Scalar | int | Width of pooling window |
| `stride_h` | Scalar | int | Stride in the height direction |
| `stride_w` | Scalar | int | Stride in the width direction |
| `pad_h` | Scalar | int | Padding in the height direction |
| `pad_w` | Scalar | int | Padding in the width direction |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `y` | `[B,C,Ho,Wo]` | Same as the main floating-point input | Output of average pooling downsampling |

### Data Types

| Input dtype | Output dtype |
|---|---|
| float16 | float16 |
| bfloat16 | bfloat16 |
| float32 | float32 |

### Constraints

- Input shape must meet requirements `proto.yaml` Dimension relationships stated in the middle
- All integer attributes must be within valid ranges
- Reference implementation relies only on PyTorch, output dtype consistent with operator definition

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**: MERE / MARE; bool output is processed by exact matching.

## 5. Standard Golden Code

```python
#!/usr/bin/python3
# coding=utf-8

import torch


def downsample_2d(
    x: torch.Tensor,
    kernel_h: int = 2,
    kernel_w: int = 2,
    stride_h: int = 2,
    stride_w: int = 2,
    pad_h: int = 0,
    pad_w: int = 0,
) -> torch.Tensor:
    if x.dim() != 4:
        raise ValueError("x must be [B,C,H,W]")
    if min(kernel_h, kernel_w, stride_h, stride_w) <= 0 or min(pad_h, pad_w) < 0:
        raise ValueError("kernel/stride must be positive and padding must be non-negative")
    out_dtype = x.dtype
    y = torch.nn.functional.avg_pool2d(
        x.float(), kernel_size=(kernel_h, kernel_w), stride=(stride_h, stride_w), padding=(pad_h, pad_w)
    )
    return y.to(out_dtype)
```
