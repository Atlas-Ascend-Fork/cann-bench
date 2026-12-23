# PatchEmbedding2D Operator API

## 1. Operator Overview

`PatchEmbedding2D` For ViT, OCR, and VLM image input layers, the input images are projected into token sequences or feature maps by patch. This operator covers the image patch projection + layout transform pattern used in popular image-text models.

**Operator Characteristics**:

- Difficulty level: L3 (FusedComposite)
- Input is `[B, C, H, W]` Image and convolution projection weights
- Optional support for bias
- Support for output `[B, N, E]` Token sequence or `[B, E, Hout, Wout]` Feature map

## 2. Operator Definition

```text
proj = conv2d(x, weight, bias, stride=(stride_h, stride_w), padding=(pad_h, pad_w))
if flatten:
    y = proj.flatten(2).transpose(1, 2)
else:
    y = proj
```

where `weight.shape = [embed_dim, C, patch_h, patch_w]`.

## 3. API Specification

```python
cann_bench.patch_embedding_2d(
    Tensor x,
    Tensor weight,
    Tensor? bias=None,
    int stride_h=16,
    int stride_w=16,
    int pad_h=0,
    int pad_w=0,
    bool flatten=True,
) -> Tensor y
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `x` | `[B, C, H, W]` | float16 / bfloat16 / float32 | Input image |
| `weight` | `[E, C, patch_h, patch_w]` | and `x` same | Patch projection weights |
| `bias` | `[E]` Or None | and `x` same | Optional bias |
| `stride_h/stride_w` | Scalar | int | Convolution stride |
| `pad_h/pad_w` | Scalar | int | Convolution padding |
| `flatten` | Scalar | bool | Whether to output a token sequence |

### Output

| `flatten` | Shape | dtype |
|---|---|---|
| true | `[B, Hout*Wout, E]` | and `x` same |
| false | `[B, E, Hout, Wout]` | and `x` same |

### Constraints

- `x` Must be a 4D tensor for NCHW.
- `weight` Must be 4D, and `weight.shape[1] == x.shape[1]`.
- `stride_h/stride_w > 0`,`pad_h/pad_w >= 0`.
- The first version only covers NCHW, not NHWC.
- Golden usage `torch.nn.functional.conv2d` Expressing reference semantics.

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


def patch_embedding_2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor = None,
    stride_h: int = 16,
    stride_w: int = 16,
    pad_h: int = 0,
    pad_w: int = 0,
    flatten: bool = True,
) -> torch.Tensor:
    if x.dim() != 4 or weight.dim() != 4:
        raise ValueError("x and weight must be 4D tensors")
    if x.shape[1] != weight.shape[1]:
        raise ValueError("weight input channels must match x channels")
    if stride_h <= 0 or stride_w <= 0 or pad_h < 0 or pad_w < 0:
        raise ValueError("stride must be positive and padding must be non-negative")

    out_dtype = x.dtype
    y = torch.nn.functional.conv2d(
        x.float(),
        weight.float(),
        None if bias is None else bias.float(),
        stride=(stride_h, stride_w),
        padding=(pad_h, pad_w),
    )
    if flatten:
        y = y.flatten(2).transpose(1, 2).contiguous()
    return y.to(out_dtype)
```
