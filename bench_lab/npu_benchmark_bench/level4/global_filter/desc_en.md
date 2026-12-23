# GlobalFilter Operator API

## 1. Operator Overview

GlobalFilter is the global frequency domain filtering operator in GFNet (Global Filter Networks): it reshapes `[B, N, C]` the token
sequence into `[B, H, W, C]` a two-dimensional grid, performs real FFT in the spatial two dimensions, multiplies with the learned complex filter
element by element, then performs inverse FFT transformation back to the spatial domain and restores the token sequence. This operation is $O(N\log N)$ implemented at the cost of
Global token aliasing is a frequency domain alternative to self-attention in visual Transformers.

**Main Use Cases**:
- Global token mixing in image classification/detection backbone networks
- Requires long-range dependencies but avoids them $O(N^2)$ Visual models with attention overhead

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- 2 mandatory tensor inputs (token sequence + frequency domain filter) + 3 attributes (dim / h / w)
- Single output, shape matching the input `x` The output dtype must be consistent with...
- `x` Supports float16 / float32 / bfloat16; filter parameters are fixed as float32
- Calculated in the fp32 complex domain internally, then converted back to the input dtype

## 2. Operator Definition

### Formula

Set the input as $\mathbf{x}\in\mathbb{R}^{B\times N\times C}$, let $N=H\cdot W$,
Filter parameters $\mathbf{W}\in\mathbb{R}^{H\times (W/2+1)\times C\times 2}$,
The last dimension is the stacked real/imaginary components, denoted in complex form as $\mathbf{W}_c$.

$$
\mathbf{x}_s = \mathrm{reshape}_{H\times W}\!\left(\mathbf{x}\right).\mathrm{float}()
\in\mathbb{R}^{B\times H\times W\times C}
$$

$$
\mathbf{X}_f = \mathrm{rfft2}\!\left(\mathbf{x}_s;\ \mathrm{dim}=(1,2),\ \mathrm{norm}=\text{'ortho'}\right)
\in\mathbb{C}^{B\times H\times (W/2+1)\times C}
$$

$$
\mathbf{Y}_f = \mathbf{X}_f \odot \mathbf{W}_c
$$

$$
\mathbf{y} = \mathrm{reshape}_{N}\!\left(
\mathrm{irfft2}\!\left(\mathbf{Y}_f;\ s=(H,W),\ \mathrm{dim}=(1,2),\ \mathrm{norm}=\text{'ortho'}\right)
\right).\mathrm{to}(\mathrm{dtype}(\mathbf{x}))
\in\mathbb{R}^{B\times N\times C}
$$

### Implementation Recommendations

1. The filter is stored as `[H, W//2+1, C, 2]` real float32 tensors, converted to `torch.view_as_complex`
   complex64 before multiplying with `rfft2` output element by element; equivalent to multiplying the real/imaginary components separately.
2. `rfft2` and `irfft2` Must use `norm='ortho'`, And `irfft2` Need to explicitly specify `s=(H, W)`.
3. Input `x` First `.float()` Transfer from fp32 to FFT; final output `.to(x.dtype)` Convert back to the input dtype.
4. Filter parameters are always float32, independent of the input dtype (source implementation) `torch.randn(..., dtype=torch.float32)`).
5. `dim` Attributes are only used as cache keys in the source implementation; they do not participate in mathematical calculations.`h * w` Must be equal to `N`.

## 3. API Specification

### Prototype

```python
cann_bench.global_filter(x, weight, dim, h, w) -> Tensor y
```

### Input Parameters

| Parameter | Shape | Description |
|---|---|---|
| `x` | `[B, N, C]` | Input the token sequence.`N = H*W` |
| `weight` | `[H, W//2+1, C, 2]` | Frequency domain filter, real part/imaginary part stacked, float32 |

### Attributes

| Parameter | Type | Description |
|---|---|---|
| `dim` | int | Channel dimension size (used only as a cache key, does not participate in calculations) |
| `h` | int | Frequency domain grid height must meet certain conditions `h * w == N` |
| `w` | int | Frequency domain grid width must meet certain conditions `h * w == N` |

### Output

| Parameter | Shape | Description |
|---|---|---|
| `y` | `[B, N, C]` | Output the token sequence, with the same dtype as specified. `x` The output dtype must be consistent with... |

### Data Types

- `x` and `y`:`float16` / `float32` / `bfloat16`The dtype of both must be the same.
- `weight`: Fixed `float32`.

### Constraints

- `h * w` Must be strictly equal to [value]. Otherwise, the source implementation will throw an error. `x.shape[1]`Otherwise, the source implementation will throw an exception. `ValueError`.
- `weight.shape == [h, w // 2 + 1, C, 2]`, And `weight` Must be a continuous tensor.`view_as_complex` Requirements must be met.
- FFT/iFFT must be used; otherwise, the values will not match the golden standard. `norm='ortho'`Otherwise, the value does not match the golden one.

## 4. Accuracy Requirements

In the fp32 complex number domain, golden performs operations such as FFT, complex multiplication, and inverse transformation. Ultimately, it returns the value back to the original dtype. The error between the result and golden's initial value must be within a certain threshold.
The unified accuracy threshold for bench testing is recommended to be approximately [value]. $10^{-3}$The relative error of (fp16 / bf16) is used as a reference.

## 5. Standard Golden Code

```python
#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import torch

"""
PyTorch golden reference implementation of GlobalFilter.

GlobalFilter Network: Reverse transformation back to space after token togken toggle filtering.

    x_s = x.view (B, H, W, C). float(). # Internal up fp32
    X_f    = rfft2(x_s, dim=(1, 2), norm='ortho')       # (B, H, W//2+1, C) complex64
    W_c    = view_as_complex(weight)                    # weight: (H, W//2+1, C, 2) fp32
    Y_f    = X_f * W_c
    y      = irfft2(Y_f, s=(H, W), dim=(1, 2), norm='ortho').reshape(B, N, C).to(input_dtype)

The filter parameters achieved by the source are always stored in float32 (not related to input dtype), so this gold
Weight input is fixed to float32; the rest of the calculation is completed in the fp32 complex field and eventually returns the input dtype.
The dim attribute is used only for the cache key achieved by the source and does not participate in mathematical calculations.
"""


def global_filter(
    x: torch.Tensor,
    weight: torch.Tensor,
    dim: int,
    h: int,
    w: int,
) -> torch.Tensor:
    """
    Global Filter Forward

    Args:
        x: Enter the token sequence [B, N, C], N = h *w
        weight: Field filter field/fiction stack [h, w // 2 + 1, C, 2], float32
        dim: Channel dimension size (used only as a cache key, does not participate in calculations)
        h: Space grid height
        w: Space grid width

    Returns:
        Output token sequence [B, N, C], dtype corresponds to x
    """
    batch, n, c = x.shape
    if h * w != n:
        raise ValueError(f"GlobalFilter: h*w ({h}*{w}={h * w}) must equal N ({n})")

    dtype = x.dtype
    x = x.view(batch, h, w, c).float()
    x_fft = torch.fft.rfft2(x, dim=(1, 2), norm="ortho")
    weight_c = torch.view_as_complex(weight)
    x_fft = x_fft * weight_c
    x_ifft = torch.fft.irfft2(x_fft, s=(h, w), dim=(1, 2), norm="ortho")
    return x_ifft.reshape(batch, n, c).to(dtype)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, N, C = 2, 77, 32
h, w = 7, 11
r_w = w // 2 + 1

x = torch.randn(B, N, C, dtype=torch.bfloat16, device="npu")
weight = torch.randn(h, r_w, C, 2, dtype=torch.float32, device="npu") * 0.05

y = cann_bench.global_filter(x, weight, C, h, w)
# y: [2, 77, 32], bfloat16
```
