# Col2Im Operator API

## 1. Operator Overview

Col2Im (col2im / fold) is the inverse operation of im2col: restoring the column tensor obtained from sliding window expansion to its original position and accumulating the contributions, then reassembling it into a complete image. This operator corresponds to ops-cv. `col2_im_v2` Integrated implementation, with single-core processing capable of rearranging and accumulating columns into images.

**Main Use Cases**:
- In backpropagation of convolutional neural networks, the column form of convolutional results is restored to feature maps.
- Column-to-image rearrangement based on im2col, such as deconvolution and deformable convolutions.
- Reconstructing a complete image after processing image patches.

**Operator Characteristics**:
- Difficulty level: L3 (Vision).
- Single input. `x` + 5 attributes of ListInt, single output `y`
- The output pixels are obtained by accumulating all the sliding window blocks that cover them; positions not covered by any sliding window block remain as 0.
- Input shape: `[N, C*kH*kW, L]`Output shape: `[N, C, H_out, W_out]`

## 2. Operator Definition

### Formula

$$
y[n, c, h, w] = \sum_{k_h, k_w} x[n,\; c\,k_H k_W + k_h k_W + k_w,\; l]
$$

Where the column index and output coordinates satisfy:

$$
l = h_{col} L_w + w_{col},\quad
h = h_{col} s_H - p_H + k_h d_H,\quad
w = w_{col} s_W - p_W + k_w d_W
$$

Summation only includes valid sliding window positions $(h_{col}, w_{col})$ of $(k_h, k_w)$The output position that is not covered by any sliding window block is taken as 0.

### Implementation Recommendations

- Can directly call the native fusion operator of PyTorch. `torch.nn.functional.fold`(Equivalent to col2im), completing all rearrangements and accumulations in one step.
- Column length: $L$ Must be equal to $L_h L_w$, where $L_h = \lfloor (H_{out} + 2p_H - d_H(k_H-1) - 1)/s_H \rfloor + 1$,$L_w$ Same applies.

## 3. API Specification

### Prototype

```python
cann_bench.col2im(Tensor x, int[] output_size, int[] kernel_size,
                  int[] dilation=[1, 1], int[] padding=[0, 0], int[] stride=[1, 1]) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Sliding window column tensor [N, C*kH*kW, L], obtained from im2col. |
| output_size | ListInt | Required | Output image size: [H_out, W_out]. |
| kernel_size | ListInt | Required | Sliding window kernel size: [kH, kW]. |
| dilation | ListInt | [1, 1] | Expansion coefficient: [dilH, dilW]. |
| padding | ListInt | [0, 0] | Fill size: [padH, padW]. |
| stride | ListInt | [1, 1] | Sliding window step size: [strideH, strideW]. |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [N, C, H_out, W_out] | Same as input | Result after rearranging back into an image. |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |

### Constraints

- `x` The 1 dimension must be divisible by… to obtain the number of channels. `kH*kW` Integer division to obtain the number of channels `C = dim1 / (kH*kW)`
- `x` The 2th dimension `L` Must be equal to $L_h L_w$Otherwise `F.fold` Errors
- `output_size`,`kernel_size`,`dilation`,`padding`,`stride` All are lists of positive integers with length 2 (`dilation` Can be 1)
- Output dtype matches the input `x` Consistent; the result of overlapping sliding window positions is the sum of contributions from each block, while the uncovered positions are represented as 0.

## 4. Standard Golden Code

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
import torch.nn.functional as F

"""
PyTorch golden reference implementation of Col2Im.

Slide window column resets the image (col2im/Fold): for each output pixel, add all the slides that overwhelm it,
Uncovered positions to fill 0.
Formula:
    y[n, c, h, w] = sum_{kh, kw} x[n, c * kH * kW + kh * kW + kw, l]
    l = h_col * Lw + w_col
    h = h_col * strideH - padH + kh * dilH
    w = w_col * strideW - padW + kw * dilW
"""


def col2im(
    x: torch.Tensor,
    output_size: list,
    kernel_size: list,
    dilation: list = None,
    padding: list = None,
    stride: list = None,
) -> torch.Tensor:
    """
    Slide window column to reset image (col2im / fund)

    Formula:
        y[n, c, h, w] = sum_{kh, kw} x[n, c * kH * kW + kh * kW + kw, l]
        l = h_col * Lw + w_col
        h = h_col * strideH - padH + kh * dilH
        w = w_col * strideW - padW + kw * dilW

    Args:
        x: Slider-bar-size [N, C*kH*kW, L]
        output_size: Output image size: [H_out, W_out].
        kernel_size: Sliding window kernel size: [kH, kW].
        dilation: Expansion coefficient: [dilH, dilW].
        padding: Fill size: [padH, padW].
        stride: Sliding window step size: [strideH, strideW].

    Returns:
        Output tensor [N, C, H_out, W_out]
    """
    if dilation is None:
        dilation = [1, 1]
    if padding is None:
        padding = [0, 0]
    if stride is None:
        stride = [1, 1]
    return F.fold(
        x,
        tuple(output_size),
        tuple(kernel_size),
        dilation=tuple(dilation),
        padding=tuple(padding),
        stride=tuple(stride),
    )
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

# The column tensor obtained from im2col: N= 1, C= 64, kH = kW = 3, L= 16
x = torch.randn(1, 64 * 3 * 3, 16, dtype=torch.float32)
y = cann_bench.col2im(x, output_size=[4, 4], kernel_size=[3, 3],
                      dilation=[1, 1], padding=[1, 1], stride=[1, 1])
# y.shape == (1, 64, 4, 4)

# The sliding window rearrangement with stride= 2
x = torch.randn(1, 128 * 3 * 3, 49, dtype=torch.float16)
y = cann_bench.col2im(x, output_size=[13, 13], kernel_size=[3, 3],
                      padding=[1, 1], stride=[2, 2])
```
