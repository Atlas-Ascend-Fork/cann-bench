# DeformableOffsets Operator API

## 1. Operator Overview

DeformableOffsets (image warp offsets) implements offset-driven image sampling: `offsets` Treat each element in the tensor as a linear index of the row-wise expanded input image. `[H*W*C]` Continuously extract C channel values from the index to form the output. `images[b]` Continuously extract C channel values to form... `warp_images[b, p, h, w, :]`This operator corresponds to ops-cv fusion. `image_warp_offsets` Equivalent to "point picking by offset" in deformable sampling (integer indices, no interpolation).`aclnnIMGWarpOffsets`This is equivalent to the step of "taking points based on offsets" in deformable sampling (integer indexing, no interpolation).

**Main Use Cases**:
- Offset sampling in deformable convolution/deformable attention.
- Index-based resampling tasks such as image registration and optical flow warping.
- Offset addressing in detection/segmentation networks using RoI or key point features.

**Operator Characteristics**:
- Difficulty level: L3 (Vision).
- Dual tensor input (image, offset), no attributes, single output.
- `offsets` Can be int32 or float32; truncated to integer indices during calculation.
- The output shape is `[B, P, new_h, new_w, C]`, and the dtype is consistent with `images` The output dtype must be consistent with...

## 2. Operator Definition

### Formula

Divide `images` Flattened by batch `[B, H*W*C]`For each offset position:

$$
\text{idx} = \text{offsets}[b, p, h, w]
$$

$$
y[b, p, h, w, c] = \text{images}.\text{reshape}(B,\, H W C)[b,\; \text{idx} + c],\qquad c = 0,\ldots,C-1
$$

Each offset points to a linear starting position, continuously reading C channel values.

### Implementation Recommendations

- To use `torch.gather` Complete offset addressing in one operation: `images` Unfold `[B, H*W*C]`, for `offsets` Add separately `[0, 1, ..., C-1]` After gathering each channel, reshape them back to the target shape to avoid Python loops at each position.
- `offsets` Must be converted to int64 before use as an index; float32 offsets are truncated to integers.
- Legal indexes must meet the requirements `0 <= idx <= H*W*C - C`, ensure `idx + C - 1 < H*W*C`.

## 3. API Specification

### Prototype

```python
cann_bench.deformable_offsets(Tensor images, Tensor offsets) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| images | Tensor | Required | Input image: [B, H, W, C] (NHWC, C is usually 3). |
| offsets | Tensor | Required | Sample offsets using [B, P, new_h, new_w]; each element is the linear index of images[b] flattened to [H*W*C], consistent with images. |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [B, P, new_h, new_w, C] | Consistent with images | Sampling Results |

### Data Types

| Input (images) Data Type | Input (offsets) Data Type | Output dtype |
|--------------------|---------------------|-----------|
| float16 | int32 | float16 |
| float16 | float32 | float16 |
| float32 | int32 | float32 |
| float32 | float32 | float32 |

### Constraints

- `images` Layout for NHWC, number of channels `C` Derived from… `images.shape[3]` Determined by
- `offsets` The first two dimensions correspond to batch and sampling points respectively`B`) and the number of sampling points`P`), the last two dimensions represent the output spatial dimensions
- `offsets` Each element must be located at `[0, H*W*C - C]`;`get_input` Random inputs will be clamped to ensure no out-of-bounds
- float32 offsets are truncated to integer values during index calculation
- Output dtype is consistent with `images` The output dtype must be consistent with...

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

"""
PyTorch golden reference implementation of DeformableOffsets.

Image sampling driven by offsets: treat elements in offsets as input-lined indexes of the image to expand [H*W*C] by line.
images[b] takes the C-channel values continuously.
Formula:
    idx = offsets[b, p, h, w]
    y[b, p, h, w, c] = images.reshape(B, H * W * C)[b, idx + c], c = 0..C-1
"""


def deformable_offsets(
    images: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """
    Image sampling driven by offset

    Formula:
        idx = offsets[b, p, h, w]
        y[b, p, h, w, c] = images.reshape(B, H * W * C)[b, idx + c], c = 0..C-1

    Args:
        images: Enter Image [B, H, W, C] (NHWC)
        offsets: Sample offset [B, P, new_h, new_w], linear index for each element of images[b] parsing [H*W*C]

    Returns:
        [B, P, new_h, new_w, C], dtype is the same as Images
    """
    b, h, w, ch = images.shape
    _, points, new_h, new_w = offsets.shape
    device = images.device

    images_flat = images.reshape(b, h * w * ch)             # [B, H*W*C]
    idx = offsets.to(torch.int64).reshape(b, -1)            # [B, P*new_h*new_w]
    # Each offset points to a linear position, allowing continuous reading of ch channels
    warp_parts = [
        torch.gather(images_flat, 1, idx + c) for c in range(ch)
    ]
    warp_flat = torch.stack(warp_parts, dim=-1)             # [B, M, C]
    return warp_flat.reshape(b, points, new_h, new_w, ch)


def get_input(
    images: torch.Tensor,
    offsets: torch.Tensor,
    **kwargs,
):
    """Regulates offsets to the lawful linear index range so that sampling does not cross the border.

    ffsets must be the integer number within [0, H*W*C - C] to ensure that idx + c (c < C) does not cross
    images[b] stretch length H*W*C. Here you can make a clamp for randomly generated offsets and replace them with
    Golden and candidate input, to be fair.

    Returns:
        [images, offsets] in the same order as the deformable_offsets signature in the order in which it was entered.
    """
    b, h, w, ch = images.shape
    max_index = h * w * ch - ch
    offsets = offsets.clamp(min=0, max=max_index)
    return [images, offsets]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

# images: NHWC images; offsets: flattened linear indices
images = torch.randn(1, 32, 32, 3, dtype=torch.float32)
offsets = torch.randint(0, 32 * 32 * 3 - 3, (1, 4, 8, 8), dtype=torch.int32)
y = cann_bench.deformable_offsets(images, offsets)
# y.shape == (1, 4, 8, 8, 3)

# float32 offsets (truncated to integer indices during calculation)
offsets_f = torch.rand(2, 4, 4, 4, dtype=torch.float32) * (8 * 12 * 3 - 3)
images_f = torch.randn(2, 8, 12, 3, dtype=torch.float16)
y = cann_bench.deformable_offsets(images_f, offsets_f)
# y.shape == (2, 4, 4, 4, 3)
```
