# CropAndResize Operator API

## 1. Operator Overview

CropAndResize extracts the region of interest from the input feature map using normalized cropping boxes from NHWC, and resizes it to the specified output size. This operator is compatible with ops-cv. `crop_and_resize` Integration implementation (compatible with `tf.image.crop_and_resize`), supports three interpolation methods: bilinear, nearest, and bilinear_v2.

**Main Use Cases**:
- Feature extraction and alignment for object detection/segmentation with RoI
- Random cropping and scaling in data augmentation
- Anchor/box feature sampling during detection network training

**Operator Characteristics**:
- Difficulty level: L3 (Vision).
- Three-tensor input (feature map, normalized box, batch index) + 3 attributes (`crop_size` / `extrapolation_value` / `method`), single output
- Each box has its own batch index, allowing batch processing of boxes belonging to different samples
- The output shape is `[num_boxes, crop_h, crop_w, C]`, and the dtype is consistent with `boxes` The output dtype must be consistent with...

## 2. Operator Definition

### Formula

For each box $b$(normalized coordinates $y_1,x_1,y_2,x_2$) and output position $(p_y,p_x)$:

$$
\text{in\_y} = y_1(H-1) + p_y\frac{(y_2-y_1)(H-1)}{crop_h-1},\qquad
\text{in\_x} = x_1(W-1) + p_x\frac{(x_2-x_1)(W-1)}{crop_w-1}
$$

$$
y[b, p_y, p_x, :] = \begin{cases}
\text{Interp}(x[box\_index[b]], \text{in\_y}, \text{in\_x}), & 0 \le \text{in\_y} \le H-1,\ 0 \le \text{in\_x} \le W-1 \\
\text{extrapolation\_value}, & \text{otherwise}
\end{cases}
$$

where `bilinear` Weighted by distance for the four adjacent corner points,`nearest` Taken as `floor(v + 0.5)` pixels at`bilinear_v2` First map using integer windows, then bilinear interpolation. When `crop_h == 1`(Or) `crop_w == 1`), take the center of the box `0.5*(y1+y2)*(H-1)`(or corresponding x direction).

### Implementation Recommendations

- Calculate all values using broadcasting once `*box × output position × channels*` The sampling coordinates and weights, then vectorize the gather of the four corner points, and finally use `where` Complete extrapolation outside the boundary to avoid Python loops for each box.
- For intermediate calculations, float32 is uniformly used to maintain accuracy, and finally converted back. `boxes` The dtype of the data.
- Note `method="nearest"` The semantic of integer division is `floor(v + 0.5)`Consistent with rounding.

## 3. API Specification

### Prototype

```python
cann_bench.crop_and_resize(Tensor x, Tensor boxes, Tensor box_index, int[] crop_size,
                           float extrapolation_value=0.0,
                           string method="bilinear") -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input feature map [N, H, W, C] (NHWC) |
| boxes | Tensor | Required | Normalized cropping boxes [num_boxes, 4], with each row being (y1, x1, y2, x2), with a value range of [0, 1]. |
| box_index | Tensor | Required | The batch index corresponding to each box is [num_boxes], with a value range of [0, N). |
| crop_size | ListInt | Required | Cropped output size [crop_h, crop_w] |
| extrapolation_value | float | 0.0 | Interpolation method used when sampling position exceeds the bounds |
| method | string | "bilinear" | Interpolation method: "bilinear" / "nearest" / bilinear_v2 |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [num_boxes, crop_h, crop_w, C] | Consistent with boxes (float32) | Result after cropping and resizing |

### Data Types

| Input (x) dtype | Input dtype: boxes. | Input (box_index) dtype | Output dtype |
|---------------|-------------------|-----------------------|-----------|
| float16 | float32 | int32 | float32 |
| float32 | float32 | int32 | float32 |

### Constraints

- `x` Layout for NHWC, number of channels `C` Derived from… `x.shape[3]` Determined by
- `boxes` Each row contains normalized coordinates `(y1, x1, y2, x2)`Must meet the conditions. `y1 <= y2`,`x1 <= x2`;`get_input` To reconstruct valid boxes
- `box_index` For int32, element values must be within `[0, N)`
- `crop_size` A positive integer list of length 2; when `crop_h` or `crop_w` When it is 1, sample from the center of the box.
- `method` Only supports `"bilinear"`,`"nearest"`,`"bilinear_v2"`
- Output dtype is consistent with `boxes` The output dtype must be consistent with...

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
PyTorch golden reference implementation of CropAndResize.

Press the unitization box [y1, x1, y2, x2] to crop and reize from NHWC input to crop_size.
Formula:
    in_y = y1 * (H - 1) + py * (y2 - y1) * (H - 1) / (crop_h - 1)
    in_x = x1 * (W - 1) + px * (x2 - x1) * (W - 1) / (crop_w - 1)
    y = bilinear (x[b], in_y, in_x) (cross-border take extrapolation_value)
"""


def crop_and_resize(
    x: torch.Tensor,
    boxes: torch.Tensor,
    box_index: torch.Tensor,
    crop_size: list,
    extrapolation_value: float = 0.0,
    method: str = "bilinear",
) -> torch.Tensor:
    """
    Crop and resize by 1 box

    Formula:
        in_y = y1 * (H - 1) + py * (y2 - y1) * (H - 1) / (crop_h - 1)
        in_x = x1 * (W - 1) + px * (x2 - x1) * (W - 1) / (crop_w - 1)
        y = bilinear (x[b], in_y, in_x) (cross-border take extrapolation_value)

    Args:
        x: Input feature map [N, H, W, C] (NHWC)
        boxes: [num_boxes, 4], every act (y1, x1, y2, x2)
        box_index: Watch Index [num_boxes]
        crop_size: Cropped output size [crop_h, crop_w]
        extrapolation_value: Interpolation method used when sampling position exceeds the bounds
        method: Interpolation method: "bilinear" / "nearest" / bilinear_v2

    Returns:
        [num_boxes, crop_h, crop_w, C], dtype corresponds to boxes
    """
    return _crop_and_resize(x, boxes, box_index, crop_size,
                            extrapolation_value, method)


def _crop_and_resize(x, boxes, box_index, crop_size,
                     extrapolation_value, method):
    n, h, w, c = x.shape
    num_boxes = boxes.shape[0]
    crop_h = int(crop_size[0])
    crop_w = int(crop_size[1])
    device = x.device

    xb = x[box_index]                                   # [num_boxes, H, W, C]
    xb = xb.to(torch.float32)                           # Intermediate calculations maintain accuracy using float32
    y1, x1, y2, x2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    py = torch.arange(crop_h, device=device, dtype=torch.float32)
    px = torch.arange(crop_w, device=device, dtype=torch.float32)

    if method in ("bilinear", "nearest"):
        if crop_h > 1:
            height_scale = (y2 - y1) * (h - 1) / (crop_h - 1)
            in_y = (y1 * (h - 1))[:, None] + py[None, :] * height_scale[:, None]
        else:
            in_y = 0.5 * (y1 + y2) * (h - 1)
            in_y = in_y[:, None].expand(num_boxes, crop_h)
        if crop_w > 1:
            width_scale = (x2 - x1) * (w - 1) / (crop_w - 1)
            in_x = (x1 * (w - 1))[:, None] + px[None, :] * width_scale[:, None]
        else:
            in_x = 0.5 * (x1 + x2) * (w - 1)
            in_x = in_x[:, None].expand(num_boxes, crop_w)

        valid = ((in_y[:, :, None] >= 0) & (in_y[:, :, None] <= h - 1)
                 & (in_x[:, None, :] >= 0) & (in_x[:, None, :] <= w - 1))

        if method == "bilinear":
            top = torch.floor(in_y)
            bottom = torch.ceil(in_y)
            left = torch.floor(in_x)
            right = torch.ceil(in_x)
            y_ratio = in_y - top
            x_ratio = in_x - left
            top_c = top.clamp(0, h - 1).long()[:, :, None]
            bottom_c = bottom.clamp(0, h - 1).long()[:, :, None]
            left_c = left.clamp(0, w - 1).long()[:, None, :]
            right_c = right.clamp(0, w - 1).long()[:, None, :]
            kk = torch.arange(num_boxes, device=device)[:, None, None]
            v_tl = xb[kk, top_c, left_c]
            v_tr = xb[kk, top_c, right_c]
            v_bl = xb[kk, bottom_c, left_c]
            v_br = xb[kk, bottom_c, right_c]
            wy = y_ratio[:, :, None]
            wx = x_ratio[:, None, :]
            val = (((1.0 - wy) * (1.0 - wx)).unsqueeze(-1) * v_tl
                   + ((1.0 - wy) * wx).unsqueeze(-1) * v_tr
                   + (wy * (1.0 - wx)).unsqueeze(-1) * v_bl
                   + (wy * wx).unsqueeze(-1) * v_br)
        else:  # nearest: Rounding = floor(v + 0.5)
            iy = torch.floor(in_y + 0.5).clamp(0, h - 1).long()[:, :, None]
            ix = torch.floor(in_x + 0.5).clamp(0, w - 1).long()[:, None, :]
            kk = torch.arange(num_boxes, device=device)[:, None, None]
            val = xb[kk, iy, ix]                        # [num_boxes, crop_h, crop_w, C]

        out = torch.where(valid.unsqueeze(-1), val,
                          torch.full_like(val, extrapolation_value))
    elif method == "bilinear_v2":
        y1o = torch.floor(y1 * h).long()
        x1o = torch.floor(x1 * w).long()
        y2o = torch.floor(y2 * h).long()
        x2o = torch.floor(x2 * w).long()
        ch = (y2o - y1o + 1).clamp(min=1).float()       # [num_boxes]
        cw = (x2o - x1o + 1).clamp(min=1).float()
        r_y = (py[None, :] + 0.5) * ch[:, None] / crop_h - 0.5
        r_x = (px[None, :] + 0.5) * cw[:, None] / crop_w - 0.5
        zero_h = torch.zeros_like(ch[:, None] - 1)
        zero_w = torch.zeros_like(cw[:, None] - 1)
        lower_y = torch.floor(r_y).clamp(zero_h, ch[:, None] - 1).long()
        upper_y = torch.ceil(r_y).clamp(zero_h, ch[:, None] - 1).long()
        lower_x = torch.floor(r_x).clamp(zero_w, cw[:, None] - 1).long()
        upper_x = torch.ceil(r_x).clamp(zero_w, cw[:, None] - 1).long()
        y_ratio = (r_y - lower_y.float())[:, :, None]
        x_ratio = (r_x - lower_x.float())[:, None, :]
        gy0 = (y1o[:, None] + lower_y).clamp(0, h - 1)[:, :, None]
        gy1 = (y1o[:, None] + upper_y).clamp(0, h - 1)[:, :, None]
        gx0 = (x1o[:, None] + lower_x).clamp(0, w - 1)[:, None, :]
        gx1 = (x1o[:, None] + upper_x).clamp(0, w - 1)[:, None, :]
        kk = torch.arange(num_boxes, device=device)[:, None, None]
        v_tl = xb[kk, gy0, gx0]
        v_tr = xb[kk, gy0, gx1]
        v_bl = xb[kk, gy1, gx0]
        v_br = xb[kk, gy1, gx1]
        out = (((1.0 - y_ratio) * (1.0 - x_ratio)).unsqueeze(-1) * v_tl
               + ((1.0 - y_ratio) * x_ratio).unsqueeze(-1) * v_tr
               + (y_ratio * (1.0 - x_ratio)).unsqueeze(-1) * v_bl
               + (y_ratio * x_ratio).unsqueeze(-1) * v_br)
    else:
        raise ValueError(f"unsupported method: {method}")

    return out.to(boxes.dtype)


def get_input(
    x: torch.Tensor,
    boxes: torch.Tensor,
    box_index: torch.Tensor,
    crop_size: list,
    extrapolation_value: float = 0.0,
    method: str = "bilinear",
    **kwargs,
):
    """Sets the test input that defines the cropping frame and can be reproduced by a real single number.

    value_range of cases.yaml cannot express the structured constraint of "Standard and landed in [0,1]".
    Reconstruct here into a legal frame for unitization (y1 < y2, x1 < x2 with coordinates in [0,1]) and within the boundary
    Watch index, with the replacement of gold and candidate input, ensures fairness.

    Returns:
        [x, boxes, box_index] in the same order as the crop_and_resize signature in the order in which it was entered.
    """
    num_boxes = boxes.shape[0]
    batch = x.shape[0]
    g = torch.Generator().manual_seed(0)  # Deterministic, reproducible across evaluations

    y1 = torch.rand(num_boxes, 1, generator=g) * 0.7
    y2 = y1 + torch.rand(num_boxes, 1, generator=g) * 0.3
    x1 = torch.rand(num_boxes, 1, generator=g) * 0.7
    x2 = x1 + torch.rand(num_boxes, 1, generator=g) * 0.3
    new_boxes = torch.cat([y1, x1, y2, x2], dim=1).to(boxes.device, boxes.dtype)

    new_box_index = torch.randint(0, batch, (num_boxes,), generator=g).to(
        box_index.device, box_index.dtype
    )
    return [x, new_boxes, new_box_index]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

# x: NHWC feature map; boxes: Normalized boxes (y1, x1, y2, x2); box_index: Batch index
x = torch.randn(2, 16, 16, 3, dtype=torch.float32)
boxes = torch.tensor([[0.1, 0.2, 0.8, 0.9], [0.0, 0.0, 0.5, 0.5]])
box_index = torch.tensor([0, 1], dtype=torch.int32)
y = cann_bench.crop_and_resize(x, boxes, box_index, crop_size=[7, 5],
                               extrapolation_value=0.0, method="bilinear")
# y.shape == (2, 7, 5, 3)

# Nearest interpolation
y = cann_bench.crop_and_resize(x, boxes, box_index, crop_size=[4, 4],
                               extrapolation_value=-1.0, method="nearest")
```
