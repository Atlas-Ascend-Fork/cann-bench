# IouV2 Operator API

## 1. Operator Overview

IouV2 calculates the intersection over union (IoU) or intersection over foreground ratio (IOF) between the predicted box (bbox) and the true box (gtbox). Supports two modes: aligned row-wise pairing and full pairing. This operator is aligned with ops-cv `iou_v2` Fusion implementation, completing the overlap area and normalization of all box pairs in one step

**Main Use Cases**:
- Box matching and positive/negative sample division during object detection model training/inferencing
- Detection result evaluation (IoU determination in mAP calculations)
- Scenarios requiring box overlap measurement, such as non-maximum suppression and box regression loss

**Operator Characteristics**:
- Difficulty level: L3 (Vision).
- Dual tensor input + 3 attributes`mode` / `eps` / `aligned`), single output
- `aligned=False` All box pairs are calculated through broadcasting `[N, M]` Box pairs are output row-wise`aligned=True` Input format is as follows: `[N, 1]`
- When setting boxes, each combination must be calculated and output separately `[x1, y1, x2, y2]`, required `x1 <= x2`,`y1 <= y2`

## 2. Operator Definition

### Formula

Set the bounding box. $b_1=(x_1,y_1,x_2,y_2)$,$b_2=(x_3,y_3,x_4,y_4)$, then:

$$
\text{inter} = \max(0, \min(x_2,x_4)-\max(x_1,x_3)) \cdot \max(0, \min(y_2,y_4)-\max(y_1,y_3))
$$

$$
\text{area}_1 = (x_2-x_1)(y_2-y_1),\qquad \text{area}_2 = (x_4-x_3)(y_4-y_3)
$$

$$
\text{iou: } y = \frac{\text{inter}}{\text{area}_1 + \text{area}_2 - \text{inter} + \epsilon}
\qquad
\text{iof: } y = \frac{\text{inter}}{\text{area}_2 + \epsilon}
$$

`aligned=False` Calculate separately for each $(n, m)$ Combine and output separately `[N, M]`;`aligned=True` Only box pairs with the same index are calculated and output `[N, 1]`.

### Implementation Recommendations

- `aligned=False` Through `bboxes[:, None, :]` and `gtboxes[None, :, :]` All box pairs are calculated through broadcasting in one go, without the need for Python loops
- The overlap width and height must be used first. `clamp(min=0)` Truncate to 0 to avoid negative areas in non-intersecting boxes.
- `iof` The denominator uses the area of gtbox. `area2`(Consistent with the source implementation).

## 3. API Specification

### Prototype

```python
cann_bench.iou_v2(Tensor bboxes, Tensor gtboxes, string mode="iou",
                  float eps=1e-05, bool aligned=False) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| bboxes | Tensor | Required | Prediction box [N, 4], each row is (x1, y1, x2, y2) |
| gtboxes | Tensor | Required | Real box [M, 4], each row is (x3, y3, x4, y4); when aligned to True, the shape is [N, 4] |
| mode | string | "iou" | Calculation mode, "iou" represents intersection over union, "iof" represents intersection over foreground |
| eps | float | 1e-05 | Denominator protection item |
| aligned | bool | false | Whether to calculate row by row; when True, output [N, 1], otherwise output [N, M] |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [N, M] or [N, 1] | float32 | Result of IoU / IOF |

### Data Types

| Input (bboxes) dtype | Input (gtboxes) dtype | Output dtype |
|-------------------|---------------------|-----------|
| float32 | float32 | float32 |

### Constraints

- `bboxes` and `gtboxes` Shapes are respectively `[N, 4]`,`[M, 4]`The last dimension must be 4
- Each box must meet `x1 <= x2`,`y1 <= y2`;`get_input` Randomly sort coordinate pairs of input to ensure well-defined definitions
- `aligned=True` when `M` Must be equal to `N`, output `[N, 1]`
- `mode` Only supports `"iou"` and `"iof"`Other values result in errors
- `eps` As a denominator protection item, usually taken as `1e-5`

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
PyTorch golden reference implementation of IouV2.

Calculates IoU or IOF between the projection and the real box.
Formula:
    inter = max(0, min(x2, x4) - max(x1, x3)) * max(0, min(y2, y4) - max(y1, y3))
    area1 = (x2 - x1) * (y2 - y1), area2 = (x4 - x3) * (y4 - y3)
    iou: y = inter / (area1 + area2 - inter + eps)
    iof: y = inter / (area2 + eps)
"""


def iou_v2(
    bboxes: torch.Tensor,
    gtboxes: torch.Tensor,
    mode: str = "iou",
    eps: float = 1e-5,
    aligned: bool = False,
) -> torch.Tensor:
    """
    Calculates IoU or IOF between the projection and the real box

    Formula:
        inter = max(0, min(x2, x4) - max(x1, x3)) * max(0, min(y2, y4) - max(y1, y3))
        area1 = (x2 - x1) * (y2 - y1), area2 = (x4 - x3) * (y4 - y3)
        iou: y = inter / (area1 + area2 - inter + eps)
        iof: y = inter / (area2 + eps)

    Args:
        bboxes: Prediction box [N, 4], each row is (x1, y1, x2, y2)
        gtboxes: Real box [M, 4], each row is (x3, y3, x4, y4); when aligned to True, the shape is [N, 4]
        mode: "iou" or "iof"
        eps: Denominator protection item
        aligned: When True is calculated by line-to-line, output [N, 1]; otherwise output [N, M]

    Returns:
        IoU / IOF result, Shape is [N, M] (or [N, 1] at signed)
    """
    if aligned:
        b1 = bboxes
        b2 = gtboxes
    else:
        b1 = bboxes.unsqueeze(1)            # [N, 1, 4]
        b2 = gtboxes.unsqueeze(0)           # [1, M, 4]

    area1 = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
    area2 = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])

    inter_w = torch.clamp(torch.min(b1[..., 2], b2[..., 2]) - torch.max(b1[..., 0], b2[..., 0]), min=0.0)
    inter_h = torch.clamp(torch.min(b1[..., 3], b2[..., 3]) - torch.max(b1[..., 1], b2[..., 1]), min=0.0)
    inter = inter_w * inter_h

    if mode == "iou":
        denom = area1 + area2 - inter
    elif mode == "iof":
        denom = area2                      # Foreground area taken as gtbox area
    else:
        raise ValueError(f"unsupported mode: {mode}")
    out = inter / (denom + eps)
    if aligned:
        out = out.unsqueeze(-1)             # Aligned output is [N, 1]
    return out


def get_input(
    bboxes: torch.Tensor,
    gtboxes: torch.Tensor,
    mode: str = "iou",
    eps: float = 1e-5,
    aligned: bool = False,
    **kwargs,
):
    """Sets the test input so that IoU/ IOF is well defined and can be reproduced by a real single number.

    value_range for cases.yaml cannot express the structured constraint of "boxing" and random values are generated
    x1 > x2/ y1 > y2 degradation frame (negative area). Here you can sort each box independently x-y-y-y-y-Y-Y-Y-Y-Y-Secure
    x1 < = x2, y1 < = y2, while replacing gold with candidate input, ensuring fairness.

    Returns:
        [bboxes, gtboxes] in the same order as the iou_v2 signature in the order in which it was entered.
    """

    def _normalize(boxes):
        x1 = torch.minimum(boxes[:, 0], boxes[:, 2])
        x2 = torch.maximum(boxes[:, 0], boxes[:, 2])
        y1 = torch.minimum(boxes[:, 1], boxes[:, 3])
        y2 = torch.maximum(boxes[:, 1], boxes[:, 3])
        return torch.stack([x1, y1, x2, y2], dim=1)

    return [_normalize(bboxes), _normalize(gtboxes)]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

# Full pair matching: boxes [N,4] and gtboxes [M,4] -> output [N,M]
bboxes = torch.tensor([[0.0, 0.0, 2.0, 2.0], [1.0, 1.0, 3.0, 3.0]])
gtboxes = torch.tensor([[1.0, 1.0, 2.0, 2.0], [0.0, 0.0, 3.0, 3.0]])
y = cann_bench.iou_v2(bboxes, gtboxes, mode="iou", eps=1e-5, aligned=False)
# y.shape == (2, 2)

# Row-by-row matching: aligned to True, output [N,1]
y = cann_bench.iou_v2(bboxes, bboxes, mode="iof", eps=1e-5, aligned=True)
# y.shape == (2, 1)
```
