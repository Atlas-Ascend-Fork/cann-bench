# NMS Operator API

## 1. Operator Overview

Perform Non-Maximum Suppression on candidate boxes, filtering overlapping boxes based on confidence scores and IoU thresholds

**Main Use Cases**:
- Post-processing for object detection models (such as YOLO, Faster R- CNN) to remove duplicates
- Screening of candidate regions in instance segmentation
- Scenarios where overlapping detection boxes need to be eliminated, such as face detection

**Operator Characteristics**:
- Difficulty level: L3 (SortSelect)
- Dual-input, single-output method: sort by confidence and iteratively filter overlapping boxes based on IoU thresholds, outputing the indices of retained boxes

## 2. Operator Definition

### Formula

$$
\text{keep\_indices} = \text{NMS}(\text{boxes}, \text{scores}, \text{iou\_threshold})
$$

### Processing flow

1. Sort candidate boxes from highest to lowest scores
2. Add the box with the highest score to the retained list
3. Calculate the IoU (intersection over union) between this box and all remaining boxes.
4. Remove overlapping boxes where IoU is greater than. `iou_threshold` overlapping boxes
5. Repeat steps 2 - 4 until all boxes have been processed

Where IoU is defined as:

$$
\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

## 3. API Specification

### Prototype

```python
cann_bench.nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor keep_indices
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| boxes | Tensor | Required | Input candidate boxes in the format of [x1, y1, x2, y2], with a shape of [N, 4]. |
| scores | Tensor | Required | Confidence scores for each candidate box, in the format of [N]. |
| iou_threshold | float | Required | IoU threshold used to filter out overlapping boxes. |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| keep_indices | [M] | int64 | Indexes of boxes retained after NMS, with M <= N. |

### Data Types

| Input dtype: boxes. | Input dtype: scores. | Output dtype |
|-------------------|-------------------|-----------|
| float32 | float32 | int64 |

### Constraints

- `boxes` The shape must be [N, 4], with each row being in [x1, y1, x2, y2] format.
- `boxes` Coordinates must be finite float32 values; pre-processing ensures x1 < x2, y1 < y2
- `scores` shape must be [N], and N must be consistent with the first dimension of boxes; all scores must be finite values and within [0, 1]
- `iou_threshold` The value range is (0, 1); the smaller the value, the stricter the filtering.
- Output `keep_indices` It is a 1D int64 tensor, with length M depending on the number of boxes retained after filtering.
- The output indexes are sorted by confidence level from high to low.
- Tie-breaking behavior: Multiple candidate boxes `scores` Sorting and maintaining order when equal**Not defined**(Sorting is not stable, golden results may differ from any valid implementation); Scoring cases are guaranteed `scores` No two are equal

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `boxes` shape | `[N, 4]`, N ∈ [1, 8192] | cases.csv is measured as N ∈ [511, 4096], including aligned cases (1024/4096) and non-aligned cases (1009/3001/4001). |
| `scores` shape | `[N]`It matches the first dimension of boxes. | cases.csv is measured as N ∈ [511, 4096]. |
| `boxes` dtype | float32 | cases.csv is measured as only float32. |
| `scores` dtype | float32 | cases.csv is measured as only float32. |
| `boxes` value | float32 has a limited value range. | cases.csv measured at [-1000000, 1000000], covering large finite ranges and small ranges close to zero, excluding NaN / Inf |
| `scores` value | [0, 1] | cases.csv is measured as [0, 1] (confidence semantics). |
| `iou_threshold` | (0, 1) | cases.csv is measured as 0.05 to 0.9, covering strict and loose thresholds. |
| Output `keep_indices` | `[M]`, M ≤ N, int64 | The length is determined by the filtering result, sorted by scores from high to low. |

Constraints:`scores.shape[0]` Must be equal to `boxes.shape[0]`;`iou_threshold` Must strictly fall within the open interval (0, 1).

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
PyTorch golden reference implementation of NMS.

Performs a non-extreme inhibition on the candidate box (non-Maximum Supplement)
Formula: keep_indices = nms(boxes, scores, iou_threshold)
"""
def nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float
) -> torch.Tensor:
    """
    Perform non-maximal suppression on candidate boxes

    Formula: keep_indices = nms(boxes, scores, iou_threshold)

    Args:
        boxes: Input candidate boxes, in the format of [x1, y1, x2, y2], with shape of [N, 4]
        scores: Confidence score for each candidate box, with shape of [N]
        iou_threshold: Threshold for IoU, used to filter overlapping boxes

    Returns:
        keep_indices: Box indices retained after NMS, with shape of [M]
    """

    # Ensure the input format is correct.
    assert boxes.dim() == 2 and boxes.shape[1] == 4, "boxes shape must be [N, 4]"
    assert scores.dim() == 1 and scores.shape[0] == boxes.shape[0], "scores shape must be [N]"

    # Pure PyTorch NMS (no torchvision, to dodge ABI issues).
    #
    # Greedy NMS is sequential, but the original element-by-element loop did a
    # `.item()` + `nonzero` every step — each forces a device->host sync, so on NPU
    # it serialises ~2N stream syncs and the op runs for tens of minutes (golden-
    # candidate ST timed out at 1801s). Split the work instead: compute the full IoU
    # matrix in ONE vectorised pass (stays on the input device — NPU when this runs
    # as a candidate), then do the inherently-sequential greedy pick on CPU after a
    # SINGLE device->host copy. Keep set is bit-identical to the per-element loop.
    n = scores.shape[0]
    dev = boxes.device
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    # Pairwise IoU[i, j] — the heavy arithmetic, vectorised on `dev`.
    x1 = torch.maximum(boxes[:, None, 0], boxes[None, :, 0])
    y1 = torch.maximum(boxes[:, None, 1], boxes[None, :, 1])
    x2 = torch.minimum(boxes[:, None, 2], boxes[None, :, 2])
    y2 = torch.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    iou = inter / (areas[:, None] + areas[None, :] - inter + 1e-6)

    _, order = scores.sort(descending=True)

    # Greedy selection on CPU: one sync (the .cpu() copies), then none.
    iou_cpu = iou.cpu()
    order_cpu = order.cpu()
    suppressed = torch.zeros(n, dtype=torch.bool)
    keep = []
    for idx_t in order_cpu:
        idx = int(idx_t)
        if suppressed[idx]:
            continue
        keep.append(idx)
        # Original loop keeps survivors with iou <= thr, so suppress the rest.
        # Use ~(iou <= thr) (not iou > thr) so nan/inf IoU suppress, matching it.
        # No explicit self-mark needed: each idx is visited once (order is a
        # permutation), so suppressed[idx] is never read after this point.
        suppressed |= ~(iou_cpu[idx] <= iou_threshold)

    return torch.tensor(keep, dtype=torch.long, device=dev)


def get_input(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float = 0.5,
    **kwargs,
):
    """Sets the test input so that NMS is well defined and can be reproduced by a real single number (replaces gold and candidate input, fair).

    Two rules:
    1. ** Legitimate Box**: cases.csv against boxes [x1,y1,x2,y2] takes value with the same value_range** independent**,
       So about half of the box x1 > x2/ y1 > y2 - Degraded (negative area) box. Golden 's IoU is specific in negative area
       Behavior,** any real NMS Single count (%1) npu_nms_v4 ** The baseline can only be respelled with a torch
       Golden. This brings each box together to x1 < x2, y1 < y2 so that NMS is well defined, and the real single number is compatible with Golden.
    2. ** Go to the parallel fraction**: keep the order is uncertain when the fraction is in the same order (tie-break is unstable between gold and candidate).
       A constant fraction or a limited precision random value may be paralleled, with the fraction being replaced by a deterministic series only when it exists.

    kernel_eval uses input name +attrs as keyword to call this function and to return value (signed by gold)
    Tensor Order) replaces gold with candidate input, so it is more equitable.

    Returns:
        [boxes, scores], in the order of nms signed (boxes, scores).
    """
    # 1) Valid boxes: Sort by box x pairs, y pairs, and ensure strict positive width and height with dtype epsilon.
    x1 = torch.minimum(boxes[:, 0], boxes[:, 2])
    x2 = torch.maximum(boxes[:, 0], boxes[:, 2])
    y1 = torch.minimum(boxes[:, 1], boxes[:, 3])
    y2 = torch.maximum(boxes[:, 1], boxes[:, 3])
    eps = torch.finfo(boxes.dtype).eps
    x2 = torch.maximum(x2, x1 + eps * torch.maximum(x1.abs(), torch.ones_like(x1)))
    y2 = torch.maximum(y2, y1 + eps * torch.maximum(y1.abs(), torch.ones_like(y1)))
    boxes = torch.stack([x1, y1, x2, y2], dim=1)

    # 2) Remove tie-breaking scores (only when there are ties).
    n = int(scores.shape[0])
    if n > 1 and int(scores.reshape(-1).unique().numel()) < n:
        g = torch.Generator().manual_seed(0)  # Deterministic, reproducible across evaluations
        ranks = (torch.randperm(n, generator=g) + 1).to(torch.float32) / float(n)
        scores = ranks.reshape(scores.shape).to(dtype=scores.dtype, device=scores.device)
    return [boxes, scores]
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

coords = torch.rand(1000, 4, dtype=torch.float32, device="npu") * 100
top_left = torch.minimum(coords[:, :2], coords[:, 2:])
bottom_right = torch.maximum(coords[:, :2], coords[:, 2:]) + 1e-3
boxes = torch.cat([top_left, bottom_right], dim=1)
scores = torch.rand(1000, dtype=torch.float32, device="npu")
keep = cann_bench.nms(boxes, scores, iou_threshold=0.5)

# Lower threshold for IoU (more stringent filtering).
keep = cann_bench.nms(boxes, scores, iou_threshold=0.3)
```
