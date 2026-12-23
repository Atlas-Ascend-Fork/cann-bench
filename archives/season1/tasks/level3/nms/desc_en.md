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
- `scores` The shape must be [N], and N must match the first dimension of boxes.
- `iou_threshold` The value range is (0, 1); the smaller the value, the stricter the filtering.
- Output `keep_indices` It is a 1D int64 tensor, with length M depending on the number of boxes retained after filtering.
- The output indexes are sorted by confidence level from high to low.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `boxes` shape | `[N, 4]`, N ∈ [1, 8192] | cases.csv is measured as N ∈ [511, 4096], including aligned cases (1024/4096) and non-aligned cases (1009/3001/4001). |
| `scores` shape | `[N]`It matches the first dimension of boxes. | cases.csv is measured as N ∈ [511, 4096]. |
| `boxes` dtype | float32 | cases.csv is measured as only float32. |
| `scores` dtype | float32 | cases.csv is measured as only float32. |
| `boxes` value | float32 has a limited value range. | cases.csv is measured as [-65504, 65504], including special values such as float16 boundaries, ±inf, nan, or all zeros. |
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

    # A pure implementation of PyTorch for NMS, to avoid compatibility issues with torchvision ABI
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    _, order = scores.sort(descending=True)

    keep = []
    while order.numel() > 0:
        if order.numel() == 0:
            break
        i = order[0].item()
        keep.append(i)

        if order.numel() == 1:
            order = order.new_empty(0)
            break

        xx1 = boxes[order[1:], 0].clamp(min=boxes[i, 0])
        yy1 = boxes[order[1:], 1].clamp(min=boxes[i, 1])
        xx2 = boxes[order[1:], 2].clamp(max=boxes[i, 2])
        yy2 = boxes[order[1:], 3].clamp(max=boxes[i, 3])

        w = (xx2 - xx1).clamp(min=0)
        h = (yy2 - yy1).clamp(min=0)
        inter = w * h

        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = (iou <= iou_threshold).nonzero(as_tuple=False).squeeze(1)

        order = order[inds + 1]

    return torch.tensor(keep, dtype=torch.long, device=boxes.device)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

boxes = torch.rand(1000, 4, dtype=torch.float32, device="npu") * 100
scores = torch.rand(1000, dtype=torch.float32, device="npu")
keep = cann_bench.nms(boxes, scores, iou_threshold=0.5)

# Lower threshold for IoU (more stringent filtering).
keep = cann_bench.nms(boxes, scores, iou_threshold=0.3)
```
