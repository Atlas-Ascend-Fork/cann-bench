# BboxDecodeAndFilter Operator API

## 1. Operator Overview

`BboxDecodeAndFilter` Decodes anchor boxes and bbox deltas into prediction boxes, and outputs a mask filtered by score threshold, used to complement the model preprocessing and table feature path coverage in research benchmarks.

**Operator Characteristics**:

- Difficulty level: L3 (Vision).
- anchors/deltas: [N,4], scores: [N], outputs decoded_boxes [N,4], keep_mask [N]
- Fixed output shape for accuracy comparison

## 2. Operator Definition

```text
decoded = apply_deltas(anchors,deltas); keep_mask = scores >= score_threshold
```

## 3. API Specification

```python
cann_bench.bbox_decode_and_filter(Tensor anchors, Tensor deltas, Tensor scores, float score_threshold=0.05, float max_shape_h=1024.0, float max_shape_w=1024.0) -> (Tensor decoded_boxes, Tensor keep_mask)
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `anchors` | `[N,4]` | float16 / bfloat16 / float32 | Anchor boxes, format [x1,y1,x2,y2] |
| `deltas` | `[N,4]` | float16 / bfloat16 / float32 | Bbox deltas, format [dx,dy,dw,dh] |
| `scores` | `[N]` | float16 / bfloat16 / float32 | Candidate box score |
| `score_threshold` | Scalar | float | Retains the score threshold for candidate boxes |
| `max_shape_h` | Scalar | float | After decode, upper bound for box y coordinate clipping |
| `max_shape_w` | Scalar | float | After decode, upper bound for box x coordinate clipping |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `decoded_boxes` | `[N,4]` | Same as the main floating-point input | After decode, boxes |
| `keep_mask` | `[N]` | bool | Score filtering mask |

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


def bbox_decode_and_filter(
    anchors: torch.Tensor,
    deltas: torch.Tensor,
    scores: torch.Tensor,
    score_threshold: float = 0.05,
    max_shape_h: float = 1024.0,
    max_shape_w: float = 1024.0,
):
    if anchors.dim() != 2 or deltas.dim() != 2 or anchors.shape[1] != 4 or deltas.shape[1] != 4:
        raise ValueError("anchors and deltas must be [N,4]")
    if anchors.shape != deltas.shape or scores.shape != (anchors.shape[0],):
        raise ValueError("anchors/deltas/scores shape mismatch")
    out_dtype = anchors.dtype
    a = anchors.float()
    d = deltas.float()
    x1 = torch.minimum(a[:, 0], a[:, 2])
    y1 = torch.minimum(a[:, 1], a[:, 3])
    x2 = torch.maximum(a[:, 0], a[:, 2])
    y2 = torch.maximum(a[:, 1], a[:, 3])
    widths = torch.clamp(x2 - x1, min=1.0)
    heights = torch.clamp(y2 - y1, min=1.0)
    ctr_x = x1 + 0.5 * widths
    ctr_y = y1 + 0.5 * heights
    dx, dy = d[:, 0], d[:, 1]
    dw = torch.clamp(d[:, 2], min=-4.0, max=4.0)
    dh = torch.clamp(d[:, 3], min=-4.0, max=4.0)
    pred_ctr_x = dx * widths + ctr_x
    pred_ctr_y = dy * heights + ctr_y
    pred_w = torch.exp(dw) * widths
    pred_h = torch.exp(dh) * heights
    decoded = torch.stack((
        pred_ctr_x - 0.5 * pred_w,
        pred_ctr_y - 0.5 * pred_h,
        pred_ctr_x + 0.5 * pred_w,
        pred_ctr_y + 0.5 * pred_h,
    ), dim=1)
    max_w = max(float(max_shape_w), 1.0)
    max_h = max(float(max_shape_h), 1.0)
    decoded[:, 0::2] = decoded[:, 0::2].clamp(0.0, max_w)
    decoded[:, 1::2] = decoded[:, 1::2].clamp(0.0, max_h)
    keep_mask = scores.float() >= float(score_threshold)
    return decoded.to(out_dtype), keep_mask
```
