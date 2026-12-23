# PointsIn2DBoxesMask Operator API

## 1. Operator Overview

The PointsIn2DBoxesMask operator is used to determine whether points on a two-dimensional image plane fall within a two-dimensional detection box, outputting a boolean mask. This operator is a general geometric filtering primitive in multi-modal perception, and can be used in scenarios such as frustum construction, PointPainting point-level semantic queries, ROI pre-screening, and 2D-3D candidate association.

**Main Use Cases**:
- In frustum construction, the laser radar projection points that fall within the 2D detection box are filtered
- In PointPainting, determine whether the projection point hits the image semantic region or instance box.
- Pre-filtering of candidate points and candidate boxes before 2D/3D detection results fusion.
- Statistics of point sets within image ROI, mask construction, and associated matching.

**Operator Characteristics**:
- Difficulty level: L1 (Geometry)
- Dual input single output, with output as a bool type.
- Supports both non-batch and batch types of inputs.
- Supports four types of box inputs: single box, multiple boxes, single box per batch, multiple boxes per batch.

## 2. Operator Definition

### Formula

Given a two-dimensional point. $p=(u,v)$ And a two-dimensional box. $b=[x_1,y_1,x_2,y_2]$The formula for determining whether a point is within the box is:

$$
mask = (u \ge x_1) \land (u < x_2) \land (v \ge y_1) \land (v < y_2)
$$

When `use_image_bounds=True` When this condition is met, it is also necessary to satisfy the image boundary constraints:

$$
mask = mask \land (u \ge 0) \land (u < image\_width) \land (v \ge 0) \land (v < image\_height)
$$

### Special Cases

| Conditions | Output shape |
|------|------------|
| points_2d is (N, 2), boxes_2d is (4) | (N) |
| points_2d is (N, 2), boxes_2d is (K, 4) | (K, N) |
| points_2d is (B, N, 2), boxes_2d is (4) or (B, 4) | (B, N) |
| points_2d is (B, N, 2), boxes_2d is (B, K, 4) | (B, K, N) |

## 3. API Specification

### Prototype

```python
cann_bench.points_in_2d_boxes_mask(Tensor points_2d, Tensor boxes_2d, int image_width, int image_height, bool use_image_bounds=True) -> Tensor mask
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| points_2d | Tensor | Required | Two-dimensional point coordinates, shape is (N, 2) or (B, N, 2), with the last dimension being (u, v) |
| boxes_2d | Tensor | Required | Two-dimensional box, shape is (4), (K, 4), (B, 4) or (B, K, 4), in the format of [x1, y1, x2, y2] |
| image_width | int | Required | Image width |
| image_height | int | Required | Image height |
| use_image_bounds | bool | True | Whether it is required that the point also be within the image boundary |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| mask | (N), (K, N), (B, N) or (B, K, N) | bool | Boolean mask indicating whether the point is within the corresponding two-dimensional box |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | bool |
| float32 | bool |
| float64 | bool |
| int32 | bool |
| int64 | bool |

### Constraints

- `points_2d` The last dimension must be 2, indicating `(u, v)`
- `boxes_2d` The last dimension must be 4, indicating `[x1, y1, x2, y2]`
- The upper left boundary of the box is a closed interval, and the lower right boundary is an open interval. `x1 <= u < x2`,`y1 <= v < y2`
- When `use_image_bounds=True` When points outside the image range fall within the frame coordinates, they are still output. `False`
- When `use_image_bounds=False` When performing the comparison between points and the frame coordinates, no additional points outside the image are filtered.

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `points_2d` Number of dimensions | 2 or 3 | Non-batch: (N, 2); Batch: (B, N, 2) |
| `boxes_2d` Number of dimensions | 1, 2, or 3 | Supports single-frame, multiple-frames, batch single-frame, and batch multiple-frames |
| `N` | 1 ~ 65536 | cases.csv measured for 1 to 65536 |
| `K` | 1 ~ 64 | cases.csv measured for 1 to 64 |
| `B` | 1 ~ 4 | cases.csv measured for 1 to 4 |
| `image_width` | 1 ~ 3840 | cases.csv measured for 1 to 3840 |
| `image_height` | 1 ~ 2160 | cases.csv measured for 1 to 2160 |

## 4. Accuracy Requirements

The operator outputs a bool mask, using precise consistency verification:

```text
actual == golden
```

If all output elements match the Golden results, it is considered passed.

## 5. Standard Golden Code

```python
import torch

def points_in_2d_boxes_mask(
    points_2d: torch.Tensor,
    boxes_2d: torch.Tensor,
    image_width: int,
    image_height: int,
    use_image_bounds: bool = True,
) -> torch.Tensor:
    single_points = points_2d.dim() == 2
    if single_points:
        pts = points_2d.unsqueeze(0)
    else:
        pts = points_2d

    B = pts.shape[0]
    u = pts[..., 0]
    v = pts[..., 1]
    boxes = boxes_2d.to(device=pts.device, dtype=pts.dtype)
    single_box = boxes.dim() == 1

    if single_box:
        boxes = boxes.view(1, 1, 4).expand(B, 1, 4)
    elif boxes.dim() == 2:
        if boxes.shape[0] == B and not single_points:
            boxes = boxes.view(B, 1, 4)
            single_box = True
        else:
            boxes = boxes.unsqueeze(0).expand(B, boxes.shape[0], 4)
    elif boxes.dim() == 3:
        if boxes.shape[0] != B:
            raise ValueError("batched boxes_2d must share batch size with points_2d")
    else:
        raise ValueError("boxes_2d must have shape (4), (K,4), (B,4), or (B,K,4)")

    x1 = boxes[..., 0].unsqueeze(-1)
    y1 = boxes[..., 1].unsqueeze(-1)
    x2 = boxes[..., 2].unsqueeze(-1)
    y2 = boxes[..., 3].unsqueeze(-1)

    uu = u.unsqueeze(1)
    vv = v.unsqueeze(1)
    mask = (uu >= x1) & (uu < x2) & (vv >= y1) & (vv < y2)

    if use_image_bounds:
        in_img = (uu >= 0) & (uu < image_width) & (vv >= 0) & (vv < image_height)
        mask = mask & in_img

    if single_box:
        mask = mask.squeeze(1)
    if single_points:
        mask = mask.squeeze(0)
    return mask
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

points_2d = torch.tensor([[100.0, 80.0], [300.0, 200.0]], device="npu")
boxes_2d = torch.tensor([[50.0, 50.0, 200.0, 150.0]], device="npu")
mask = cann_bench.points_in_2d_boxes_mask(
    points_2d, boxes_2d, image_width=640, image_height=480, use_image_bounds=True
)
```
