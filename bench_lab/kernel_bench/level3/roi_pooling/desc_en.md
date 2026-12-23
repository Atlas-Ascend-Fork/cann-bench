# ROIPooling Operator API

## 1. Operator Overview

Apply maximum pooling to the input feature map according to ROI.

**Main Use Cases**:
- In object detection, perform feature extraction on candidate regions with fixed dimensions.
- Fast R-CNN, Faster R-CNN and other detection frameworks use ROI for feature pooling.
- Map regions of different sizes to a unified feature representation.

**Operator Characteristics**:
- Difficulty level: L3 (Reduction)
- Dual-input (feature map x and ROI box ROIs), single-output. Apply maximum pooling to each ROI region.

## 2. Operator Definition

### Formula

$$
y = \text{roi\_pool}(x, rois, \text{output\_size})
$$

For each ROI, map it to the region on the input feature map using spatial_scale. Then divide the region into pooled_h x pooled_w bins, and take the maximum value within each bin to obtain a fixed-size output.

## 3. API Specification

### Prototype

```python
cann_bench.roi_pooling(Tensor x, Tensor rois, int pooled_h, int pooled_w, float spatial_scale) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input feature map, shape is [N, C, H, W] |
| rois | Tensor | Required | ROI box, with a shape of [num_rois, 5]. |
| pooled_h | int | Required | Height after pooling. |
| pooled_w | int | Required | Width after pooling. |
| spatial_scale | float | Required | Spatial scaling factor (used to map ROI coordinates to input feature map size). |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [num_rois, C, pooled_h, pooled_w] | Same as input x | Output tensor, the result of ROI pooling. |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float32 | float32 |
| float16 | float16 |

### Constraints

- The shape of the input feature map x is [N, C, H, W], which is a four-dimensional format including batch, channel, height, and width
- The shape of ROI box ROIs is [num_rois, 5], with each row in the format of [batch_index, x1, y1, x2, y2].
- The dtype of x and ROIs must be consistent.
- pooled_h and pooled_w must be positive integers
- spatial_scale is used to map ROI coordinates from the original image scale to the feature map scale

## 4. Accuracy Requirements

Compare the calculated results with the PyTorch Golden implementation element by element, and ensure that the following error thresholds are met:

| Data Types | Verification method. | rtol | atol |
|---------|---------|------|------|
| float16 | Relative error | 1e-3 | 1e-3 |
| float32 | Relative error | 1e-4 | 1e-4 |

**Comparison formula**:

$$
|output - golden| \leq atol + rtol \times |golden|
$$

## 5. Standard Golden Code

```python
import torch

def roi_pooling(
    x: torch.Tensor, rois: torch.Tensor, pooled_h: int, pooled_w: int,
    spatial_scale: float = 1.0
) -> torch.Tensor:
    """
    Apply maximum pooling to the input feature map using ROI.

    Formula: y = roi_pool(x, rois, output_size)

    Args:
        x: Input feature map [N, C, H, W]
        rois: ROI frame [K, 5] (batch_idx, x1, y1, x2, y2)
        pooled_h: Height after pooling
        pooled_w: Width after pooling
        spatial_scale: Spatial scaling factor

    Returns:
        Output tensor [K, C, pooled_h, pooled_w]
    """

    num_rois = rois.shape[0]
    channels = x.shape[1]

    output = torch.zeros(
        (num_rois, channels, pooled_h, pooled_w),
        dtype=x.dtype, device=x.device
    )

    for i in range(num_rois):
        roi = rois[i]
        batch_idx = int(roi[0])
        x1, y1, x2, y2 = roi[1:].tolist()

        x1 *= spatial_scale
        y1 *= spatial_scale
        x2 *= spatial_scale
        y2 *= spatial_scale

        roi_width = max(x2 - x1, 0.0)
        roi_height = max(y2 - y1, 0.0)

        bin_size_h = roi_height / pooled_h
        bin_size_w = roi_width / pooled_w

        roi_data = x[batch_idx:batch_idx + 1]

        for ph in range(pooled_h):
            for pw in range(pooled_w):
                y_start = int(y1 + ph * bin_size_h)
                x_start = int(x1 + pw * bin_size_w)
                y_end = int(y1 + (ph + 1) * bin_size_h)
                x_end = int(x1 + (pw + 1) * bin_size_w)

                y_start = max(y_start, 0)
                x_start = max(x_start, 0)
                y_end = min(y_end, roi_data.shape[2])
                x_end = min(x_end, roi_data.shape[3])

                if y_end > y_start and x_end > x_start:
                    output[i, :, ph, pw] = roi_data[:, :, y_start:y_end, x_start:x_end].max(dim=2)[0].max(dim=2)[0]

    return output
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(2, 256, 64, 64, dtype=torch.float32, device="npu")
rois = torch.tensor([[0, 10.0, 10.0, 50.0, 50.0], [1, 20.0, 20.0, 60.0, 60.0]], dtype=torch.float32, device="npu")
y = cann_bench.roi_pooling(x, rois, 7, 7, 0.0625)
```

### Performance baseline reference

Based on cases.yaml, with 20 test cases, all baseline_perf_us values are None. Baseline performance has not been measured yet. Test cases cover different feature map sizes (32x32 to 128x128), different output sizes (1x1 to 14x14), different spatial_scale types (0.015625 to 1.0), as well as float16, float32, and other data types.

### Related operators

- **ROIAlign**Similar to ROIPooling, but uses bilinear interpolation instead of quantized coordinates, offering higher precision.
- **Conv2D**Two-dimensional convolution operator, often used in feature extraction networks in conjunction with ROIPooling
- **NMS**: Non-maximum suppression operator, used in the target detection pipeline in conjunction with ROIPooling
