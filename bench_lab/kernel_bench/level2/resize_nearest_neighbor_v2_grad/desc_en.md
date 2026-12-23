# ResizeNearestNeighborV2Grad

## Operator Overview

ResizeNearestNeighborV2Grad is a backpropagation operator for ResizeNearestNeighborV2. It belongs to the Image operator category, with a difficulty level of L2. It maps gradients from the output space back to the original input space using nearest-neighbor interpolation, and then accumulates them. This method is widely used in networks that require learnable/down-sampling, such as semantic segmentation and object detection.

- Supported hardware: Ascend 950PR/950DT
This evaluation set only supports: `align_corners=false`: PyTorch of aten `upsample_nearest2d_backward` / `_upsample_nearest_exact2d_backward` The API itself is not present. `align_corners` To avoid semantic inconsistency between "golden" and the actual NPU, the evaluation set no longer specifies this term. `align_corners=true` support.

## Operator Definition

### Forward mapping review

The forward ResizeNearestNeighborV2 scales the input image from its spatial size to: `(H_in, W_in)` Each output pixel is copied from a certain input pixel: `(H_out, W_out)`Each output pixel is copied from an input pixel:

```text
scaleH = H_in / H_out
scaleW = W_in / W_out
```

By default (`align_corners=false, half_pixel_centers=false`):

```text
h_src = min(floor(h_out * scaleH), H_in - 1)
w_src = min(floor(w_out * scaleW), W_in - 1)
```

### Backpropagation

During backpropagation, the output gradient is: `grads(N, C, H_out, W_out)` Scattered back according to the nearest-neighbor mapping of the forward direction:

```text
y(N, C, h_src, w_src) += grads(N, C, h_out, w_out)
```

where `(h_src, w_src)` Calculated using the above mapping formula.

### Mapping under different attribute combinations

| half_pixel_centers | Calculation method of h_src |
|--------------------|----------------|
| false              | `min(floor(h_out * scaleH), H_in - 1)` |
| true               | `min(floor((h_out + 0.5) * scaleH), H_in - 1)` |

## API Specification

### Prototype

```python
resize_nearest_neighbor_v2_grad(Tensor grads, Tensor size, bool half_pixel_centers=false, float[] scales=[0.0, 0.0]) -> Tensor y
```

### Input

| Name | Type | Description |
|------|------|------|
| grads | float16/float32/bfloat16 | Gradient at the forward output end, 4D, either NCHW or NHWC. |
| size | int32 | Original input image size, 1D, with a length equal to 2,`[H_in, W_in]`. |

### Output

| Name | Type | Description |
|------|------|------|
| y | float16/float32/bfloat16 | Gradient at the forward input end, 4D, in the same format and data type as grads. |

### Attributes

| Name | Type | Default | Description |
|------|------|--------|------|
| half_pixel_centers | bool | false | Whether the pixel center is placed at half-pixel coordinates. |
| scales | list_float | [0.0, 0.0] | Spatial size multiplier `[scaleH, scaleW]`When it is 0, it is derived from size and grads sizes. |

## Supported Scope

- **Dimension**: Only 4D tensors are supported.
- **Data format**: NCHW (default for this evaluation set) or NHWC.
- **Data Types**: float16, float32, bfloat16.
- **Size constraints**:`H_out` and `W_out` Derived from… `grads` The last two dimensions are determined.`H_in` and `W_in` Derived from… `size` Determined.
- **Attribute constraints**: This evaluation set does not support `align_corners=true`, only based on `align_corners=false` Calculation and evaluation.

## Golden implementation

Based on the PyTorch aten API (both only correspond to `align_corners=false` nearest neighbor reverse semantics):

- `half_pixel_centers=false`: `torch.ops.aten.upsample_nearest2d_backward`
- `half_pixel_centers=true`: `torch.ops.aten._upsample_nearest_exact2d_backward`

Key points of implementation:

1. Divide `size` Converted to `[N, C, H_in, W_in]` 4D `input_size`.
2. Directly return when input and output sizes are the same `grads`.
3. Low-precision inputs (fp16 / bf16) are calculated under fp32, then cast back to the original dtype.
4. `get_input` The preprocessing function is responsible for replacing the placeholder size in cases.yaml with the actual `input_size`.
5. This implementation does not provide `align_corners` parameters; uniformly calculated based on `align_corners=false` Evaluation instructions

## Evaluation Instructions

Up-sampling (2x, 3x), down-sampling (20.5x, 4x), equal-sized cases

- Up-sampling (2x, 3x), Down-sampling (0.5x, 4x), Equal Size
- Two attributes: false/true
- `half_pixel_centers` Two attributes: false/true
- Three data types: float16, float32, bfloat16
- Boundary scenarios such as extremely small and large graphs

> Note: The original case 3 / 12 / 18 / 20 was set, `align_corners=true`but the golden calculation was actually performed according to `align_corners=false` Calculation: To avoid semantic conflicts with the document/NPU, they have been renamed as follows `align_corners=false`and removed from proto/desc. `align_corners` Attribute declaration.

Performance baseline passed. `torch.ops.aten.upsample_nearest2d_backward` / `_upsample_nearest_exact2d_backward` Obtained through actual testing on NPU.
