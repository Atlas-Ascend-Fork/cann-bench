# PointsToImage Operator API

## 1. Operator Overview

The PointsToImage operator projects three-dimensional points onto a two-dimensional image plane, outputting corresponding pixel coordinates. This operator is a fundamental geometric primitive in camera-lidar multimodal fusion, applicable to point cloud projection, voxel center projection, 3D detection frame corner projection, BEV grid projection, and preprocessing before frustum construction.

**Main Use Cases**:
- Projecting LiDAR points onto the image plane is used for image semantic queries and PointPainting.
- Projecting 3D box corners onto the image plane is used for 2D/3D candidate matching.
- Projecting voxel centers or BEV grid centers from the camera perspective.
- Constructing frustums, image ROI point sets, and cross-modal geometric relationships.

**Operator Characteristics**:
- Difficulty level: L1 (Geometry)
- Dual input, single output. The output shape matches the prefix dimension of the input point set, with the last dimension changing from 3 to 2.
- Supports single projection matrices. `(3, 4)` And batch projection matrices. `(B, 3, 4)`
- Supports any point set prefix dimension, for example: `(N, 3)`,`(B, N, 3)`,`(B, K, N, 3)`

## 2. Operator Definition

### Formula

Given three-dimensional points $p=(x,y,z)$ And projection matrices $P \in R^{3 \times 4}$First, construct homogeneous coordinates:

$$
p_h = [x, y, z, 1]^T
$$

Then, perform projection:

$$
[x_i, y_i, z_i]^T = P \cdot p_h
$$

The final pixel coordinates are:

$$
u = \frac{x_i}{max(z_i, eps)}, \quad v = \frac{y_i}{max(z_i, eps)}
$$

### Special Cases

| Conditions | Output shape |
|------|------------|
| points_3d is `(N, 3)`proj_matrix is `(3, 4)` | `(N, 2)` |
| points_3d is `(B, N, 3)`proj_matrix is `(3, 4)` | `(B, N, 2)` |
| points_3d is `(B, N, 3)`proj_matrix is `(B, 3, 4)` | `(B, N, 2)` |
| points_3d is `(B, K, N, 3)`proj_matrix is `(B, 3, 4)` | `(B, K, N, 2)` |

## 3. API Specification

### Prototype

```python
cann_bench.points_to_image(Tensor points_3d, Tensor proj_matrix, float eps=1e-6) -> Tensor pixel_coords
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| points_3d | Tensor | Required | Three-dimensional point coordinates, with shape `(..., 3)`And the last dimension is `(x, y, z)` |
| proj_matrix | Tensor | Required | Camera projection matrix, with shape `(3, 4)` or `(B, 3, 4)` |
| eps | float | 1e-6 | Depth denominator minimum value, used to avoid division by zero |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| pixel_coords | `(..., 2)` | and `points_3d` same | Two-dimensional pixel coordinates, with the last dimension being `(u, v)` |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| float64 | float64 |

### Constraints

- `points_3d` The last dimension must be 3, indicating `(x, y, z)`
- `proj_matrix` Must be `(3, 4)` or `(B, 3, 4)`
- When `proj_matrix` In batch format,`points_3d` The 0 dimension must be consistent with `proj_matrix` The batch dimension is the same
- `proj_matrix` It will be transferred to `points_3d` and participate in the calculation after being converted to device and dtype
- The output does not perform image boundary cropping, and does not check whether a point is within the image

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `points_3d` Number of dimensions | 2 ~ 4 | cases.csv measured `(N,3)`,`(B,N,3)`,`(B,K,N,3)` |
| Number of points | 1 ~ 65536 | Total number of points measured for cases.csv from 1 to 65536 |
| `B` | 1 ~ 8 | Batch projection matrix measurement results: 1 ~ 8 |
| `K` | 1 ~ 16 | Measurement of prefix dimension for high-dimensional point sets: 1 ~ 16 |
| `eps` | 1e-8 ~ 1e-3 | Measured results for cases.csv in 1e-8, 1e-6, 1e-4, and 1e-3 |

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

| Data Types | FLOAT16 | FLOAT32 | FLOAT64 |
|----------|---------|---------|---------|
| **Pass Threshold** | 2^-10 | 2^-13 | 2^-20 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

## 5. Standard Golden Code

fp16 is refined to fp32 during input, and the result is returned to fp16 for output

```python
import torch

def points_to_image(
    points_3d: torch.Tensor,
    proj_matrix: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    orig_shape = points_3d.shape[:-1]
    device = points_3d.device
    input_dtype = points_3d.dtype

    if input_dtype == torch.float16:
        compute_dtype = torch.float32
    else:
        compute_dtype = input_dtype

    points_compute = points_3d.to(compute_dtype)
    P = proj_matrix.to(device=device, dtype=compute_dtype)

    if P.dim() == 3:
        batch_size = P.shape[0]
        pts = points_compute.reshape(batch_size, -1, 3)
        ones = torch.ones((batch_size, pts.shape[1], 1), device=device, dtype=compute_dtype)
        pts_h = torch.cat([pts, ones], dim=-1)
        pixels_h = pts_h @ P.transpose(-1, -2)
        depth = pixels_h[..., 2:3].clamp_min(float(eps))
        pixels = pixels_h[..., :2] / depth
        pixels = pixels.reshape(orig_shape + (2,))
    else:
        pts = points_compute.reshape(-1, 3)
        ones = torch.ones((pts.shape[0], 1), device=device, dtype=compute_dtype)
        pts_h = torch.cat([pts, ones], dim=1)
        pixels_h = pts_h @ P.t()
        depth = pixels_h[:, 2:3].clamp_min(float(eps))
        pixels = pixels_h[:, :2] / depth
        pixels = pixels.reshape(orig_shape + (2,))

    if input_dtype == torch.float16:
        return pixels.to(input_dtype)
    return pixels
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

points_3d = torch.randn(4096, 3, dtype=torch.float32, device="npu")
proj_matrix = torch.randn(3, 4, dtype=torch.float32, device="npu")
pixel_coords = cann_bench.points_to_image(points_3d, proj_matrix, eps=1e-6)
```
