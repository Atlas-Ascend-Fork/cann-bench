# BevPool Operator API

## 1. Operator Overview

The BEVPoolV2-style view cone feature pooling operator is a core step in view transformation in BEV perception networks, following the LSS (Lift-Splat-Shoot) paradigm. After multi-camera image features are predicted to have a per-pixel depth distribution through DepthNet, the outer product of image features and depth weights forms a view cone point cloud; BevPool aggregates (adds up) the weighted features of each view cone point into the BEV (bird's-eye view) grid they belong to, completing the transformation from a perspective of perspective to a BEV perspective.

The key optimization of BEVPoolV2 is**Pre-calculating indices**The geometric mapping from the view cone to BEV depends only on the camera's internal and external parameters. Three sets of linear indices (ranks_depth, ranks_feat, ranks_bev) can be calculated offline. During the online phase, the operator simplifies to a pure gather- multiply-scatter-add operation, eliminating the need to materialize the view cone point cloud itself.

**Main Use Cases**:
- BEVDet / BEVDet4D / BEVFusion and other multi-camera BEV for 3D object detection view transformation
- Feature construction for the camera branch in autonomous driving multi-sensor fusion using BEV
- Perception tasks that require cone-to-voxel aggregation, such as the occupancy network

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Five-input (depth, feat, three sets of int32 indices) with single-output, integrating two paths of gather, point-wise multiplication, and scatter-add
- **ranks_bev is unordered and highly repetitive**: When multiple cone points fall within the same BEV grid, there is a write conflict. The kernel needs to use atomic accumulation or a strategy of "sorting by ranks_bev + piecewise reduction" to handle this issue. This is the main challenge of this operator.
- Pure memory-intensive (only one multiplication per point), memory locality determined by indirect indexing
- Accumulating the entire fp32, converting the output back to the input's data type

## 2. Operator Definition

### Formula

Flattening depth into a one-dimensional matrix, feat into a two-dimensional row-major matrix:

$$
\text{depth}^{flat} \in \mathbb{R}^{N_{cam} \cdot D \cdot fH \cdot fW}, \qquad
\text{feat}^{flat} \in \mathbb{R}^{(N_{cam} \cdot fH \cdot fW) \times C}
$$

For each cone point $i \in [0, P)$:

$$
\text{out}^{flat}[\text{ranks\_bev}[i],\, :] \mathrel{+}= \text{depth}^{flat}[\text{ranks\_depth}[i]] \cdot \text{feat}^{flat}[\text{ranks\_feat}[i],\, :]
$$

The BEV grid not hit by any point remains in 0 format.

### Substeps of calculation

1. **Gather depth weights**:$w_i = \text{depth}^{flat}[\text{ranks\_depth}[i]]$, scalar (depth probability per point)
2. **Gather feature rows**:$v_i = \text{feat}^{flat}[\text{ranks\_feat}[i], :] \in \mathbb{R}^C$(The same feature row is referenced by D depth grid points)
3. **Point-wise multiplication of weights**:$c_i = w_i \cdot v_i$
4. **Scatter-add for aggregation**:$\text{out}^{flat}[\text{ranks\_bev}[i]] \mathrel{+}= c_i$, fp32 accumulation
5. **Output**: Reshape to [bev_h, bev_w, C] and convert back to the input dtype

### Characteristics of write conflicts and parallelization

- ranks_bev is unordered and repetitive (in real scenarios, on average, each BEV grid is hit by ten to hundreds of cone points). Naive parallelization will lead to**Write conflicts at the same address**
- Feasible strategies: (a) Atomic accumulation of AtomicAdd; (b) Pre-sorting ranks_bev + segmented reduction (the interval solution implemented by BEVPoolV2 and CUDA); (c) Bucketing by BEV grid, serializing within each bucket
- fp32 The rounding differences for different accumulation orders are extremely small; accuracy verification is performed according to the standard threshold.
- The gather of feat has D repeated usage (C-dimensional feature rows of the same pixel are referenced by all depth grid points of that pixel), and on-chip caching can significantly reduce redundant transportation.

## 3. API Specification

### Prototype

```python
bev_pool(Tensor depth, Tensor feat, Tensor ranks_depth, Tensor ranks_feat, Tensor ranks_bev, int bev_h, int bev_w) -> Tensor bev_feat
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| depth | Tensor | Yes | float16/float32 | [N_cam, D, fH, fW] | Cone depth distribution prediction (DepthNet softmax output, value [0, 1]) |
| feat | Tensor | Yes | Consistent with depth | [N_cam, fH, fW, C] | Camera image features (channel-last) |
| ranks_depth | Tensor | Yes | int32 | [P] | Linear index after flattening depth, value [0, N_cam · D · fH · fW − 1] |
| ranks_feat | Tensor | Yes | int32 | [P] | The flattened feat is [N_cam · fH · fW, C], and the row index is [0, N_cam · fH · fW − 1] |
| ranks_bev | Tensor | Yes | int32 | [P] | BEV grid linear index, value [0, bev_h · bev_w − 1], can be repeated in disorder |
| bev_h | int | Yes | - | Scalar | BEV grid height |
| bev_w | int | Yes | - | Scalar | BEV grid width |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| bev_feat | Consistent with depth/feat | [bev_h, bev_w, C] | BEV grid feature, grid not hit is 0 |

### Data Types

| depth/feat dtype | ranks dtype | Output dtype | Internal accumulation |
|------------------|------------|-----------|---------|
| float16 | int32 | float16 | fp32 |
| float32 | int32 | float32 | fp32 |

### Constraints

- The dtype of depth and feat must be the same, and the first dimension (N_cam) must be the same; the fH and fW of feat must be consistent with the last two dimensions of depth
- The lengths of ranks_depth, ranks_feat, and ranks_bev must be the same (all P), with the dtype fixed at int32
- The values of the three sets of indices must fall within their respective valid ranges (the evaluation framework generates them independently according to value_range, and out-of-range values are excluded by value_range):
  - ranks_depth ∈ [0, N_cam·D·fH·fW − 1]
  - ranks_feat ∈ [0, N_cam·fH·fW − 1]
  - ranks_bev ∈ [0, bev_h·bev_w − 1]
- There are no sorting or corresponding relationship constraints between the three sets of indices: ranks_bev is unordered and can be repeated, and the kernel must correctly handle concurrent accumulation of the same BEV grid (atomic addition or sorted aggregation)
- The accumulation must be performed at the fp32 accuracy level, and the final result is converted back to the input dtype; the BEV grid that does not hit the target outputs 0.
- In real-world deployments, the ranks are pre-computed offline by the camera geometry (including view cone point filtering, P ≤ N_cam ·D· fH · fW); this operator treats them as any valid index input.

### Supported Scope

| Dimension / Parameter | Supported values: | Remarks |
|---|---|---|
| `N_cam`(Number of cameras) | 6 | nuScenes panoramic configuration |
| `D`(Number of depth grid points) | {59, 118} | BEVDet - R50 (1 ~60m step size, 1m interval) / BEVFusion high-resolution configuration |
| `fH × fW`(Feature map) | 16×44 / 32×88 | The input resolution is 256 × 704 / 512 × 1408, downsampled by 16 times |
| `C`(Feature channels) | {64, 80, 128} | Covers all three types of cases.csv |
| `P`(Number of view cone points) | 50000 ~ 1993728 | On a similar scale to N_cam ·D· fH · fW (approximately 40% ~ 100% after geometric filtering) |
| `bev_h × bev_w` | 128×128 / 256×256 | Perception range: 51.2m, grid 0.8m / 0.4m (or 102.4m, 0.4m) |
| `depth` Value range. | [0, 1] | Softmax depth probability |
| `feat` Value range. | Typical [-1, 1] | |
| dtype | float16 / float32 | Both cases.csv types are covered. |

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


def _bev_pool_core(depth, feat, ranks_depth, ranks_feat, ranks_bev, bev_h, bev_w, compute_dtype):
    """Core computation: Execute gather- multiply-scatter-add with compute_dtype accuracy"""
    C = feat.shape[-1]
    depth_flat = depth.reshape(-1).to(compute_dtype)               # [N_cam*D*fH*fW]
    feat_flat = feat.reshape(-1, C).to(compute_dtype)              # [N_cam*fH*fW, C]

    # Gather: Depth weights [P] and feature rows [P, C]
    w = depth_flat[ranks_depth.long()]                             # [P]
    v = feat_flat[ranks_feat.long()]                               # [P, C]
    contrib = w.unsqueeze(-1) * v                                  # [P, C]

    # Scatter-add: Add to the BEV grid according to ranks_bev
    bev = torch.zeros(bev_h * bev_w, C, dtype=compute_dtype, device=feat.device)
    bev.index_add_(0, ranks_bev.long(), contrib)
    return bev.reshape(bev_h, bev_w, C)


def bev_pool(
    depth: torch.Tensor,
    feat: torch.Tensor,
    ranks_depth: torch.Tensor,
    ranks_feat: torch.Tensor,
    ranks_bev: torch.Tensor,
    bev_h: int,
    bev_w: int,
) -> torch.Tensor:
    """
    Pooling of cone features in BEVPoolV2 style (plain golden = bench: accumulate with fp32)

    Args:
        depth: Prediction of cone depth distribution for [N_cam, D, fH, fW], float16 / float32
        feat: Camera image features of [N_cam, fH, fW, C] (channel-last), dtype consistent with depth
        ranks_depth: Linear index of depth flattened by [P] (int32), value taken as [0, N_cam*D*fH*fW - 1]
        ranks_feat: Row index of features flattened to [N_cam*fH*fW, C] by [P] (int32), value taken as [0, N_cam*fH*fW - 1]
        ranks_bev: Grid linear index of [P] and BEV (int32), value taken as [0, bev_h*bev_w - 1], unordered and repeatable
        bev_h: Grid height of BEV
        bev_w: Grid width of BEV

    Returns:
        bev_feat: Grid features of [bev_h, bev_w, C] and BEV, dtype consistent with input
    """
    bev = _bev_pool_core(depth, feat, ranks_depth, ranks_feat, ranks_bev, bev_h, bev_w, torch.float32)
    return bev.to(feat.dtype)


def bev_pool_oracle(
    depth: torch.Tensor,
    feat: torch.Tensor,
    ranks_depth: torch.Tensor,
    ranks_feat: torch.Tensor,
    ranks_bev: torch.Tensor,
    bev_h: int,
    bev_w: int,
) -> torch.Tensor:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _bev_pool_core(depth, feat, ranks_depth, ranks_feat, ranks_bev, bev_h, bev_w, feat.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

N_cam, D, fH, fW, C = 6, 59, 16, 44, 64   # BEVDet - R50 configuration
bev_h, bev_w = 128, 128
P = 200000

depth = torch.rand(N_cam, D, fH, fW, dtype=torch.float16, device="npu")
feat = torch.randn(N_cam, fH, fW, C, dtype=torch.float16, device="npu")
ranks_depth = torch.randint(0, N_cam * D * fH * fW, (P,), dtype=torch.int32, device="npu")
ranks_feat = torch.randint(0, N_cam * fH * fW, (P,), dtype=torch.int32, device="npu")
ranks_bev = torch.randint(0, bev_h * bev_w, (P,), dtype=torch.int32, device="npu")

bev_feat = bev_pool(depth, feat, ranks_depth, ranks_feat, ranks_bev, bev_h, bev_w)
# bev_feat.shape: [bev_h, bev_w, C]
```
