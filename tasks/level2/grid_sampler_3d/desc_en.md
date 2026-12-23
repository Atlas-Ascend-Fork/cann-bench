# GridSampler3D Operator API

## 1. Operator Overview

Fills output based on coordinate information in the grid, achieving 3D spatial sampling

**Main Use Cases**:
- Spatial transformation and registration in 3D medical image processing
- Feature alignment and sampling in 3D object detection
- Interpolation and resampling of voxel data
- Differentiable sampling in spatial transformation networks (STN)

**Operator Characteristics**:
- Difficulty level: L2 (FusedComposite)
- Dual input, single output, input is a 5D tensor (N, C, D, H, W) and sampling grid (N, D, H, W, 3)
- Supports multiple interpolation and filling modes

## 2. Operator Definition

### Formula

$$
y = \text{grid\_sample}(x, \text{grid})
$$

Based on the normalized coordinates specified in the grid $(\theta_d, \theta_h, \theta_w) \in [-1, 1]^3$Sampling is performed from the input tensor $x$ Output is obtained $y$.

- **Bilinear mode**: Under 5D input, it actually uses trilinear interpolation, calculating the sampling value based on the weights of 8 adjacent voxels
- **Nearest mode**: Take the value of the nearest voxel
- **align_corners**: Controls the coordinate mapping method; if true, $-1$ and $1$ Map to the center of the corner pixels; if false, map to the boundary of the corner pixels

> **Does not support bicubic**: Of PyTorch `grid_sample` Supports bicubic only in 4D input, not in 5D (3D volumetric data) input `bicubic` Causes an error directly `RuntimeError: bicubic interpolation only supports 4D input`. This operator only supports `bilinear` / `nearest`.

## 3. API Specification

### Prototype

```python
cann_bench.grid_sampler_3d(Tensor x, Tensor grid, str interpolation_mode="bilinear", str padding_mode="zeros", bool align_corners=false) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensors with dimensions (N, C, D, H, W) |
| grid | Tensor | Required | Sampling grid with dimensions (N, D_out, H_out, W_out, 3) |
| interpolation_mode | str | "bilinear" | Interpolation mode ('bilinear': trilinear, 'nearest': nearest). Does not support 'bicubic' in 5D input |
| padding_mode | str | "zeros" | Fill mode ('zeros': zero filling, 'border': border filling, 'reflection': reflection filling) |
| align_corners | bool | false | Whether to align with the corners |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | (N, C, D_out, H_out, W_out) | Same as input x | Output tensor, sampling result |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |

### Constraints

- Input x must be a 5D tensor with dimensions (N, C, D, H, W)
- Grid must be a 5D tensor with dimensions (N, D_out, H_out, W_out, 3), with the last dimension being 3 representing (d, h, w) coordinates
- The batch dimension N of x and grid must be the same
- The data type of x and grid must be the same
- The coordinates in grid are usually normalized to the [-1, 1] range
- interpolation_mode can be 'bilinear' or 'nearest' (does not support 'bicubic', limited in 5D input with PyTorch)
- padding_mode can be set to 'zeros', 'border', or 'reflection'.
- Special value behavior (compared with golden/)`torch.nn.functional.grid_sample` Consistency: The NaN /±Inf values in the input are interpolated and weighted before being propagated according to the IEEE. When the grid coordinates contain NaN /±Inf, they participate in the coordinate denormalization and boundary detection according to the IEEE. The result is determined based on the golden value. The comparison is performed by checking if NaN == NaN, with Inf values matching if they have the same sign.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `N` (batch) | 1 ~ 32 | cases.csv covers 2 to 5. The batch dimension N must match between x and grid. |
| `C`(Input channels) | 1 ~ 512 | cases.csv measured for 7 to 256 |
| `D`(Input depth) | 1 ~ 256 | cases.csv measured for 8 to 64 |
| `H`(Input height) | 1 ~ 256 | cases.csv measured for 8 to 127 |
| `W`(Input width) | 1 ~ 4096 | cases.csv measured for 8 to 4001 |
| `D_out`, `H_out`, `W_out`(Grid space) | 1 ~ 256 | cases.csv measured for 7 to 127 |
| `grid.shape[-1]` | = 3 | The last dimension is fixed to 3, representing normalized coordinates of (d, h, w). |
| `interpolation_mode` | `bilinear` / `nearest` | cases.csv covers both modes. PyTorch does not support `bicubic` for 5D inputs. |
| `padding_mode` | `zeros` / `border` / `reflection` | cases.csv covers all cases. |
| `align_corners` | `true` / `false` | cases.csv covers all cases. |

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
PyTorch golden reference implementation of GridSampler3D.

Fill the output based on the coordinate information in the grid
Formula: y = grid_sample(x, grid)
"""
def grid_sampler_3d(
    x: torch.Tensor, grid: torch.Tensor, interpolation_mode: str = 'bilinear', padding_mode: str = 'zeros', align_corners: bool = False
) -> torch.Tensor:
    """
    Fill the output based on the coordinate information in the grid

    Formula: y = grid_sample(x, grid)

    Args:
        x: Input tensor
        grid: Sampling grid
        interpolation_mode: Interpolation mode ('bilinear': trilinear interpolation for 5D inputs; 'nearest': nearest neighbor). PyTorch does not support 'bicubic' for 5D inputs.
        padding_mode: Filling mode ('zeros': zero filling, 'border': border filling, 'reflection': reflection filling)
        align_corners: Whether to align with corner points

    Returns:
        Output tensor, sampling results
    """

    return torch.nn.functional.grid_sample(
        x, grid, mode=interpolation_mode, padding_mode=padding_mode, align_corners=align_corners
    )
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(2, 32, 16, 64, 64, dtype=torch.float16, device="npu")
grid = torch.rand(2, 8, 8, 8, 3, dtype=torch.float16, device="npu") * 2 - 1  # Normalized to [-1, 1].
y = cann_bench.grid_sampler_3d(x, grid, interpolation_mode="bilinear", padding_mode="zeros", align_corners=True)

# Nearest interpolation + border filling.
y = cann_bench.grid_sampler_3d(x, grid, interpolation_mode="nearest", padding_mode="border", align_corners=False)
```
