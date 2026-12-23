# ResizeBilinear Operator API

## 1. Operator Overview

Use bilinear interpolation to adjust image size

**Main Use Cases**:
- Scaling and resolution adjustment in image preprocessing
- Up sampling operation in the feature pyramid network (FPN)
- Restoring the feature map to the original resolution in semantic segmentation
- Alignment of features of different scales in object detection

**Operator Characteristics**:
- Difficulty level: L2 (FusedComposite)
- Single input single output, input is a 4D tensor (N, C, H, W), output spatial dimensions are specified by output_size or scale_factor

## 2. Operator Definition

### Formula

$$
y = \text{resize\_bilinear}(x, \text{size})
$$

Perform bilinear interpolation scaling on the spatial dimensions of the input tensor (H, W). For the output position $(i, j)$, Based on its mapping coordinates in the input space $(h, w)$, Use the weighted average of the values of the nearest 4 pixels around it:

$$
y(i, j) = (1-\alpha)(1-\beta) \cdot x(\lfloor h \rfloor, \lfloor w \rfloor) + \alpha(1-\beta) \cdot x(\lceil h \rceil, \lfloor w \rfloor) + (1-\alpha)\beta \cdot x(\lfloor h \rfloor, \lceil w \rceil) + \alpha\beta \cdot x(\lceil h \rceil, \lceil w \rceil)
$$

where $\alpha = h - \lfloor h \rfloor$,$\beta = w - \lfloor w \rfloor$.

- **align_corners=true**: The corner pixels of the input and output are aligned.$H_{out}>1$ When the coordinates are mapped to $h = i \times \frac{H_{in}-1}{H_{out}-1}$;$H_{out}=1$ Take when $h=0$.
- **align_corners=false**: Use `output_size` When the coordinates are mapped to $h = (i + 0.5) \times \frac{H_{in}}{H_{out}} - 0.5$; Use `scale_factor` When, take $h = (i + 0.5) / \text{scale\_height} - 0.5$. Golden is not enabled `recompute_scale_factor`, Do not recalculate the scaling factor using the rounded output size.

Width coordinates $w$ Calculated according to the same rules. Interpolation uses edge values for filling: Sampled positions outside the input boundary take the corresponding edge pixels; Similarly, $h$,$w$ can be limited to $[0,H_{in}-1]$,$[0,W_{in}-1]$first, and then substituted into the above bilinear weight formula. See [PyTorch interpolation parameter description](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html).

## 3. API Specification

### Prototype

```python
cann_bench.resize_bilinear(Tensor x, int[]? output_size=None, bool align_corners=false, float[]? scale_factor=None) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensor, with shape (N, C, H, W) |
| output_size | int[] | None | Output size [output_height, output_width], choose either scale_factor |
| align_corners | bool | false | Whether to align with the corners |
| scale_factor | float[] | None | Scaling factor [scale_height, scale_width], mutually exclusive with output_size |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | (N, C, H_out, W_out) | Same as input x | Output tensor, the resized result |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- The input x must be a 4D tensor, with shape (N, C, H, W)
- output_size and scale_factor are mutually exclusive, cannot be specified simultaneously
- If output_size is set to [output_height, output_width], specify the output spatial dimension size
- If scale_factor is set to [scale_height, scale_width], specify the scaling ratio
- The output dtype is the same as the input dtype
- Supports upsampling (output greater than input) and downsampling (output less than input)

### Supported Scope

The supported range for each dimension of the input tensor (only 4D input `(N, C, H, W)`):

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `N` (batch) | 1 ~ 256 | cases.csv measured for 1 to 127 |
| `C`(Channel) | 1 ~ 1024 | cases.csv measured for 1 to 363 |
| `H`(input height)) | 1 ~ 8192 | cases.csv measured for 13 to 4097 |
| `W`(Input width) | 1 ~ 8192 | cases.csv measured for 67 to 4001 |
| `output_size[0]`(Output height) | 1 ~ 4096 | cases.csv measured for 64 to 2048 |
| `output_size[1]`(Input width) | 1 ~ 4096 | cases.csv measured for 64 to 1024 |
| `align_corners` | {false, true} | cases.csv: Both values are covered in the test |
| `scale_factor` | null or a floating-point array with length = 2 | cases.csv is tested to be exactly null `output_size` Mutually exclusive; only one of the two can be selected |

Constraints:
- The rank of the input tensor is strictly 4, and the shape is `(N, C, H, W)`
- `output_size` and `scale_factor` Mutually exclusive; exactly one of the two must be provided; both have a fixed length of 2 (height, width)
- The non-spatial dimension (N, C) of the output shape is the same as the input, while the spatial dimension is calculated by `output_size` or `[floor(H * scale_factor[0]), floor(W * scale_factor[1])]` and must be a positive integer after rounding
- Not within the scope of this operator: 1D/3D/5D inputs (linear/trilinear mode) — handled by other branches of PyTorch, not within the benchmark evaluation scope `interpolate` Other branches are responsible for this, not within the scope of this benchmark evaluation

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
from typing import List, Optional

"""
PyTorch golden reference implementation of ResizeBilinear.

Resize the spatial dimensions of the 4D image (N, C, H, W) using a double linear plugin
Formula: y = resize_bilinear(x, size)

References PyTorch API: torch.nn.functional.interpolate (mode='bilinear')
    https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html
"""


def resize_bilinear(
    x: torch.Tensor,
    output_size: Optional[List[int]] = None,
    align_corners: bool = False,
    scale_factor: Optional[List[float]] = None,
) -> torch.Tensor:
    """
    Adjust image size using bilinear interpolation (only for 4D inputs)

    Args:
        x: Input tensor, shape (N, C, H, W)
        output_size: Output size [output_height, output_width], mutually exclusive with scale_factor
        align_corners: Whether to align with corner points
        scale_factor: Scaling factor [scale_height, scale_width], mutually exclusive with output_size

    Returns:
        Output tensor (N, C, H_out, W_out), dtype consistent with x
    """
    if x.dim() != 4:
        raise ValueError(f"ResizeBilinear requires 4D input (N, C, H, W), got {x.dim()}D")
    return torch.nn.functional.interpolate(
        x,
        size=output_size,
        scale_factor=scale_factor,
        mode='bilinear',
        align_corners=align_corners,
    )
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(2, 8, 512, 512, dtype=torch.float16, device="npu")
y = cann_bench.resize_bilinear(x, output_size=[256, 256], align_corners=False)  # Down-sampling

x = torch.randn(4, 4, 64, 64, dtype=torch.float32, device="npu")
y = cann_bench.resize_bilinear(x, output_size=[128, 128], align_corners=True)  # Up-sampling + corner alignment

x = torch.randn(1, 16, 128, 128, dtype=torch.bfloat16, device="npu")
y = cann_bench.resize_bilinear(x, output_size=[256, 256])  # bfloat16 up-sampling
```
