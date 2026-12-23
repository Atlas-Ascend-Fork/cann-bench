# Conv3DBackpropFilter Operator API

## 1. Operator Overview

Filter gradient of Conv3D

**Main Use Cases**:
- Backpropagation in 3D convolutional neural network training
- Weight gradient calculation for Conv3D layers in video understanding models
- Training process for 3D segmentation models in medical images

**Operator Characteristics**:
- Difficulty level: L3 (Contraction)
- Dual-input (input feature map and output gradient) single-output (filter gradient)
- Input x is a [N, C_in, D, H, W] 5-dimensional tensor
- Input grad is a [N, C_out, D_out, H_out, W_out] 5-dimensional tensor

## 2. Operator Definition

### Formula

$$
y = \text{conv3d\_filter\_grad}(x, \text{grad}, \text{filter\_size})
$$

Calculate the gradient of the convolutional kernel (filter) in Conv3D operations. Given the input feature map from the forward propagation $x$ and the output gradient from the downstream $\text{grad}$The gradient of the filter is calculated through backpropagation. $y$.

### Calculate the output shape

The shape of the output filter gradient is determined by `filter_size` Parameters specified:

$$
\text{shape}(y) = [C_{out}, C_{in}/groups, K_d, K_h, K_w]
$$

Where the spatial dimension of grad must satisfy:

$$
D_{out} = \left\lfloor\frac{D_{in} + \text{pad}_{front} + \text{pad}_{back} - \text{dilation}_d \cdot (K_d - 1) - 1}{\text{stride}_d}\right\rfloor + 1
$$

## 3. API Specification

### Prototype

```python
cann_bench.conv_3d_backprop_filter(Tensor x, Tensor grad, int[] strides, int[] pads, int[] dilations, int groups, int[] filter_size) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input feature map, shape is [N, C_in, D, H, W] |
| grad | Tensor | Required | Output gradient, shape is [N, C_out, D_out, H_out, W_out] |
| strides | int[] | Required | Stride, elements of 3 are [stride_d, stride_h, stride_w] |
| pads | int[] | Required | Padding, format of elements of 6 is [D_front, D_back, H_top, H_bottom, W_left, W_right] |
| dilations | int[] | Required | Dilation rate, elements of 3 are [dilation_d, dilation_h, dilation_w] |
| groups | int | 1 | Number of groups |
| filter_size | int[] | Required | Shape of filter, [C_out, C_in/groups, K_d, K_h, K_w] |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [C_out, C_in/groups, K_d, K_h, K_w] | Same as input x | Filter gradient |

### Data Types

| Input (x, grad) dtype | Output dtype |
|---------------------|-----------|
| float16 | float16 |
| bfloat16 | bfloat16 |

### Constraints

- The shape of x is [N, C_in, D, H, W]
- Shape of grad, format is [N, C_out, D_out, H_out, W_out]
- Dtypes of x and grad must be the same
- Strides specify the stride of 3D convolution, list of elements is 3
- Pads specify the padding value, list of elements is 6 and [D_front, D_back, H_top, H_bottom, W_left, W_right]
- Dilations specify the dilation rate, list of elements is 3
- Groups specify the number of groups, both C_in and C_out must be divisible by groups
- filter_size specifies the shape of the output filter gradient
- The spatial dimension of grad must be the same as the output dimension calculated from x, filter_size, strides, pads, and dilations
- Numerical paths are free: Any internal calculation paths and accuracy can be used (including HF32 and multi-stage splitting/compensation algorithms, etc.), as long as the output meets the "accuracy requirements" of this document; accuracy gate is the only criterion, not limited to the same calculation path as golden.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `N` (batch) | 1 ~ 16 | cases.csv measured for 2 to 5 |
| `C_in`(Input channels) | 1 ~ 256 | Measured values of cases.csv are 7 ~ 128; must be divisible by `groups` Spatial dimensions |
| `C_out`(Output channels) | 1 ~ 512 | Measured values of cases.csv are 14 ~ 256; must be divisible by `groups` Spatial dimensions |
| `D` (depth) | 4 ~ 32 | cases.csv measured for 4 to 17 |
| `H`, `W`(Spatial dimensions) | 8 ~ 256 | cases.csv measured for 13 to 128 |
| `K_d`(Depth convolution kernel) | 1 ~ 8 | cases.csv measured against 1/3/5 |
| `K_h`, `K_w`(Spatial convolution kernel) | 1 ~ 16 | cases.csv measured against 1/3/5 |
| `strides[i]` | 1 ~ 4 | The measured values of cases.csv are (1, 1, 1) and (2, 2, 2). |
| `pads[i]` | 0 ~ 8 | Measured values of cases.csv are 0 ~ 2 (symmetrical) |
| `dilations[i]` | 1 ~ 16 | Measured values of cases.csv are 1 / 2 |
| `groups` | 1 ~ 64 | Measured values of cases.csv are 1 / 2 / 64; must be divisible by the spatial dimension at the same time `C_in` and `C_out` |

Constraints:`grad` the spatial dimension `(D_out, H_out, W_out)` It must be consistent with the forward conv3d. `(x.shape, filter_size, strides, pads, dilations)` The calculated output dimensions are consistent (see § 2 formula).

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
import torch.nn.functional as F

"""
PyTorch golden reference implementation of Conv3DBackpropFilter.

Filter gradient for Conv3D
Formula: y = conv3d_filter_grad(x, grad, filter_size)
"""
def conv_3d_backprop_filter(
    x: torch.Tensor, grad: torch.Tensor, strides: list, pads: list, dilations: list, groups: int = 1, filter_size: list = None
) -> torch.Tensor:
    """
    Filter gradient for Conv3D

    Formula: y = conv3d_filter_grad(x, grad, filter_size)

    Args:
        x: Input feature map, with shape [N, C_in, D, H, W]
        grad: Output gradient, with shape [N, C_out, D_out, H_out, W_out]
        strides: Stride, 3 elements become [stride_d, stride_h, stride_w]
        pads: Fill, 6 Element [D_front, D_back, H_top, H_bottom, W_left, W_right]
        dilations: Expansion factor, 3 elements become [dilation_d, dilation_h, dilation_w]
        groups: Number of groups
        filter_size: Shape of filter for [C_out, C_in/groups, K_d, K_h, K_w]

    Returns:
        Filter gradient, with the same shape as filter_size
    """

    if filter_size is None:
        raise ValueError("filter_size is required (proto.yaml declares it as a required attr)")

    stride = (strides[0], strides[1], strides[2])
    dilation = (dilations[0], dilations[1], dilations[2])

    # conv3d_weight only accepts three-element symmetric padding. First, perform explicit six-way padding,
    # then calculate the filter gradient with zero padding to maintain the asymmetric semantics stated in the proto.
    x_padded = F.pad(x, (pads[4], pads[5], pads[2], pads[3], pads[0], pads[1]))
    y = F.grad.conv3d_weight(
        x_padded,
        tuple(filter_size),
        grad,
        stride=stride,
        padding=(0, 0, 0),
        dilation=dilation,
        groups=groups,
    )
    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(2, 64, 8, 16, 16, dtype=torch.float16, device="npu")
grad = torch.randn(2, 128, 6, 14, 14, dtype=torch.float16, device="npu")

# filter_size: [C_out, C_in/groups, K_d, K_h, K_w]
y = cann_bench.conv_3d_backprop_filter(x, grad, strides=[1, 1, 1], pads=[1, 1, 1, 1, 1, 1], dilations=[1, 1, 1], groups=1, filter_size=[128, 64, 3, 3, 3])
```
