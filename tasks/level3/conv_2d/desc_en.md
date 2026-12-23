# Conv2D Operator API

## 1. Operator Overview

Calculate 2D convolution.

**Main Use Cases**:
- Core operations for visual tasks such as image classification, object detection, and semantic segmentation
- Basic module for feature extraction in CNN networks
- 2D filtering operation in signal processing

**Operator Characteristics**:
- Difficulty level: L3 (Contraction)
- Three-input (feature map, convolution kernel, bias) single-output, supports dilation convolution
- Input x is [N, C_in, H, W], convolution kernel filter is [C_out, C_in, K_h, K_w]

## 2. Operator Definition

### Formula

$$
y = \text{CONV}(x, \text{filter}) + \text{bias}
$$

That is, for the input feature map $x$ Use the convolution kernel $\text{filter}$ Perform 2D convolution operation with bias $\text{bias}$Convolution operation supports control of stride through strides, padding through pads, and dilation rate through dilations.

## 3. API Specification

### Prototype

```python
cann_bench.conv_2d(Tensor x, Tensor filter, Tensor bias, int[] strides, int[] pads, int[] dilations) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input feature map, shape is [N, C_in, H, W] |
| filter | Tensor | Required | Convolution kernel, shape is [C_out, C_in, K_h, K_w] |
| bias | Tensor | Required | Bias |
| strides | int[] | Required | Stride |
| pads | int[] | Required | Padding |
| dilations | int[] | [1, 1] | Dilation rate |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Determined by input size, convolution kernel, stride, padding, and dilation rate | Same as input x | Output feature map |

### Data Types

| Input (x, filter, bias) data type | Output dtype |
|-----------------------------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- The shape of x is [N, C_in, H, W]
- The shape of filter is [C_out, C_in, K_h, K_w]
- The data types of x, filter, and bias must be consistent
- Strides specify the stride of the convolution
- pads specify four-way filling for [pad_top, pad_bottom, pad_left, pad_right]
- Dilations specify the expansion rate, default is [1, 1]
- Grouped convolution is not supported; use for grouped/depthwise if needed `depthwise_conv_2d`
- Numerical paths are free: Any internal calculation paths and accuracy can be used (including HF32 and multi-stage splitting/compensation algorithms, etc.), as long as the output meets the "accuracy requirements" of this document; accuracy gate is the only criterion, not limited to the same calculation path as golden.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `N` (batch) | 1 ~ 256 | cases.csv measured for 2 to 8 |
| `C_in`(Input channels) | 1 ~ 2048 | cases.csv measured for 7 to 2048 |
| `C_out`(Output channels) | 1 ~ 2048 | cases.csv measured for 7 to 2048 |
| `H`, `W`(Spatial dimensions) | 8 ~ 256 | cases.csv measured for 13 to 128 |
| `K_h`, `K_w`(Convolutional kernels) | 1 ~ 16 | cases.csv measured against 1/3/5 |
| `strides[i]` | 1 ~ 4 | cases.csv has measured results with (1, 1) and (2, 2) |
| `pads[i]` | 0 ~ 8 | cases.csv measured for 0 to 2 |
| `dilations[i]` | 1 ~ 16 | cases.csv measured against 1/2/3 |

Constraint: output spatial dimension `(H_out, W_out)` must satisfy `H_out = (H + pad_top + pad_bottom - dilation_h*(K_h-1) - 1) / stride_h + 1 ≥ 1`,`W_out` Same applies.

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
PyTorch golden reference implementation of Conv2D.

Calculate 2D convolution
Formula: y = CONV(x, filter) + bias
"""


def conv_2d(
    x: torch.Tensor,
    filter: torch.Tensor,
    bias: torch.Tensor,
    strides: list,
    pads: list,
    dilations: list = [1, 1],
) -> torch.Tensor:
    """
    Calculate 2D convolution

    Formula: y = CONV(x, filter) + bias

    Args:
        x: Input feature map
        filter: Convolution kernel
        bias: Bias
        strides: Stride
        pads: Padding
        dilations: Expansion factor

    Returns:
        Output feature map
    """

    # Pad format: [pad_top, pad_bottom, pad_left, pad_right]
    # PyTorch conv2d padding format: (left, right, top, bottom) or (pad_h, pad_w) symmetric mode
    # Check for symmetric padding
    if pads[0] == pads[1] and pads[2] == pads[3]:
        # Symmetric mode: (pad_height, pad_width)
        padding = (pads[0], pads[2])
    else:
        # Asymmetric mode: (left, right, top, bottom)
        x = torch.nn.functional.pad(x, (pads[2], pads[3], pads[0], pads[1]))
        padding = 0
    stride = (strides[0], strides[1])
    dilation = (dilations[0], dilations[1])

    y = torch.nn.functional.conv2d(
        x, filter, bias, stride=stride, padding=padding, dilation=dilation
    )
    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1, 64, 56, 56, dtype=torch.float16, device="npu")
weight = torch.randn(128, 64, 3, 3, dtype=torch.float16, device="npu")
bias = torch.randn(128, dtype=torch.float16, device="npu")

y = cann_bench.conv_2d(x, weight, bias, strides=[1, 1], pads=[1, 1, 1, 1], dilations=[1, 1])
```
