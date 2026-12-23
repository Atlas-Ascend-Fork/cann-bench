# DepthwiseConv2D Operator API

## 1. Operator Overview

Two-dimensional depth convolution operation.

**Main Use Cases**:
- Depthwise convolution in lightweight networks such as MobileNet, EfficientNet, etc.
- Efficient feature extraction on edge devices.
- Channel-by-channel filtering operation in image processing.

**Operator Characteristics**:
- Difficulty level: L3 (Contraction)
- Three-input (feature map, convolution kernel, bias) single-output, supports dilation convolution
- Input x is [N, C, H, W], and the convolution kernel weight is [C, K_h, K_w].
- This is a special case of grouped convolution: The constraint groups = C_in, and C_out = C_in (channel_multiplier = 1). Each channel is convolved independently, without cross-channel summation.

## 2. Operator Definition

### Formula

For each batch n, channel c, and output spatial position (h, w):

$$
y[n,c,h,w] = \text{bias}[c] + \sum_{k_h=0}^{K_h-1}\sum_{k_w=0}^{K_w-1} x[n,\,c,\,h\cdot s_h + k_h\cdot d_h - p_h,\,w\cdot s_w + k_w\cdot d_w - p_w]\cdot \text{weight}[c,0,k_h,k_w]
$$

where $s_h, s_w$ This is the stride.$p_h, p_w$ This is the padding.$d_h, d_w$ This is the dilation.
The key difference from standard 2D convolution: In the summation sign,**there is no accumulation across input channels.**Each output channel c is obtained only by the corresponding input channel c and the independent kernel weight[c] convolved with it (i.e., the grouped convolution special case in PyTorch / cuDNN). `groups = C_in = C_out` This is a special case of group convolution.

## 3. API Specification

### Prototype

```python
cann_bench.depthwise_conv_2d(Tensor x, Tensor weight, Tensor bias, int[] kernelSize, int[] stride, int[] padding, int[] dilation, int groups) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input feature map, shape is [N, C, H, W] |
| weight | Tensor | Required | Convolutional kernels, with a shape of [C, K_h, K_w] (one independent kernel for each channel, K_h × K_w) |
| bias | Tensor | Required | The bias has a shape of [C]. |
| kernelSize | int[] | Required | The convolution kernel size is [K_h, K_w], which must be consistent with weight.shape and [2:]. |
| stride | int[] | Required | The stride is [s_h, s_w]. |
| padding | int[] | Required | The padding is [p_h, p_w]. |
| dilation | int[] | Required | The dilation rate is [d_h, d_w]. |
| groups | int | Required | The number of groups,**must be equal to C.**(Definition constraints of depthwise) |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [N, C, H_out, W_out] | Same as input x | Output feature map |

Output space dimensions:
$$
H_{out} = \left\lfloor \frac{H + 2 p_h - d_h(K_h - 1) - 1}{s_h} \right\rfloor + 1, \quad
W_{out} = \left\lfloor \frac{W + 2 p_w - d_w(K_w - 1) - 1}{s_w} \right\rfloor + 1
$$

### Data Types

| Input (x, weight, bias) dtype | Output dtype |
|-----------------------------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- The shape of x is [N, C, H, W]
- The shape of weight is [C, K_h, K_w] (each input channel has an independent K_h × K_w kernel, no accumulation across channels)
- The shape of bias is [C]
- **Groups must equal C (number of input channels)**; The number of output channels C_out = C_in = C (channel_multiplier = 1), this is the definition constraint of depthwise convolution. Violation will degenerate to ordinary grouping convolution
- The dtypes of x, weight, and bias must be consistent
- kernelSize must be consistent with weight.shape, [1:] = [K_h, K_w]
- stride specifies the convolution step size [s_h, s_w]
- Padding specifies symmetric padding [p_h, p_w]
- Dilation specifies the dilation factor [d_h, d_w]
- Numerical paths are free: Any internal calculation paths and accuracy can be used (including HF32 and multi-stage splitting/compensation algorithms, etc.), as long as the output meets the "accuracy requirements" of this document; accuracy gate is the only criterion, not limited to the same calculation path as golden.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `N` (batch) | 1 ~ 256 | cases.csv measured for 2 to 8 |
| `C`(Channel; =`C_in`=`C_out`=`groups`) | 1 ~ 2048 | cases.csv measured 7 ~ 2048; Definition constraints of depthwise |
| `H`, `W`(Spatial dimensions) | 8 ~ 256 | cases.csv measured for 13 to 128 |
| `K_h`, `K_w`(Convolutional kernels) | 1 ~ 16 | cases.csv measured against 1/3/5 |
| `stride[i]` | 1 ~ 4 | cases.csv has measured results with (1, 1) and (2, 2) |
| `padding[i]` | 0 ~ 8 | cases.csv measured for 0 to 2 |
| `dilation[i]` | 1 ~ 16 | cases.csv measured against 1/2/3 |
| `groups` | 1 ~ 2048 | **Must be equal to `C`**(Definition constraints of depthwise) |

Constraint: output spatial dimension `(H_out, W_out)` Must be ≥ 1 (calculated according to the output formula for § 3)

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
PyTorch golden reference implementation of DepthwiseConv2D.

2D Depth Volume Accumulation (independent volume per input channel, groups = C_in = C_out)
y[n,c,h,w] = bias[c] + Σ_{kh,kw} x[n,c,h·s+kh·d-p,w·s+kw·d-p] · weight[c,kh,kw]
"""
def depthwise_conv_2d(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, kernelSize: list, stride: list, padding: list, dilation: list, groups: int
) -> torch.Tensor:
    """
    2D depth convolution operation

    Formula: y = bias + weight * x

    Args:
        x: Input feature map
        weight: Convolution kernel
        bias: Bias
        kernelSize: Size of convolution kernel
        stride: Stride
        padding: Padding
        dilation: Expansion factor
        groups: Number of groups

    Returns:
        Output feature map
    """

    stride_val = (stride[0], stride[1])
    padding_val = (padding[0], padding[1])
    dilation_val = (dilation[0], dilation[1])

    # The weight shape of spec is [C, K_h, K_w]; torch.conv2d should be [C_out, C_in/groups, K_h, K_w]
    # Under depthwise, C_in /groups = 1, the redundant dimension of unsqueeze is used for PyTorch and API
    weight = weight.unsqueeze(1)

    y = torch.nn.functional.conv2d(x, weight, bias, stride=stride_val, padding=padding_val, dilation=dilation_val, groups=groups)
    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1, 64, 56, 56, dtype=torch.float16, device="npu")
weight = torch.randn(64, 3, 3, dtype=torch.float16, device="npu")
bias = torch.randn(64, dtype=torch.float16, device="npu")

y = cann_bench.depthwise_conv_2d(x, weight, bias, kernelSize=[3, 3], stride=[1, 1], padding=[1, 1], dilation=[1, 1], groups=64)
```
