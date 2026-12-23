# Dilation2D Operator API

## 1. Operator Overview

2D morphological dilation operation, using maximum pooling to obtain the maximum value within the local neighborhood.

**Main Use Cases**:
- Dilation operation in image morphological processing
- Expansion of target edges and filling of connected regions
- Morphological post-processing in medical image segmentation
- Stroke dilation enhancement in text recognition

**Operator Characteristics**:
- Difficulty level: L3 (Contraction)
- Dual-input (image and structural element/convolution kernel) single-output
- Input shape: [batch, height, width, depth] (NHWC format), output shape determined by padding and stride

## 2. Operator Definition

### Formula

$$
y[b, y, x, c] = \max_{dy, dx} \left( x[b, y \cdot \text{stride\_h} + \text{rate\_h} \cdot dy, x \cdot \text{stride\_w} + \text{rate\_w} \cdot dx, c] + \text{filter}[dy, dx, c] \right)
$$

For each output position, $(b, y, x, c)$, add the input and the structuring element elementwise within the dilated sampling window determined by rates, then take the maximum.

## 3. API Specification

### Prototype

```python
cann_bench.dilation_2d(Tensor x, Tensor filter, int[] strides, int[] rates, str padding_mode, int[] pads, bool ceil_mode, str data_format) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input image |
| filter | Tensor | Required | Structural element/convolution kernel |
| strides | int[] | Required | Sliding window step size [1, stride_h, stride_w, 1], fixed at 1 at the beginning and end |
| rates | int[] | Required | Dilation rate: [1, rate_h, rate_w, 1], fixed at 1, used for dilation |
| padding_mode | str | "SAME" | Fill mode: 'SAME' or 'VALID' |
| pads | int[] | [0, 0, 0, 0] | Fill value [pad_top, pad_bottom, pad_left, pad_right] |
| ceil_mode | bool | False | Whether to round up the output size**Only applicable for VALID/custom pads mode**The output of the SAME mode is fixed to ceil(in/stride).|
| data_format | str | "NHWC" | Data format, such as 'NHWC'. |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Determined by input size, strides, rates, and padding. | Same as input x | The expanded image. |

### Data Types

| Input type (x, filter). | Output dtype |
|-----------------------|-----------|
| float16 | float16 |

### Constraints

- The input x is in NHWC format, with a shape of [batch, height, width, depth].
- The filter is a structural element, with a shape of [filter_h, filter_w, channels].
- The strides are in [1, stride_rows, stride_cols, 1] format, with the first and last dimensions fixed at 1.
- The format of rates is [1, rate_rows, rate_cols, 1], with the first and last dimensions fixed as 1. It is used to control the expansion of voids.
- padding_mode supports two modes: 'SAME' and 'VALID'.
- In the SAME mode, padding is automatically calculated, resulting in an output size of ceil(input_size / stride).
- In the VALID mode, padding can be manually specified using the pads parameter.
- ceil_mode controls whether the output size is rounded up during calculation.**This applies only in the VALID or explicit-pads mode.**The output size in the SAME mode is semantically fixed to TF. `ceil(in/stride)`The output size remains unchanged regardless of the value chosen for ceil_mode.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `N` (batch) | 1 ~ 16 | cases.csv measured for 2 to 7 |
| `H`(Input height) | 8 ~ 1024 | cases.csv measured for 11 to 509 |
| `W`(Input width) | 8 ~ 1024 | cases.csv measured for 13 to 512 |
| `C`(Depth / Number of Channels) | 1 ~ 1024 | Measured 17 ~ 512 in cases.csv; the last dimension of x and filter must be consistent |
| `filter_h`, `filter_w`(Structural Element H/W) | 1 ~ 16 | Measured values of cases.csv are 3 / 5 |
| `strides` | `[1, stride_h, stride_w, 1]`,`stride_h`, `stride_w` ∈ 1 ~ 8 | The measured stride_h for cases.csv /w ∈ { 1, 2 }; the first and last dimensions are fixed at 1. |
| `rates` | `[1, rate_h, rate_w, 1]`,`rate_h`, `rate_w` ∈ 1 ~ 8 | The measured rate_h for cases.csv /w ∈ { 1, 2, 3, 4 }; the first and last dimensions are fixed at 1. |
| `padding_mode` | {"SAME", "VALID"} | cases.csv was measured to cover SAME / VALID |
| `pads` | `[pad_top, pad_bottom, pad_left, pad_right]`Each 0 ~ 8 | cases.csv was measured to be all [0,0,0,0] (automatically filled in SAME mode) |
| `ceil_mode` | {false, true} | cases.csv was measured to cover both false / true cases;**Ignored in SAME mode**(Equivalent to ceil_mode = false)|
| `data_format` | {"NHWC"} | cases.csv was measured to only cover NHWC |

Constraints:

- Input `x` Number of channels `C` Must be consistent with `filter` the last dimension (channel-by-channel structural elements).
- Effective convolution kernel size `effective_filter = (filter_size - 1) * rate + 1`Must meet the requirements in VALID mode. `effective_filter_h ≤ H + pad_top + pad_bottom`,`effective_filter_w` Otherwise, the output spatial dimension ≤ 0.
- Output spatial size in SAME mode `out = ceil(in / stride)`In VALID mode `out = floor((in - effective_filter) / stride) + 1`.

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
PyTorch golden reference implementation of Dilation2D.

2D morphological dilation operation, take the maximum value of input + filter at each position within the dilation window
Formula: y[b, y, x, c] = max_{dy,dx} (x[b, y*stride_h + rate_h*dy, x*stride_w + rate_w*dx, c] + filter[dy, dx, c])
"""
def dilation_2d(
    x: torch.Tensor, filter: torch.Tensor, strides: list, rates: list,
    padding_mode: str = 'SAME', pads: list = [0, 0, 0, 0],
    ceil_mode: bool = False, data_format: str = 'NHWC'
) -> torch.Tensor:
    """
    2D morphological dilation operation, take the maximum value of input + filter at each position within the dilation window

    Formula: y[b, y, x, c] = max_{dy,dx} (x[b, y*stride_h + rate_h*dy, x*stride_w + rate_w*dx, c] + filter[dy, dx, c])

    Args:
        x: Input image, with shape [batch, height, width, depth] (NHWC) or [batch, depth, height, width] (NCHW)
        filter: Structural elements/convolution kernels, with shape [filter_h, filter_w, depth]
        strides: Stride [1, stride_h, stride_w, 1], fixed at 1 at the beginning and end
        rates: Expansion factor [1, rate_h, rate_w, 1], fixed at 1 at the beginning and end
        padding_mode: Filling pattern: 'SAME' or 'VALID'
        pads: Filling value: [pad_top, pad_bottom, pad_left, pad_right]
        ceil_mode: Whether to round up the output size
        data_format: Data format, 'NHWC' or 'NCHW'

    Returns:
        Expanded image
    """

    if data_format == 'NHWC':
        x = x.permute(0, 3, 1, 2)  # NHWC -> NCHW
        filter = filter.permute(2, 0, 1)  # [H, W, C] -> [C, H, W]

    batch, channels, in_h, in_w = x.shape
    filter_h, filter_w = filter.shape[1], filter.shape[2]
    stride_h, stride_w = strides[1], strides[2]
    rate_h, rate_w = rates[1], rates[2]

    effective_filter_h = (filter_h - 1) * rate_h + 1
    effective_filter_w = (filter_w - 1) * rate_w + 1

    if padding_mode == 'SAME':
        # The output size in SAME mode is fixed by TF / TensorFlow to ceil(in/stride), independent of ceil_mode parameters;
        # Original code adding ceil_mode under SAME would result in multiple 1 outputs when (in - 1)% stride!= 0
        # (F205 P0). ceil_mode only applies in VALID / else branch.
        out_h = (in_h + stride_h - 1) // stride_h
        out_w = (in_w + stride_w - 1) // stride_w
        pad_h = max((out_h - 1) * stride_h + effective_filter_h - in_h, 0)
        pad_w = max((out_w - 1) * stride_w + effective_filter_w - in_w, 0)
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        # Morphological dilation: padding area filled with negative infinity, making max operation ignore these positions
        x = torch.nn.functional.pad(x, [pad_left, pad_right, pad_top, pad_bottom], value=float('-inf'))
    elif padding_mode == 'VALID':
        # VALID mode does not require padding (or using specified pads)
        if pads and sum(pads) > 0:
            x = torch.nn.functional.pad(x, [pads[2], pads[3], pads[0], pads[1]], value=float('-inf'))
        out_h = (in_h - effective_filter_h + stride_h) // stride_h
        out_w = (in_w - effective_filter_w + stride_w) // stride_w
    else:
        if pads and sum(pads) > 0:
            x = torch.nn.functional.pad(x, [pads[2], pads[3], pads[0], pads[1]], value=float('-inf'))
        out_h = (x.shape[2] - effective_filter_h + stride_h) // stride_h
        out_w = (x.shape[3] - effective_filter_w + stride_w) // stride_w
        if ceil_mode:
            out_h = (x.shape[2] - effective_filter_h + stride_h - 1) // stride_h + 1
            out_w = (x.shape[3] - effective_filter_w + stride_w - 1) // stride_w + 1

    # Morphological dilation: Use unfold to obtain patches
    # The dilation parameter of unfold will automatically sample at the rate step
    # kernel_size uses the actual filter size, not the effective size
    patches = torch.nn.functional.unfold(
        x,
        kernel_size=(filter_h, filter_w),
        dilation=(rate_h, rate_w),
        stride=(stride_h, stride_w)
    )

    # patches shape: [batch, channels * filter_h * filter_w, out_h * out_w]
    patches = patches.view(batch, channels, filter_h, filter_w, out_h, out_w)

    # Morphological dilation: input_patch + filter, then take the maximum value
    # filter shape: [C, H, W] -> expand to [batch, C, filter_h, filter_w, out_h, out_w]
    filter_expanded = filter.unsqueeze(0).unsqueeze(4).unsqueeze(5).expand(batch, -1, -1, -1, out_h, out_w)

    # For each patch position, calculate input + filter, and then take the maximum value.
    # patches shape: [batch, C, filter_h, filter_w, out_h, out_w]
    # The maximum value needs to be taken at the filter_h (dim= 2) and filter_w (dim= 3) dimensions.
    y = (patches + filter_expanded).amax(dim=(2, 3))  # [batch, C, out_h, out_w]

    if data_format == 'NHWC':
        y = y.permute(0, 2, 3, 1)  # NCHW -> NHWC

    # Permute only the stride, while the output contract requires contiguousness (issue # 146).
    return y.contiguous()
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(2, 64, 64, 64, dtype=torch.float16, device="npu")  # NHWC: [N, H, W, C]
filter = torch.randn(3, 3, 64, dtype=torch.float16, device="npu")   # [filter_h, filter_w, C]

y = cann_bench.dilation_2d(x, filter, strides=[1, 1, 1, 1], rates=[1, 1, 1, 1], padding_mode='SAME', pads=[0, 0, 0, 0], ceil_mode=False, data_format='NHWC')
```
