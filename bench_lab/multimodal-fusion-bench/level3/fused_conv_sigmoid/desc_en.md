# FusedConvSigmoid operator

## Operator Overview

FusedConvSigmoid is a fusion operator that combines 2D convolution operations with sigmoid activation functions in a single step:
`y = sigmoid(conv2d(x, filter, bias))`

This fusion avoids memory read/write operations for intermediate tensors, improving computational efficiency

## Operator Definition

### Formula

```text
y = σ(x * filter + bias)
```

where `σ(z) = 1 / (1 + exp(-z))` For the sigmoid function,`*` it represents the 2D convolution operation

## API Specification

```python
def fused_conv_sigmoid(x, filter, bias, strides, pads, dilations=[1,1]):
    """
    Args:
        x: Tensor[N, C_in, H, W] - Enter feature diagram
        filter: Tensor[C_out, C_in, K_h, K_w] - Volume core
        bias: Tensor[C_out] - Offset
        strides: List[int] - [stride_h, stride_w]
        pads: List[int] - [pad_top, pad_bottom, pad_left, pad_right]
        dilations: List[int] - [dilation_h, dilation_w], default [1,1]

    Returns:
        y: Tensor[N, C_out, H_out, W_out] - Output characterization
    """
```

### Supported data types

| Input | Weights | Bias | Output |
|------|------|------|------|
| float16 | float16 | float16 | float16 |
| float32 | float32 | float32 | float32 |
| bfloat16 | bfloat16 | bfloat16 | bfloat16 |

### Supported parameter ranges

- N: 1~16
- C_in / C_out: 3~1024
- H / W: 8~256
- K_h / K_w: 1~7
- strides: 1~2
- pads: 0~3
- dilations: 1~2

## Accuracy Requirements

| dtype | Threshold | Pass condition |
|-------|-----------|---------|
| float16 | 2^-10 ≈ 0.00098 | MERE < T and MARE < 10T |
| bfloat16 | 2^-7 ≈ 0.0078 | Same as above |
| float32 | 2^-13 ≈ 0.000122 | Same as above |

## Standard Golden code

```python
import torch
import torch.nn.functional as F

def fused_conv_sigmoid(
    x: torch.Tensor, filter: torch.Tensor, bias: torch.Tensor,
    strides: list, pads: list, dilations: list = [1, 1]
) -> torch.Tensor:
    stride = tuple(strides)
    dilation = tuple(dilations)
    if pads[0] == pads[1] and pads[2] == pads[3]:
        padding = (pads[0], pads[2])
    else:
        x = F.pad(x, (pads[2], pads[3], pads[0], pads[1]))
        padding = 0
    conv_out = F.conv2d(x, filter, bias, stride=stride, padding=padding, dilation=dilation)
    return torch.sigmoid(conv_out)
```

## Examples

```python
import cann_bench

x = torch.randn(1, 32, 16, 16, dtype=torch.float16, device='npu')
weight = torch.randn(32, 32, 3, 3, dtype=torch.float16, device='npu')
bias = torch.randn(32, dtype=torch.float16, device='npu')
y = cann_bench.fused_conv_sigmoid(x, weight, bias, strides=[1,1], pads=[1,1,1,1], dilations=[1,1])
```
