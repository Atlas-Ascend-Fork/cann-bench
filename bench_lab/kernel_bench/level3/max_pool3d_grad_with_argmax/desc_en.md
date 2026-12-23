# MaxPool3dGradWithArgmax Operator API

## 1. Operator Overview

MaxPool3dGradWithArgmax is a backward propagation operator for the 3D max pooling forward operator, used to backpropagate the gradient from the forward output to the input coordinates where the maximum value of each pooling window is located; gradients at the same coordinates are accumulated.

**Main Use Cases**:
- Backpropagation of pooling layers in 3D convolutional neural networks (3D CNN)
- Training of 3D data models such as video understanding and medical imaging

**Operator Characteristics**:
- Difficulty Level: L3 (Composite)
- Multi-input single-output: 3 input tensors, 1 output tensors
- Supports 5D NCDHW inputs
- Depends on the indices of the forward maxpool operation
- Supported hardware: Ascend 950PR/950DT

## 2. Operator Definition

### Mathematical description

For each output position `(n, c, d_o, h_o, w_o)`On the input, take the maximum value within the corresponding pooling window, and record the local index of the maximum value simultaneously in the forward direction. `(d_o, h_o, w_o)` The corresponding pooling window takes the maximum value. The forward direction also records the local index of the maximum value within the window. `idx`During backpropagation, take the corresponding coordinates of: `grad[n, c, d_o, h_o, w_o]` to the input gradient at the corresponding coordinates: `y` At the corresponding coordinate:

```text
*window = x[n, c, d_o*sD:d_o*sD+kD, h_o*sH:h_o*sH+kH, w_o*sW:w_o*sW+kW] (considering padding/dilation)*
y[n, c, flat_idx_to_dhw(idx)] += grad[n, c, d_o, h_o, w_o]
```

where `idx` is the flattened index of the maximum value within the window (DHW_ONLY encoding, range `[0, kD*kH*kW-1]`).

### Variable descriptions

| Variable | Description |
|------|------|
| x | Forward input (5D NCDHW) |
| grad | Gradient of the forward output (5D NCDHW, shape consistent with the forward output) |
| argmax | Index of the maximum element in the forward input (5D NCDHW, shape consistent with the grad) |
| ksize | Pooling window size `[kD, kH, kW]` |
| strides | Pooling step size `[sD, sH, sW]` |
| pads | Number of zero-padding layers in the D, H, W directions `[pD, pH, pW]` |
| dilation | Step size of elements within the window `[dD, dH, dW]` |
| ceil_mode | Whether to round up the output shape |
| y | Gradient of input x (shape consistent with x) |

## 3. API Specification

### Prototype

```python
cann_bench.max_pool3d_grad_with_argmax(
    Tensor x,
    Tensor grad,
    Tensor argmax,
    int[] ksize,
    int[] strides,
    int[] pads,
    int[] dilation=[1, 1, 1],
    bool ceil_mode=False,
) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Forward input, 5D NCDHW |
| grad | Tensor | Required | Gradient of forward output, shape consistent with forward output |
| argmax | Tensor | Required | Index of the largest element in forward input, shape consistent with grad |
| ksize | int[] | Required | Pooling window size `[kD, kH, kW]` |
| strides | int[] | Required | Pooling step size `[sD, sH, sW]` |
| pads | int[] | Required | Number of zero-padding layers in the D, H, W directions `[pD, pH, pW]` |
| dilation | int[] | [1,1,1] | Step size of elements within the window |
| ceil_mode | bool | false | Whether to round up the output shape |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as x | Same as x | Gradient of input x |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- Shape, dtype, and data format of x, grad, y must be consistent
- Shape of grad must be consistent with argmax
- Data type of argmax supports int32, int64
- Length of ksize equals 1 or 3; length of strides equals 0, 1, or 3; length of pads equals 1 or 3; length of dilation equals 1 or 3
- Padding values must meet requirements `0 <= pad <= ksize / 2`

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `N` (batch) | 1 ~ 8 | cases.csv measured for 1 to 4 |
| `C` (channel) | 1 ~ 128 | cases.csv measured for 3 to 64 |
| `D / H / W`(Spatial dimension) | 4 ~ 32 | cases.csv measured for 4 to 32 |
| `ksize` | [1,1,1] ~ [3,3,3] | cases.csv measured for 1 to 3 |
| `strides` | [1,1,1] ~ [3,3,3] | cases.csv measured for 1 to 3 |
| `pads` | [0,0,0] ~ [1,1,1] | cases.csv measured for 0 to 1 |
| `dilation` | [1,1,1] | Currently only supports 1; for cases.csv, use 1 |
| `ceil_mode` | {false, true} | Two values of cases.csv have been tested |

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**:

1. Average relative error (MERE):

   ```text
   MERE = avg(abs(actual - golden) / (abs(golden) + 1e-7))
   ```

2. Maximum relative error (MARE):

   ```text
   MARE = max(abs(actual - golden) / (abs(golden) + 1e-7))
   ```

**Pass Criteria**:

| Data Types | FLOAT16 | BFLOAT16 | FLOAT32 |
|----------|---------|----------|---------|
| **Pass Threshold** | 2^-10 | 2^-7 | 2^-13 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

## 5. Standard Golden Code

```python
import torch
import torch.nn.functional as F


def get_input(x, grad, argmax, ksize, strides, pads, dilation=None, ceil_mode=False, **kwargs):
    """Generate valid grad and argmax based on forward maxpooling."""
    if dilation is None:
        dilation = [1, 1, 1]
    with torch.no_grad():
        _, indices = F.max_pool3d(
            x.float(), ksize, stride=strides, padding=pads,
            dilation=dilation, ceil_mode=ceil_mode, return_indices=True
        )
    grad = torch.randn_like(indices, dtype=x.dtype)
    return x, grad, indices


def max_pool3d_grad_with_argmax(
    x: torch.Tensor,
    grad: torch.Tensor,
    argmax: torch.Tensor,
    ksize: List[int],
    strides: List[int],
    pads: List[int],
    dilation: List[int] = None,
    ceil_mode: bool = False,
) -> torch.Tensor:
    if dilation is None:
        dilation = [1, 1, 1]
    return torch.ops.aten.max_pool3d_with_indices_backward(
        grad, x, kernel_size=ksize, stride=strides, padding=pads,
        dilation=dilation, ceil_mode=ceil_mode, indices=argmax
    )
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(2, 8, 8, 8, 8, dtype=torch.float16, device="npu")
grad = torch.randn(2, 8, 4, 4, 4, dtype=torch.float16, device="npu")
argmax = torch.randint(0, 8, (2, 8, 4, 4, 4), dtype=torch.int32, device="npu")

y = cann_bench.max_pool3d_grad_with_argmax(
    x, grad, argmax, ksize=[2, 2, 2], strides=[2, 2, 2], pads=[0, 0, 0]
)
```

### Precautions

- Within cases.yaml `grad` and `argmax` Shape must be consistent with the output shape of forward maxpool under given parameters
- Since the framework generates randomly `argmax`, in golden.py `get_input()` hooks to re-run forward maxpool to generate valid `argmax` indices, ensuring that the golden indices use the same set of valid indices as NPU
- `get_input()` Using `F.max_pool3d(..., return_indices=True)` Generate indices with dtype as `int64`; therefore in cases.csv `argmax` marked as `int64`It is consistent with the actual index type used.
