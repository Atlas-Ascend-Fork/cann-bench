# BatchNormGradV3 Operator API

## 1. Operator Overview

BatchNormGradV3 is the backward operator of BatchNorm's forward operator, used to calculate the gradients of the input tensor, scaling parameters, and bias parameters.

**Main Use Cases**:
- Backpropagation of batch normalization layers in deep learning model training
- Calculation of normalization layer gradients in models such as convolutional neural networks and Transformers

**Operator Characteristics**:
- Difficulty Level: L3 (Composite)
- Multi-input multi-output: 7 input tensors, 3 output tensors
- Supports 2 -8D inputs, with the channel axis fixed at the 1 dimension
- Supported hardware: Ascend 950PR/950DT

## 2. Operator Definition

### Formula

When `is_training=true` when:

```text
denominator = sqrt(saveVar + epsilon)
gradInput = weight / (n * denominator) * (n * gradOut - sum(gradOut) - (x - saveMean) / denominator * sum(gradOut * (x - saveMean) / denominator))
gradWeight = sum(gradOut * (x - saveMean)) / denominator
gradBias = sum(gradOut)
```

When `is_training=false` when:

```text
denominator = sqrt(runningVar + epsilon)
gradInput = gradOut * weight / denominator
gradWeight = sum(gradOut * (x - runningMean)) / denominator
gradBias = sum(gradOut)
```

where `n` Represents the product of all dimensions except the channel axis (i.e., the number of samples per channel)

### Variable descriptions

| Variable | Description |
|------|------|
| gradOut | Gradient of the forward output |
| x | Forward input |
| weight | Scaling weights |
| runningMean / runningVar | Mean/variance accumulated during training (for inference scenarios) |
| saveMean / saveInvstd | Reciprocal of mean/std deviation saved during forward pass (for training scenarios) |
| epsilon | Minimum value to prevent division by zero |
| gradInput | Gradient of input x |
| gradWeight | Gradient of weight weight |
| gradBias | Gradient of bias |

## 3. API Specification

### Prototype

```python
cann_bench.batch_norm_grad_v3(
    Tensor grad_out,
    Tensor x,
    Tensor weight,
    Tensor running_mean,
    Tensor running_var,
    Tensor save_mean,
    Tensor save_invstd,
    bool is_training=True,
    float epsilon=1e-5,
) -> (Tensor dx, Tensor dweight, Tensor dbias)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| grad_out | Tensor | Required | Forward output gradient, same shape as x |
| x | Tensor | Required | Forward input |
| weight | Tensor | Required | Scaling weights, 1D, length equal to the number of channels |
| running_mean | Tensor | Required | Training accumulated mean, 1D, length equal to the number of channels |
| running_var | Tensor | Required | Training accumulated variance, 1D, length equal to the number of channels |
| save_mean | Tensor | Required | Mean saved during forward pass, 1D, length equal to the number of channels |
| save_invstd | Tensor | Required | Reciprocal of std deviation saved during forward pass, 1D, length equal to the number of channels |
| is_training | bool | true | Whether it is a training scenario |
| epsilon | float | 1e-5 | Minimum value to prevent division by zero |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| dx | Same as x | Same as x | Gradient of input x |
| dweight | [C] | fp32 (when x is fp16/bf16) / Same as x (when x is fp32) | Gradient of weight weight |
| dbias | [C] | fp32 (when x is fp16/bf16) / Same as x (when x is fp32) | Gradient of bias |

### Data Types

| Input dtype | dx dtype | dweight / dbias dtype |
|-----------|----------|----------------------|
| float16 | float16 | float32 |
| float32 | float32 | float32 |
| bfloat16 | bfloat16 | float32 |

> Note: When the input is float16 or bfloat16, to avoid overflow due to low-precision accumulation, dweight and dbias are calculated in golden. **float32** Calculate and return; dx maintains the same dtype as the input. NPU behavior is consistent with this.

### Constraints

- The shape, dtype, and data format of grad_out, x, and dx must be consistent.
- The length of the shape of weight, running_mean, running_var, save_mean, save_invstd, dweight, and dbias must be 1, and equal to the size of the channel axis
- Supports 2 -8D input, with the channel axis being the 1 dimension.
- When is_training is true, use save_mean / save_invstd; when is_training is false, use running_mean / running_var.
- When the input is float16 / bfloat16, dweight and dbias are returned according to float32 (dx still has the same data type as the input).

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `N` (batch) | 1 ~ 256 | cases.csv measured for 1 to 127 |
| `C` (channel) | 1 ~ 8192 | cases.csv measured for 3 to 1024 |
| `H / W / D`(Spatial dimension) | 1 ~ 8192 | cases.csv measured for 7 to 2048 |
| `is_training` | {false, true} | cases.csv: Both values are covered in the test |
| `epsilon` | [1e-7, 1e-3] | cases.csv measured for 1e-7 to 1e-3 |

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
from typing import Tuple


def batch_norm_grad_v3(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    save_mean: torch.Tensor,
    save_invstd: torch.Tensor,
    is_training: bool = True,
    epsilon: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    BatchNormGradV3 operator: Torch Golden reference implementation.

    Reference for PyTorch and API: torch.ops.aten.native_batch_norm_backward.
    """
    # Low-precision accumulation can easily lead to overflow, so it is calculated up to fp32.
    orig_dtype = x.dtype
    if x.dtype in (torch.float16, torch.bfloat16):
        grad_out = grad_out.float()
        x = x.float()
        weight = weight.float()
        running_mean = running_mean.float()
        running_var = running_var.float()
        save_mean = save_mean.float()
        save_invstd = save_invstd.float()

    dx, dweight, dbias = torch.ops.aten.native_batch_norm_backward(
        grad_out,
        x,
        weight,
        running_mean,
        running_var,
        save_mean,
        save_invstd,
        is_training,
        epsilon,
        output_mask=[True, True, True],
    )

    # For fp16 / bf16 inputs, NPU returns fp32 dweight/dbias, and the golden follows this convention.
    if orig_dtype in (torch.float16, torch.bfloat16):
        return dx.to(orig_dtype), dweight, dbias
    return dx, dweight, dbias
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

grad_out = torch.randn(2, 8, 32, 32, dtype=torch.float16, device="npu")
x = torch.randn(2, 8, 32, 32, dtype=torch.float16, device="npu")
weight = torch.randn(8, dtype=torch.float16, device="npu")
running_mean = torch.randn(8, dtype=torch.float16, device="npu")
running_var = torch.rand(8, dtype=torch.float16, device="npu")
save_mean = torch.randn(8, dtype=torch.float16, device="npu")
save_invstd = torch.rand(8, dtype=torch.float16, device="npu")

dx, dweight, dbias = cann_bench.batch_norm_grad_v3(
    grad_out, x, weight, running_mean, running_var, save_mean, save_invstd
)
```
