# aggregate_hidden_grad Operator API

## 1. Operator Overview

aggregate_hidden_grad operator implements the backward gradient calculation for the aggregation operation of hidden states.

**Main Use Cases**:
- Custom deep learning operators
- Model training and inference
- Computing acceleration for specific domains

**Operator Characteristics**:
- Difficulty level: L2 (Convolution)
- 4 inputs, 2 outputs, 0 attribute parameters
- Supports input in ND format

## 2. Operator Definition

### Formula

- Assuming that the shape of the gradient of the convolution input input, the gradient of the convolution output grad_output, and the gradient of the convolution input grad_input is [S, B, H], the shape of the weight is [W, H], i and j represent the indices on the S/B axis, k is the index within the convolution window W. Then the calculation can be expressed as:

  $$
  grad\_output\_masked[i,j] = mask[j,i] * grad\_output[i,j]
  $$

  $$
  grad\_input[i,j] = \sum_{k=0}^{W-1} grad\_output\_masked[i+k,j] * weight[W-1-k]
  $$

  $$
  grad\_weight[k] = \sum_{j=0}^{B-1}\sum_{i=0}^{S-1} grad\_output\_masked[i+W-1-k,j] * input[i,j]
  $$

  Where the padding for invalid positions is 0; the current W only supports 3.

### Special Cases

| Input | Output |
|------|------|
| Each dimension is the degenerate shape of 1. | In normal calculations, the output shape is the same as the input. |
| Empty tensors (with a dimension of 0) | undefined behavior, should be avoided |

## 3. API Specification

### Prototype

```python
cann_bench.aggregate_hidden_grad(Tensor grad_output, Tensor input, Tensor weight, Tensor? mask=None) -> (Tensor grad_input, Tensor grad_weight)
```

### Input Parameters

<table style="undefined;table-layout: fixed; width: 1565px">
  <colgroup>
    <col style="width: 146px">
    <col style="width: 135px">
    <col style="width: 326px">
    <col style="width: 246px">
    <col style="width: 275px">
    <col style="width: 101px">
    <col style="width: 190px">
    <col style="width: 146px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Usage Instructions</th>
      <th>Data Types</th>
      <th>Data format</th>
      <th>Dimension (shape)</th>
      <th>Discontinuous Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>grad_output</td>
      <td>Input</td>
      <td>Device-side aclTensor represents the gradient of the grouped convolution output output, corresponding to grad_output in the formula.</td>
      <td><ul><li>Empty Tensors are not supported.<li>Shape is [S, B, H].</ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>input</td>
      <td>Input</td>
      <td>Device-side aclTensor represents the grouped convolution input, corresponding to input in the formula.</td>
      <td><ul><li>Empty Tensors are not supported.<li>The shape and data type are consistent with grad_output.</ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>Input</td>
      <td>Device-side aclTensor represents the convolution weights, corresponding to weight in the formula.</td>
      <td><ul><li>Empty Tensors are not supported.<li>Shape is [W, H].<li>W currently only supports 3.<li>The data type must be consistent with grad_output.</ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>maskOptional</td>
      <td>Input</td>
      <td>Device-side aclTensor represents the output mask of the convolution operation, corresponding to mask in the formula.</td>
      <td><ul><li>Shape is [B, S].<li>Optional input, default value is None.</ul></td>
      <td>BOOL</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
  </tbody>
</table>


### Output

<table style="undefined;table-layout: fixed; width: 1565px">
  <colgroup>
    <col style="width: 146px">
    <col style="width: 135px">
    <col style="width: 326px">
    <col style="width: 246px">
    <col style="width: 275px">
    <col style="width: 101px">
    <col style="width: 190px">
    <col style="width: 146px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Usage Instructions</th>
      <th>Data Types</th>
      <th>Data format</th>
      <th>Dimension (shape)</th>
      <th>Discontinuous Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>grad_input</td>
      <td>Output</td>
      <td>Device-side aclTensor represents the gradient of the grouped convolution input input, corresponding to grad_input in the formula.</td>
      <td><ul><li>Empty Tensors are not supported.<li>The shape and data type are consistent with grad_output.</ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>grad_weight</td>
      <td>Output</td>
      <td>Device-side aclTensor represents the gradient of the grouped convolution input weight, corresponding to grad_weight in the formula.</td>
      <td><ul><li>Empty Tensors are not supported.<li>Shape is [W, H].<li>W currently only supports 3.<li>The data type must be consistent with grad_output.</ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
  </tbody>
</table>


### Data Types

| grad_output dtype | input dtype | weight dtype | mask dtype | grad_input dtype | grad_weight dtype |
|-------------------|-------------|--------------|------------|------------------|-------------------|
| float16 | float16 | float16 | bool | float16 | float16 |
| bfloat16 | bfloat16 | bfloat16 | bool | bfloat16 | bfloat16 |

### Constraints

- Input `grad_output`,`input` The shape is `[T, B, D]`.
- Input `weight` The shape is `[3, D]`.
- Optional inputs `mask` The shape is `[B, T]`The data type is bool.
- Output `grad_input` The shape is the same as `grad_output` The same.
- Output `grad_weight` The shape is the same as `weight` The same.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `ndim`(Number of input dimensions) | 2 ~ 3 | Cases: Actual measurement range |
| `dim_0`(Size of the 0 dimension) | 1 ~ 16384 | Cases: Actual measurement range |
| `dim_1`(Size of the 1 dimension) | 1 ~ 24576 | Cases: Actual measurement range |
| `dim_2`(Size of the 2 dimension) | 384 ~ 24576 | Cases: Actual measurement range |
| `dtype` | bfloat16, bool, float16 | Cases: Actual coverage |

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
from torch import Tensor


def aggregate_hidden_grad(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    mask: torch.Tensor = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Torch Golden reference implementation for the aggregate_hidden_grad operator.

    Perform backward gradient calculation for the aggregation operation on hidden states (causal convolution with width 3).

    Args:
        grad_output: Input the backward gradient, with shape [T, B, D].
        input: Input the forward result, with shape [T, B, D].
        weight: Convolution weights, with shape [3, D].
        mask: Optional mask tensor, with shape [B, T], data type bool.

    Returns:
        grad_input: Input gradient, with shape [T, B, D].
        grad_weight: Weight gradient, with shape [3, D].
    """
    dtype = grad_output.dtype
    grad_output = grad_output.to(torch.float32)
    input = input.to(torch.float32)
    weight = weight.to(torch.float32)

    if mask is not None:
        grad_output = grad_output.clone()
        grad_output[~mask.transpose(0, 1)] = 0

    grad_input0 = grad_output * weight[0].unsqueeze(0).unsqueeze(0)
    grad_input1 = grad_output * weight[1].unsqueeze(0).unsqueeze(0)
    grad_input2 = grad_output * weight[2].unsqueeze(0).unsqueeze(0)

    grad_input2[:-1, :, :] += grad_input1[1:, :, :]
    grad_input2[:-2, :, :] += grad_input0[2:, :, :]

    grad_weight = torch.stack(
        [
            (grad_output[2:, :, :] * input[:-2, :, :]).sum(dim=0).sum(dim=0),
            (grad_output[1:, :, :] * input[:-1, :, :]).sum(dim=0).sum(dim=0),
            (grad_output[:, :, :] * input[:, :, :]).sum(dim=0).sum(dim=0),
        ],
        dim=0,
    )

    grad_input2 = grad_input2.to(dtype)
    grad_weight = grad_weight.to(dtype)

    return grad_input2, grad_weight
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

grad_output = torch.randn(4096, 4, 768, dtype=torch.float16, device="npu")
input = torch.randn(4096, 4, 768, dtype=torch.float16, device="npu")
weight = torch.randn(3, 768, dtype=torch.float16, device="npu")
mask = torch.ones(4, 4096, dtype=torch.bool, device="npu")
grad_input, grad_weight = cann_bench.aggregate_hidden_grad(grad_output, input, weight, mask=mask)
```
