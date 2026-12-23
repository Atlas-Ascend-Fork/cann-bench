# MoeGatingTopKBackward Operator API

## 1. Operator Overview

Complete the backward gradient calculation for MoE (Mixture of Experts) gating Top-K selection. This operator is the inverse operator of MoeGatingTopK. Based on the normalized score output by the forward operator (xNorm), the upstream gradient (gradY), and expert indices (expertIdx), it calculates the gradient of the input score matrix (gradX). Supports sigmoid mode (normType = 1).

**Main Use Cases**:
- Backward gradient calculation for gating routing in MoE model
- Training of large-scale sparse expert models
- Gradient backpropagation for Top-K expert selection strategy

**Operator Characteristics**:
- Difficulty level: L2 (MoE)
- 3 inputs, 1 outputs, 4 attribute parameters
- Supports input in ND format
- Optional attributes: renorm, norm_type, routed_scaling_factor, eps

## 2. Operator Definition

### Formula

**Step 1: Scale the upstream gradient**

$$
gradYScaled_{ip} = routedScalingFactor \cdot gradY_{ip}
$$

**Step 2: Gather the forward normalized scores**

$$
wPrime_{ip} = xNorm_{i,\ expertIdx_{ip}}
$$

**Step 3: Calculate the normalized denominator**

$$
D_i = \sum_{p=1}^{K} wPrime_{ip} + eps
$$

**Step 4: Normalize**

$$
w_{ip} = \frac{wPrime_{ip}}{D_i}
$$

**Step 5: Renormalize in reverse**

$$
\beta_i = \sum_{p=1}^{K} w_{ip} \cdot gradYScaled_{ip}
$$

$$
gradWPrime_{ip} = \frac{gradYScaled_{ip} - \beta_i}{D_i}
$$

**Step 6: Scatter back to the full dimension**

$$
gradNormX_{in} = \sum_{p:\ expertIdx_{ip}=n} gradWPrime_{ip}
$$

**Step 7: Reverse sigmoid operation**

$$
gradX_{in} = xNorm_{in} \cdot (1 - xNorm_{in}) \cdot gradNormX_{in}
$$

## 3. API Specification

### Prototype

```python
cann_bench.moe_gating_top_k_backward(Tensor x_norm, Tensor grad_y, Tensor expert_idx, int64 renorm=0, int64 norm_type=0, float routed_scaling_factor=1.0, float eps=1e-20) -> Tensor grad_x
```

### Input Parameters

| Parameter | Input/Output | Description | Usage Instructions | Data Types | Data format | Dimension (shape) | Discontinuous Tensor |
|--------|----------|------|---------|---------|---------|------------|-------------|
| x_norm | Input | Input for calculation | The input should be a 2D Tensor with dimensions [M,N]. The number of experts (last dimension) should not exceed 2048. Empty Tensors are not supported. | FLOAT32 | ND | 2 | Supported |
| grad_y | Input | Gradient of yOut output by the forward operator | The input should be a 2D Tensor with dimensions [M,K], 0 <K<=N. Empty Tensors are not supported. | FLOAT16/BFLOAT16/FLOAT32 | ND | 2 | Not supported |
| expert_idx | Input | Output of the forward operator, expertIdxOut, corresponding to the indices of the top-k experts | The shape should match grad_y. Empty Tensors are not supported. | INT32 | ND | 2 | Not supported |
| renorm | Input | Renorm flag | Currently, only 0 is supported. It indicates that normalization is performed first, followed by Top-K calculation. | INT64 | - | - | - |
| norm_type | Input | Type of the norm function | 1 indicates the use of the Sigmoid function, 0 indicates the Softmax function. Currently, only 1 is supported. | INT64 | - | - | - |
| routed_scaling_factor | Input | Calculate the scaling factor used by yOut. | The default value is 1.0. | DOUBLE | - | - | - |
| eps | Input | The eps coefficient used in forward calculation. | The default value is 1e-20. | DOUBLE | - | - | - |


### Output

| Parameter | Input/Output | Description | Usage Instructions | Data Types | Data format | Dimension (shape) | Discontinuous Tensor |
|--------|----------|------|---------|---------|---------|------------|-------------|
| grad_x | Output | The gradient of the input parameter x for the forward operator. | The data type must be consistent with grad_y, and the shape must be consistent with x_norm. | FLOAT16/BFLOAT16/FLOAT32 | ND | 2 | Not supported |


### Data Types

| x_norm dtype | grad_y dtype | expert_idx dtype | grad_x dtype |
|-------------|-------------|-----------------|-------------|
| float32 | float32 | int32 | float32 |
| float32 | bfloat16 | int32 | bfloat16 |
| float32 | float16 | int32 | float16 |

### Constraints

- x_norm only supports the float32 type. The output type of grad_x is consistent with grad_y.
- All Tensor inputs are 2D, in the format of ND.
- The last dimension of x_norm (number of experts N) should not be greater than 2048.
- The shape of expert_idx must be consistent with grad_y, both being [M, K].
- Currently, only renorm= 0 is supported. norm_type = 1 (Sigmoid mode).
- The index values in expert_idx must be within the range of [0, N-1].

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| M (number of tokens, 0 dimension) | 1 ~ 512000 | The 0 dimension of x_norm / grad_y / expert_idx |
| N (number of experts, x_norm 1 dimension) | 2 ~ 2048 | Kernel restriction: N ≤ 2048 |
| K (number of top-k items, grad_y 1 dimension) | 1 ~ N | 0 < K ≤ N |
| x_norm dtype | float32 | Only float32 is supported. |
| grad_y dtype | float16, bfloat16, float32 | Determines the output dtype |
| expert_idx dtype | int32 | Only int32 is supported. |
| renorm | 0 | Currently, only 0 is supported. |
| norm_type | 1 | Currently, only 1 (Sigmoid) is supported. |
| routed_scaling_factor | Any positive floating-point number | Default: 1.0 |
| eps | Any positive floating-point number | Default: 1e-20 |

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
from typing import Optional
import sys
def moe_gating_top_k_backward(x_norm: torch.Tensor, grad_y: torch.Tensor, expert_idx: torch.Tensor,
                               renorm: int = 0, norm_type: int = 1,
                               routed_scaling_factor: float = 1.0, eps: float = 1e-20
):
    """
    MoE Gating Top-K backpropagation (implemented as a regular function), currently only for sigmoid mode

    Args:
        x_norm: Forward normalized score [M, N], float32 (sigmoid output)
        grad_y: Upstream gradient [M, K], data types support float16, bfloat16, float32
        expert_idx: Forward selected expert index [M, K], int32
        renorm: Not used, parameters retained
        norm_type: Normalization method (1 - sigmoid, otherwise - softmax), currently only supports 1
        routed_scaling_factor: Scaling factor for final weights, float32
        eps: Small constant to prevent division by zero, float32

    Returns:
        grad_x: Gradient of input score matrix for [M, N], data type consistent with grad_y
    """
    # Convert to float32 for calculation
    grad_y_fp32 = grad_y.float() if grad_y.dtype != torch.float32 else grad_y.clone()
    x_norm_fp32 = x_norm.float() if x_norm.dtype != torch.float32 else x_norm.clone()
    grad_y_scaled = grad_y_fp32 * routed_scaling_factor  # [M, K]

    # Step 2: Gather forward normalized scores (w')
    w_prime = x_norm_fp32.gather(1, expert_idx.long())  # [M, K]
    if norm_type == 1:
        D = w_prime.sum(dim=-1, keepdim=True) + eps  # [M, 1]

        inv_D = 1.0 / D  # [M, 1]

        w = w_prime * inv_D  # [M, K]
        beta = (w * grad_y_scaled).sum(dim=-1, keepdim=True)  # [M, 1]
        grad_w_prime = (grad_y_scaled - beta) * inv_D  # [M, K]
    else:
        # Softmax mode (reserved)
        grad_w_prime = grad_y_scaled

    # Step 3: Scatter back to the full dimension [M, N]
    grad_norm_x = torch.zeros_like(x_norm_fp32)
    grad_norm_x.scatter_(1, expert_idx.long(), grad_w_prime)


    # Step 4: Sigmoid backward: grad_x = x_norm * (1 - x_norm) * grad_norm_x
    if norm_type == 1:
        grad_x = x_norm_fp32 * (1.0 - x_norm_fp32) * grad_norm_x
    else:
        # Softmax backward (reserved)
        grad_x = grad_norm_x

    # Convert back to the original data type
    return grad_x.to(grad_y.dtype)

```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x_norm = torch.randn(2048, 192, dtype=torch.bfloat16, device="npu")
grad_y = torch.randn(192, dtype=torch.bfloat16, device="npu")
grad_x = cann_bench.moe_gating_top_k_backward(x_norm, grad_y, expert_idx, renorm=0, norm_type=1, routed_scaling_factor=1.0, eps=1e-20)
```
