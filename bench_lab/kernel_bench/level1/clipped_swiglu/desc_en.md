# ClippedSwiglu Operator API

## 1. Operator Overview

Clipped SwiGLU activation function for Swish gating linear units with truncation. Compared to the standard SwiGLU, it adds parameters such as limit, scaling factor (alpha), bias, group index (group_index), and interleaved method, to support the variant SwiGLU used in GPT - OSS models, as well as the group scenario of MoE models.

**Main Use Cases**:
- Variant SwiGLU activation in large models such as GPT - OSS.
- MoE (Mixture of Experts) Model Group Gating Activation
- Activation function scenarios requiring truncation control

**Operator Characteristics**:
- Difficulty level: L1 (Elementwise)
- 1 required inputs + 1 optional inputs, 1 outputs, 5 attribute parameters
- Supports input in ND format
- Supports both interleaved and sequential splitting modes
- Supports FLOAT16 and BFLOAT16 data types

## 2. Operator Definition

### Formula

For a given input tensor x (with [d0, d1,..., dn] dimensions), using dim as the splitting axis:

1. **Consolidation axis**: Combine x based on dim into [pre, cut, after], and then combine cut and after into [pre, cut*after].

2. **Group filtering**(Optional): Filter pre-axis based on group_index
$$
sum = \text{Sum}(group\_index), \quad x = x[:sum, :]
$$

3. **Splitting**:
  - interleaved=true (interleaved splitting):$A = x[:, ::2], \ B = x[:, 1::2]$
  - interleaved=false (sequential splitting):$A = x[:, :h], \ B = x[:, h:]$, where $h = cut*after / 2$

4. **Variant SwiGLU calculation**:
$$
A = A.clamp(max=limit)
$$
$$
B = B.clamp(-limit, limit)
$$
$$
y = A \cdot sigmoid(alpha \cdot A) \cdot (B + bias)
$$

5. **Reshaping**: The dimension of y is the same as the original x. The size of the dim axis is half of x.

## 3. API Specification

### Prototype

```python
cann_bench.clipped_swiglu(Tensor x, Tensor group_index=None, int64 dim=-1, float alpha=1.702, float limit=7.0, float bias=1.0, bool interleaved=true) -> Tensor y
```

### Input Parameters

| Parameter | Input/Output | Description | Data Types | Data format |
|--------|----------|------|---------|---------|
| x | Input | Input tensor, the dim corresponding dimension must be even | FLOAT16 / BFLOAT16 | ND |
| group_index | Optional inputs | MoE group index, 1 dimension with no more than 1024 elements | INT64 | ND |
| dim | Attributes | Dimension sequence for consolidation and splitting, value range [-x.dim(), x.dim()-1], default -1 | INT64 | - |
| alpha | Attributes | Variant SwiGLU parameters, default 1.702 | FLOAT | - |
| limit | Attributes | Threshold, must be > 0, default 7.0 | FLOAT | - |
| bias | Attributes | Bias parameter, default 1.0 | FLOAT | - |
| interleaved | Attributes | true=interleaved splitting, false=sequential splitting, default true | BOOL | - |

### Output

| Parameter | Input/Output | Description | Data Types | Data format |
|--------|----------|------|---------|---------|
| y | Output | Output tensor, the dim corresponding dimension is half of x | Consistent with x | ND |

### Constraints

- x must be even in the dim corresponding dimension
- group_index is a dimension of 1, with the number of elements ≤ 1024
- The limit must be > 0
- Supports x for FLOAT16, BFLOAT16, and FLOAT32, but performance verification is only required for FLOAT16 and BFLOAT16 scenarios

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| Number of dimensions of x | 1 ~ 8 | Format of ND |
| dim | [-x.dim(), x.dim()-1] | Default: -1 |
| Length of group_index | ≤ 1024 | Optional inputs |
| alpha | > 0 | Default: 1.702 |
| limit | > 0 | Default: 7.0 |
| interleaved | true / false | Default: true |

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


def clipped_swiglu(x: torch.Tensor, group_index: Optional[torch.Tensor] = None,
                    dim: int = -1, alpha: float = 1.702,
                    limit: float = 7.0, bias: float = 1.0,
                    interleaved: bool = True):
    """
    Truncated Swish gating linear unit activation function.

    Args:
        x: Input tensor, data type either float16 or bfloat16.
        group_index: Optional, MoE group index, 1-dimensional INT64 tensor, None indicates no grouping used.
        dim: Dimension sequence for combined axes and segmentation, default is -1.
        alpha: SwiGLU parameters, default is 1.702.
        limit: Threshold value, default is 7.0.
        bias: Bias parameter, default is 1.0.
        interleaved: true=parity segmentation, false=front-back segmentation, default is true.

    Returns:
        y: Output tensor, dim corresponds to half of x, data type consistent with x.
    """
    dim = dim if dim >= 0 else dim + x.dim()
    dtype = x.dtype
    if x.dtype in [torch.bfloat16, torch.float16]:
        x = x.to(torch.float32)
    shape = list(x.shape)
    if x.ndim > 1:
        if dim != 0:
            dim1 = int(torch.prod(torch.tensor(shape[:dim])).item())
            x = x.reshape(dim1, int(torch.prod(torch.tensor(shape[dim:])).item())).clone()
        else:
            x = x.reshape(1, int(torch.prod(torch.tensor(shape[dim:])).item())).clone()
    else:
        x = x.reshape(1, shape[0]).clone()
    group = x.shape[0]
    if group_index is not None:
        group = min(int(torch.sum(group_index).item()), x.shape[0])
    x_tensor = x[:group]
    remain_tensor = torch.zeros_like(x[group:, :x.shape[1] // 2])
    if interleaved:
        x_glu = x_tensor[..., ::2]
        x_linear = x_tensor[..., 1::2]
    else:
        out = torch.chunk(x_tensor, 2, dim=-1)
        x_glu = out[0]
        x_linear = out[1]
    x_glu = x_glu.clamp(min=None, max=limit)
    x_linear = x_linear.clamp(min=-limit, max=limit)
    sigmoid_part = torch.sigmoid(alpha * x_glu)
    result = x_glu * sigmoid_part * (x_linear + bias)
    result = torch.cat((result, remain_tensor), dim=0)
    res_shape = list(shape)
    res_shape[dim] = res_shape[dim] // 2
    if result.numel() != 0:
        result = result.reshape(res_shape)
    return result.to(dtype)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(20, 20, 4, 4, 48, 120, dtype=torch.float16, device="npu")
group_index = torch.randint(1, 122, (53,), dtype=torch.int64, device="npu")
out = cann_bench.clipped_swiglu(
    x,
    group_index=group_index,
    dim=-2,
    alpha=1.0,
    limit=3.0,
    bias=1.0,
    interleaved=False,
)
# out shape: [20, 20, 4, 4, 48, 60]
```
