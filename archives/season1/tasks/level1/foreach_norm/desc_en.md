# ForeachNorm Operator API

## 1. Operator Overview

The operator for ForeachNorm performs a norm operation on each tensor in the input tensor list (TensorList), supporting various norm orders.

**Main Use Cases**:
- Calculation of gradient norm in gradient clipping
- Monitoring of parameter norm in the optimizer
- Weight norm constraints in model regularization

**Operator Characteristics**:
- Difficulty level: L1 (Reduction)
- Input is a list of tensors; calculates the norm independently for each tensor, and outputs a list of scalar tensors
- Supports input in ND format

## 2. Operator Definition

### Formula

**General p-norm**:

$$
y = \left(\sum_i |x_i|^p\right)^{1/p}
$$

### Common norms

| Norm order (scalar) | Formula | Meaning |
|-------------------|------|------|
| 0 | $\sum_i \mathbb{1}(x_i \neq 0)$ | L0 Norm (Number of Non-Zero Elements) |
| 1 | $\sum_i \|x_i\|$ | L1 Norm (Sum of Absolute Values) |
| 2 | $\sqrt{\sum_i x_i^2}$ | L2 Norm (Euclidean Distance) |
| inf | $\max_i \|x_i\|$ | Infinite Norm (Maximum Absolute Value) |

## 3. API Specification

### Prototype

```python
cann_bench.foreach_norm(Tensor[] x, float scalar) -> Tensor[] y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor[] | Required | List of Input Tensors (TensorList) |
| scalar | float | Required | Order of Norm |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Each Element Is a Scalar Tensor | Has the same data type as the input | List of Norm Results for Each Input Tensor |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- Input is TensorList; Norm is calculated independently for each tensor in the list
- The data types of the tensors in the list must be consistent
- `scalar` Supports positive, negative, 0, inf, and other values
- Negative-order norms require non-zero input elements

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| Length of TensorList`L`) | 1 ~ 64 | cases.csv measured for 1 to 4 |
| Number of dimensions of each tensor | 1 ~ 8 | cases.csv is tested for 1D to 5D |
| Size of each dimension of each tensor | 1 ~ 1048576 | cases.csv measured in 2 to 1000003 across dimensions |
| Total number of elements in each tensor | 1 ~ 48M | cases.csv measured in ~1M to ~47M for each tensor |
| `scalar`(Order of Norm) | -1024.0 ~ 1024.0 | cases.csv measured in -1.0 to 5.0 (including inf); non-zero input elements required for negative-order or 0-order norms |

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
from typing import List

def foreach_norm(
    x: List[torch.Tensor], scalar: float
) -> List[torch.Tensor]:
    """
    Performing norm operations on each tensor in the input tensor list

    Formula: y = (sum |x_i|^p)^(1/p)

    Args:
        x: Input tensor list (TensorList)
        scalar: Norm order

    Returns:
        List of output tensors, with the norm result for each tensor
    """

    # Detect input dtype
    input_dtype = x[0].dtype if x else torch.float32

    # FP16/BF16 inputs need to be upgraded to FP32 for accuracy
    # FP32/FP64 inputs remain unchanged
    if input_dtype in (torch.float16, torch.bfloat16):
        compute_dtype = torch.float32
    else:
        compute_dtype = input_dtype

    # Convert to calculation accuracy
    x_compute = [t.to(compute_dtype) for t in x]

    y = [torch.norm(tensor, p=scalar) for tensor in x_compute]

    # Return to original dtype
    if input_dtype in (torch.float16, torch.bfloat16):
        return [t.to(input_dtype) for t in y]
    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

t1 = torch.randn(1024, 1024, dtype=torch.float32, device="npu")
t2 = torch.randn(2048, 512, dtype=torch.float32, device="npu")
y = cann_bench.foreach_norm([t1, t2], scalar=2.0)  # L2 Norm
```
