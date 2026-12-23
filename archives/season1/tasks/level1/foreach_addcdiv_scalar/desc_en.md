# ForeachAddcdivScalar Operator API

## 1. Operator Overview

ForeachAddcdivScalar operator performs element-wise addition, subtraction, and multiplication operations on multiple tensor lists, which is a common operation in optimizers such as Adam.

**Main Use Cases**:
- Parameter update step of Adam/AdamW optimizer
- Scenarios where addcdiv operation needs to be performed on multiple sets of parameters simultaneously
- Batch parameter update in distributed training

**Operator Characteristics**:
- Difficulty level: L1 (FusedComposite)
- Three sets of TensorList inputs, element-wise composite operations, output TensorList with the same shape as the input

## 2. Operator Definition

### Formula

For the $i$ Number of tensors:

$$
y_i = x1_i + \frac{x2_i}{x3_i} \cdot scalar
$$

## 3. API Specification

### Prototype

```python
cann_bench.foreach_addcdiv_scalar(Tensor[] x1, Tensor[] x2, Tensor[] x3, float scalar) -> Tensor[] y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x1 | Tensor[] | Required | The 1th input tensor list (TensorList), the addend |
| x2 | Tensor[] | Required | The 2th input tensor list (TensorList), the numerator of the divisor |
| x3 | Tensor[] | Required | The 3th input tensor list (TensorList), the denominator of the divisor |
| scalar | float | Required | Scaling factor |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Has the same shape as the elements of the input TensorList | Has the same data type as the input | List of composite operations for each element |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- The lengths of x1, x2, and x3 must be the same for three TensorLists
- The shape of the tensors in corresponding positions must be consistent
- The data types of the tensors in the list must be consistent
- The elements in x3 should not be zero (division by zero will result in inf/nan)

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| Length of TensorList`L`) | 1 ~ 64 | cases.csv is tested against 1 ~ 4; the lengths of the lists x1, x2, and x3 must be the same |
| Number of dimensions of each tensor | 1 ~ 8 | cases.csv is tested for 1D to 5D |
| Size of each dimension of each tensor | 1 ~ 1048576 | cases.csv measured for each dimension from 2 to 8193 (including 1D tensor length 1000003) |
| Total number of elements in each tensor | 1 ~ 64M | cases.csv measured from ~1M to 64M |
| `scalar` | -1024.0 ~ 1024.0 | cases.csv is tested against -1.0 ~ 2.0 (including special values like inf/nan) |

Constraint: The shapes and data types of x1[i], x2[i], and x3[i] must be consistent; the elements in x3 should not be zero.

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

def foreach_addcdiv_scalar(
    x1: List[torch.Tensor], x2: List[torch.Tensor], x3: List[torch.Tensor], scalar: float
) -> List[torch.Tensor]:
    """
    Performing element-wise addition, multiplication, and division operations on multiple tensors

    Formula: y_i = x1_i + (x2_i / x3_i) * scalar

    Args:
        x1: List of input tensors, 1-th (TensorList)
        x2: List of input tensors, 2-th (TensorList)
        x3: List of input tensors, 3-th (TensorList)
        scalar: Scaling factor

    Returns:
        List of output tensors
    """

    # FP16 / BF16 is first upgraded to FP32 for calculation to ensure accuracy
    input_dtype = x1[0].dtype if x1 else torch.float32
    compute_dtype = torch.float32 if input_dtype in (torch.float16, torch.bfloat16) else input_dtype

    x1_compute = [t.to(compute_dtype) for t in x1]
    x2_compute = [t.to(compute_dtype) for t in x2]
    x3_compute = [t.to(compute_dtype) for t in x3]

    y = [x1_i + (x2_i / x3_i) * scalar for x1_i, x2_i, x3_i in zip(x1_compute, x2_compute, x3_compute)]

    # After calculation, returns the input dtype
    if input_dtype in (torch.float16, torch.bfloat16):
        return [t.to(input_dtype) for t in y]
    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x1 = [torch.randn(1024, 1024, dtype=torch.float32, device="npu")]
x2 = [torch.randn(1024, 1024, dtype=torch.float32, device="npu")]
x3 = [torch.rand(1024, 1024, dtype=torch.float32, device="npu") + 0.1]  # Avoid division by zero
y = cann_bench.foreach_addcdiv_scalar(x1, x2, x3, scalar=1.0)
```
