# ApplyAdamW Operator API

## 1. Operator Overview

AdamW optimizer implementation, decoupling weight decay.

**Main Use Cases**:
- Optimization of deep learning model parameters, especially the training of Transformer-like models.
- Decoupling weight decay regularization to avoid coupling issues between L2 regularization and adaptive learning rates.
- Optimizer implementation for large-scale pre-trained models (such as GPT, BERT).

**Operator Characteristics**:
- Difficulty level: L2 (FusedComposite)
- Four-input (var, grad, m, v) single-output (y), element-wise operation, output shape consistent with input.
- Supports 1 - 8 dimensional tensors.

## 2. Operator Definition

### Formula

$$
m_t = \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot grad
$$

$$
v_t = \beta_2 \cdot v_{t-1} + (1 - \beta_2) \cdot grad^2
$$

$$
\hat{m} = \frac{m_t}{1 - \beta_1^t}
$$

$$
\hat{v} = \frac{v_t}{1 - \beta_2^t}
$$

$$
var_t = var_{t-1} - lr \cdot \left( \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon} + weight\_decay \cdot var_{t-1} \right)
$$

where:
- $m_t$ For first-order moment estimation (momentum).
- $v_t$ For second-order moment estimation.
- $\hat{m}$,$\hat{v}$ For moment estimation with bias correction.
- Weight decay (weight_decay) acts directly on parameters in a decoupled manner.

## 3. API Specification

### Prototype

```python
cann_bench.apply_adam_w(Tensor var, Tensor grad, Tensor m, Tensor v, float lr, float beta1, float beta2, float weight_decay, float epsilon=1e-8, int step=1, bool maximize=false) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| var | Tensor | Required | Variable tensors (parameters to be optimized). |
| grad | Tensor | Required | Gradient tensors. |
| m | Tensor | Required | First-order moment tensors (momentum). |
| v | Tensor | Required | Second-order moment tensors. |
| lr | float | Required | Learning rate. |
| beta1 | float | Required | Exponential decay rate for first-order moment estimation (default: 0.9). |
| beta2 | float | Required | Exponential decay rate for second-order moment estimation (default: 0.999). |
| weight_decay | float | Required | Weight decay coefficient (decoupled). |
| epsilon | float | 1e-8 | Numerical stability constant. |
| step | int | 1 | Current optimization step t, used for bias correction denominator (1 - beta^t); default: 1 equivalent to single-step update. |
| maximize | bool | false | Whether to maximize the objective function (default: minimize). |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as input var. | Same as input var. | Updated variables. |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float32 | float32 |
| float16 | float16 |
| bfloat16 | bfloat16 |

### Constraints

- The shape and dtype of the four tensors var, grad, m, v must be exactly consistent.
- Supports 1 - 8 dimensional tensors.
- Output shape must be exactly the same as the input var's shape, and the output dtype must be the same as the input.
- `beta1`,`beta2` Value range is typically [0, 1).
- `epsilon` Used to prevent division by zero, usually a very small positive number is taken.
- When `maximize=true` When updating direction is reversed (for maximizing the objective function)
- `step` Default is 1 (default is used when cases.yaml is not provided); denominator in formula `1 - beta^step` Degrades to when step = 1 `1 - beta`Compatible with historical baselines; multi-step training scenarios are provided by the caller as needed

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `var/grad/m/v` Number of dimensions (ndim) | 1 ~ 8 | cases.csv tested with 1 ~ 5; shapes/dtypes of the four tensors must be consistent |
| `var/grad/m/v` Single-dimensional size | 1 ~ 1048576 | cases.csv measured for 2 to 1000003 |
| `var/grad/m/v` Total number of elements | 1 ~ 256M | cases.csv tested with ~1M ~ ~47M  |
| `lr` | 0.0 ~ 1.0 | cases.csv measured for 1e-4 to 0.1 |
| `beta1` | 0.0 ~ 1.0 | cases.csv tested with 0.0 ~ 0.99; value range `[0, 1)` |
| `beta2` | 0.0 ~ 1.0 | cases.csv tested with 0.5 ~ 0.999; value range `[0, 1)` |
| `weight_decay` | 0.0 ~ 1.0 | cases.csv measured for 0.0 to 0.5 |
| `epsilon` | 0.0 ~ 1.0 | cases.csv tested with 0.0 ~ 1e-4; usually takes a very small positive number (default is 1e-8) |
| `maximize` | `false` / `true` | cases.csv covers two values`true` When updating direction is reversed |

Constraint: shapes and dtype of the four tensors must be exactly consistent; output `var/grad/m/v` Shape/dtype must be consistent with `y` Bias correction: Denominator takes an exponential with step `var` Consistent.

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
PyTorch golden reference implementation of ApplyAdamW.

AdamW optimizer implementation, decoupled from weight decay
Formula:
    m_t = beta1 * m_{t-1} + (1 - beta1) * grad
    v_t = beta2 * v_{t-1} + (1 - beta2) * grad^2
    m_hat = m_t / (1 - beta1^t)
    v_hat = v_t / (1 - beta2^t)
    var_t = var_{t-1} - lr * (m_hat / (sqrt(v_hat) + eps) + weight_decay * var_{t-1})
"""
def apply_adam_w(
    var: torch.Tensor,
    grad: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    lr: float,
    beta1: float,
    beta2: float,
    weight_decay: float,
    epsilon: float = 1e-8,
    step: int = 1,
    maximize: bool = False,
) -> torch.Tensor:
    """
    AdamW optimizer implementation, decoupled from weight decay

    Args:
        var/grad/m/v: Four tensor inputs, with consistent shape/dtype
        lr/beta1/beta2/weight_decay/epsilon: See above
        step: Current optimization step count t, default 1
        maximize: Whether to maximize the objective function

    Returns:
        Updated variables
    """
    input_dtype = var.dtype
    if input_dtype in (torch.float16, torch.bfloat16):
        compute_dtype = torch.float32
    else:
        compute_dtype = input_dtype

    var = var.to(compute_dtype)
    grad = grad.to(compute_dtype)
    m = m.to(compute_dtype)
    v = v.to(compute_dtype)

    m_new = beta1 * m + (1 - beta1) * grad
    v_new = beta2 * v + (1 - beta2) * grad * grad
    # Bias correction: The denominator is taken to an exponential power step by step.
    m_hat = m_new / (1 - beta1 ** step)
    v_hat = v_new / (1 - beta2 ** step)
    update = m_hat / (v_hat.sqrt() + epsilon)
    if weight_decay != 0:
        update = update + var * weight_decay
    result = var + lr * update if maximize else var - lr * update

    if input_dtype in (torch.float16, torch.bfloat16):
        return result.to(input_dtype)
    return result
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

var = torch.randn(1024, 1024, dtype=torch.float32, device="npu")
grad = torch.randn(1024, 1024, dtype=torch.float32, device="npu")
m = torch.zeros(1024, 1024, dtype=torch.float32, device="npu")
v = torch.zeros(1024, 1024, dtype=torch.float32, device="npu")

y = cann_bench.apply_adam_w(var, grad, m, v, lr=0.001, beta1=0.9, beta2=0.999, weight_decay=0.01)
y = cann_bench.apply_adam_w(var, grad, m, v, lr=0.001, beta1=0.9, beta2=0.999, weight_decay=0.0, epsilon=1e-8, maximize=True)
```
