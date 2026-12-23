# GroupNorm Operator API

## 1. Operator Overview

Calculate group-normalized values.

**Main Use Cases**:
- Normalization layers in computer vision models (ResNeXt, EfficientNet, etc.)
- When the batch size is small, it replaces BatchNorm (GroupNorm does not depend on batch statistics)
- Normalization layers in generative models (GAN, Diffusion Model)

**Operator Characteristics**:
- Difficulty level: L2 (Normalization)
- Three-input (x, gamma, beta) single-output, involving multiple steps such as grouping, mean calculation, variance calculation, normalization, and affine transformation.
- Divide the channel dimension into num_groups groups, with each group independently calculating mean and variance.

## 2. Operator Definition

### Formula

**Basic formula**:

$$
y = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \gamma + \beta
$$

The mean and variance are calculated per group:

$$
\mu_g = \frac{1}{|S_g|}\sum_{i \in S_g} x_i, \quad \sigma_g^2 = \frac{1}{|S_g|}\sum_{i \in S_g}(x_i - \mu_g)^2
$$

where:
- `S_g` For the elements contained in the g-th group (all spatial positions of the same group's channels)
- `num_groups` The number of groups must be divisible by num_groups.
- `gamma` and `beta` These are the scaling and bias parameters per channel, with shape of (C,).
- `epsilon` These are parameters for numerical stability to prevent division by zero.

## 3. API Specification

### Prototype

```python
cann_bench.group_norm(Tensor x, Tensor gamma, Tensor beta, int num_groups, float epsilon) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensor, with shape of (N, C,...) |
| gamma | Tensor | Required | Scaling parameters, with shape of (C,) |
| beta | Tensor | Required | Bias parameters, with shape of (C,) |
| num_groups | int | Required | Number of groups |
| epsilon | float | 1e-5 | Numerical stability parameters |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as input x | Same as input x | Grouped normalized tensor |

### Data Types

| x dtype | gamma dtype | beta dtype | Output dtype |
|---------|------------|-----------|-----------|
| float16 | float16 | float16 | float16 |
| float32 | float32 | float32 | float32 |
| bfloat16 | bfloat16 | bfloat16 | bfloat16 |

### Constraints

- The shape of x is (N, C,...) or (N, C), where N is the batch size and C is the number of channels
- C must be divisible by num_groups
- The shape of gamma and beta is (C,), and the dtype should be the same as x
- When num_groups = 1, it is equivalent to LayerNorm (normalization for all channels)
- When num_groups = C, it is equivalent to InstanceNorm (independent normalization for each channel)
- Attention to numerical stability: when the variance within a group is extremely small, the normalization result may be unstable

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `N` (batch) | 1 ~ 2048 | cases.csv measured for 1 to 1023 |
| `C`(Channel) | 1 ~ 1024 | cases.csv is measured to be approximately equal to 31 ~ 513; it must be divisible by `num_groups` Spatial dimensions |
| Spatial dimensions (`H`, `W`, ...) | 1 ~ 512 | cases.csv was tested from 5 to 480; 2D is supported `(N, C)`, 3D `(N, C, L)`, 4D `(N, C, H, W)`, 5D `(N, C, D, H, W)` etc. |
| `num_groups` | 1 ~ 64 | cases.csv measured 1 ~ 32; must be divisible `C`= 1 is equivalent to LayerNorm, =C is equivalent to InstanceNorm |
| `epsilon` | 1e-8 ~ 1 | cases.csv is measured to be approximately equal to 1e-8 ~ 1e-3; it must be > 0 |

Constraints:`C % num_groups == 0`;`gamma`,`beta` The shape is `(C,)` and the dtype is the same as `x` Consistent.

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
PyTorch golden reference implementation of GroupNorm.

Calculate group normalization

Formula:
    y = (x - mean) / sqrt(var + eps) * gamma + beta

Reference for PyTorch and API: torch.nn.functional.group_norm.
    https://pytorch.org/docs/stable/generated/torch.nn.functional.group_norm.html

Parameters:
    - x: (N, C,...) Enter the number of sheets, N=batch size, C= number of channels
    - gamma: (C,) Scale Parameters
    - beta: (C,) Distortion parameters
    - num_groups: Int - Group Number, C must be able to be divided by num_groups
    - epsilon: float, default 1e-5 - Numerical stability parameters
"""


def group_norm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    num_groups: int,
    epsilon: float = 1e-5
) -> torch.Tensor:
    """
    Calculate group normalization

    Args:
        x: Input tensor, shape (N, C,...) or (N, C)
           N = batch size, C = number of channels
           C must be divisible by num_groups
        gamma: Scaling parameter, shape (C,)
        beta: Bias parameter, shape (C,)
        num_groups: Number of groups, dividing C channels into num_groups groups
                    Calculate mean and variance independently within each group
        epsilon: Numerical stability parameter, prevents division by zero
                 Default value: 1e-5

    Returns:
        Tensor after group normalization, same shape as the input

    Examples:
        >>> x = torch.randn(8, 32, 64, 64)
        >>> gamma = torch.ones(32)
        >>> beta = torch.zeros(32)
        >>> y = group_norm(x, gamma, beta, num_groups=8, epsilon=1e-5)
    """
    y = torch.nn.functional.group_norm(
        input=x,
        num_groups=num_groups,
        weight=gamma,
        bias=beta,
        eps=epsilon
    )

    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(8, 32, 64, 64, dtype=torch.float32, device="npu")
gamma = torch.ones(32, dtype=torch.float32, device="npu")
beta = torch.zeros(32, dtype=torch.float32, device="npu")

y = cann_bench.group_norm(x, gamma, beta, num_groups=8, epsilon=1e-5)
y = cann_bench.group_norm(x, gamma, beta, num_groups=4, epsilon=1e-5)
y = cann_bench.group_norm(x, gamma, beta, num_groups=32, epsilon=1e-5)
```
