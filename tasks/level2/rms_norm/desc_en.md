# RmsNorm Operator API

## 1. Operator Overview

Calculate RMS (root mean square) normalization.

**Main Use Cases**:
- Normalization layer in large language models (LLaMA, Gemma, etc. uses RMSNorm instead of LayerNorm)
- Pre-normalization in Transformer architecture
- Saves computation of mean value, improving inference efficiency compared to LayerNorm

**Operator Characteristics**:
- Difficulty level: L2 (Normalization)
- Dual input (x and gamma) single output, involving multiple calculations such as square, mean, square root, division, multiplication
- Normalization along the last dimension, with gamma as a learnable scaling parameter

## 2. Operator Definition

### Formula

**Basic formula**:

$$
y = \frac{x}{\sqrt{\text{mean}(x^2) + \epsilon}} \cdot \gamma
$$

Expressed as:

$$
y_i = \frac{x_i}{\sqrt{\frac{1}{D}\sum_{j=1}^{D}x_j^2 + \epsilon}} \cdot \gamma_i
$$

where:
- `D` Size of the last dimension (normalization dimension)
- `epsilon` These are parameters for numerical stability to prevent division by zero.
- `gamma` Scaling parameter per element, with shape of (D,)
- Different from LayerNorm, RMSNorm does not calculate the mean, nor has a bias (beta) parameter

## 3. API Specification

### Prototype

```python
cann_bench.rms_norm(Tensor x, Tensor gamma, float epsilon=1e-6) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensor |
| gamma | Tensor | Required | Scaling parameter, with shape equal to the size of the last dimension of the input |
| epsilon | float | 1e-6 | Numerical stability parameters |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as input x | Same as input x | Tensor after normalization with RMS |

### Data Types

| x dtype | gamma dtype | Output dtype |
|---------|------------|-----------|
| float16 | float16 | float16 |
| float32 | float32 | float32 |
| bfloat16 | bfloat16 | bfloat16 |

### Constraints

- The shape of x is (..., D), and the shape of gamma is (D,), where D is the size of the last dimension.
- The dtype of gamma must be the same as that of x.
- epsilon should be a positive number, typically taken as 1e-6 or 1e-5.
- Attention to numerical stability: when the input values are extremely small, mean(x^2) may underflow; when the input values are extremely large, x^2 may overflow.
- Numerical precision: Internally **fp32 Accumulation**Calculate the mean of x² (implemented as described in golden), and the participating implementations must ensure equivalent accumulation accuracy.
- Special value behavior (consistent with golden): If a line contains NaN, the output of that line is the entire line of NaN; if a line contains ±Inf (without NaN), then mean(x²) = +Inf, and NaN is output at the position of Inf/Inf; for finite positions, 0 is output (finite/Inf, multiplied by gamma); if gamma contains NaN/±Inf, it is propagated according to IEEE; comparisons are made according to NaN == NaN, with Inf matching the same sign.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `x` Number of dimensions | 2 ~ 8 | cases.csv has been tested on dimensions ranging from 2 to 5. |
| `D`(Last dimension/normalized dimension) | 1 ~ 16384 | cases.csv is measured against 2 ~ 8192.`gamma` The shape must be `(D,)` |
| The product of the leading dimensions `S = N0*N1*...` | 1 ~ 2097152 | cases.csv measured for 231 to 1000003 |
| `gamma` Number of dimensions | 1 | Fixed to 1 dimensions |
| `epsilon` | 1e-12 ~ 1 | cases.csv is measured against 1e-12 ~ 1e-3; it must be a positive number, commonly 1e-6 / 1e-5 |
| `x` Element values | \|x\| ≤ 1e19 | fp32 defines a safe limit for accumulating x² without overflow; scoring cases must not exceed this limit (except for special value cases, see rules and constraints for semantics). |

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
PyTorch golden reference implementation of RmsNorm.

Calculate RMS (root mean square) normalization

Formula:
    y = x / sqrt(mean(x^2) + eps) * gamma

Reference for PyTorch and API: torch.nn.functional.rms_norm.
    https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.rms_norm.html

Reference paper by Root Mean Square Layer Normalization
    https://arxiv.org/abs/1910.07467

Parameters:
    - x: (..., D) Enter the number of frames, the last dimension is the degree of integration
    - gamma: (D,) Zoom parameters
    - epsilon: float, default 1e-6 - Numerical stability parameters
"""


def rms_norm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    epsilon: float = 1e-6
) -> torch.Tensor:
    """
    Calculate RMS (root mean square) normalization

    Args:
        x: Input tensor, shape (..., D)
           The last dimension D is the normalization dimension
        gamma: Scaling parameter, shape (D,)
               Same size as the last dimension of the input
        epsilon: Numerical stability parameter, prevents division by zero
                 Default value: 1e-6

    Returns:
        Tensor after RMS normalization, shape same as input

    Examples:
        >>> x = torch.randn(32, 128, 4096)
        >>> gamma = torch.ones(4096)
        >>> y = rms_norm(x, gamma, epsilon=1e-6)
    """
    # Directly call PyTorch native RMSNorm implementation; fp16 / bf16 input is processed internally by F.rms_norm
    # Automatically accumulate with fp32 to avoid overflow of x^2 when |x|> 256
    return torch.nn.functional.rms_norm(
        x, normalized_shape=gamma.shape, weight=gamma, eps=epsilon
    )
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(32, 128, 4096, dtype=torch.float32, device="npu")
gamma = torch.ones(4096, dtype=torch.float32, device="npu")

y = cann_bench.rms_norm(x, gamma, epsilon=1e-6)
y = cann_bench.rms_norm(x, gamma, epsilon=1e-5)
```
