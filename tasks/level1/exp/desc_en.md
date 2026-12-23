# Exp Operator API

## 1. Operator Overview

The Exp operator is used to compute the generalized exponential function of the input tensor. It supports three parameters: a custom base, a scale factor, and an offset. It covers various variants such as natural exponents and exponents with any base.

**Main Use Cases**:
- Computing natural exponents in Softmax
- Exponent scaling in attention mechanisms
- Conversion between probability distributions and the log domain
- Learning rate scheduling and exponential decay

**Operator Characteristics**:
- Difficulty level: L1 (Elementwise)
- Single input, single output, element-wise operation. The output shape is exactly the same as the input shape.

## 2. Operator Definition

### Formula

**General formula**:

$$
y = e^{(x \cdot scale + shift) \cdot \ln(base)}, \quad base > 0
$$

**Natural exponents**(When $base \leq 0$ conditions are met, use the natural base) $e$):

$$
y = e^{x \cdot scale + shift}
$$

### Special Cases

| Conditions | Simplified formula |
|------|---------|
| base ≤ 0, scale=1, shift=0 | $y = e^x$ |
| base > 0, scale=1, shift=0 | $y = base^x$ |
| base= 1 and x is a finite value (any scale, shift) | $y = 1$(Because $\ln 1 = 0$) |
| base= 1 and x contains ±Inf / NaN | Corresponding positions $y = \mathrm{NaN}$ ($\pm\mathrm{Inf} \cdot 0 = \mathrm{NaN}$(consistent with golden) |
| scale= 0 and x is a finite value (any base) | $y = base^{shift}$(Constant output, independent of x) |

## 3. API Specification

### Prototype

```python
cann_bench.exp(Tensor x, float base=-1.0, float scale=1.0, float shift=0.0) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | the input tensor supports any dimension) |
| base | float | -1.0 | Exponent base; ≤ 0 indicates using the natural base) $e$> 0 indicates using a custom base) |
| scale | float | 1.0 | Input scale factor |
| shift | float | 0.0 | Input offset |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as input x | Same as input x | Exponent calculation result |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- The output shape is exactly the same as the input shape, and the output dtype is the same as the input dtype)
- `base` Parameters: When ≤ 0, it is always considered as the natural base) $e$;> When using 0, this value is used as the base number.
- `x` Supports any dimension (1D to 5D and higher), no specific shape restrictions)
- Note for numerical overflow: The valid range of float16 is approximately [-65504, 65504], under float32) $e^x$ In $|x| > 88$ Left and right may overflow to inf
- Special value behavior (consistent with golden): NaN is propagated according to IEEE; ±Inf is processed as... $(x \cdot scale + shift) \cdot \ln base$ Exponent operations generate 0 / Inf / NaN according to IEEE rules (for non-finite inputs with base = 1, see "Special Cases" table); comparisons are performed using NaN == NaN, with Inf matching the same sign.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `x` Number of dimensions | 1 ~ 8 | cases.csv measured for 1D to 5D; operator per element, no limit on number of dimensions |
| `x` Size of each dimension | 1 ~ 1048576 | cases.csv measured for each dimension from 2 to 8192 (including 1D tensor length 1000007) |
| `x` Total number of elements | 1 ~ 64M | cases.csv measured from ~1M to 64M |
| `base` | -1.0 ~ 1024.0 | cases.csv measured for -1.0 / 1.0 / 2.0 / 10.0; when ≤ 0, considered as natural base e |
| `scale` | -1024.0 ~ 1024.0 | cases.csv measured for 0.5 to 2.0 |
| `shift` | -1024.0 ~ 1024.0 | cases.csv measured for 0.0 to 2.0 |
| `x` Element values | Full range (including ±Inf / NaN) | Special value semantics see "Special Cases" and "Rules and Constraints" |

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

def exp(
    x: torch.Tensor, base: float = -1.0, scale: float = 1.0, shift: float = 0.0
) -> torch.Tensor:
    """
    Computing the exponential function of the input tensor

    - base <= 0: y = exp(scale * x + shift)
    - base > 0: y = exp((shift + scale * x) * ln(base))

    Args:
        x: Input tensor
        base: The base of the exponent, where base <= 0 indicates the use of the natural base e
        scale: Input scaling factor
        shift: Input offset

    Returns:
        Exponent calculation result
    """
    temp = scale * x + shift
    if base > 0:
        temp = temp * torch.log(torch.tensor(base, dtype=x.dtype, device=x.device))
    return torch.exp(temp)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1024, 1024, dtype=torch.float16, device="npu")
y = cann_bench.exp(x, base=-1.0, scale=1.0, shift=0.0)  # Natural exponential e^x
y = cann_bench.exp(x, base=2.0, scale=1.0, shift=0.0)   # 2^x
y = cann_bench.exp(x, base=-1.0, scale=2.0, shift=1.0)  # e^(2x+1)
```
