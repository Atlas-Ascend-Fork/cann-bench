# Gelu Operator API

## 1. Operator Overview

Gelu is an activation function widely used in Transformer architectures, supporting both precise calculation and tanh approximation modes.

**Main Use Cases**:
- Feedforward network activation layers in Transformer models such as BERT, GPT, etc.
- MLP module in Vision Transformer (ViT)
- Intermediate activations for various pre-trained language models

**Operator Characteristics**:
- Difficulty level: L1 (Elementwise)
- Single input, single output, element-wise operation. The output shape is exactly the same as the input shape.
- Supports input dimensions from 0 to 8

## 2. Operator Definition

### Formula

**Precise mode** (approximate="none"):

$$
y = x \cdot \Phi(x) = x \cdot \frac{1}{2}\left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right]
$$

**Tanh approximation mode** (approximate="tanh"):

$$
y = 0.5 \cdot x \cdot \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} \cdot (x + 0.044715 \cdot x^3)\right)\right)
$$

### Special Cases

| Input | Output |
|------|------|
| x = 0 | y = 0 |
| x → +∞ | y → x |
| x → -∞ | y → 0 |

## 3. API Specification

### Prototype

```python
cann_bench.gelu(Tensor x, str approximate="none") -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input a tensor, supporting dimensions from 0 to 8 |
| approximate | str | "none" | Approximation algorithm for GELU, optional values: 'none' (exact calculation) or 'tanh' (tanh approximation) |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as input x | Same as input x | Activation result of GELU |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### Constraints

- The output shape is exactly the same as the input shape, and the output dtype is the same as the input dtype)
- `approximate` The parameter supports only two values: "none" and "tanh"
- Input supports dimensions from 0 to 8

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `x` Number of dimensions | 0 ~ 8 | cases.csv is tested for 1D to 5D; the API specification supports dimensions from 0 to 8 |
| `x` Size of each dimension | 1 ~ 1048576 | cases.csv measured for each dimension from 2 to 8192 (including 1D tensor length 1000003) |
| `x` Total number of elements | 1 ~ 64M | cases.csv measured from ~1M to 64M |
| `approximate` | {"none", "tanh"} | Both values of cases.csv are supported; only these two strings are allowed |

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

def gelu(
    x: torch.Tensor,
    approximate: str = "none"
) -> torch.Tensor:
    """
    Gaussian error linear unit activation function

    Formula: y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

    Args:
        x: Input tensor
        approximate: GELU approximate calculation algorithm, optional values: 'none' (exact calculation) or 'tanh' (tanh approximation)

    Returns:
        Output tensor, GELU activation result
    """

    y = torch.nn.functional.gelu(x, approximate=approximate)
    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1024, 1024, dtype=torch.float32, device="npu")
y = cann_bench.gelu(x)                          # Precise mode
y = cann_bench.gelu(x, approximate="tanh")       # Tanh approximation mode
```
