# MultiAddRmsNormDynamicQuant Operator API

## 1. Operator Overview

Operator that combines Add + RmsNorm + DynamicQuant. In the DeepSeek inference architecture for MoE, after communication, multiple routing experts/shared/inter-machine hidden states need to be accumulated, and then AddRmsNorm + DynamicQuant are executed. This operator combines the n Add operators before RmsNorm with RmsNorm to normalize the output for DynamicQuant, reducing the number of transfer operations (n supports 1 to 5).

**Main Use Cases**:
- In the inference scenario of DeepSeek and MoE, the hidden states after communication are fused, normalized, and quantized.
- In large model inference, scenarios requiring multiple Add + RmsNorm + DynamicQuant operations are needed.

**Operator Characteristics**:
- Difficulty level: L2 (Fusion of Normalization + Quantization)
- Inputs for 3 ~ 7 (List of x1, 1 ~ 5, x2 + gamma + optional smooth_scale1 + optional smooth_scale2), output for 6
- Supports input in ND format, supports 2D and higher dimensions
- Optional attribute: epsilon
- Strategies for tiling in 3 (normal / single_row / cut_d)

## 2. Operator Definition

### Formula

**Step 1: Multiple addition operations**

$$
x_1 = x_{1a} + x_{1b_{opt}} + x_{1c_{opt}} + x_{1d_{opt}} + x_{1e_{opt}}
$$

**Step 2: Residual connection**

$$
x = x_1 + x_2
$$

**Step 3: Normalization of RmsNorm**

$$
y = \operatorname{RmsNorm}(x) = \frac{x}{\operatorname{Rms}(x)} \cdot \gamma, \quad \operatorname{Rms}(x) = \sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2 + \epsilon}
$$

**Step 4: Dynamic quantization**

- If neither smoothScale1 nor smoothScale2 is input:

$$
scale_1 = \frac{\text{row\_max}(|y|)}{127}, \quad y_1 = \text{round}\left(\frac{y}{scale_1}\right)
$$

- If only smoothScale1 is entered:

$$
input_1 = y \cdot smoothScale_1, \quad scale_1 = \frac{\text{row\_max}(|input_1|)}{127}, \quad y_1 = \text{round}\left(\frac{input_1}{scale_1}\right)
$$

- If both smoothScale1 and smoothScale2 are entered:

$$
input_1 = y \cdot smoothScale_1, \quad input_2 = y \cdot smoothScale_2
$$

$$
scale_i = \frac{\text{row\_max}(|input_i|)}{127}, \quad y_i = \text{round}\left(\frac{input_i}{scale_i}\right), \quad i = 1, 2
$$

## 3. API Specification

### Prototype

```python
cann_bench.multi_add_rms_norm_dynamic_quant(
    x1: List[torch.Tensor],           # 1 to 5 x1 tensors, with the same shape as x2
    x2: torch.Tensor,                 # Residual input, with a shape identical to x1.
    gamma: torch.Tensor,              # Normalized weights, with a shape of [D].
    smooth_scale1: torch.Tensor = None,
    smooth_scale2: torch.Tensor = None,
    epsilon: float = 1e-6
) -> (Tensor y1, Tensor y2, Tensor x, Tensor y, Tensor scale1, Tensor scale2)
```

> **Note**:`x1_count` Attributes are not passed in, but determined by `cases.yaml` / `cases.csv` Middle `input_shape[0]` the nested length. For example `input_shape[0] = [[7823, 659], [7823, 659]]` Representation `x1_count = 2`.

### Input Parameters

| Parameter | Description | Data Types | Data format |
|------|------|------|---------|
| List of x1 | List of source data tensors during standardization (1 ~ 5), corresponding to x1a ~ x1e in the formula | FLOAT16, BFLOAT16 | ND |
| x2 | Source data tensors during standardization, with shape same as x1 | FLOAT16, BFLOAT16 | ND |
| gamma | Normalized weight tensors, with shape [D], D being the last dimension of x1 / x2 | FLOAT16, BFLOAT16 | ND |
| smooth_scale1 | Optional, smooth coefficient for the quantization path 1, with shape [D] | FLOAT16, BFLOAT16 | ND |
| smooth_scale2 | Optional, smooth coefficient for the quantization path 2, with shape [D] | FLOAT16, BFLOAT16 | ND |

| Attributes | Type | Default | Description |
|------|------|--------|------|
| epsilon | float | 1e-6 | To prevent division by a small constant of 0 |

### Output

| Parameter | Description | Data Types | Accuracy comparison |
|--------|------|---------|---------|
| y1 | First quantization output | INT8 | Yes |
| y2 | Second quantization output (meaningless if smooth2 does not exist) | INT8 | No |
| x | Sum of (x1_list) + x2 | FLOAT16, BFLOAT16 | Yes |
| y | Normalized result of RmsNorm | FLOAT16, BFLOAT16 | Yes |
| scale1 | First quantization scale, per row | FLOAT32 | Yes |
| scale2 | Second quantization scale (meaningless if smooth2 does not exist) | FLOAT32 | No |

### Data Types

| x1/x2/gamma/smooth dtype | y1/y2 dtype | x/y dtype | scale1/scale2 dtype |
|--------------------------|-------------|-----------|---------------------|
| float16 | int8 | float16 | float32 |
| bfloat16 | int8 | bfloat16 | float32 |

### Constraints

- All tensors in the x1 list must have the same shape and dtype, and must match the shape of x2
- gamma is a 1D tensor, with length equal to the last dimension size D of x1 / x2
- smooth_scale1 and smooth_scale2 are 1D tensors, with length equal to D, optional
- If smooth_scale2 exists, then smooth_scale1 must also exist
- The dtype of all input tensors must be consistent (either both float16 or bfloat16).
- Supports Atlas A2 / A3 training/inferencing series products (ascend910b, ascend910_93).

### Encoding conventions for cases.yaml / cases.csv.

`input_shape` Organized in the following order:

1. `input_shape[0]`: The shape of each tensor in the x1 list, presented in the form of a nested list. The length is... `x1_count`
2. `input_shape[1]`: The shape of x2
3. `input_shape[2]`: The shape of gamma
4. `input_shape[3]`(Optional): The shape of smooth_scale1.
5. `input_shape[4]`(Optional): The shape of smooth_scale2.

`dtype` Presented in the same order, all tensor dtype values in the x1 list must be listed.

### Supported Scope

| Parameter | Range | Remarks |
|------|------|------|
| x1_count | 1 ~ 5 | Derived from… `input_shape[0]` The nested length determines |
| Input Dimension | 2D and above | Format of ND |
| D (last dimension) | Any | gamma/smooth length |
| epsilon | Any positive floating-point number | Default: 1e-6 |

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**:

1. Average relative error (MERE):

   $$
   \text{MERE} = \text{avg}\left(\frac{|actual - golden|}{|golden| + 10^{-7}}\right)
   $$

2. Maximum relative error (MARE):

   $$
   \text{MARE} = \max\left(\frac{|actual - golden|}{|golden| + 10^{-7}}\right)
   $$

**Pass Criteria**:

| Data Types | FLOAT16 | BFLOAT16 | FLOAT32 |
|----------|---------|----------|---------|
| **By threshold.** | 2^-10 | 2^-7 | 2^-13 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

Note: y1 / y2 are quantized outputs of INT8. Accuracy standards refer to the corresponding input dtype (float16 / bfloat16). y2 and scale2 are not included in the accuracy comparison when smooth2 does not exist.

## 5. Standard Golden Code

```python
import torch
from typing import Optional, List


def multi_add_rms_norm_dynamic_quant(
    x1: List[torch.Tensor],
    x2: torch.Tensor,
    gamma: torch.Tensor,
    smooth_scale1: Optional[torch.Tensor] = None,
    smooth_scale2: Optional[torch.Tensor] = None,
    epsilon: float = 1e-6
):
    """
    MultiAddRmsNormDynamicQuant golden implementation.

    Fuses Add + RmsNorm + DynamicQuant:
      1. x = x1 + x2
      2. y = RmsNorm(x, gamma, epsilon)
      3. y1, scale1 = DynamicQuant(y, smooth1)  (smooth1 optional)
      4. y2, scale2 = DynamicQuant(y, smooth2)  (smooth2 optional)

    Returns:
      (y1, y2, x, y, scale1, scale2)
      - y1: int8, quantized output path 1
      - y2: int8, quantized output path 2 (zeros if smooth2 absent)
      - x:  original dtype, x1 + x2
      - y:  original dtype, RmsNorm result
      - scale1: float32, per-row quant scale path 1
      - scale2: float32, per-row quant scale path 2 (zeros if smooth2 absent)
    """
    ori_dtype = x2.dtype

    # Convert to float32 for computation
    x1_fp32 = [t.float() for t in x1]
    x2_fp32 = x2.float()
    gamma_fp32 = gamma.float()

    # Step 1: Add all x1 tensors with x2
    x_sum = x2_fp32.clone()
    for t in x1_fp32:
        x_sum = x_sum + t

    # Step 2: RmsNorm
    rstd = torch.rsqrt(x_sum.pow(2).mean(dim=-1, keepdim=True) + epsilon)
    y_fp32 = x_sum * rstd * gamma_fp32

    # Step 3: DynamicQuant path 1
    if smooth_scale1 is not None:
        input1 = y_fp32 * smooth_scale1.float()
    else:
        input1 = y_fp32

    x_max1 = torch.max(torch.abs(input1), dim=-1, keepdim=True)[0]
    x_max1 = torch.clamp(x_max1, min=1e-8)#Prevent division by zero.
    gs_rev1 = 127.0 / x_max1
    scale1 = x_max1 / 127.0
    y1 = torch.round(input1 * gs_rev1).to(torch.int8)

    # Step 4: DynamicQuant path 2
    if smooth_scale2 is not None:
        input2 = y_fp32 * smooth_scale2.float()
        x_max2 = torch.max(torch.abs(input2), dim=-1, keepdim=True)[0]
        gs_rev2 = 127.0 / x_max2
        scale2 = x_max2 / 127.0
        y2 = torch.round(input2 * gs_rev2).to(torch.int8)
    else:
        y2 = torch.zeros_like(y1)
        scale2 = torch.zeros_like(scale1)

    # Convert outputs to original dtype
    x_out = x_sum.to(ori_dtype)
    y_out = y_fp32.to(ori_dtype)

    # Remove keepdim from scale
    scale1_out = scale1.squeeze(-1).float()
    scale2_out = scale2.squeeze(-1).float()

    return y1, y2, x_out, y_out, scale1_out, scale2_out
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# x1_count=1, with smooth1 and smooth2
x1a = torch.randn(2048, 7680, dtype=torch.bfloat16, device="npu")
x2 = torch.randn(2048, 7680, dtype=torch.bfloat16, device="npu")
gamma = torch.randn(7680, dtype=torch.bfloat16, device="npu")
smooth1 = torch.randn(7680, dtype=torch.bfloat16, device="npu")
smooth2 = torch.randn(7680, dtype=torch.bfloat16, device="npu")

y1, y2, x, y, scale1, scale2 = cann_bench.multi_add_rms_norm_dynamic_quant(
    [x1a], x2, gamma, smooth1, smooth2, epsilon=1e-6
)
```
