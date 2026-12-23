# QuantMatmul Operator API

## 1. Operator Overview

Quantized matrix multiplication operator. Undquantize the quantized matrix multiplication of int8 to output float16/bfloat16.

**Main Use Cases**:
- Linear layer in the inference of large language model W8A8.
- Quantized GEMM in the KV cache quantization pipeline.
- Static per-channel or dynamic per-token quantization scheme.

**Operator Characteristics**:
- Difficulty level: L3 (Contraction)
- Input: int8 (dimension 2 – 6)
- Output: float16 or bfloat16
- Support per-tensor/per-channel quantization, optional per-token scaling.

## 2. Operator Definition

### Formula

- **No bias**:
$$
out = x1 \mathbin{@} x2 * scale
$$

- **Bias is int32 (pre-scale)**:
$$
out = (x1 \mathbin{@} x2 + bias) * scale
$$

- **Bias is bfloat16/float16/float32 (post-scale)**:
$$
out = x1 \mathbin{@} x2 * scale + bias
$$

- **With pertoken_scale**:
$$
out = (x1 \mathbin{@} x2 * scale) * pertoken\_scale
$$

- **With offset (asymmetric quantization)**:
$$
out = x1 \mathbin{@} x2 * scale + offset
$$

### Procedure

1. **Matrix multiplication**:`mm[...,m,n] = x1[...,m,k] @ x2[...,k,n]`int8 is accumulated in hardware to int32.
2. **int32 bias (pre-scale)**If the bias is int32, first add it to the accumulated result.
3. **Undquantized scale**Broadcast according to the scale shape, support per-tensor `[1]` or per-channel `[n]`.
4. **Offset (asymmetric quantization)**Optional, add zero-point offset after undquantization; for symmetric quantization, it is None.
5. **pertoken_scale**Optional, per-token scaling broadcast along m dimensions.
6. **Floating-point bias (post-scale)**: If the bias is bf16 / fp16 / fp32, add them after inverse quantization.
7. **cast**Output float16 or bfloat16 according to output_dtype.

## 3. API Specification

### Prototype

```python
cann_bench.quant_matmul(
    Tensor x1,
    Tensor x2,
    Tensor scale,
    *,
    Tensor? offset=None,
    Tensor? pertoken_scale=None,
    Tensor? bias=None,
    str? output_dtype=None,
) -> Tensor out
```

### Input Parameters

| Parameter | Type | Shape | dtype | Description |
|------|------|-------|-------|------|
| x1 | Tensor (required) | `[..., m, k]`Dimension of 2 – 6 | int8 | Left matrix |
| x2 | Tensor (required) | `[..., k, n]`,2 – 6 dimension; the last dimension is ≤ 65535 | int8 | Right matrix |
| scale | Tensor (required) | `[t]` (t = 1 or n) | float32 / bfloat16 | Quantization scaling factor |
| offset | Tensor (optional) | `[t]` (t = 1 or n) | float32 | Asymmetric quantization offset (zero-point); symmetric quantization to None |
| pertoken_scale | Tensor (optional) | `[m]` | float32 | Scaling factor per token |
| bias | Tensor (optional) | `[n]` / `[1, n]` / `[batch, 1, n]` | int32 / bfloat16 / float16 / float32 | Bias term |
| output_dtype | str (optional) | - | - | Output dtype: "float16" (default) or "bfloat16" |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| out | `[..., m, n]` | float16 / bfloat16 | Calculation result |

### Data type combination

| x1 | x2 | scale | offset | pertoken_scale | bias | output_dtype |
|----|----|-------|--------|----------------|------|--------------|
| int8 | int8 | float32 | float32/None | float32/None | int32/None | float16 |
| int8 | int8 | float32 | float32/None | float32/None | int32/bfloat16/float16/float32/None | bfloat16 |
| int8 | int8 | bfloat16 | float32/None | None | int32/None | bfloat16 |

### Constraints

- `x1.shape[-1] == x2.shape[-2] == k`;`x2.shape[-1] ≤ 65535`
- Bias: When outputting dimensions of 2 / 4 / 5 / 6, it must be 1D; when outputting dimension of 3, it can be 1D or 3D
- When scale is bfloat16, output_dtype must be bfloat16

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `batch`(Prefix batch dimension) | 1 ~ 256 | Input dimensions of 2 - 6; no batch in 2D; measured 2D and 3D B = 8 for cases.csv |
| `m`(Second last dimension of x1) | 1 ~ 4096 | cases.csv measured for 1 to 4096 |
| `k`(Last dimension of x1 / Second last dimension of x2) | 16 ~ 16384 | `x1.shape[-1] == x2.shape[-2]`; cases.csv measured from 256 to 7168 |
| `n`(Last dimension of x2) | 16 ~ 65535 | Hardware limitations ≤ 65535; measured 512 ~ 14336 for cases.csv |
| `scale.shape[0]` | 1 or n | per-tensor = 1 / per-channel = n; measured 1 / n for cases.csv |
| `offset.shape[0]` | 1 or n | Is isomorphic to scale during asymmetric quantization; all cases.csv are symmetric quantization (offset = None) |
| `pertoken_scale.shape[0]` | = m | cases.csv measured against 1024 |
| `bias.shape[-1]` | = n | 1D `[n]` Or 3D `[batch, 1, n]` |
| `output_dtype` | `float16` / `bfloat16` | cases.csv covers everything |

Constraint: x1 / x2 must both be int8; when scale is bfloat16, output_dtype must be bfloat16.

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

| Data Types | FLOAT16 | BFLOAT16 |
|----------|---------|----------|
| **Pass Threshold** | 2^-10 | 2^-7 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.


## 5. Standard Golden Code

```python
import torch
from typing import Optional

def quant_matmul(
    x1: torch.Tensor,
    x2: torch.Tensor,
    scale: torch.Tensor,
    offset: Optional[torch.Tensor] = None,
    pertoken_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    output_dtype: Optional[str] = None,
) -> torch.Tensor:
    """
    Quantized matrix multiplication

    Args:
        x1: Left matrix of [..., m, k] and int8
        x2: Right matrix of [..., k, n] and int8
        scale: Dequantized scale of [t] (float32 / bfloat16)
        offset: Asymmetric quantization offset of [t] (float32, t = 1 or n). During dequantization, out += offset;
                For symmetric quantization, it is None
        pertoken_scale: [m] per-token scale (float32)
        bias: Bias of [n] or [batch, 1, n]. int32 undergoes pre-scale, and floating-point operations undergo post-scale
        output_dtype: Output type "float16" (default) or "bfloat16"

    Returns:
        out: [..., m, n], float16, or bfloat16
    """
    # Matrix multiplication: int8 / int32 directly go to fp64 matmul.
    # PR - 001: int8 × int8 single product ≤ 127² = 16129; K maximum accumulated |mm| = 16129 ·K.
    # Even when K = 65535, it only reaches ~1.06e9, far less than the integer exact upper bound of fp64, 2 ^ 53 (≈9e15).
    # Therefore, fp64 matmul is *accurate* for this range (equal to int64's accumulation bit by bit).
    # Without int64 matmul: int64 GEMM on CPU has no BLAS, and the naive implementation is ~1000x slower than fp64.
    # (For large shapes, it can take ~60s at a time), which will cause the evaluation to time out in the golden phase. Use fp64 instead of BLAS.
    # Accuracy remains unchanged while speed is improved. fp32 is not available (24 -bit mantissa, K > 1024 will overflow).
    if x1.dtype in (torch.int8, torch.int32) and x2.dtype in (torch.int8, torch.int32):
        mm = torch.matmul(x1.double(), x2.double())
    else:
        # The input paths of bf16 / fp16 maintain the original fp32 equivalent calculation.
        mm = torch.matmul(x1.float(), x2.float()).double()

    # int32 bias is accumulated before inverse quantization (pre-scale).
    if bias is not None and bias.dtype == torch.int32:
        mm = mm + bias.double()

    # Undquantized scale
    y = mm * scale.double()

    # Asymmetric quantization offset (zero-point correction): out = mm*scale + offset
    # Offset and scale are paired (on the NPU side, it is packaged with npu_trans_quant_param (scale, offset));
    # In symmetric quantization, offset = None, and this step is a no-op.
    if offset is not None:
        y = y + offset.double()

    # pertoken_scale is broadcast along the m-dimensional axis.
    if pertoken_scale is not None:
        y = y * pertoken_scale.double().unsqueeze(-1)

    # The floating-point bias is added after post-scale processing.
    if bias is not None and bias.dtype != torch.int32:
        y = y + bias.double()

    # Output dtype, default is float16.
    if output_dtype is None or output_dtype == "float16":
        return y.to(torch.float16)
    elif output_dtype == "bfloat16":
        return y.to(torch.bfloat16)
    else:
        raise ValueError(f"unsupported output_dtype: {output_dtype}")
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# Inputs are int8, outputs are float16, with per-channel scaling.
x1 = torch.randint(-128, 127, (1024, 3584), dtype=torch.int8, device="npu")
x2 = torch.randint(-128, 127, (3584, 3584), dtype=torch.int8, device="npu")
scale = torch.rand(3584, dtype=torch.float32, device="npu") * 0.01
out = cann_bench.quant_matmul(x1, x2, scale, output_dtype="float16")

# With int32 bias + pertoken_scale, the output is bfloat16.
x1 = torch.randint(-128, 127, (1024, 4096), dtype=torch.int8, device="npu")
x2 = torch.randint(-128, 127, (4096, 14336), dtype=torch.int8, device="npu")
scale = torch.rand(14336, dtype=torch.float32, device="npu") * 0.01
bias = torch.randint(-100, 100, (14336,), dtype=torch.int32, device="npu")
pertoken = torch.rand(1024, dtype=torch.float32, device="npu")
out = cann_bench.quant_matmul(x1, x2, scale, pertoken_scale=pertoken,
                               bias=bias, output_dtype="bfloat16")
```

### The underlying implementation of CANN.

- **aclnnQuantMatmulV4**Basic quantization matrix multiplication
