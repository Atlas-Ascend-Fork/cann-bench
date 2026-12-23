# Description of the FlatQuant per-token INT4 operator

## 1. Operator Overview

FlatQuant is a fusion operator for large language model quantization. It flattens input features by performing right-side and left-side matrix multiplications on three-dimensional inputs in sequence, then calculates the scaling factor based on tokens and quantizes the results to INT4.

**Main Use Cases**:

- Quantization of per-token INT4 for large language model activation values
- Low-bit activation conversion during decode/batch-decode stages
- Fusion rotation and quantization with MoE tokens during prefill
- Preparation of inputs for subsequent low-bit matrix multiplications or low-bit storage

**Operator Characteristics**:

- Difficulty level: L3 (Contraction + Reduction + Quantization)
- Input: BFLOAT16, three-dimensional `[K,M,N]`
- Calculation: Two matrix multiplications, per-token ReduceMax quantization, and INT4 quantization
- Output: Physical INT4 `out` And FP32 per-token `quantScale`
- Data flow: After matrix multiplication of CUBE, it connects to VECTOR for reduction and quantization

This benchmark fixes the input of Atlas A2 / A3, BF16, per-token INT4, and
`tiling key=1 / MM_BASE_MODE` path. It does not overwrite per-group FLOAT4_E2M1
And `MM_DOUBLE_MODE`,`MM_SPLIT_MODE`,`MM_HIGH_MODE`,`MM_ONE_MODE`.

The corresponding official implementation path is:

```text
aclnnFlatQuant
  -> FlatQuant
  -> TILING_KEY_IS(1)
  -> FlatQuantCube<bfloat16_t, MM_BASE_MODE>
     + FlatQuantVec<bfloat16_t, MM_BASE_MODE>
```

## 2. Operator Definition

### Formula

Input `x` First, multiply on the right `kroneckerP2`:

$$
x' = x \mathbin{@} kroneckerP2
$$

Then, by `kroneckerP1` Left multiplication:

$$
x'' = kroneckerP1 \mathbin{@} x'
$$

For each `x''[k,:,:]` independently calculate the maximum absolute value:

$$
maxAbs[k] = \max\left(\left|x''[k,:,:]\right|\right)
$$

Calculate the per-token quantization factor:

$$
quantScale[k] = \operatorname{float32}\left(\frac{maxAbs[k] \cdot clipRatio}{7}\right)
$$

Normalize the matrix multiplication result based on the quantization factor:

$$
normalized[k,:,:] = \frac{x''[k,:,:]}{quantScale[k]}
$$

Finally, round according to the AscendC `CAST_RINT` rules, and saturate to the signed INT4 range:

$$
out[k,:,:]
=
\operatorname{sat}_{[-8,7]}
\left(
\operatorname{rint}(normalized[k,:,:])
\right)
$$

When a non-zero token `quantScale` becomes 0 due to underflow under FP32, output according to the sign: positive values as 7, negative values as -8, zero values as 0 (for all-zero tokens, `quantScale` it is 0, and the output is still 0).

### Procedure

1. **Right matrix multiplication**:`x1 = x @ kroneckerP2`, maintain the output shape. `[K,M,N]`.
2. **Left matrix multiplication**:`x2 = kroneckerP1 @ x1`, maintain the output shape. `[K,M,N]`.
3. **Per-token reduction**: Keep it as is. `K` dimensions, for each `[M,N]` slice, calculate the maximum absolute value.
4. **Scale calculation**:`quantScale = maxAbs * clipRatio / 7`(Calculated with FP32)`clipRatio` Preserve the Host double precision), with shape as follows: `[K]`.
5. **Normalization**: Translate it into English. Just provide the translated text, no additional explanations needed. `[K]` Reshape to `[K,1,1]`: Calculate, `x2 / quantScale`.
6. **All-zero/floating-point overflow handling**: When a certain token... `maxAbs=0` results in 0; when `quantScale` FP32 overflows to 0 and the token is non-zero, output according to signed saturation (positive 7 / negative -8).
7. **Conversion of INT4**: Simulate AscendC. `Cast(..., RoundMode::CAST_RINT, ...)` The nearest even rounding, and within the range of signed INT4 `[-8,7]` saturation.

Golden uses INT8 Tensor to carry the aforementioned logical INT4 values.**Forced constraint: The actual output of AscendC operators must use physical INT4; it cannot be replaced with INT8, FP16, BF16, or FP32 as an output; INT8 is only allowed as a logical carrier type for Golden and accuracy comparators.**

## 3. API Specification

### Prototype

```python
cann_bench.flat_quant(
    Tensor x,
    Tensor kroneckerP1,
    Tensor kroneckerP2,
    float clipRatio,
) -> tuple[Tensor out, Tensor quantScale]
```

### Input Parameters

| Parameter | Type | Shape | dtype | Description |
|---|---|---|---|---|
| `x` | Tensor (required) | `[K,M,N]` | bfloat16 | Original input,`K` Represents the number of tokens |
| `kroneckerP1` | Tensor (required) | `[M,M]` | bfloat16 | Left multiplication with a small matrix, dtype must match `x` same |
| `kroneckerP2` | Tensor (required) | `[N,N]` | bfloat16 | Right multiplication with a small matrix, dtype must match `x` same |
| `clipRatio` | float (required) | Scalar | aclnn Host double semantics | Scaling ratio, value range `(0,1]` |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `out` | `[K,M,N]` | INT4 | True operator output, each element is a signed INT4 |
| `quantScale` | `[K]` | FLOAT32 | One quantization factor for each token |

Limited by the PyTorch reference expression and accuracy comparison method, Golden will be represented as `out` Is represented as `torch.int8`, but its value is strictly limited to `[-8,7]`The INT8 Tensor is merely a logical comparison mechanism and does not alter the INT4 output contract of the actual operator.

### Data type combination

| `x` | `kroneckerP1` | `kroneckerP2` | `out` | `quantScale` | Quantization mode |
|---|---|---|---|---|---|
| bfloat16 | bfloat16 | bfloat16 | INT4 | FLOAT32 | per-token INT4 |

### Constraints

- `x` It must be a non-empty three-dimensional Tensor, with a shape of `[K,M,N]`.
- `kroneckerP1.shape == [M,M]`.
- `kroneckerP2.shape == [N,N]`.
- The dtype of the three input tensors must be exactly the same.
- `1 <= K <= 262144`.
- `1 <= M <= 256`,`1 <= N <= 256`.
- `out=INT4` When,`N` It must be even.
- **The AscendC operator's `out` must use a physical INT4; the logical INT8 representation of Golden cannot be used as the operator's output.**
- `0 < clipRatio <= 1`.
- The input and output formats must be ND.
- INT4 path `quantScale` Must be FLOAT32 `[K]`.

### Supported Scope

| Dimension / Parameter | Cases cover values | Remarks |
|---|---:|---|
| `K` | `1/2/4/8/16/32/64/128/256/257/512` | Cover decode, prefill, MoE tail, long sequences |
| `M` | `64/80/86/96/112/125/127/128` | Do not include those that will cause issues `MM_ONE_MODE` of `M=1` |
| `N` | `32/64/128` | All are even numbers; the current case does not include them `N=10` Not aligned with 8 / 16 at the end |
| `M*N` | `4000/4064/4096/5120/7168/8192/11008/12288/14336/16384` | Actual hidden dimension combination for the current cases |
| `clipRatio` | `0.5/0.75/0.9/0.95/1.0` | Cover cases without pruning and different pruning intensities |
| Input dtype | BFLOAT16 | Benchmark fixed for BF16 |

Let `mAlign=ceil16(M)`,`nAlign=ceil16(N)`All 20 cases are satisfied:

- `M != 1`They will not enter the tiling key 5 / `MM_ONE_MODE`;
- `K>1` when `mAlign>64`They will not enter the tiling key 2 / `MM_DOUBLE_MODE`;
- `mAlign<=128` And `nAlign<=128`They will not enter the tiling key 3 / `MM_SPLIT_MODE`;
- `mAlign^2+nAlign^2+4*mAlign*nAlign` The maximum value is 98304, which is less than the threshold of key 4 /
  `MM_HIGH_MODE` The 262144 threshold.

Therefore, all cases ultimately fall within the tiling key 1. The `splitRow` on the vector side is always not less than
`M`, uniformly executed `FlatQuantVec::Quant`, will not switch `SplitQuant`.

## 4. Accuracy Requirements

Use [CANN Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md)

### Floating-point output `quantScale`

Yes `quantScale` Statistical average relative error for MERE and maximum relative error for MARE:

$$
\operatorname{MERE}
=
\operatorname{avg}
\left(
\frac{|actual-golden|}{|golden|+10^{-7}}
\right)
$$

$$
\operatorname{MARE}
=
\max
\left(
\frac{|actual-golden|}{|golden|+10^{-7}}
\right)
$$

`quantScale` The API type is FLOAT32. However, due to limitations regarding the input format of BF16 and matrix multiplication operations, this type is used instead. `input_dtype_inherited`:

| Output | Inherit the dtype | Threshold | Pass condition |
|---|---|---:|---|
| `quantScale` | BFLOAT16 | `2^-7` | `MERE < 2^-7` And `MARE < 10 * 2^-7` |

### Integer output. `out`

Logical INT4 output is used. `int8_three_tier`Do not use relative error:

| Metrics | Pass condition |
|---|---|
| `abs(actual-golden) >= 2` Number of elements | Must be 0 |
| `abs(actual-golden) <= 1` Element ratio | Must be 100% |
| `actual == golden` Element ratio | Must not be lower than 99.5% |

## 5. Standard Golden Code

```python
#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import math

import torch


def flat_quant(x, p1, p2, clipRatio):
    """Execute BF16 per-token INT4 FlatQuant

    Computational semantics:
        x1 = x @ p2
        x2 = p1 @ x1
        quantScale[k] = max(abs(x2[k, :, :])) * clipRatio / 7
        out = round(x2 / quantScale), and truncate to the signed INT4 range of [-8, 7]
        If the non-zero token's quantScale underflows to 0, output 7 for positive values, -8 for negative values, and 0 for zero values

    Input:
        x:
            Non-empty tensors with shape [K, M, N] and dtype torch.bfloat16
            K <= 262144, M <= 256, N <= 256; the output of INT4 requires N to be even
        p1:
            Non-empty tensors with shape [M, M] and dtype torch.bfloat16
        p2:
            Non-empty tensors with shape [N, N] and dtype torch.bfloat16
        clipRatio:
            The range is (0, 1) with a limited number of Hostdoule floats; None in Golden
            1.0 is handled. ValueError is dropped when it is not limited or out of range.

    Output:
        out:
            The logical shape is [K, M, N], and the numerical range is [-8, 7].
            The real output of the algorithm must use the symbol INT4. Current PyTorch Golden
            torch.int8 Tensor loads INT4 values; physical storage of real INT4
            The unpacking and reassembly are processed by the operator for running and comparison purposes.
        quantScale:
            A per-token quantization factor with a shape of [K] and a dtype of torch.float32.
            Zero token's scale is 0; non-zero token's scale may also be due
            The FP32 spills down to 0, at which point out the saturation rule of the above symbol.

    Typical case (where x, p1, and p2 are all torch.bfloat16):
        - Smoke：x=[1, 2, 8]，p1=[2, 2]，p2=[8, 8]，clipRatio=1.0。
        - decode：x=[1, 64, 64]，p1=[64, 64]，p2=[64, 64]，
          clipRatio=1.0。
        - MoE/tail：x=[257, 86, 128]，p1=[86, 86]，
          p2=[128, 128]，clipRatio=0.5。

    The complete test set can be found in the same directory as cases.csv.
    """
    clipRatio = 1.0 if clipRatio is None else float(clipRatio)
    if not math.isfinite(clipRatio) or not 0.0 < clipRatio <= 1.0:
        raise ValueError("clipRatio must be finite and in (0, 1]")

    # Input x is first multiplied by p2 on the right, then by p1 on the left.
    x1 = torch.matmul(x, p2)
    x2 = torch.matmul(p1, x1)

    # Per-token semantics: Each x2[k,:,:] calculates the maximum absolute value independently.
    x2_flat = x2.flatten(-2, -1)
    qscale = torch.abs(x2_flat).max(dim=-1, keepdim=True)[0].to(torch.float32)
    fp32 = torch.finfo(torch.float32)
    if clipRatio >= 8 * fp32.tiny:
        # Within this range, 7 / clipRatio are limited, maintaining the existing FP32 calculation and rounding order.
        ratio = torch.ones_like(qscale) * 7 / clipRatio
        quantScale = torch.flatten(qscale / ratio)
    else:
        # clipRatio = mantissa * 2 **exponent. Avoid calculating the reciprocal that could lead to overflow,
        # or directly converting the extremely small Host double scalar to FP32 before it becomes 0 too early.
        mantissa, exponent = math.frexp(clipRatio)
        scaled = qscale * (mantissa / 7.0)
        while exponent < 0:
            step = min(-exponent, 126)
            scaled = scaled * math.ldexp(1.0, -step)
            exponent += step
        quantScale = torch.flatten(scaled)

    # Formula: out = x2 / quantScale.
    # reshape is only used to broadcast quantScale from [K] to [K, M, N].
    scale = quantScale.reshape(x2.shape[0], 1, 1)

    # First crop the numerator, then perform division; this is equivalent to saturating to [-8, 7], and will not
    # produce Inf if x2 / scale exceeds the range of FP32. Zero scale uses a safe denominator.
    positive_scale = scale > 0
    safe_scale = torch.where(positive_scale, scale, torch.ones_like(scale))
    lower = -8 * safe_scale.clamp(max=fp32.max / 8)
    upper = 7 * safe_scale
    bounded = torch.minimum(torch.maximum(x2.to(torch.float32), lower), upper)
    normalized = bounded / safe_scale

    # AscendC kernel uses Cast(..., RoundMode:: CAST_RINT,...): rounding to the nearest integer;
    # Even numbers are taken when the value is exactly between two integers (ties-to-even).
    # The representation range for signed INT4 is [-8, 7].
    # Golden uses INT8 to carry logical INT4; the actual operator output must use physical INT4.
    rounded = torch.round(normalized).clamp(-8, 7)

    # Underflow of FP32 scale does not equal the token being zero. Any non-zero BF16 value is much larger than
    # At this scale, quantization will inevitably lead to saturation; the actual zero value will still output 0.
    underflow_out = torch.where(x2 > 0, 7.0, torch.where(x2 < 0, -8.0, 0.0))
    out = torch.where(positive_scale, rounded, underflow_out).to(torch.int8)

    return out, quantScale
```

The above code describes the accuracy strategy of the benchmark Golden, which does not replicate each instruction of the intermediate dtype of the AscendC kernel:

- Golden maintains the BF16 input and does not increase the accuracy twice in a row; `torch.matmul` Increase precision for the previous active case;
- `qscale` After ReduceMax, it converts to FP32, therefore `ratio`division and the final result `quantScale` are all FP32;
- `out` According to AscendC `CAST_RINT` semantic rounding, and then simulate the saturated range of signed INT4;
- Golden uses INT8 to carry the logical INT4. Before accuracy comparison, the actual INT4 needs to be unpacked into a logical integer of the same shape.

If further closeness to the existing AscendC implementation is desired, the main intermediate path of its BF16 kernel can be referenced. CUBE uses FP32 for accumulation. The result of the first right matrix multiplication is converted to BF16, and the result of the second left matrix multiplication is converted to FP16 and written to the workspace; VECTOR calculates the absolute value and maximum value from the FP16 result, converts the maximum value to FP32, and then generates FP32 `quantScale`, then executes FP32 scaling,`CAST_RINT` rounding, and writes the physical INT4 back. This path is only used to assist accuracy analysis and implementation design, and does not require Golden or the generating operator to replicate each instruction; this benchmark is based on mathematical semantics and input-output contracts.

## 6. Additional Information

### Golden call example

```python
import torch

from golden import flat_quant

# LLM prefill example: K= 128, M*N= 112 * 128 = 14336, hitting MM_BASE_MODE
x = torch.randn((128, 112, 128), dtype=torch.bfloat16)
p1 = torch.randn((112, 112), dtype=torch.bfloat16)
p2 = torch.randn((128, 128), dtype=torch.bfloat16)

out, quant_scale = flat_quant(x, p1, p2, 0.95)

# Logical output of the benchmark reference
assert out.shape == (128, 112, 128)
assert quant_scale.shape == (128,)
assert out.dtype == torch.int8
assert quant_scale.dtype == torch.float32
```

The INT8 in the above example is the logical carrier used by Golden/comparators; the AscendC operator's `out` The API still needs to be declared and INT4 should be written out.

### Case Design

`cases.yaml` and `cases.csv` There are 20 positive cases and BF16 negative cases in total:

- 3 basic and non-aligned tail cases;
- 7 items `K=1` decode case;
- 10 items `K>1` prefill, MoE token tail, or long sequence cases;
- Hidden dimensions `M*N` Overlapping `4000/4064/4096/5120/7168/8192/11008/12288/14336/16384`;
- `K` Overlapping `1/2/4/8/16/32/64/128/256/257/512`;
- All `N` All are even numbers, with values being `32/64/128`, meeting INT4 path constraints;
- All cases have fixed hits `TILING_KEY_IS(1)` of `MM_BASE_MODE` Templates;
- The range of values for the three inputs is unified as `[-1,1]`, covering positive and negative values and controlling the numerical scale of matrix multiplication results.

### Implementation of alignment basis

- **aclnnFlatQuant**: Two-stage aclnn API
- **flat_quant_tiling.cpp**:`MM_BASE_MODE` tiling key selection conditions
- **flat_quant.cpp**: A2/A3 `TILING_KEY_IS(1)` CUBE / VECTOR distribution
- **flat_quant_cube.h**:`MM_BASE_MODE` CUBE paths for two matrix multiplications
- **flat_quant_vec.h**:`MM_BASE_MODE` per-token ReduceMax, scale, and INT4 quantization paths
- **executor_aclnnFlatQuant.py**:`quantScale` Accuracy comparison reference

### References

- [CANN 9.0 aclnnFlatQuant documentation](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/aolapi/context/ops-nn/aclnnFlatQuant.md)
- [Cann-bench QuantMatmul desc.md template](https://gitcode.com/LAIM321/cann-bench/blob/master/tasks/level3/quant_matmul/desc.md)
