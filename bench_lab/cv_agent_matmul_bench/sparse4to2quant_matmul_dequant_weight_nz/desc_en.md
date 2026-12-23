# Sparse4to2QuantMatmul Operator API

## 1. Operator Overview

`sparse4to2quant_matmul_dequant` Align with the source code directory `ops-nn/matmul/sparse4to2quant_matmul`Corresponding to the aclnn API. `aclnnSparse4to2QuantMatmulWeightNz`This operator performs 4 to 2 sparse quantization matrix multiplication: on the C side, sparse INT8 weights are used (exactly 2 elements per continuous 4 element) + indexing. `index` for reconstruction, matmul is performed on the V side `xScale / sparseWeightScale` inverse quantization and optional BF16 bias, belong to **C->V kernel flow**.

Applicable Products:

| Product | Whether it supports |
|------|----------|
| Atlas A3 training series products / Atlas A3 inference series products | Supported |
| Atlas A2 training series products / Atlas A2 inference series products | Supported |

## 2. Operator Definition

Set `x` shape to `[M, K]`Dense. `weight` shape to `[N, K]`And it satisfies the 4 to 2 sparse pattern (exactly 2 elements per continuous 4 element are 0). Calculation formula:

$$
out = (x \cdot weight^T) \odot sparseWeightScale[None, :] \odot xScale[:, None] + bias
$$

When NPU is actually executed:
1. Called on the host side `aclnnTransSparse4to2Para` for dense `weight` Compressed to `sparseWeight`(Only non-zero elements are retained, FRACTAL_NZ layout)+ `index`(UINT8 4D index)
2. Used in the C section of the device end `sparseWeight + index` Reconstruction performed as INT8 matmul, V section performs dequantization + bias

Mathematically equivalent to "direct matmul with dense weights" (since zero elements multiplied together result in zero), thus golden calculation uses dense weights directly.

## 3. API Specification

### aclnn two-stage API

```cpp
aclnnStatus aclnnSparse4to2QuantMatmulWeightNzGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *sparseWeight,
  const aclTensor *index,
  const aclTensor *xScale,
  const aclTensor *sparseWeightScale,
  const aclTensor *biasOptional,
  aclTensor       *out,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)

aclnnStatus aclnnSparse4to2QuantMatmulWeightNz(
  void *workspace, uint64_t workspaceSize,
  aclOpExecutor *executor, aclrtStream stream)
```

### Benchmark abstract API (trans preprocessing completed internally by driver)

```python
sparse4to2quant_matmul_dequant(
    x, weight, xScale, sparseWeightScale, bias=None, with_bias=True, dtype=27
) -> out
```

### Parameters

| Parameter | Input/Output | dtype | format | shape | Description |
|------|-----------|-------|--------|-------|------|
| `x` | Input | `INT8` | ND | `[M, K]` | Quantized activation matrix |
| `weight` | Input | `INT8` | ND | `[N, K]` | Benchmark API accepts**Already 4: Dense representation of 2 with sparsity**(50% is equivalent to 0); Benchmark driver calls internally `aclnnTransSparse4to2Para` Required for conversion to NPU `sparseWeight`(FRACTAL_NZ) + `index` |
| `xScale` | Input | `FLOAT32` | ND | `[M]` | Per-token dequantization scale |
| `sparseWeightScale` | Input | `FLOAT32` | ND | `[N]` | Per-channel inverse quantization scale |
| `bias` | Input | `BFLOAT16` | ND | `[N]` | Optional bias,`with_bias=true` Enabled at time |
| `with_bias` | Attributes | `bool` | - | Scalar | Whether to enable bias, default `true` |
| `dtype` | Attributes | `int` | - | Scalar | Fixed value `27`Represents the BF16 output. |
| `out` | Output | `BFLOAT16` | ND | `[M, N]` | Output of dequantized matrix multiplication |

## 4. Constraints

Atlas A2 / A3 product constraints:

- `K` Should not exceed 65535 (constraint from docs; tiling code does not directly verify, relies on upstream) `aclnnTransSparse4to2Para` Neither can be nullptr
- `xScale` and `sparseWeightScale` None of them can be nullptr.
- `weight` It must satisfy the 4 to 2 sparse pattern (exactly 2 elements per continuous 4 element are 0). Therefore, `K` Must be divisible by 4; random weights generated automatically during data preparation phase of this benchmark meet this constraint
- `K` **No requirement for exact division by 8**: NPU end passes `CeilAlign(K, SPARSE_ATOMIC_SIZE=8)` Internal padding; tiling verification `ceil(K/8)*8 == 2 * sparseWeight.K_half`
- `N` **No requirement for exact division by 16**:`sparseWeight` Is FRACTAL_NZ, StorageShape `[ceil(N/16), ceil(K_half/32), 16, 32]`NPU internally uses 16 ceil padding for output. `out` Shape remains logical `[M, N]`, Padding does not contaminate the output
- dtype constraints (tiling hard check, cannot be relaxed):
  - `x` / `sparseWeight`:`INT8`
  - `xScale` / `sparseWeightScale`:`FLOAT32`
  - `bias`(Optional):`BFLOAT16`
  - `out`:`BFLOAT16`
- op_def has been registered `dtype` Int attribute (REQUIRED), but tiling is currently fixed `out == BF16`, this attribute does not actually take effect; benchmark is fixed `dtype = 27`(`ge::DT_BF16` Enumeration values to ensure compatibility
- All inputs are supported `IgnoreContiguous`(Discontinuous tensors), but this benchmark only tests continuous tensors
- This benchmark is fixed `aclnnSparse4to2QuantMatmulWeightNz` Path, does not overwrite other output dtypes that may be expanded in the future

## 5. Accuracy Requirements

This operator's accuracy determination follows [`benchmark_spec.md` §4.4](../../../docs/spec/benchmark_spec_en.md) It is defined in the same directory through conditional and threshold parameters. `proto.yaml` of `precision` Nodes, here are only specific considerations for this operator.

### Specific instructions for 5.1 operator

- **`out` Threshold attribution**: Rules `output_dtype`, fixed BFLOAT16 → threshold `2^-7`. INT8 matmul within Cube, int32 accumulation (bit-exact) + V segments, FP32 dequantization + cast to BF16, the final accuracy limit is the output dtype, no hidden intermediate accuracy loss
- **4: 2 sparse determination**:`weight` In the data preparation stage, it is necessary to generate according to the 4: 2 pattern (exactly 2 elements are considered as 0 for each consecutive 4 element). NPU end `aclnnTransSparse4to2Para` The compression logic expects this pattern; if the weight does not meet the requirements, the actual calculation result of NPU will be inconsistent with the golden result (based on dense weights). This should not be attributed to accuracy issues.
- **No V-segment non-linearity / no atomic operations**: This operator only performs element-wise dequantization + bias in the V-segment, no activation function, no cross-core accumulation, accuracy is directly determined by the output dtype.

## 6. Standard Golden Code

`golden.py` Use PyTorch FP32 to complete INT8 matmul and inverse quantization, finally cast to BF16. Core logic:

```python
out_fp32 = torch.matmul(x.float(), weight.t().float())   # [M, N]
out_fp32 = out_fp32 * xScale.float().reshape(-1, 1)
out_fp32 = out_fp32 * sparseWeightScale.float().reshape(1, -1)
if with_bias and bias is not None:
    out_fp32 = out_fp32 + bias.float().reshape(1, -1)
out = out_fp32.to(torch.bfloat16)
```

Due to `weight` Already 4: 2 sparse dense representation (50% is 0). Zero elements participating in matmul do not contribute to the result. Therefore, directly using dense weights for golden calculations is equivalent to NPU using compressed reconstruction calculations. `sparseWeight + index` Reconstruction calculation.

## 7. Additional Information

### Corresponding data for testing

- `docs/aclnnSparse4to2QuantMatmulWeightNz.md`:aclnn API Specification and End-to-End Call Examples
- `op_kernel/sparse4to2quant_matmul.h`: Implemented with the C segment of sparse matmul and the V segment of dequantization
- `examples/`: M = 64, K = 512, N = 128 end-to-end example

### Design of this benchmark case

`cases.yaml` Currently includes 20 positive cases:

- **Case 1 - 18: Aligning shapes is essential**
  - `M ∈ {1, 2, 3, 4, 5, 7, 8, 16, 24, 32, 33, 40, 64, 96, 128, 256}`(Includes degradation of M=1 and non-2 powers of tailM)
  - `K ∈ {64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65528}`(All are multiples of 8, near the upper bound of K)
  - `N ∈ {32, 64, 96, 128, 256, 512, 768}`(All are multiples of 16)
- **Case 19 - 20: Non-aligned shape boundaries**(Verify the internal K-dimensional structure of NPU) `CeilAlign(K, 8)` and N-dimensional FRACTAL_NZ `ceil(N/16)` padding is correct)
  - case 19:`K=132`(Non-aligned 8, 4 integers to satisfy 4: 2 pattern) + `N=64`(Aligned)
  - case 20:`K=128`(Aligned) + `N=33`(Non-aligned 16, ceil to 48)
- `with_bias` Balance between enabling and disabling cases
- Weight data preparation script randomly zeros according to 4: 2 pattern (randomly select 2 elements for each consecutive 4 element and set them to 0);**K-dimensional values must be multiples of 4 to cleanly slice 4: 2 grouping**This is an implicit constraint in case design

## Standard Golden Code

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

import torch


def sparse4to2quant_matmul_dequant(
    x: torch.Tensor,
    weight: torch.Tensor,
    xScale: torch.Tensor,
    sparseWeightScale: torch.Tensor,
    bias: torch.Tensor = None,
    with_bias: bool = True,
    dtype: int = 27,
):
    """Torch golden for aclnnSparse4to2QuantMatmulWeightNz.

    Notes:
      - ``weight`` is the 4:2-sparsified DENSE representation (every 4 consecutive
        elements have exactly 2 zeros). NPU compresses it via
        ``aclnnTransSparse4to2Para`` into ``sparseWeight`` + ``index``; the golden
        uses the dense form directly because zero elements contribute nothing to
        the matmul (mathematically equivalent).
      - This benchmark fixes the BF16 output + FP32 per-token/per-channel scale +
        optional BF16 bias path.
    """
    if x.dim() != 2:
        raise ValueError(f"x expects 2D [M, K], got {list(x.shape)}")
    if weight.dim() != 2:
        raise ValueError(f"weight expects 2D [N, K], got {list(weight.shape)}")
    if dtype != 27:
        raise ValueError("This benchmark fixes dtype=27 (BF16 output)")

    m, k = x.shape
    n, wk = weight.shape
    if wk != k:
        raise ValueError(f"x.K ({k}) must match weight.K ({wk})")
    if k > 65535:
        raise ValueError(f"K ({k}) exceeds 65535")
    if k % 4 != 0:
        raise ValueError(f"K ({k}) must be divisible by 4 for the 4:2 pattern")
    # K and N do NOT need to be aligned: NPU pads K via CeilAlign(K, 8) and pads N
    # via FRACTAL_NZ ceil(N/16). Golden uses dense weight; padding bytes on the
    # NPU side are zero-filled and do not pollute the logical [M, N] output.
    # Non-aligned K/N cases are included in cases.yaml to cover this padding path.
    if xScale.shape != (m,):
        raise ValueError(f"xScale expects shape [{m}], got {list(xScale.shape)}")
    if sparseWeightScale.shape != (n,):
        raise ValueError(f"sparseWeightScale expects shape [{n}], got {list(sparseWeightScale.shape)}")
    if with_bias:
        if bias is None:
            raise ValueError("with_bias=True but bias tensor is None")
        if bias.shape != (n,):
            raise ValueError(f"bias expects shape [{n}], got {list(bias.shape)}")

    # Verify 4:2 sparsity pattern (every 4 consecutive elements have exactly 2 zeros).
    # Reshape weight to [N, K/4, 4] and count zeros per group.
    weight_view = weight.reshape(n, k // 4, 4)
    zeros_per_group = (weight_view == 0).sum(dim=-1)
    if not bool((zeros_per_group == 2).all()):
        raise ValueError(
            "weight does not satisfy 4:2 sparsity pattern "
            "(every 4 consecutive elements must have exactly 2 zeros). "
            "Check data preparation step."
        )

    # Cube accumulates INT8 x INT8 in INT32 bit-exactly (op_kernel/sparse4to2quant_matmul.h:
    # mmOutGm_ is int32_t, CMatmulType=MatmulType<..., int32_t>, srcLocal=AllocTensor<int32_t>).
    # An FP32 matmul rounds partial sums once they exceed 2^24, so accumulate in int32 first.
    out_i32 = torch.matmul(x.to(torch.int32), weight.t().to(torch.int32))   # [M, N] exact int32
    out_fp32 = out_i32.to(torch.float32)
    # Dequant ORDER matches kernel: AscendDequant applies sparseWeightScale (per-channel) FIRST,
    # then PertokenCalculate applies xScale (per-token). FP32 mul is non-associative so order is
    # precision-relevant. (op_kernel/sparse4to2quant_matmul.h BasicDequantCompute + docs formula:
    # out = x@sparseWeight * sparseWeightScale * xScale + bias)
    out_fp32 = out_fp32 * sparseWeightScale.to(torch.float32).reshape(1, -1)
    out_fp32 = out_fp32 * xScale.to(torch.float32).reshape(-1, 1)
    if with_bias:
        # Kernel casts bf16 bias -> fp32 (Cast CAST_NONE, lossless) then adds in fp32 (CalBiasAdd).
        out_fp32 = out_fp32 + bias.to(torch.float32).reshape(1, -1)
    # Final fp32 -> bf16 via round-to-nearest-even (kernel Cast RoundMode::CAST_RINT == torch default).
    return out_fp32.to(torch.bfloat16)
```
