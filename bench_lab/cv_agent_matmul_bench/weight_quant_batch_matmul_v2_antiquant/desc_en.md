# WeightQuantBatchMatmulV2 Operator API

## 1. Operator Overview

`weight_quant_batch_matmul_v2` Align with the source code directory `ops-nn/matmul/weight_quant_batch_matmul_v2`This benchmark selects the path of matrix multiplication after weight inverse quantization: on the V side `antiquantScale/antiquantOffset` Restoring weights, performing floating-point matmul on the C side, and finally adding a floating-point bias. This belongs to the V->C kernel flow. The directory name indicates that the output quantization branch is not overwritten. `_antiquant` Used to clarify that the output quantization branch is not overwritten.

## 2. Operator Definition

```text
if antiquant_group_size == 0:
    weight_dq = (weight + antiquantOffset[None, :]) * antiquantScale[None, :]
else:
    weight_dq[k, n] = (weight[k, n] + antiquantOffset[k // G, n]) * antiquantScale[k // G, n]
acc = float32(x) @ float32(weight_dq) + float32(cast(bias, compute_dtype))
y = float32(cast(acc, compute_dtype))
```

`antiquant_group_size=0` Represents per-channel scale; values greater than 0 indicate K-dimensional per-group scale.

## 3. API Specification

```python
weight_quant_batch_matmul_v2(x, weight, antiquantScale, antiquantOffset, bias, transpose_x=False, transpose_weight=False, antiquant_group_size=0, output_quant=False, y_dtype="float32") -> y
```

| Parameter | Input/Output | dtype | shape | Description |
|------|-----------|-------|-------|------|
| `x` | Input | `FLOAT16/BFLOAT16` | `[M,K]` | Left matrix |
| `weight` | Input | `INT8` | `[K,N]` | Pseudo-quantization weights |
| `antiquantScale` | Input | `FLOAT32` | `[N]` or `[ceil(K/G),N]` | Weight inverse quantization scale |
| `antiquantOffset` | Input | `FLOAT32` | Same as above `antiquantScale` | Weight inverse quantization offset |
| `bias` | Input | `FLOAT32` | `[N]` | Floating-point bias |
| `y` | Output | `FLOAT32` | `[M,N]` | Matmul result |

## 4. Constraints

- Fixed `transpose_x=False`,`transpose_weight=False`.
- Fixed `output_quant=False`,`y_dtype="float32"`; Actual calculation based on inputs `x` The FP16 / BF16 are rounded to a narrow type before returning the float32.
- It covers two types of paths: per-channel and per-group antiquant; it does not cover the output quantization branch.
- The packaging details of INT4 / FRACTAL_NZ are not included in the benchmark mathematical definition.

## 5. Accuracy Requirements

This operator's accuracy determination follows [`benchmark_spec.md` §4.4](../../../docs/spec/benchmark_spec_en.md) It is defined in the same directory through conditional and threshold parameters. `proto.yaml` of `precision` Nodes, here are only specific considerations for this operator.

### Specific instructions for 5.1 operator

- **`y` Threshold attribution**: Rules `input_dtype_inherited` It is closer to the error limit of FP16 / BF16 when inputting into matmul on NPU.

## 6. Standard Golden Code

`golden.py` First, generate based on `antiquant_group_size` broadcast scale/offset `weight_dq`Round the inverse quantization weights and bias to the calculation precision of the input x, then perform the FP32 accumulation; finally, return the result after rounding to the input precision as the float32.

## 7. Additional Information

### Corresponding data for testing

- `docs/aclnnWeightQuantBatchMatmulV2.md`: Inverse quantization formula, per-channel/per-group shape constraints.
- `op_kernel/anti_quant.h`: Weight inverse quantization auxiliary logic.

### Design of this benchmark case

`cases.yaml` Currently includes 20 positive cases, covering BF16 / FP16 input, per-channel, per-group `32/64/128`, different `M/K/N` and tail M.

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


def weight_quant_batch_matmul_v2(
    x: torch.Tensor,
    weight: torch.Tensor,
    antiquantScale: torch.Tensor,
    antiquantOffset: torch.Tensor,
    bias: torch.Tensor,
    transpose_x: bool = False,
    transpose_weight: bool = False,
    antiquant_group_size: int = 0,
    output_quant: bool = False,
    y_dtype: str = "float32",
) -> torch.Tensor:
    """Torch golden for weight_quant_batch_matmul_v2 antiquant matmul path."""
    if transpose_x or transpose_weight or output_quant or str(y_dtype).lower() != "float32":
        raise ValueError(
            "This benchmark fixes transpose_x=False, transpose_weight=False, "
            "output_quant=False, y_dtype=float32"
        )
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("x must be float16 or bfloat16")
    if antiquant_group_size < 0:
        raise ValueError("antiquant_group_size must be non-negative")
    if transpose_x:
        x = x.transpose(-2, -1)
    if transpose_weight:
        weight = weight.transpose(-2, -1)
    m, k = x.shape
    k2, n = weight.shape
    if k != k2 or bias.shape != (n,):
        raise ValueError("shape mismatch")

    # Compute dtype = x dtype (kernel requires antiquantScale/offset & y dtype == x dtype:
    # docs/ aclnnWeightQuantBatchMatmulV2.md scale/offset/y "consistent with x").
    compute_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float16
    # anti_quant.h AntiQuantCalType: xType=half -> compute in fp16; bf16 -> compute in fp32.
    # (op_kernel/weight_quant_batch_matmul_v2_common.h:84-91,100)
    antiquant_dtype = torch.float16 if compute_dtype == torch.float16 else torch.float32

    # WeightCopyInAndCast: int8 weight -> half (common.h:714); bf16 also -> fp32 (:722).
    w = weight.to(antiquant_dtype)
    # scale/offset participate in antiquant at compute dtype (loaded as xType in common.h:343-344;
    # bf16 upcast to fp32 in BroadCastAntiquantParams common.h:630/664). Round to x dtype first.
    scale = antiquantScale.to(compute_dtype).to(antiquant_dtype)
    offset = antiquantOffset.to(compute_dtype).to(antiquant_dtype)

    if antiquant_group_size == 0:
        if scale.shape != (n,) or offset.shape != (n,):
            raise ValueError("per-channel antiquant expects [N] scale/offset")
        # anti_quant.h AntiQuant: Adds(offset) then Muls(scale) => (w + offset) * scale in compute dtype.
        w_dq = (w + offset.reshape(1, n)) * scale.reshape(1, n)
    else:
        group_num = (k + antiquant_group_size - 1) // antiquant_group_size
        if scale.shape != (group_num, n) or offset.shape != (group_num, n):
            raise ValueError("per-group antiquant expects [ceil(K/group),N] scale/offset")
        chunks = []
        for g, start in enumerate(range(0, k, antiquant_group_size)):
            end = min(start + antiquant_group_size, k)
            chunks.append((w[start:end, :] + offset[g:g + 1, :]) * scale[g:g + 1, :])
        w_dq = torch.cat(chunks, dim=0)

    # w_dq is materialized in x dtype before the cube: fp16 kept (common.h:886);
    # bf16 cast back with CAST_RINT round-to-nearest (common.h:883). This narrow-dtype
    # rounding is the precision the all-fp32 golden missed.
    w_dq = w_dq.to(compute_dtype)

    # bias GM dtype tracks the kernel's biasType template param, not always fp32: DTYPE_BIAS
    # macro in weight_quant_batch_matmul_v2.cpp (:49-54) sets biasType = DTYPE_X (fp16) when
    # x is fp16, else float32; op_host/weight_quant_batch_matmul_v2_def.cpp pairs the bias
    # dtype array 1:1 with the x dtype array the same way (fp16 x -> fp16 bias, bf16 x ->
    # float32 bias, never bf16 bias). biasType is also what selects antiQuantCalType
    # (common.h:100), so it equals antiquant_dtype here. Round bias through that dtype before
    # promoting to fp32 for the cube accumulator, matching scale/offset's existing
    # compute_dtype/antiquant_dtype round-trip -- otherwise fp16-x cases silently keep a
    # higher-precision bias than the real fp16 bias buffer holds.
    bias_cast = bias.to(antiquant_dtype).to(torch.float32)
    # Cube matmul accumulates in fp32; bias added in fp32 (MatmulImpl fp32 accum + SetBias, custom.h:74,305).
    y = x.to(torch.float32) @ w_dq.to(torch.float32) + bias_cast.reshape(1, n)

    # y dtype == x dtype (docs: y "consistent with x"); round to x dtype, then present as fixed float32 output.
    y = y.to(compute_dtype)
    return y.to(torch.float32)


def weight_quant_batch_matmul_v2_oracle(
    x: torch.Tensor,
    weight: torch.Tensor,
    antiquantScale: torch.Tensor,
    antiquantOffset: torch.Tensor,
    bias: torch.Tensor,
    transpose_x: bool = False,
    transpose_weight: bool = False,
    antiquant_group_size: int = 0,
    output_quant: bool = False,
    y_dtype: str = "float32",
) -> torch.Tensor:
    """The mathematical true value of A16W8 is referred to in docs/guide/contributing.md § 2.4.

    Structured similar to plain golden, but with reverse quantization (weight + offset) * scale followed by matmul throughout the input.
    Accuracy and non-hardcoding of.float()/.double() — in golden_precision = fp64_cpu, x is upgraded to fp64.
    The entire process is calculated in fp64, which is the upper bound of the true value of fp64 with precise reverse quantization (no further downgrading to fp32), making
    |bench − oracle| no longer always equal to 0. The output dtype follows x.dtype.
    """
    if transpose_x or transpose_weight or output_quant or str(y_dtype).lower() != "float32":
        raise ValueError(
            "This benchmark fixes transpose_x=False, transpose_weight=False, "
            "output_quant=False, y_dtype=float32"
        )
    if antiquant_group_size < 0:
        raise ValueError("antiquant_group_size must be non-negative")
    if transpose_x:
        x = x.transpose(-2, -1)
    if transpose_weight:
        weight = weight.transpose(-2, -1)
    m, k = x.shape
    k2, n = weight.shape
    if k != k2 or bias.shape != (n,):
        raise ValueError("shape mismatch")
    cdt = x.dtype
    w = weight.to(cdt)
    if antiquant_group_size == 0:
        if antiquantScale.shape != (n,) or antiquantOffset.shape != (n,):
            raise ValueError("per-channel antiquant expects [N] scale/offset")
        w_dq = (w + antiquantOffset.reshape(1, n).to(cdt)) * antiquantScale.reshape(1, n).to(cdt)
    else:
        group_num = (k + antiquant_group_size - 1) // antiquant_group_size
        if antiquantScale.shape != (group_num, n) or antiquantOffset.shape != (group_num, n):
            raise ValueError("per-group antiquant expects [ceil(K/group),N] scale/offset")
        chunks = []
        for g, start in enumerate(range(0, k, antiquant_group_size)):
            end = min(start + antiquant_group_size, k)
            chunks.append((w[start:end, :] + antiquantOffset[g:g + 1, :].to(cdt)) * antiquantScale[g:g + 1, :].to(cdt))
        w_dq = torch.cat(chunks, dim=0)
    y = torch.matmul(x, w_dq) + bias.to(cdt).reshape(1, n)
    return y.to(x.dtype)
```
