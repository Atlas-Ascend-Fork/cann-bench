# TransposeQuantBatchMatMul Operator API

## 1. Operator Overview

`transpose_quant_batch_mat_mul` Align with the source code directory `ops-nn/matmul/transpose_quant_batch_mat_mul`This benchmark selects the K-C quantization path: first... `permX1/permX2` Adjust the input views for batch matmul. On the C side, complete INT8 batch matmul. On the V side, perform per-token/per-channel scaling, bias adjustment, and optional operations. This belongs to the C->V kernel flow. `permY`, as part of the C->V kernel flow.

## 2. Operator Definition

```text
A = permute(x1, permX1)
B = permute(x2, permX2)
Y = ((A @ B) * x2Scale[..., None, :]) * x1Scale[..., :, None] + bias[..., None, :]
out = permute(Y, permY)
```

## 3. API Specification

```python
transpose_quant_batch_mat_mul(x1, x2, x1Scale, x2Scale, bias, permX1=(0,1,2), permX2=(0,1,2), permY=(0,1,2), groupSize=0, batchSplitFactor=1, y_dtype="float32") -> out
```

| Parameter | Input/Output | dtype | shape | Description |
|------|-----------|-------|-------|------|
| `x1` | Input | `INT8` | `[B,M,K]` or `[B,K,M]` | Left matrix, by `permX1` Explanation |
| `x2` | Input | `INT8` | `[B,K,N]` or `[B,N,K]` | Right matrix, according to `permX2` Explanation |
| `x1Scale` | Input | `FLOAT32` | `[B,M]` | per-token scale |
| `x2Scale` | Input | `FLOAT32` | `[B,N]` | per-channel scale |
| `bias` | Input | `FLOAT32` | `[B,N]` | Floating-point bias |
| `out` | Output | `FLOAT32` | `[B,M,N]` or `[B,N,M]` | Output matrix |

## 4. Constraints

- Fixed K-C path,`K=512`,`N=128`,`groupSize=0`,`batchSplitFactor=1`,`y_dtype="float32"`.
- Overlapping `permX1/permX2/permY` Common `[0,1,2]` and `[0,2,1]` Combinations.
- In the directory name: `_kc` This benchmark specifies a fixed K-C quantization path; MX quantization and FP8 details are not included in this directory.

## 5. Accuracy Requirements

This operator's accuracy determination follows [`benchmark_spec.md` §4.4](../../../docs/spec/benchmark_spec_en.md) It is defined in the same directory through conditional and threshold parameters. `proto.yaml` of `precision` Nodes, here are only specific considerations for this operator.

### Specific instructions for 5.1 operator

- **`out` Threshold attribution**: Rules `output_dtype`The output is float32 golden. The key verification involves the transpose view and scale/bias broadcasting.

## 6. Standard Golden Code

`golden.py` Using `permute` Construct logical inputs, then perform batch matmul, scale/bias, and output transposition.

## 7. Additional Information

### Corresponding data for testing

- `docs/aclnnTransposeQuantBatchMatMul.md`:K-C/ MX constraints`permX1/permX2/permY` and `groupSize` Explanation.
- `op_kernel/arch35/transpose_quant_batch_mat_mul.cpp`: arch35 kernel entry.

### Design of this benchmark case

`cases.yaml` Currently includes 20 forward cases, covering batch, different types, `M`Three types of perm combinations and output transposes.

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


def transpose_quant_batch_mat_mul(
    x1: torch.Tensor,
    x2: torch.Tensor,
    x1Scale: torch.Tensor,
    x2Scale: torch.Tensor,
    bias: torch.Tensor,
    permX1=(0, 1, 2),
    permX2=(0, 1, 2),
    permY=(0, 1, 2),
    groupSize: int = 0,
    batchSplitFactor: int = 1,
    y_dtype: str = "float32",
) -> torch.Tensor:
    """Torch golden for transpose_quant_batch_mat_mul K-C path."""
    allowed_perms = {(0, 1, 2), (0, 2, 1)}
    for name, perm in (("permX1", permX1), ("permX2", permX2), ("permY", permY)):
        if tuple(perm) not in allowed_perms:
            raise ValueError(f"{name} must be [0, 1, 2] or [0, 2, 1]")
    if groupSize != 0 or batchSplitFactor != 1 or str(y_dtype).lower() != "float32":
        raise ValueError("This benchmark fixes groupSize=0, batchSplitFactor=1, y_dtype=float32")

    a = x1.permute(*permX1).to(torch.float32)
    b = x2.permute(*permX2).to(torch.float32)
    if a.dim() != 3 or b.dim() != 3:
        raise ValueError("This benchmark fixes 3D batched inputs")
    batch, m, k = a.shape
    batch2, k2, n = b.shape
    if batch != batch2 or k != k2:
        raise ValueError("shape mismatch after permute")
    if x1Scale.shape != (batch, m) or x2Scale.shape != (batch, n) or bias.shape != (batch, n):
        raise ValueError("x1Scale, x2Scale, and bias must match the permuted matmul dimensions")
    # int8 matmul accumulates int32 in the cube PE, but the arch35 kernel's
    # cT = MatmulType<VECIN, ND_ALIGN, l0cDtype=float> (transpose_quant_batch_mat_mul_
    # asw_kernel_advanced.h) makes GetTensorC(l0cOutUb_, 0, true) in MMCompute() land the
    # accumulator in UB already cast to float32 (framework fixpipe), before VFDoDequant
    # ever reads it. That int32->fp32 cast and the plain fp32 matmul below are both
    # bit-exact here (K=512 => |acc| <= 512*127*127 < 2^24 stays exactly representable
    # in fp32), so torch.matmul in fp32 reproduces the hardware accumulation regardless
    # of summation order.
    y = torch.matmul(a, b)
    # Dequant order MUST be x2Scale (per-channel N) then x1Scale (per-token M):
    # VFDoDequant in ..._asw_kernel_advanced.h does mul(scale) then mul(perTokenScale);
    # repo tests/assets golden _kc_matmul does the same. Do NOT pre-combine the scales.
    y = y * x2Scale.to(torch.float32).reshape(batch, 1, n)
    y = y * x1Scale.to(torch.float32).reshape(batch, m, 1)
    # bias added last, after both scales (design.md epilogue: ((mm*x2Scale)*x1Scale)+bias).
    y = y + bias.to(torch.float32).reshape(batch, 1, n)
    return y.permute(*permY)
```
