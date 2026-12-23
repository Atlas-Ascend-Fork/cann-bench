# QuantMatmulReduceSum Operator API

## 1. Operator Overview

`quant_matmul_reduce_sum` Completes a batch of int8 matrix multiplications, scales and dequantizes them before summing in batch dimension. This benchmark is aligned with the source code directory `ops-nn/matmul/quant_matmul_reduce_sum` in `aclnnQuantMatmulReduceSumWeightNz` Semantics:`x1` For ND int8,`x2` For NZ int8 weights, AIC performs block matmul, AIV does `x2Scale/x1Scale` Dequantize and write back through batch dimension accumulation.

This path is a C->V operator: The cube side outputs the int32 matmul intermediate results, and the vector side performs dequantization and reduce-sum.

## 2. Operator Definition

Set `x1` shape to `[B, M, K]`,`x2` The logical original shape is `[B, K, N]`The physical NZ shape is `[B, ceil(N/32), ceil(K/16), 16, 32]`.

$$
out = \operatorname{BF16\_sequential\_sum}_{b=0}^{B-1}\left(\operatorname{BF16}\left((x1_b @ x2_b) \odot x1Scale_b[:, None] \odot x2Scale[None, :]\right)\right)
$$

where `x1Scale` shape to `[B, M]`,`x2Scale` shape to `[N]`, output `out` shape to `[M, N]`.

## 3. API Specification

Benchmark abstract API:

```python
quant_matmul_reduce_sum(
    x1, x2, x1Scale, x2Scale,
    dims=[0], keep_dims=False, x2_format="NZ"
) -> out
```

Parameters:

| Parameter | Input/Output | dtype | shape | Description |
|------|-----------|-------|-------|------|
| `x1` | Input | `INT8` | `[B, M, K]` | Batch quantization activation |
| `x2` | Input | `INT8` | `[B, ceil(N/32), ceil(K/16), 16, 32]` | NZ weights, logical shape is `[B, K, N]` |
| `x1Scale` | Input | `FLOAT32` | `[B, M]` | Per-token activation scale |
| `x2Scale` | Input | `BFLOAT16` | `[N]` | Channel-specific weight scaling. |
| `dims` | Input | `int[]` | `[1]` | This benchmark fixes `[0]` |
| `keep_dims` | Input | `bool` | Scalar | This benchmark fixes `False` |
| `out` | Output | `BFLOAT16` | `[M, N]` | Batch dimension reduced dequantized matmul |

## 4. Constraints

- `dims` Fixed value `[0]`Only covers the summation of the batch dimension.
- `keep_dims` Fixed value `False`.
- `x2_format` Fixed value `NZ`Does not cover the weight path of ND.
- Reserved parameters `yScale/x1Offset/x2Offset/yOffset/bias` Not within the scope of this benchmark.
- `x2` NZ must meet the physical shape requirements. `k1 == ceil(K / 16)`,`n1 == ceil(N / 32)`The tail padding is only removed during the restoration logic for ND.

## 5. Accuracy Requirements

This operator's accuracy determination follows [`benchmark_spec.md` §4.4](../../../docs/spec/benchmark_spec_en.md) It is defined in the same directory through conditional and threshold parameters. `proto.yaml` of `precision` Nodes, here are only specific considerations for this operator.

### Specific instructions for 5.1 operator

- **`out` Threshold attribution**: Rules `output_dtype`Fix BFLOAT16 to the threshold values 2 ^ -7.
- **Accumulation order**: Golden first casts the inverse quantization results of each batch to BF16, then accumulates them in batch order using BF16; if an alternative intermediate accumulation using FP32 is adopted, the results must still be accepted at the SPEC threshold of the output BF16, with attention paid to the error variation in large batches.

## 6. Standard Golden Code

`golden.py` First restore the weights of NZ to logical ND. `[B, K, N]`Then perform matmul and scale, and convert the results of each batch to BF16 before accumulating them in batch order using BF16.

```python
x2_nd = x2.permute(0, 2, 3, 1, 4).contiguous().reshape(B, K1 * 16, N1 * 32)
x2_nd = x2_nd[:, :K, :N]
mm = torch.matmul(x1.to(torch.int32), x2_nd.to(torch.int32)).to(torch.float32)
mm = mm * x1Scale.float().reshape(B, M, 1)
mm = mm * x2Scale.to(torch.bfloat16).float().reshape(1, 1, N)
batch_out = mm.to(torch.bfloat16)
out = batch_out[0]
for b in range(1, B):
    out = (out.float() + batch_out[b].float()).to(torch.bfloat16)
```

## 7. Additional Information

### Corresponding data for testing

- `docs/aclnnQuantMatmulReduceSumWeightNz.md`Description `x1/x2/x1Scale/x2Scale`: Shape of NZ and formula for batch-wise summation.
- `op_kernel/quant_matmul_reduce_sum_mixcore.h`: Completed on the vector side `x2Scale` Inverse quantization,`x1Scale` Broadcast multiplication, and atomic accumulation.
- `tests/ut/op_kernel/test_quant_matmul_reduce_sum.cpp`: Includes `B=8, M=32, K=64, N=32` basic kernel samples.

### Design of this benchmark case

`cases.yaml` Currently includes 20 positive cases, covering different `B/M/K/N`, NZ padding,`K/N` cases where 16/32 is not divisible, single batch, tail M, and medium-sized batch reductions. All cases are fixed `dims=[0]`,`keep_dims=false`,`x2_format=NZ`.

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


def quant_matmul_reduce_sum(
    x1: torch.Tensor,
    x2: torch.Tensor,
    x1Scale: torch.Tensor,
    x2Scale: torch.Tensor,
    dims=(0,),
    keep_dims: bool = False,
    x2_format: str = "NZ",
) -> torch.Tensor:
    """Torch golden for quant_matmul_reduce_sum with x2 in NZ layout."""
    if tuple(dims) != (0,):
        raise ValueError("This benchmark fixes dims=[0]")
    if keep_dims:
        raise ValueError("This benchmark fixes keep_dims=False")
    if str(x2_format).upper() != "NZ":
        raise ValueError("This benchmark fixes x2_format=NZ")
    if x1.dim() != 3:
        raise ValueError(f"x1 expects 3D [B,M,K], got {list(x1.shape)}")
    if x2.dim() != 5:
        raise ValueError(f"x2 expects 5D NZ [B,N1,K1,16,32], got {list(x2.shape)}")

    b, m, k = x1.shape
    if x2Scale.dim() != 1:
        raise ValueError(f"x2Scale expects 1D [N], got {list(x2Scale.shape)}")
    n = x2Scale.shape[0]
    if x1Scale.shape != (b, m):
        raise ValueError(f"x1Scale expects shape [{b}, {m}], got {list(x1Scale.shape)}")

    x2_nd = _nz_weight_to_nd(x2, b, k, n)
    # cType=int32 (kernel .cpp): int8xint8 matmul accumulates exactly in int32.
    mm = torch.matmul(x1.to(torch.int32), x2_nd.to(torch.int32)).to(torch.float32)
    # AscendDequant applies bf16 x2Scale FIRST (mixcore.h: x2ScaleGm is bfloat16_t),
    # then per-token x1Scale (fp32) is multiplied; both stages stay fp32.
    mm = mm * x2Scale.to(torch.bfloat16).to(torch.float32).reshape(1, 1, n)
    mm = mm * x1Scale.to(torch.float32).reshape(b, m, 1)
    # Kernel Casts each batch to bf16 (RoundMode::CAST_RINT) then AtomicAdd<bf16>
    # into a zero-init bf16 output, so batch reduce accumulates in bfloat16.
    out = mm[0].to(torch.bfloat16)
    for bi in range(1, b):
        out = (out.to(torch.float32) + mm[bi].to(torch.bfloat16).to(torch.float32)).to(torch.bfloat16)
    return out


def _nz_weight_to_nd(x2: torch.Tensor, batch: int, k: int, n: int) -> torch.Tensor:
    b, n1, k1, k0, n0 = x2.shape
    if b != batch:
        raise ValueError(f"x2 batch ({b}) must match x1 batch ({batch})")
    if k0 != 16 or n0 != 32:
        raise ValueError(f"NZ x2 expects k0=16,n0=32, got k0={k0}, n0={n0}")
    if k1 != (k + 15) // 16:
        raise ValueError(f"x2 K1 ({k1}) must equal ceil(K/16) for K={k}")
    if n1 != (n + 31) // 32:
        raise ValueError(f"x2 N1 ({n1}) must equal ceil(N/32) for N={n}")
    nd = x2.permute(0, 2, 3, 1, 4).contiguous().reshape(b, k1 * k0, n1 * n0)
    return nd[:, :k, :n]
```
