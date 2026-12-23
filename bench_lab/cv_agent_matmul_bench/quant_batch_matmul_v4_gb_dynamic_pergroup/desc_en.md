# QuantBatchMatmulV4 Operator API

## 1. Operator Overview

`quant_batch_matmul_v4` alignment with the main operator `aclnnQuantMatmulV5` (`ops-nn/matmul/quant_batch_matmul_v4`) of **G-B per-group static quantization scenario**.consumption**Quantized INT8** of `x1/x2` and**Pre-quantized FLOAT32** of `x1Scale/x2Scale`Group by K according to 128, perform block matmul, accumulate inverse quantization, add bias, output bf16. This belongs to the C->V kernel flow (no online dynamic quantization). Main line `transposeX2=true`,`N%256==0`,`K%512==0`.

## 2. Operator Definition

```text
gsK = 128
for each K group j (block j*128:(j+1)*128):
    block = x1[:, Kj] @ x2[Kj, :]            # INT8 × INT8 block matmul (x2 has been transposed to [K,N])
    out += block * x1Scale[m, j] * x2Scale[floor(n/128), j]
out += bias                                   # FLOAT32 bias
out -> bfloat16                               # cast
```

Fixed `group_size=[1,128,128]`;`x1Scale`/`x2Scale` Store static scale (not calculated online).

## 3. API Specification

```python
quant_batch_matmul_v4(x1, x2, x1_scale, x2_scale, bias, variant="GB_STATIC_PERGROUP", group_size=(1,128,128)) -> out
```

| Parameter | Input/Output | dtype | shape | Description |
|------|-----------|-------|-------|------|
| `x1` | Input | `INT8` | `[M,K]` | Quantized left matrix (transposeX1 = false) |
| `x2` | Input | `INT8` | `[N,K]` | Quantized right matrix (transposeX2 = true) |
| `x1_scale` | Input | `FLOAT32` | `[M,⌈K/128⌉]` | pergroup scale along K |
| `x2_scale` | Input | `FLOAT32` | `[⌈N/128⌉,⌈K/128⌉]` | perblock scale (Document: N-groups in front) |
| `bias` | Input | `FLOAT32` | `[N]` | Floating-point bias |
| `out` | Output | `BFLOAT16` | `[M,N]` | Inverse quantization accumulation output |

## 4. Constraints

- Fixed `variant=GB_STATIC_PERGROUP`,`transpose_x1=false`,`transpose_x2=true`,`group_size=[1,128,128]`.
- Input is**Pre-stored static quantized data**(INT8 x1 / x2 + pre-stored FLOAT32 scale), no online dynamic quantization.
- Main line shape constraints:`K%512==0`(i.e., 4 × 128),`N%256==0`.

## 5. Accuracy Requirements

This operator's accuracy determination follows [`benchmark_spec.md` §4.4](../../../docs/spec/benchmark_spec_en.md) It is defined in the same directory through conditional and threshold parameters. `proto.yaml` of `precision` Nodes, here are only specific considerations for this operator.

### Specific instructions for 5.1 operator

- **`out` Threshold attribution**: Rules `output_dtype`Output BFLOAT16, cast RINT (round-to-nearest-even).

## 6. Standard Golden Code

`golden.py` By `groupSizeK=128` Block INT8 matmul, multiply with stored scale, accumulate, add bias, cast bf16. See the same directory for details `golden.py`.

## 7. Additional Information

### Corresponding data for testing

- `docs/aclnnQuantMatmulV5.md`: G-B formula (L99 - 107 / L204 - 210), A2 constraint (L655 - 664 / L869 - 870), dtype table.
- `tests/assets/golden.py::_compute_per_tile_int8`Reference: main line G-B golden.
- `op_kernel/quant_batch_matmul_v4_perblock.h`: perblock kernel.

### Design of this benchmark case

`cases.yaml` Currently includes 20 positive cases, shape meets the main line `K%512==0、N%256==0`(K∈{512, 1024}, N∈{256, 512, 768, 1024}), covers different M.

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


# ===== Specification alignment explanation (alignment with the main line aclnnQuantMatmulV5 for G-B pergroup static quantization scenario) =====
# Mainline operator: aclnnQuantMatmulV5 (graph op: QuantBatchMatmulV5, implements quant_batch_matmul_v4)
# Corresponding scenario: G-B quantization (pergroup-perblock, group=(1, 128, 128)), static quantized input
# Mainline formula:
#   gsK = 128
#   out[m,n] = bias[n] + sum_{j=0}^{ceil(K/128)-1} (x1_blk[m,Kj] @ x2_blk[Kj,n]) * x1Scale[m,j] * x2Scale[floor(n/128), j]
#   (x1/x2 have been quantized to INT8, scale is pre-stored as FLOAT32, no online amax/round/clamp)
#   Source: docs/aclnnQuantMatmulV5.md (G-B formula: L99 - 107 / L204 - 210, A2 constraints: L655 - 664 / L869 - 870, dtype table: L653);
#         tests/assets/golden.py::_compute_per_tile_int8 (L323-453);
#         op_kernel/quant_batch_matmul_v4_perblock.h; tests/.../gen_data.py (L30 - 44 scale is randomly generated)
# Mainline dtype/shape specifications:
#   x1: INT8, [M,K] (transposeX1 = false, already quantized)
#   x2: INT8, [N,K] (transposeX2 = true, already quantized; logical [K,N] participates in calculation)
#   x1_scale: FLOAT32, [M, ceil(K/128)] (pergroup along K)
#   x2_scale: FLOAT32, [ceil(N/128), ceil(K/128)] (perblock; document shape: N-groups in front; golden internal transpose)
#   bias      : FLOAT32, [N]
#   out       : BFLOAT16, [M,N]   (cast RINT)
#   groupSize: [1,128,128] (encoded value 4303356032 = gsK | gsN << 16 | gsM << 32)
# Key constraints: A2 on K% of 512 == 0 (4 * 128), N% of 256 == 0; 32B alignment; non-empty.
# Alignment instructions for this golden version with the main version:
#   - Remove online amax/127/round/clamp dynamic quantization (aligned with main static contract: consume quantified x1/x2 + pre-stored scale).
#   - Group by K according to 128: INT8 block matmul(int32 accumulation, fp32 expression) * x1Scale * x2Scale accumulation + bias, cast bf16.
#   - x2 interpreted according to main transposeX2 =true ([N,K] -> [K,N] participation).
#   - Calculate equivalent mathematics using torch.float32, no physical dtype storage conversion for INT8.
# ===========================================================================================


def quant_batch_matmul_v4(
    x1: torch.Tensor,
    x2: torch.Tensor,
    x1_scale: torch.Tensor,
    x2_scale: torch.Tensor,
    bias: torch.Tensor,
    variant: str = "GB_STATIC_PERGROUP",
    transpose_x1: bool = False,
    transpose_x2: bool = True,
    group_size=(1, 128, 128),
) -> torch.Tensor:
    """Torch golden for quant_batch_matmul_v4, aligned to aclnnQuantMatmulV5 (G-B pergroup static scenario).

    Consumption of quantified INT8, x1, x2 + pre-stored FLOAT32 scale, grouped by K into 128 blocks for matmul accumulation and inverse quantization + bias, cast to bf16.
    Details of specifications can be found at the top of the module, "Specification Alignment Instructions".

    x1: [M,K], int8 (quantified); x2: [N,K], int8 (quantified, transposeX2 = true)
    x1_scale: [M,⌈K/128⌉] float32      x2_scale: [⌈N/128⌉,⌈K/128⌉] float32
    bias: [N] float32                  out: [M,N] bfloat16
    """
    if variant != "GB_STATIC_PERGROUP":
        raise ValueError("This benchmark fixes variant=GB_STATIC_PERGROUP (static G-B)")
    if transpose_x1 is not False or transpose_x2 is not True or tuple(group_size) != (1, 128, 128):
        raise ValueError("This benchmark fixes transpose_x1=False, transpose_x2=True, group_size=(1,128,128)")
    a = x1.t() if transpose_x1 else x1
    b = x2.t() if transpose_x2 else x2
    a = a.to(torch.float32)
    b = b.to(torch.float32)
    m, k = a.shape
    k2, n = b.shape
    if k != k2 or bias.shape != (n,):
        raise ValueError("shape mismatch")
    # Main G-B hard constraints (document L662 - 663): K% of 512 == 0 (4 * 128) and N% of 256 == 0.
    if k % 512 != 0 or n % 256 != 0:
        raise ValueError(f"G-B requires K%512==0 and N%256==0 (docs L662-663), got K={k} N={n}")
    gs_k = 128
    nblk_k = (k + gs_k - 1) // gs_k
    if x1_scale.shape != (m, nblk_k):
        raise ValueError(f"x1_scale expects [{m},{nblk_k}], got {list(x1_scale.shape)}")
    nblk_n = (n + 127) // 128
    if x2_scale.shape != (nblk_n, nblk_k):
        raise ValueError(f"x2_scale expects [{nblk_n},{nblk_k}] (N-group first), got {list(x2_scale.shape)}")
    # x2_scale document shape (nblk_n, nblk_k) -> transpose (aligned with main golden.py: scale also transposed when transpose_x2 =true)
    # -> (nblk_k, nblk_n) -> repeat N dimensions -> (nblk_k, N)
    x2s = x2_scale.to(torch.float32).t().repeat_interleave(128, dim=1)[:, :n]  # [nblk_k, N]
    out = torch.zeros(m, n, dtype=torch.float32, device=x1.device)
    for j in range(nblk_k):
        s = j * gs_k
        e = min((j + 1) * gs_k, k)
        a_blk = a[:, s:e]   # [M, gs_k]
        b_blk = b[s:e, :]   # [gs_k, N]
        partial = a_blk @ b_blk   # [M, N], INT8 × INT8 int32 accumulation (expressed as fp32)
        out = out + partial * x1_scale[:, j].reshape(m, 1) * x2s[j, :].reshape(1, n)
    out = out + bias.to(torch.float32).reshape(1, n)
    return out.to(torch.bfloat16)
```
