# QuantBatchMatmulInplaceAdd Operator API

## 1. Operator Overview

`quant_batch_matmul_inplace_add` alignment with the main operator `aclnnQuantBatchMatmulInplaceAdd` (`ops-nn/matmul/quant_batch_matmul_inplace_add`) of **MX (mxFP8) static quantization + inplace add scenario**.consumption**Real fp8** of `x1/x2`(torch.float8_e4m3fn, main FLOAT8_E4M3FN) and**Pre-stored E8M0 scale**(uint8 bytes. Decoded to 2 ^(raw-127)). Process these values in blocks along the K axis, using 32 for grouping. Then perform a block matmul operation, followed by scaling and inverse quantization. The results are accumulated together. `yRef`, belongs to C->V kernel flow (no online dynamic quantization). Main line `transposeX1=true`/`transposeX2=false`The last dimension of scale = 2, only 950.

## 2. Operator Definition

Fixed `transposeX1=true`,`transposeX2=false`,`x1` Input `[K,M]`(Logic `[M,K]`),`x2` is `[K,N]`K-dimensional by `groupSize=32` Block division:

```text
y = yRef
for each K block j:
    block = x1[Kj,:] @ x2[Kj,:]             # Quantized fp8 block matmul (without rounding)
    y += block * scale1[m,j] * scale2[j,n]  # Pre-storing E8M0 scale and inverse quantization
```

`scale1`/`scale2` Pre-storing E8M0 scale (not for online calculation)

## 3. API Specification

```python
quant_batch_matmul_inplace_add(x1, x2, x1_scale, x2_scale, yRef, variant="MX_STATIC", transposeX1=True, transposeX2=False, groupSize=32) -> y
```

| Parameter | Input/Output | dtype | shape | Description |
|------|-----------|-------|-------|------|
| `x1` | Input | `FLOAT8_E4M3FN`(Actual torch.float8_e4m3fn) | `[K,M]` | Quantized left matrix (transposeX1 = true) |
| `x2` | Input | `FLOAT8_E4M3FN`(Actual torch.float8_e4m3fn) | `[K,N]` | Quantized right matrix |
| `x1_scale` | Input | `E8M0`(uint8 bytes, decoding 2 ^(raw - 127)) | `[⌈K/64⌉,M,2]` | Pre-storing the scale (document shape) |
| `x2_scale` | Input | `E8M0`(uint8 bytes, decoding 2 ^(raw - 127)) | `[⌈K/64⌉,N,2]` | Pre-storing the scale (document shape) |
| `yRef` | Input/Output | `FLOAT32` | `[M,N]` | In-place addition of initial values |
| `y` | Output | `FLOAT32` | `[M,N]` | Result after cumulative addition |

## 4. Constraints

- Fixed `variant=MX_STATIC`,`transposeX1=true`,`transposeX2=false`,`groupSize=32`.
- Input is**Pre-stored static quantized data**(FLOAT8 x1 / x2 + pre-stored E8M0 scale), no online dynamic quantization.
- Main line x1 / x2 = FLOAT8, scale = FLOAT8_E8M0 (last dimension = 2); this benchmark uses float32 for approximation (see golden.py specification header).
- K must be a multiple of 64 (E8M0 scale 3D layout is neat).

## 5. Accuracy Requirements

This operator's accuracy determination follows [`benchmark_spec.md` §4.4](../../../docs/spec/benchmark_spec_en.md) It is defined in the same directory through conditional and threshold parameters. `proto.yaml` of `precision` Nodes, here are only specific considerations for this operator.

### Specific instructions for 5.1 operator

- **`y` Threshold attribution**: Rules `output_dtype`Output float32, in-place addition for accumulation.

## 6. Standard Golden Code

`golden.py` Block matmul by K-dimensional 32, multiply with pre-stored E8M0 scale and inverse quantization, in-place accumulation to `yRef`For details, see the same directory `golden.py`.

## 7. Additional Information

### Corresponding data for testing

- `docs/aclnnQuantBatchMatmulInplaceAdd.md`: MX quantitative formula`groupSize` Encoding, in-place addition.
- `op_api/aclnn_quant_batch_matmul_inplace_add.cpp`E8M0 scale shape (L321 - 328 / L641 - 643), groupSize encoding (L207 - 232).
- `op_kernel/arch35/qbmmia_mx_*.h`: MX basic API path.
- `examples/arch35/test_aclnn_quant_batch_matmul_inplace_add_mxfp8.cpp`: MXFP8 example.

### Design of this benchmark case

`cases.yaml` Currently contains 20 positive cases, where K is a multiple of 64 (K ∈ {64, 128, 192, 256, 320, 384, 512}), covering different M/N combinations and non-zero accumulations. `yRef` Non-zero accumulation.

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


# ===== Specification alignment instructions (alignment with the main aclnnQuantBatchMatmulInplaceAdd, MX, mxFP8 static scenarios) =====
# Mainline operator: aclnnQuantBatchMatmulInplaceAdd (graph operation: QuantBatchMatmulInplaceAdd, only applicable to ascend950)
#   Implementation: ops-nn/matmul/quant_batch_matmul_inplace_add
# Corresponding scenarios: MX (mxFP8) quantization, groupSizeK = 32, in-place addition (consuming already quantized fp8 + E8M0 scale, no online quantization)
# Mainline formula:
#   gsK = 32
#   y[m,n] = yRef[m,n] + sum_{j=0}^{ceil(K/32)-1} (x1_blk[Kj,m] @ x2_blk[Kj,n]) * (scale1[m,j] * scale2[j,n])
#   (x1 / x2 already quantized with fp8, scale is pre-stored as E8M0, no online amax/round)
#   Source: docs/aclnnQuantBatchMatmulInplaceAdd.md (MX formula L22 - 28, shape table L284, example L403 - 407);
#         op_api / aclnn_quant_batch_matmul_inplace_add.cpp (L207 - 232 groupSize encoding, L321 - 328 E8M0 shape);
#         op_kernel/arch35/quant_batch_matmul_inplace_add.cpp (QBMMIA_IS_MX L29-36)
# Mainline dtype/shape specifications:
#   x1: FLOAT8_E4M3FN / E5M2, 2D (K,M) (transposeX1 = true -> logical [M,K])
#   x2        : FLOAT8_E4M3FN/E5M2, 2D (K,N)   (transposeX2=false)
#   x1_scale: FLOAT8_E8M0, 3D (ceil(K/64), M, 2) [Document shape; for each 32, K elements, 1 E8M0 scale]
#   x2_scale: FLOAT8_E8M0, 3D (ceil(K/ 64), N, 2) [Document shape]
#   yRef / y  : FLOAT32, 2D (M,N), inplace add
#   groupSize: 32 (encoded value 4295032864 = gsK = 32 | gsN = 1 << 16 | gsM = 1 << 32)
# Key constraints: transposeX1 = true && transposeX2 = false; the last dimension of E8M0 scale = 2; only available at 950PR/950DT.
# Alignment instructions for this golden version with the main version:
#   - x1 / x2 use [real torch.float8_e4m3fn] (local torch 2.9 CPU supports fp8 native matmul), no longer using float approximation.
#   - Scale uses [uint8 bytes (E8M0)], golden version decodes as 2 ^(raw - 127) (strictly 2 power, aligned with E8M0 discreteness).
#   - 3D scale document shape (ceil(K/ 64),*, 2) -> golden version internally permutes 0, 2, 1. reshape(ceil(K/ 32),*) to extract the scale logic, indexed by K-group j.
#   - Group by K and 32: partial = matmul(x1_blk_fp8, x2_blk_fp8).float(); out += partial*scale1*scale2; in-place accumulation of yRef.
# ===========================================================================================


def quant_batch_matmul_inplace_add(
    x1: torch.Tensor,
    x2: torch.Tensor,
    x1_scale: torch.Tensor,
    x2_scale: torch.Tensor,
    yRef: torch.Tensor,
    variant: str = "MX_STATIC",
    transposeX1: bool = True,
    transposeX2: bool = False,
    groupSize: int = 32,
) -> torch.Tensor:
    """Torch gold for quant_batch_matmul_inplace_add, signed to aclnnQuantBatchMatmulInplaceAdd (MX mxFP8 static).

    Consumption Real fp8 x1 / x2 + E8M0 (uint8) scale, press K 32 Group block matmul times scale indent, add yRef.
    Details of specifications can be found at the top of the module, "Specification Alignment Instructions".

    x1: [K,M] float8_e4m3fn           x2: [K,N] float8_e4m3fn
    x1_scale: [⌈K/64⌉,M,2] uint8(E8M0)   x2_scale: [⌈K/64⌉,N,2] uint8(E8M0)
    yRef: [M,N] float32              out: [M,N] float32
    """
    if variant != "MX_STATIC":
        raise ValueError("This benchmark fixes variant=MX_STATIC (static mxFP8)")
    if transposeX1 is not True or transposeX2 is not False or groupSize != 32:
        raise ValueError("This benchmark fixes transposeX1=True, transposeX2=False, groupSize=32")
    a = x1.t() if transposeX1 else x1   # [M,K] fp8
    b = x2.t() if transposeX2 else x2   # [K,N] fp8
    m, k = a.shape
    k2, n = b.shape
    if k != k2 or yRef.shape != (m, n):
        raise ValueError("shape mismatch")
    expected_scale_blocks = (k + 63) // 64
    expected_x1_scale_shape = (expected_scale_blocks, m, 2)
    expected_x2_scale_shape = (expected_scale_blocks, n, 2)
    if tuple(x1_scale.shape) != expected_x1_scale_shape or tuple(x2_scale.shape) != expected_x2_scale_shape:
        raise ValueError(
            f"E8M0 scale shapes must be {expected_x1_scale_shape}/{expected_x2_scale_shape}, "
            f"got {list(x1_scale.shape)}/{list(x2_scale.shape)}"
        )
    # E8M0 and uint8 bytes -> decoded as 2^(raw-127) (strictly 2 power)
    s1 = torch.pow(2.0, x1_scale.to(torch.float32) - 127.0)
    s2 = torch.pow(2.0, x2_scale.to(torch.float32) - 127.0)
    # 3D (ceil(K/64),*,2) -> permute(0,2,1) -> (ceil(K/64),2,*) -> reshape(ceil(K/32),*)
    ng = (k + groupSize - 1) // groupSize            # ceil(K/32) = num K-groups
    s1 = s1.permute(0, 2, 1).contiguous().reshape(ng, m)
    s2 = s2.permute(0, 2, 1).contiguous().reshape(ng, n)
    out = yRef.to(torch.float32).clone()
    for j in range(ng):
        s = j * groupSize
        e = min((j + 1) * groupSize, k)
        a_blk = a[:, s:e]   # fp8 [M, 32]
        b_blk = b[s:e, :]   # fp8 [32, N]
        partial = a_blk.to(torch.float32) @ b_blk.to(torch.float32)   # fp8 -> float matmul(accumulated fp32, to avoid saturation of fp8 native, aligned with main line L0C fp32 accumulation)
        out = out + partial * s1[j].reshape(m, 1) * s2[j].reshape(1, n)
    return out
```
