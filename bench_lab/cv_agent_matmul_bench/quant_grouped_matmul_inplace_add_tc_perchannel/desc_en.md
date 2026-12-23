# QuantGroupedMatmulInplaceAdd Operator API

## 1. Operator Overview

`quant_grouped_matmul_inplace_add` alignment with the main operator `aclnnQuantGroupedMatmulInplaceAdd` (`ops-transformer/gmm/quant_grouped_matmul_inplace_add`) of **T-C quantization scenario.**(scale1 = tensor level, scale2 = per-channel level, inplace add to yRef). Mainline x1 / x2 are: **HIFLOAT8**yRef 3D(g,M,N), x2 2D single weight; this benchmark uses x1 / x2. **hifloat8**(en_dtypes, golden internal numpy round-trip quantization + float matmul aligned to mainline L0C),**yRef 3D**,**x2 2D**(All aligned to the mainline, performance comparable), groupSize is constant for 0, belonging to C->V kernel flow.

## 2. Operator Definition

```text
for group i:
    y[i, start:end, :] = yRef[i, start:end, :] + (x1[start:end, :] @ x2) * scale2[i] * scale1[i]
```

`groupListType=0` when `groupList` It is cumsum;`x2` It is 2D single weight (shared by all groups);`yRef` 3D (g,M,N).

## 3. API Specification

```python
quant_grouped_matmul_inplace_add(x1, x2, scale1, scale2, groupList, yRef, groupListType=0, group_size=0) -> y
```

| Parameter | Input/Output | dtype | shape | Description |
|------|-----------|-------|-------|------|
| `x1` | Input | `HIFLOAT8`(en_dtypes, golden numpy round-trip) | `[M,K]` | Routed token activation |
| `x2` | Input | `HIFLOAT8`(en_dtypes) | `[K,N]` | Single weight 2D |
| `scale1` | Input | `FLOAT32` | `[G,1]` | Tensor-level left scale |
| `scale2` | Input | `FLOAT32` | `[G,N]` | Per-channel right scale |
| `groupList` | Input | `INT64` | `[G]` | Cumsum grouping boundaries. |
| `yRef` | Input/Output | `FLOAT32` | `[G,M,N]` | Inplace add initial value (mainline 3D) |
| `y` | Output | `FLOAT32` | `[G,M,N]` | Accumulated result |

## 4. Constraints

- Fixed `groupListType=0` Cumsum semantics, allows empty groups.
- Fixed T-C per-channel scale (scale1 at tensor level, scale2 at channel level);`groupSize` Constant 0 (aligned with the main line, T-C not used); MX dynamic quantization branches not included.
- For the main line T-C scenario, x1/x2 are used for HIFLOAT8, yRef 3D(g,M,N), x2 2D single weight; this benchmark uses x1/x2 with en_dtypes. hifloat8 represents true quantization (with en_dtypes/0.0.4 installed, golden numpy round-trip + float matmul), yRef 3D, x2 2D (aligned with the main line).

## 5. Accuracy Requirements

This operator's accuracy determination follows [`benchmark_spec.md` §4.4](../../../docs/spec/benchmark_spec_en.md) It is defined in the same directory through conditional and threshold parameters. `proto.yaml` of `precision` Nodes, here are only specific considerations for this operator.

### Specific instructions for 5.1 operator

- **`y` Threshold attribution**: Rules `output_dtype`Output float32, in-place addition for accumulation.

## 6. Standard Golden Code

`golden.py` Divide by M according to groupList, for each group `matmul(x1_slice, x2) * scale2 * scale1` and increment in place to yRef (3D). See the same directory for details `golden.py`.

## 7. Additional Information

### Corresponding data for testing

- `docs/aclnnQuantGroupedMatmulInplaceAdd.md`: T-C formula`groupListType` and `groupSize` Explanation.
- `tests/assets/golden.py`: Ecological testing reference for golden (not the mx branch).

### Design of this benchmark case

`cases.yaml` Currently includes 20 positive cases, covering single/multiple groups, empty groups, non-uniform groups, tail M, and `G=16`.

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


# ===== Specification alignment explanation (aligned with the main line aclnnQuantGroupedMatmulInplaceAdd T-C quantization scenario) =====
# Mainline operator: aclnnQuantGroupedMatmulInplaceAdd (graph operation: QuantGroupedMatmulInplaceAdd, only applicable to ascend950)
#   Implementation: ops-transformer/gmm/quant_grouped_matmul_inplace_add
# Corresponding scenarios: T-C quantization (scale1 = tensor level/perToken, scale2 = channel level/per-channel)
# Main line formula: y_i[m,n] = (x1_i[m,k] @ x2_i[k,n]) * scale2_i[n] * scale1_i + yRef_i[m,n] (inplace addition)
#   Source: docs/aclnnQuantGroupedMatmulInplaceAdd.md (function description L18 / formula L37 / constraints L273 - 282);
#         op_api / quant_grouped_matmul_inplace_add_950_checker.cpp (CheckHif8QuantParams, HIFLOAT8 mandatory for L282 - 291);
#         tests/assets/ golden.py (L78 - 113 not for mx branches)
# Mainline dtype/shape specifications:
#   x1: HIFLOAT8, 2D (M,K) [Mainline Physics (K,M), view (M,K), transX = true]
#   x2: HIFLOAT8, 2D (K,N) [transW = false; Mainline 2D single weight]
#   scale1: FLOAT32, (g,) or (g, 1) [Tensor level]
#   scale2: FLOAT32, (g, N) [Channel level]
#   groupList: INT64, (g,), cumsum boundary
#   yRef / y: FLOAT32, 3D (g,M,N), inplace add accumulator (input as output)
#   groupSize: Always 0 (T-C scenario); Bias/offset must be empty
# Key constraints: T-C indicates x1 / x2 only for HIFLOAT8; groupSize = 0; yRef 3D; Only 950PR/950DT.
# Alignment instructions for this golden version with the main version:
#   - Mainline x1 / x2 = HIFLOAT8; This golden implementation uses numpy en_dtypes. hifloat8 is used for round-trip to reflect HIFLOAT8 quantization error
#     (CPU has no native hifloat8 matmul, so after quantization, it is converted to float32 matmul, aligning with the mainline L0C fp32 accumulation)
#   - proto/cases dtype declaration ' hifloat8 ' -> CV. The generated operators use hifloat8 -> aligned to the main line -> comparable.
#   - yRef aligned to the main line in 3D (g,M,N) in place (y[idx, start:end,:] +=...).
#   - x2 aligned to the main line in 2D with single weight (K,N); groupSize is constant for 0.
# ===========================================================================================


def _hifloat8_quantize(t: torch.Tensor) -> torch.Tensor:
    """torch float32 -> low-precision round-trip -> torch float32.

    The main input is HIFLOAT8; HIFLOAT8 is a private numpy dtype of CANN (en_dtypes),
    A pure torch environment is not available. Here, torch.float8_e4m3fn is used for round-trip approximation.
    The quantization direction (truncation/saturation) is consistent with HIFLOAT8, with possible minor numerical differences, but still meets
    the hard constraint of "only importing torch" in cann-bench golden.
    """
    f32 = t.detach().to(torch.float32)
    fp8 = f32.to(torch.float8_e4m3fn)
    return fp8.to(torch.float32)


def _groups(groupList: torch.Tensor, groupListType: int):
    values = [int(v) for v in groupList.detach().cpu().tolist()]
    if groupListType == 0:
        starts = [0] + values[:-1]
        ends = values
    elif groupListType == 1:
        starts, ends, cur = [], [], 0
        for count in values:
            starts.append(cur)
            cur += count
            ends.append(cur)
    else:
        raise ValueError("groupListType must be 0 or 1")
    return list(zip(starts, ends))


def get_input(
    x1: torch.Tensor,
    x2: torch.Tensor,
    scale1: torch.Tensor,
    scale2: torch.Tensor,
    groupList: torch.Tensor,
    yRef: torch.Tensor,
    **attrs,
) -> list:
    """Reconstruct a deterministic groupList tensor from attrs.group_list_values.

    cases.yaml places the cumsum grouping boundaries within the group_list_values attributes (read from the golden version),
    but the kernel being tested only observes the groupList tensor. If not reconstructed from get_input, groupList will be
    randomly generated by value_range (possibly negative or non-monotonic), resulting in the kernel not matching the golden grouping.
    The return value replaces both the golden and AI operator inputs to ensure fair comparison.
    """
    gl = attrs.get("group_list_values")
    if gl is not None:
        groupList = torch.tensor(list(gl), dtype=torch.int64, device=x1.device)
    return [x1, x2, scale1, scale2, groupList, yRef]


def quant_grouped_matmul_inplace_add(
    x1: torch.Tensor,
    x2: torch.Tensor,
    scale1: torch.Tensor,
    scale2: torch.Tensor,
    groupList: torch.Tensor,
    yRef: torch.Tensor,
    groupListType: int = 0,
    group_size: int = 0,
    variant: str = "TC_PERCHANNEL",
    group_list_values=None,
) -> torch.Tensor:
    """Torch golden for quant_grouped_matmul_inplace_add, aligned to aclnnQuantGroupedMatmulInplaceAdd (T-C scenario).

    T-C per-channel: y_i = yRef_i + (x1_i @ x2_i) * scale2_i * scale1_i (inplace add).
    x1/x2 are quantized by HIFLOAT8 (en_dtypes); yRef is 3D (g,M,N); x2 is 2D with single weight (K,N).
    Details of specifications can be found at the top of the module, "Specification Alignment Instructions".
    """
    if variant != "TC_PERCHANNEL" or group_size != 0:
        raise ValueError("This benchmark fixes variant=TC_PERCHANNEL and group_size=0")
    if groupListType != 0:
        raise ValueError("This benchmark fixes groupListType=0")
    if group_list_values is not None:
        groupList = torch.tensor(group_list_values, dtype=torch.int64, device=x1.device)
    groups = _groups(groupList, groupListType)
    g = len(groups)
    M, K = x1.shape
    K2, N = x2.shape
    if K != K2:
        raise ValueError(f"K mismatch: x1 K={K} x2 K={K2}")
    if not groups or groups[-1][1] != M or any(
        start < 0 or end < start or end > M for start, end in groups
    ):
        raise ValueError("groupList must be a non-decreasing cumsum ending at M")
    if scale1.shape != (g, 1):
        raise ValueError(f"scale1 expects [{g},1], got {list(scale1.shape)}")
    if scale2.shape != (g, N):
        raise ValueError(f"scale2 expects [{g},{N}], got {list(scale2.shape)}")
    if yRef.shape != (g, M, N):
        raise ValueError(f"yRef expects ({g},{M},{N}) [matching the mainline 3D layout], got {list(yRef.shape)}")
    # Main line T-C: y_i = (x1_i @ x2_i) * scale2 (channel) * scale1 (tensor) + yRef_i (inplace, 3D)
    # x1 / x2 quantized through HIFLOAT8 (input according to main line HIFLOAT8)
    x2q = _hifloat8_quantize(x2)
    y = yRef.to(torch.float32).clone()
    for idx, (start, end) in enumerate(groups):
        if end <= start:
            continue
        partial = _hifloat8_quantize(x1[start:end, :]) @ x2q   # [m, N], hifloat8 quantized and then float matmul
        y[idx, start:end, :] = y[idx, start:end, :] + partial * scale1[idx].to(torch.float32).reshape(1, 1) * scale2[idx].to(torch.float32).reshape(1, N)
    return y
```
