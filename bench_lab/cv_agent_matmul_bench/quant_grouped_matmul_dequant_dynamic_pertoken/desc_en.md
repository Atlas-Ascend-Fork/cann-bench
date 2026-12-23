# QuantGroupedMatmulDequant Operator API

## 1. Operator Overview

`quant_grouped_matmul_dequant` alignment with the main operator `aclnnQuantGroupedMatmulDequant` (`ops-transformer/gmm/quant_grouped_matmul_dequant`) of **Formula 4.1 + dynamic per-token quantization scenario**.V side for floating point `x` Dynamic calculation per token `xScale` Quantization is performed on the C side, executing grouped INT8 matmul operations. On the V side, it is done in accordance with internal procedures. `weightScale` Inverse quantization belongs to the V->C->V kernel flow. This is the main line. `xScale` Inverse quantization, belongs to V->C->V kernel flow. Mainline `transposeWeight` It is mandatory to set true and x to FLOAT16 only (aligned with the main line).`out` = x dtype;`bias` Document formula L47 includes (prefix "scale"), document L166 current implementation requires null, case without bias, golden retained for calculation.

## 2. Operator Definition

```text
xScale = row_max(abs(x)) / 127
x_quantized = round(x / xScale)        # Truncated to [-128,127].
for group i:
    out[start:end] = (x_quantized[start:end] @ weight[i]) * weightScale[i] * xScale[start:end]
```

`bias` In document formula L47, prefix "scale" before scaling`out=(xq@w+bias)*scale`); The current implementation of document L166 requires bias = null. Therefore, the case does not include bias, while the golden case retains the bias calculation logic (default is None).

## 3. API Specification

```python
quant_grouped_matmul_dequant(x, quantized_weight, weightScale, groupList, quant_mode="pertoken", xScaleOptional=None) -> out
```

| Parameter | Input/Output | dtype | shape | Description |
|------|-----------|-------|-------|------|
| `x` | Input | `FLOAT16/BFLOAT16` | `[M,K]` | Unquantized activation (only applicable to FLOAT16 in the main line). |
| `quantized_weight` | Input | `INT8` | `[G,N,K]` | Quantized weights (transposeWeight = true). |
| `weightScale` | Input | `FLOAT32` | `[G,N]` | Channel-specific weight scaling. |
| `groupList` | Input | `INT64` | `[G]` | Cumsum grouping boundaries. |
| `out` | Output | `= x dtype` | `[M,N]` | Inverse quantization output. |

## 4. Constraints

- Fixed `quant_mode=pertoken`,`xScaleOptional=None`,`transposeWeight=true`(Align with the main line, weight is calculated as...) `[G,N,K]` (Explanation),`groupListType=0`.
- `bias`: Document formula L47 includes (preceding scale); Document L166 currently requires null implementation, with case not including bias; golden retains the bias calculation logic (bias = None, added according to the formula if provided).
- `groupList` Allow empty group, the last value is equal to `M`.
- The main line N and K must be integer multiples of 16; the main line x is only allowed to be of FLOAT16. This benchmark retains fp16/bf16 for coverage, with out = x dtype.
- `smoothScale` and `weightScale=INT64 + xScale=FP16 + pertensor` Static paths are not included in this directory.

## 5. Accuracy Requirements

This operator's accuracy determination follows [`benchmark_spec.md` §4.4](../../../docs/spec/benchmark_spec_en.md) It is defined in the same directory through conditional and threshold parameters. `proto.yaml` of `precision` Nodes, here are only specific considerations for this operator.

### Specific instructions for 5.1 operator

- **`out` Threshold attribution**: Rules `input_dtype_inherited`Inputs are FP16/BF16. The inverse quantization error of the output is affected by dynamic quantization round-trip.

## 6. Standard Golden Code

`golden.py` Internal calculations are performed per-token. `xScale`Then, INT8 matmul and inverse quantization operations are performed on each group (without bias). See the same directory for details. `golden.py`.

## 7. Additional Information

### Corresponding data for testing

- `docs/aclnnQuantGroupedMatmulDequant.md`: Dynamic per-token quantization,`xScaleOptional` Formula 4.1 when empty.
- `op_kernel/quant_grouped_matmul_dequant_normal.h`: Ordinary grouped dequantization path.

### Design of this benchmark case

`cases.yaml` Currently contains 20 positive cases, covering multiple groups, empty groups, non-uniform groups, BF16/FP16, and different K/N.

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


# ===== Specification alignment explanation (alignment with main line aclnnQuantGroupedMatmulDequant, formula 4.1 + dynamic pertoken scenario) =====
# Mainline operator: aclnnQuantGroupedMatmulDequant (non-WeightNZ variant)
#   Implementation: ops-transformer/gmm/quant_grouped_matmul_dequant
# Corresponding scenarios: Formula 4.1 (weightScale = FLOAT32) + xQuantMode = pertoken + xScaleOptional = null (dynamic quantization)
# Mainline formula:
#   xScale[m]   = rowmax(|x[m,:]|) / 127
#   xq[m,:] = round_half_to_even (x / xScale), truncated to [-128,127]
#   out[m,n] = (xq[start:end] @ weight[i] + bias) * weightScale[i,n] * xScale[m] (bias added before scale, document L47)
#   Source: docs/aclnnQuantGroupedMatmulDequant.md (formula 2/3/4.1);
#         op_host/quant_grouped_matmul_dequant_tiling.cpp (L138 - 141 does not support bias, L143 - 150 dynamically enforce pertoken, L901 transposeWeight only support true);
#         op_api/aclnn_quant_grouped_matmul_dequant.cpp (L80-83, L191-193);
#         op_kernel/quant_grouped_matmul_dequant_phase_x.h / phase_mm.h
# Mainline dtype/shape specifications:
#   x: FLOAT16, 2D (M,K) [Mainline only supports FLOAT16]
#   quantized_weight: INT8, 3D (G,N,K) [transposeWeight forces true]
#   weightScale: FLOAT32, 2D (G,N)
#   groupList: INT64, 1D (G,), cumsum boundary (final value=M)
#   bias: The document formula for L47 includes (pre-added before scale); the current implementation in the document L166 requires null; case without bias; golden remains for calculation
#   xScaleOptional: In this scenario, nullptr (dynamic quantization, forced pertoken)
#   out      : FLOAT16(= x dtype), 2D (M,N)
# Key constraints: N, K are integer multiples of 16; transposeWeight = true; bias/xOffset must be empty; main line only 310P.
# Alignment instructions for this golden version with the main version:
#   - Bias: The document formula for L47 includes (pre-added before scale); the current implementation in the document L166 requires null; case without bias (bias= None);
#     Golden retains the calculation logic for bias (if there is bias) and aligns it with the formula. This will be implemented in the future.
#   - transposeWeight is fixed as true: Weight input is interpreted according to [G,N,K], and internally transposed to use [G,K,N].
#   - Out cast to x.dtype (alignment with main line out = x dtype; main line x is only FLOAT16, this benchmark retains fp16/bf16 for coverage).
#   - Dynamic per-token quantization is retained (present in the main line): amax/127 + round_half_to_even + truncated [-128,127] (aligned with INT8's signed range).
#   - clamp_min (eps) prevents division by 0 in cases where there is no main line (noted); row reduction uses fp32 (better than the main line fp16, noted).
#   - Calculations use torch.float32 to express equivalent mathematics, without physical conversion of hardware dtype.
# ===========================================================================================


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
    x: torch.Tensor,
    quantized_weight: torch.Tensor,
    weightScale: torch.Tensor,
    groupList: torch.Tensor,
    **attrs,
) -> list:
    """Reconstruct a deterministic groupList tensor from attrs.group_list_values.

    cases.yaml places the cumsum grouping boundaries within the group_list_values attributes (read from the golden version),
    but the kernel being tested only observes the groupList tensor. If not reconstructed from get_input, groupList will be
    randomly generated by value_range (possibly negative or non-monotonic), resulting in the kernel not matching the golden grouping.
    The return value replaces both the golden and AI operator inputs to ensure fair comparison.
    Bias is not included in the proto inputs (case fixed, bias = None), therefore not involved in get_input.
    """
    gl = attrs.get("group_list_values")
    if gl is not None:
        groupList = torch.tensor(list(gl), dtype=torch.int64, device=x.device)
    return [x, quantized_weight, weightScale, groupList]


def quant_grouped_matmul_dequant(
    x: torch.Tensor,
    quantized_weight: torch.Tensor,
    weightScale: torch.Tensor,
    groupList: torch.Tensor,
    bias: torch.Tensor = None,
    quant_mode: str = "pertoken",
    xScaleOptional=None,
    transposeWeight: bool = True,
    groupListType: int = 0,
    group_list_values=None,
) -> torch.Tensor:
    """Torch golden for quant_grouped_matmul_dequant, aligned to aclnnQuantGroupedMatmulDequant (formula 4.1 + dynamic pertoken).

    Dynamic per-token quantization -> INT8 grouped matmul -> weightScale * xScale inverse quantization (bias constant 0), output = x dtype.
    Details of specifications can be found at the top of the module, "Specification Alignment Instructions".
    """
    if quant_mode != "pertoken" or xScaleOptional is not None:
        raise ValueError("This benchmark fixes dynamic per-token path with xScaleOptional=None")
    if transposeWeight is not True or groupListType != 0:
        raise ValueError("This benchmark fixes transposeWeight=True and groupListType=0")
    if group_list_values is not None:
        groupList = torch.tensor(group_list_values, dtype=torch.int64, device=x.device)
    # transposeWeight is fixed as true (aligned with the main line): Weight input [G,N,K] -> internally [G,K,N].
    if transposeWeight:
        quantized_weight = quantized_weight.transpose(-2, -1)
    groups = _groups(groupList, groupListType)
    g, k, n = quantized_weight.shape
    if len(groups) != g or x.shape[1] != k:
        raise ValueError("shape mismatch")
    if not groups or groups[-1][1] != x.shape[0] or any(
        start < 0 or end < start or end > x.shape[0] for start, end in groups
    ):
        raise ValueError("groupList must be a non-decreasing cumsum ending at M")
    if weightScale.shape != (g, n):
        raise ValueError(f"weightScale expects [{g},{n}], got {list(weightScale.shape)}")
    if bias is not None and bias.shape != (g, n):
        raise ValueError(f"bias expects [{g},{n}] when provided, got {list(bias.shape)}")
    # Mainline hard constraints (Document L347 / L289): The N and K of weights must be integer multiples of 16.
    if n % 16 != 0 or k % 16 != 0:
        raise ValueError(f"N,K must align to 16 (docs L347/L289), got N={n} K={k}")
    eps = torch.finfo(torch.float32).tiny
    # Dynamic per-token quantization (Available in the mainline): amax/ 127, round_half_to_even, truncated [-128,127].
    x_scale = x.to(torch.float32).abs().amax(dim=1).clamp_min(eps) / 127.0
    xq = torch.round(x.to(torch.float32) / x_scale.reshape(-1, 1)).clamp(-128, 127)
    out = torch.zeros(x.shape[0], n, dtype=torch.float32, device=x.device)
    for idx, (start, end) in enumerate(groups):
        if end <= start:
            continue
        # Formula for 4.1: out = (xq@weight + bias) * weightScale * xScale.
        # The Document L47 formula includes bias (preceding the scale); the current implementation in the Document L166 requires bias = null; cases without bias.
        # Golden retains the calculation logic for bias (if there is bias) and aligns it with the formula. This will be implemented in the future.
        acc = xq[start:end, :] @ quantized_weight[idx].to(torch.float32)
        if bias is not None:
            acc = acc + bias[idx].to(torch.float32).reshape(1, n)
        out[start:end, :] = acc * weightScale[idx].to(torch.float32).reshape(1, n) * x_scale[start:end].reshape(-1, 1)
    # out dtype = x dtype (aligned to mainline out = x dtype).
    return out.to(x.dtype)
```
