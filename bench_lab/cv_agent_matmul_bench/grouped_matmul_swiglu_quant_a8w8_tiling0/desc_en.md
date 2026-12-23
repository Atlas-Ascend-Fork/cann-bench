# GroupedMatmulSwigluQuant Operator API

## 1. Operator Overview

`grouped_matmul_swiglu_quant` Fusion of grouped matmul, inverse quantization, SwiGLU, and dynamic int8 quantization. This benchmark is aligned with the source code directory `ops-transformer/gmm/grouped_matmul_swiglu_quant`, selection `A8W8_tiling_key_0` Path: AIC completes grouped int8 matmul write workspace, AIV executes `xScale/weightScale` Inverse quantization, SwiGLU, token-by-token absmax, and int8 quantization.

The selected kernel path is a single kernel C->V path. This benchmark does not cover A8W4 MSD, weight NZ, split workspace, or v2 cross-workplace scheduling paths.

## 2. Operator Definition

Set `x` shape to `[M, K]`,`weight` shape to `[E, K, N]`,`weightScale` shape to `[E, N]`,`xScale` shape to `[M]`.`N` Must be even, output `y` width to `N / 2`.

```text
start = 0
for expert i in [0, E):
    end = groupList[i]
    C = matmul(float32(x[start:end]), float32(weight[i]))
    C = C * xScale[start:end, None] * weightScale[i][None, :]
    C_act, gate = split(C, 2, dim=-1)
    S = swish(C_act) * gate
    yScale[start:end] = max(abs(S), dim=-1) / 127
    y[start:end] = round(S / yScale[:, None]).clamp(-128, 127).to(int8)
    start = end
```

where `swish(x) = x / (1 + exp(-x))`. When a certain line `max(abs(S)) == 0` At that time, the golden value remains unchanged. `yScale=0`Correspondingly, `y` line output 0.

## 3. API Specification

Benchmark abstract API:

```python
grouped_matmul_swiglu_quant(
    x, weight, weightScale, xScale, groupList,
    variant="A8W8_tiling_key_0", group_list_values=None, tiling_key=0
) -> (y, yScale)
```

Parameters:

| Parameter | Input/Output | dtype | shape | Description |
|------|-----------|-------|-------|------|
| `x` | Input | `INT8` | `[M, K]` | Routed token activation |
| `weight` | Input | `INT8` | `[E, K, N]` | Expert weight, this benchmark fixes the A8W8 and ND paths. |
| `weightScale` | Input | `FLOAT32` | `[E, N]` | per-expert per-channel weight scale |
| `xScale` | Input | `FLOAT32` | `[M]` | per-token activation scale |
| `groupList` | Input | `INT64` | `[E]` | Cumsum token boundary |
| `group_list_values` | Attributes | `list[int]` | `[E]` | Optional deterministic cumsum boundary; prefer using this value when available. |
| `y` | Output | `INT8` | `[M, N/2]` | Dynamic quantization output after SwiGLU |
| `yScale` | Output | `FLOAT32` | `[M]` | Output quantization scale for each token |

## 4. Constraints

- `variant` Fixed value `A8W8_tiling_key_0`,`tiling_key` Fixed value `0`.
- `groupList` Using cumsum semantics, it must be non-negative, monotonically non-decreasing, and the last value should be equal to `M`.
- `weight.shape[-1] == N` It must be even.
- This benchmark fixes `weightScale` is `[E, N]` The FLOAT32 per-channel scale.
- No override `bias/offset/weightAssistanceMatrix`, A8W4, weight NZ, split workspace, and cross-kernel v2 scheduling.

## 5. Accuracy Requirements

This operator's accuracy determination follows [`benchmark_spec.md` §4.4](../../../docs/spec/benchmark_spec_en.md) It is defined in the same directory through conditional and threshold parameters. `proto.yaml` of `precision` Nodes, here are only specific considerations for this operator.

### Specific instructions for 5.1 operator

- **`y` Threshold attribution**: Rules `int8_three_tier`Using default parameters (fatal = 2 / tolerance = 1 / bit_exact_ratio = 0.99).
- **`yScale` Threshold attribution**: Rules `intermediate_dtype_inherited`.`yScale` Its own dtype is FLOAT32, but its value is derived from the V-segment SwiGLU:`*int8 matmul → fp32 dequant → V-segment swish*gate → ReduceMax → / 127*`. Directly follow the FLOAT32 threshold `2^-13` Will ignore the upper limit of the V-segment intermediate accuracy.
  - **Default assumption**: NPU segment SwiGLU is used in conjunction with FP32. The corresponding thresholds are 2 and -13.`proto.yaml.precision.outputs[yScale].intermediate_dtype = float32`).
  - **Observation item**: If measured `yScale` MARE is close to 2 ^ -13, it indicates that the V segment may actually use FP16 as the intermediate value; change `intermediate_dtype` to `float16`(Threshold relaxed to 2 ^ -10).
- **Empty expert / `yScale = 0`**(Empty expert range or after SwiGLU in a certain line, amax= 0): Special handling by the smaller values of SPEC § 5; no operator-specific logic.

## 6. Standard Golden Code

`golden.py` Use PyTorch float32 to complete grouped matmul, inverse quantization, SwiGLU, and dynamic quantization:

```python
c = torch.matmul(x_i.float(), weight_i.float())
c = c * xScale_i.float().reshape(-1, 1)
c = c * weightScale_i.float().reshape(1, -1)
act, gate = c.chunk(2, dim=-1)
s = (act * torch.sigmoid(act)) * gate
scale = torch.abs(s).amax(dim=-1) / 127.0
q = torch.where(scale[:, None] > 0, s / scale[:, None], 0)
q = torch.round(q).clamp(-128, 127).to(torch.int8)
```

## 7. Additional Information

### Corresponding data for testing

- `docs/aclnnGroupedMatmulSwigluQuant.md`Describes the semantics of A8W8 formulas, groupList cumsum operations, and the dynamic quantization of SwiGLU and its output.
- `op_kernel/grouped_matmul_swiglu_quant.cpp`:`tiling_key=0` Call `GMM_CV_SPLIT_IMP(GMMSwigluCompute, ...)`.
- `op_kernel/grouped_matmul_swiglu_quant.h`: Execute on the vector side `SwiGLU`,`ReduceMax`,`quantScale=max(abs(S))/127` and int8 cast.

### Design of this benchmark case

`cases.yaml` Currently includes 20 positive cases, covering single expert, multiple experts, empty expert, single token, tail M, non-uniform group,`K=64..512`,`N=32..768`Small width output and medium scale width output. The A8W8 is fixed for all cases. `tiling_key=0`.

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


def get_input(
    x: torch.Tensor,
    weight: torch.Tensor,
    weightScale: torch.Tensor,
    xScale: torch.Tensor,
    groupList: torch.Tensor,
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
        groupList = torch.tensor(list(gl), dtype=torch.int64, device=x.device)
    return [x, weight, weightScale, xScale, groupList]


def grouped_matmul_swiglu_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    weightScale: torch.Tensor,
    xScale: torch.Tensor,
    groupList: torch.Tensor,
    variant: str = "A8W8_tiling_key_0",
    group_list_values=None,
    tiling_key: int = 0,
):
    """Torch golden for grouped_matmul_swiglu_quant A8W8 tiling_key=0."""
    if variant != "A8W8_tiling_key_0" or tiling_key != 0:
        raise ValueError("This benchmark fixes grouped_matmul_swiglu_quant A8W8 tiling_key=0")
    if x.dim() != 2:
        raise ValueError(f"x expects 2D [M,K], got {list(x.shape)}")
    if weight.dim() != 3:
        raise ValueError(f"weight expects 3D [E,K,N], got {list(weight.shape)}")

    m, k = x.shape
    expert_num, wk, n = weight.shape
    if wk != k:
        raise ValueError(f"weight K ({wk}) must match x K ({k})")
    if n % 2 != 0:
        raise ValueError("weight last dimension N must be even for SwiGLU split")
    if weightScale.shape != (expert_num, n):
        raise ValueError(f"weightScale expects shape [{expert_num}, {n}], got {list(weightScale.shape)}")
    if xScale.numel() != m:
        raise ValueError(f"xScale length ({xScale.numel()}) must match M ({m})")

    hidden = n // 2
    groups = _cumsum_group_list(groupList, m, expert_num, group_list_values)
    y = torch.zeros(m, hidden, dtype=torch.int8, device=x.device)
    y_scale = torch.zeros(m, dtype=torch.float32, device=x.device)

    start = 0
    for expert_id, end in enumerate(groups):
        if end == start:
            continue
        x_i = x[start:end].to(torch.float32)
        w_i = weight[expert_id].to(torch.float32)
        c = torch.matmul(x_i, w_i)
        c = c * xScale[start:end].to(torch.float32).reshape(-1, 1)
        c = c * weightScale[expert_id].to(torch.float32).reshape(1, n)

        act, gate = c.chunk(2, dim=-1)
        s = (act * torch.sigmoid(act)) * gate

        abs_max = torch.abs(s).amax(dim=-1)
        scale = abs_max / 127.0
        safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        normalized = s / safe_scale.reshape(-1, 1)
        normalized = torch.where(scale.reshape(-1, 1) > 0, normalized, torch.zeros_like(s))
        q = torch.round(normalized).clamp(-128, 127).to(torch.int8)
        y[start:end] = q
        y_scale[start:end] = scale
        start = end

    return y, y_scale


def _cumsum_group_list(group_list, total_m: int, group_num: int, group_list_values):
    if group_list_values is not None:
        values = torch.tensor(group_list_values, dtype=torch.int64)
    else:
        values = group_list.to(torch.int64).flatten()
    if values.numel() != group_num:
        raise ValueError(f"groupList length ({values.numel()}) must match expert count ({group_num})")
    if bool(torch.any(values < 0)):
        raise ValueError("groupList values must be non-negative")
    if bool(torch.any(values[1:] < values[:-1])):
        raise ValueError("groupList must be non-decreasing cumsum")
    if int(values[-1]) != total_m:
        raise ValueError(f"groupList last value ({int(values[-1])}) must equal M ({total_m})")
    return [int(v) for v in values.tolist()]
```
