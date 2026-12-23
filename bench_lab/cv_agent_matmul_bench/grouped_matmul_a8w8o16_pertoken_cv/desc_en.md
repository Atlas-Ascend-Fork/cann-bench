# GroupedMatmul, A8W8O16 per-token/per-channel operator description

## 1. Operator Overview

GroupedMatmul is a grouped matrix multiplication operator for inference in the large language model MoE. The input tokens are arranged in a continuous sequence according to the expert. The operator `groupList` Divide the token intervals of each expert, perform matrix multiplication using the corresponding INT8 weights, then complete the inverse quantization for per-channel and per-token, and output BF16.

**Main Use Cases**:

- MoE routed token's expert grouped matmul
- INT8 activation and INT8 expert weights A8W8 inference
- Dynamic dequantization of per-token activation scale and per-channel weight scale

**Operator Characteristics**:

- Difficulty level: L4 (Grouped Contraction + Dequantization)
- Input: INT8 `x/weight`, BF16 per-channel `scale`, FP32 `perTokenScale`
- Calculation: Grouped INT8 matrix multiplication, INT32 accumulation, FP32 dequantization
- Output: BF16 `[M,N]`
- Data flow: CUBE calculates INT8 x INT8 -> INT32, and VECTOR performs inverse quantization, per-token scaling, and BF16 Cast.

This benchmark is fixed-aligned with Atlas A3. `aclnnGroupedMatmulV5` The following paths are used:

```text
aclnnGroupedMatmulV5
  -> A8W8O16
  -> x per-token scale [M]
  -> weight per-channel scale [E,N]
  -> groupType=0, groupListType=0, splitItem=3
  -> GMM_QUANT_BF16
  -> GMM_CV_SPLIT_IMP(GMMQuantMixCoreCompute, GMMProcess, ...)
```

This path is in use `ops-transformer/gmm/grouped_matmul/op_kernel` The following A3 C->V implementation is not used `arch35` The RegBase/MicroAPI kernels do not overwrite the A8W8O8, A8W8O32, A4W4, A8W4, A16W8, weight NZ, transpose weight, bias, offset, activation, or dynamic output quantization paths.

## 2. Operator Definition

### Formula

Let:

- `x` The shape be `[M,K]`;
- `weight` The shape be `[E,K,N]`;
- `scale` The shape be `[E,N]`;
- `perTokenScale` The shape be `[M]`;
- `groupList` The length be `E` The cumsum expert boundaries be.

Let $g_{-1}=0$,$g_i=groupList[i]$. Chapter 1 $i$ The input range for each expert is:

$$
X_i=x[g_{i-1}:g_i,:]
$$

The matrix multiplication result of the $i$ The matrix multiplication of one expert results in:

$$
Z_i=X_i \mathbin{@} weight[i,:,:]
$$

Yes $Z_i$ Each element, applying the scale of the corresponding output channel and the scale of the corresponding token:

$$
y[g_{i-1}+r,n]
=
\left(
\sum_{k=0}^{K-1}
x[g_{i-1}+r,k]
\times
weight[i,k,n]
\right)
\times
scale[i,n]
\times
perTokenScale[g_{i-1}+r]
$$

where $0 \le r < g_i-g_{i-1}$,$0 \le n < N$.

### Procedure

1. By cumsum `groupList` Divide `x` the M-axis into E continuous expert intervals.
2. For each non-empty expert interval, multiply the token by the weight of that expert.
3. Multiply each output channel of the matrix multiplication result by the corresponding per-channel scale.
4. Multiply each row of the result by the per-token scale of the corresponding token.
5. Write the results of each expert into the output according to the original intervals.

Adjacent values `groupList` can be equal, indicating that the corresponding expert is empty. Empty experts do not perform matmul, nor do they change the row intervals of other experts. This benchmark is fixed, `groupList[-1] == M`therefore the output `[0,M)` consists of each row written by only one non-empty expert interval.

## 3. API Specification

### Prototype

The generated operator only needs to implement the fixed single path of this benchmark. The logical API is:

```python
cann_bench.grouped_matmul(
    Tensor x,
    Tensor weight,
    Tensor scale,
    Tensor groupList,
    Tensor perTokenScale,
) -> Tensor y
```

AscendC is designed to directly receive the aforementioned 5 tensors and output one tensor as a result. This benchmark has fixed the input-output of a single tensor, M-axis cumsum grouping, ND non-transposed weights, no bias, no offset, no activation, and no tuning input. No general implementation is required. `aclnnGroupedMatmulV5` The TensorList distribution should not add runtime parameters or branches to these fixed semantics.

### Input Parameters

| Parameter | Type | Shape | dtype | Description |
|---|---|---|---|---|
| `x` | Tensor (required) | `[M,K]` | int8 | The routed tokens are arranged continuously according to the expert. |
| `weight` | Tensor (required) | `[E,K,N]` | int8 | Group E of ND expert weights; this benchmark fixes the non-transposition. |
| `scale` | Tensor (required) | `[E,N]` | bfloat16 | Each expert and each output channel have a dequantization factor. |
| `groupList` | Tensor (required) | `[E]` | int64 | Cumsum expert grouping boundaries. |
| `perTokenScale` | Tensor (required) | `[M]` | float32 | Each token has an activation dequantization factor. |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `y` | `[M,N]` | BFLOAT16 | Dequantized results of grouped matmul operations. |

### Data type combination

| `x` | `weight` | `scale` | `groupList` | `perTokenScale` | `y` | Quantization mode |
|---|---|---|---|---|---|---|
| INT8 | INT8 | BFLOAT16 | INT64 | FLOAT32 | BFLOAT16 | activation per-token / weight per-channel |

### Constraints

- `M >= 1`,`K >= 1`,`N >= 1`, And `1 <= E <= 1024`.
- `x.shape == [M,K]`.
- `weight.shape == [E,K,N]`are not transposed.
- `scale.shape == [E,N]`Fixed as per-channel BF16 scale.
- `groupList.shape == [E]`the dtype must be INT64.
- `perTokenScale.shape == [M]`the dtype must be FLOAT32.
- `y.shape == [M,N]`The dtype is fixed to BFLOAT16.
- `groupList` Must be non-negative, monotonically decreasing; this benchmark fixes the last value to be equal to M.
- Adjacent cumsum boundaries can be equal, indicating an empty expert.
- Requirements for non-transposed ND scenarios. `K < 65536`,`N < 65536`.
- `x/weight/y` All scenarios involve a single tensor, not covering multiple TensorList inputs or outputs.
- This benchmark fixes no bias, no offset, no activation, and no dynamic output quantization.

### Supported Scope

`cases.yaml` and `cases.csv` There are 20 positive cases and BF16 negative cases in total:

| Dimension / Parameter | Cases coverage | Remarks |
|---|---:|---|
| `M` | 1~96 | Covers single tokens, regular batch sizes, tail M. |
| `K` | 64~1025 | Covers alignment K.`K=257` and `K=1025` Tail blocks. |
| `N` | 32~1024 | Covers narrow output, regular output, and wide output. |
| `E` | 1, 2, 3, 4, 5, 6, 7, 8, 16 | Covers single expert to multiple experts. |
| `groupList` | Balanced, unbalanced, empty experts. | Includes empty first experts, empty intermediate experts, and multiple empty experts. |
| Input range. | `[-2,2]` | Controls the scale of INT32 accumulation results. |

The maximum case is. `M=96, K=1024, N=1024, E=4`A single case approximately contains 1.01 billion multiply-additions.`case11` Reserved for `M=1, K=64, N=32` the smallest smoke case;`case3` and `case16` Using separately `K/N=257/191` and `1025/511` to cover non-aligned tail blocks.

## 4. Accuracy Requirements

Use [CANN Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md)

### Floating-point output `y`

For BF16 `y` Statistical average relative error for MERE and maximum relative error for MARE:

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

`y` The API dtype is fixed to BFLOAT16, and the accuracy threshold is determined based on the output dtype:

| Output | Determine the dtype | Threshold | Pass condition |
|---|---|---:|---|
| `y` | BFLOAT16 | `2^-7` | `MERE < 2^-7` And `MARE < 10 * 2^-7` |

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

import torch


def get_input(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    groupList: torch.Tensor,
    perTokenScale: torch.Tensor,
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
        values = [int(value) for value in gl]
        if len(values) != groupList.numel():
            raise ValueError(
                f"group_list_values length ({len(values)}) must match "
                f"groupList length ({groupList.numel()})"
            )
        if not values or values[0] < 0:
            raise ValueError("group_list_values must be a non-empty non-negative cumsum")
        if any(values[index] < values[index - 1] for index in range(1, len(values))):
            raise ValueError("group_list_values must be non-decreasing cumsum")
        if values[-1] != x.shape[0]:
            raise ValueError(
                f"group_list_values last value ({values[-1]}) must equal M ({x.shape[0]})"
            )
        groupList = torch.tensor(values, dtype=torch.int64, device=x.device)
    return [x, weight, scale, groupList, perTokenScale]


# Atlas A3: grouped_matmul.cpp A8W8O16 -> GMM_CV_SPLIT_IMP(GMMQuantMixCoreCompute, GMMProcess).
def grouped_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    groupList: torch.Tensor,
    perTokenScale: torch.Tensor,
) -> torch.Tensor:
    """Execute the Atlas A3 aclnnGroupedMatmulV5 with A8W8O16 per-token grouped matmul.

    Official kernel path alignment:
        op_kernel/grouped_matmul.cpp
          -> GMM_QUANT_BF16
          -> GMM_CV_SPLIT_IMP(GMMQuantMixCoreCompute, GMMProcess, ...)

    Computational semantics:
        groupList uses cumsum boundaries to divide the M-axis of x among E experts.
        For each non-empty expert interval [start, end):
            accumulator = x[start:end].int32 @ weight[expert].int32
            dequantized = accumulator.float32 * scale[expert].float32
            output = dequantized * perTokenScale[start:end].float32
        Finally, convert the intermediate results of FP32 to BF16.

        This sequence corresponds to the INT32 Cube accumulation in GMMQuantMixCoreCompute,
        AscendDequant, per-token FP32 Mul, and final Cast. This benchmark is fixed
        without bias, without offset, actType = 0, without activation or dynamic output quantization.

    Input:
        x:
            The routed token has shape [M, K] and dtype torch.int8.
        weight:
            The ND expert weights have shape [E, K, N] and dtype torch.int8;
            This benchmark does not flip the matrix.
        scale:
            Per-expert tensor of shape [E, N] and dtype torch.bfloat16
            per-channel counterquantitative factor.
        groupList:
            Shape is [E], dtype is torch.int64 non-reducing
            cumsum boundary. The official operator allows the last value to be less than or equal to M; this benchmark
            is fixed at M to ensure that each row of the output is defined.
            Adjacent values can be equal, indicating that the corresponding expert is empty.
        perTokenScale:
            The per-token factor has shape [M] and dtype torch.float32.

    Fixed scenario:
        This function directly outputs a single Tensor, with M-axis grouping, cumsum on groupList, and
        no activation semantics, thus it no longer exposes the ACLNN attribute that is solely responsible for routing.

    Output:
        The shape is [M, N], and the dtype is torch.bfloat16.

    Typical case:
        - Regular case: x = [16,128], weight = [2,128,64], groupList = [8,16].
        - K/N tail：x=[18,1025]，weight=[4,1025,511]，
          groupList=[4,9,13,18]。

    The complete test set can be found in the same directory as cases.yaml and cases.csv.
    """
    m = x.shape[0]
    n = weight.shape[2]
    groups = [int(v) for v in groupList.detach().to(device="cpu").reshape(-1).tolist()]
    if len(groups) != weight.shape[0]:
        raise ValueError(
            f"groupList length ({len(groups)}) must match expert count ({weight.shape[0]})"
        )
    if not groups or groups[0] < 0:
        raise ValueError("groupList must be a non-empty non-negative cumsum")
    if any(groups[index] < groups[index - 1] for index in range(1, len(groups))):
        raise ValueError("groupList must be non-decreasing cumsum")
    if groups[-1] != m:
        raise ValueError(f"groupList last value ({groups[-1]}) must equal M ({m})")

    out = torch.zeros(m, n, dtype=torch.float32, device=x.device)

    start = 0
    for expert_id, end in enumerate(groups):
        if end > start:
            accumulator = torch.matmul(
                x[start:end].to(torch.int32),
                weight[expert_id].to(torch.int32),
            )
            dequantized = accumulator.to(torch.float32) * scale[expert_id]
            out[start:end] = dequantized * perTokenScale[start:end, None]
        start = end

    return out.to(torch.bfloat16)
```

`group_list_values` Only used for making the benchmark runner `groupList` Inject a specified cumsum value, not input for the AscendC kernel; this parameter is `None` When, Golden directly reads `groupList` Tensor.

Golden retains the dtype conversion required for operator computation: converting INT8 input to INT32 for hardware accumulation, converting the accumulation result to FP32, then multiplying by per-channel and per-token scales, and finally converting to BF16.

The above order cannot be changed to merging two scales first and then multiplying by the INT32 accumulation result; although the real number formulas are equivalent, changes in the FP32 multiplication order may result in different rounding results.

## 6. Additional Information

### Golden call example

```python
import torch

from golden import grouped_matmul

M, K, N, E = 16, 128, 64, 2
groups = [8, 16]

x = torch.randint(-2, 3, (M, K), dtype=torch.int8)
weight = torch.randint(-2, 3, (E, K, N), dtype=torch.int8)
scale = torch.rand((E, N), dtype=torch.bfloat16)
group_list = torch.tensor(groups, dtype=torch.int64)
per_token_scale = torch.rand((M,), dtype=torch.float32)

y = grouped_matmul(
    x,
    weight,
    scale,
    group_list,
    per_token_scale,
    group_list_values=groups,
)

assert y.shape == (M, N)
assert y.dtype == torch.bfloat16
```

### Case Design

`cases.csv` The 20 cases are divided into the following categories:

- Basic and boundary: single token, single expert, few experts, and multiple experts.
- Group distribution: balanced, unbalanced, first expert empty, intermediate expert empty, multiple experts empty.
- Alignment coverage: common 128 / 256 / 512 alignment K/N, as well as 257 / 191, 1025 / 511 non-aligned tail blocks.
- Scale coverage: retaining small smoke cases, while expanding the maximum scale to `M96 x K1024 x N1024`.
- Dimension expansion: maintaining the semantics of M, E, and groupList, only expanding K/N.

### Implementation of alignment basis

- **aclnnGroupedMatmulV5.md**: A3 / A2, A8W8 dtype combination, dynamic K-C scale, groupType and groupList constraints
- **aclnn_grouped_matmul_v5.h**:`aclnnGroupedMatmulV5` ACLNN parameter prototype
- **grouped_matmul.cpp**: Of A8W8O16 `GMM_QUANT_BF16` and `GMM_CV_SPLIT_IMP` Distribution
- **grouped_matmul_quant_mixcore.h**:`AscendDequant`, per-token FP32 `Mul` and final BF16 `Cast`
- **grouped_matmul_tiling.cpp**: Static tiling, AIV/AIC ratio, Host routing conditions for fixed-axis and pretiling
- **executor_aclnnGroupedMatmulV5_A8W8O16.py**: Official PyTorch reference's INT32 matmul and FP32 inverse quantization order
