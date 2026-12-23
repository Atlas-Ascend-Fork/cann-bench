# GroupedMatmulFinalizeRouting WeightNzV2 A8W8 per-token/per-channel operator description

## 1. Operator Overview

GroupedMatmulFinalizeRouting is a fusion operator designed for inference by the large language model MoE. It groups quantized tokens arranged by experts, performs matrix multiplication and inverse quantization, then aggregates the expert results based on routing weights and target row numbers. Additionally, it incorporates the shared expert output into the final result.

**Main Use Cases**:

- MoE expert, INT8 weight, and INT8 activated grouped matmul
- Per-token activation of anti-quantization and per-channel weight anti-quantization
- Finalize routing and scatter-add for Top-K expert results
- Fusion of shared expert output with routed expert output

**Operator Characteristics**:

- Difficulty level: L4 (Grouped Contraction + Dequantization + Indexed Reduction)
- Input: INT8 activation, INT8 expert weights, FP32 scale, BF16 sharedInput
- Calculation: Grouped matrix multiplication, FP32 inverse quantization, weighted logit, and rowIndex aggregation
- Output: FP32 `[output_bs,7168]`
- **Mandatory constraints—weight layout: Real operator API `x2` Must use FRACTAL_NZ; used in Golden and cases `[E,2048,7168]` Only represents equivalent logical matrices**

This benchmark fixes the following paths for Atlas A2/A3:

```text
aclnnGroupedMatmulFinalizeRoutingWeightNzV2
  -> A8W8
  -> per-token scale [M]
  -> per-channel scale [E,7168]
  -> rowIndex INT64
  -> groupListType=0
  -> GMMFR_A8W8_IMPL(int64_t, float, true, false)
```

Do not cover A8W4, MX quantization, BF16 scale, INT32, rowIndex, no sharedInput,`groupListType=1` or other platform paths.

> **Important Notice**
>
> - **The only AscendC implementation meets the objectives.**:`grouped_matmul_finalize_routing`The implementation is based on the input, output, and mathematical semantics of the function.
> - **Preparation of Benchmark Input**: The runner writes according to the case metadata before calling Golden. `groupList` and `rowIndex` Set the deterministic running mode; these metadata are not parameters of the Golden or AscendC operator.
> - **Forced Constraints**: Before calling the AscendC operator, it is necessary to `x2` to FRACTAL_NZ.

## 2. Operator Definition

### Formula

`x1` The M rows have been arranged in a continuous sequence by experts.`groupListType=0` When,`groupList[i]` This is the end position of the cumulative end of the i-th expert's corresponding interval:

$$
[start_i,end_i)
=
\begin{cases}
[0,groupList[0]), & i=0 \\
[groupList[i-1],groupList[i]), & i>0
\end{cases}
$$

The i-th expert performs matrix multiplication with INT8 and accumulates using INT32:

$$
acc_i
=
\operatorname{MatMul}_{INT32}
\left(
x1[start_i:end_i,:],
x2[i,:,:]
\right)
$$

Use the expert's per-channel scale, the per-token scale for each routing record, and the upstream logit to obtain the routing result:

$$
routed[t,n]
=
\operatorname{FP32}(acc[t,n])
\cdot scale[expert(t),n]
\cdot pertokenScaleOptional[t]
\cdot logit[t]
$$

The shared expert branch only writes `[sharedInputOffset, sharedInputOffset+L)`:

$$
shared[b,n]
=
\begin{cases}
\operatorname{FP32}(sharedInput[b-sharedInputOffset,n])
\cdot sharedInputWeight, & sharedInputOffset \le b < sharedInputOffset+L \\
0, & \text{otherwise}
\end{cases}
$$

The final output is executed according to `rowIndex` Perform scatter-add:

$$
out[b,n]
=
shared[b,n]
+
\sum_{t:rowIndex[t]=b} routed[t,n]
$$

### Procedure

1. Divide according to cumsum `groupList` Divide `x1` into E expert intervals, where repeated boundaries represent empty experts.
2. Each expert calculates `INT8 x INT8 -> INT32` grouped matmul.
3. Using `[E,7168]` of `scale` Complete per-channel dequantization.
4. Using `[M]` of `pertokenScaleOptional` and `logit` Complete scaling for each routing record; the operator does not `logit` perform softmax or normalization.
5. Transfer BF16 `sharedInput` to the FP32 aggregation path and multiply `sharedInputWeight`.
6. Read each item `rowIndex[t]`, `routed[t,:]` Add to the corresponding output line.

`sharedInputOffset` Only determines the placement range of sharedInput.**must not be added to rowIndex**.
`M` Does not need to be divisible by. `output_bs` The number of occurrences in each output line can also be different. `rowIndex` The number of occurrences in each output line can also be different.

## 3. API Specification

### Operator Golden prototype

```text
grouped_matmul_finalize_routing(
    Tensor x1,
    Tensor x2,
    Tensor scale,
    Tensor pertokenScaleOptional,
    Tensor groupList,
    Tensor sharedInput,
    Tensor logit,
    Tensor rowIndex,
    int output_bs,
    float sharedInputWeight=1.0,
    int sharedInputOffset=0,
) -> Tensor out
```

`grouped_matmul_finalize_routing` Also the only Golden entry and AscendC implementation target.`groupListType=0` It is a fixed condition for this path, not a variable parameter for Golden or case.

### Tensor input

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `x1` | `[M,2048]` | INT8 | Activated according to the expert-continuous routing |
| `x2` | `[E,2048,7168]` | INT8 | Logical matrix used by Golden/cases; must be converted to FRACTAL_NZ when the real operator is called |
| `scale` | `[E,7168]` | FLOAT32 | One inverse quantization factor for each expert, each output channel |
| `pertokenScaleOptional` | `[M]` | FLOAT32 | One activation inverse quantization factor for each routing record |
| `groupList` | `[E]` | INT64 | Cumsum expert group boundary |
| `sharedInput` | `[L,7168]` | BFLOAT16 | Shared expert output |
| `logit` | `[M]` | FLOAT32 | Pre-calculated routing weights from upstream |
| `rowIndex` | `[M]` | INT64 | Scatter-add target line for each routing record in out |

### `x2` Forced constraints of FRACTAL_NZ

`cases.yaml`,`cases.csv` And Golden use a logical shape of `[E,K,N]` of ND `x2`The purpose is to directly express the matrix multiplication semantics. This logic does not change the true API contract of WeightNzV2:`x1` Maintain ND,`x2` Must be passed in the operator in FRACTAL_NZ format.

**The generated AscendC operator and its PyTorch call adaptation layer must meet the following constraints:**

1. First, place the logical INT8 `x2` into NPU.
2. Call `torch_npu.npu_format_cast(x2_npu, 29)` Convert to FRACTAL_NZ, where the format number `29` Corresponding to `ACL_FORMAT_FRACTAL_NZ`.
3. Pass the transformed `x2_nz` to the AscendC operator; the weights read by the Kernel must be stored in the FRACTAL_NZ.
4. It is prohibited to pass the ND `x2` directly along this path, and it is also prohibited to interpret the memory of ND in the Kernel according to the NZ layout.
5. `reshape`,`view`,`transpose` or `contiguous` Format conversion cannot be replaced.

The call to the adaptation layer by PyTorch should include a cast equivalent to the following code:

```python
import torch_npu

x1_npu = x1.to("npu")  # x1 maintains the ND layout.
x2_npu = x2.to("npu")
x2_nz = torch_npu.npu_format_cast(x2_npu, 29)
out = custom_op(x1_npu, x2_nz, ...)
```

`torch_npu.npu_format_cast` It belongs to the Host/Python input preparation layer; the AscendC Kernel receives `x2` which is already in the FRACTAL_NZ format. Golden does not perform this physical layout conversion because the layout change does not affect the logical values. Performance timing only covers `grouped_matmul_finalize_routing`Do not include the weight format conversion in the Kernel time consumption.

### Scalar parameters and output shape

| Parameter | Type | Description |
|---|---|---|
| `output_bs` | int | The first dimension B used by Golden when creating out is required. |
| `sharedInputWeight` | float | ACLNN scalar parameter; the multiplier used before integrating into out by sharedInput |
| `sharedInputOffset` | int | ACLNN scalar parameter; the row offset of the first line in out by sharedInput |

The actual ACLNN call is determined by the pre-created `out` Tensor, so there is no interface parameter named `output_bs` The API parameters. Golden cannot infer B from the yet-to-be-created output, so it will `output_bs` is required as the output shape parameter.

### Benchmark runner metadata

The following fields are declared in `proto.yaml` of `runner_attrs` and consumed by the runner before calling Golden. They do not participate in the operator's mathematical calculations, nor appear in the parameter list of Golden, AscendC, or ACLNN:

| Fields | Type | Runner behavior |
|---|---|---|
| `group_list_values` | list[int] | By `groupList` determined by the dtype and device construction of `[E]` Tensor, and replace the random input |
| `row_index_values` | list[int] | By `rowIndex` determined by the dtype and device construction of `[M]` Tensor, and replace the random input |
| `deterministic` | bool | Set before the call `torch.use_deterministic_algorithms`After the call ends, `finally` after the call ends |

After the runner completes the above preparations, it only needs to `grouped_matmul_finalize_routing` pass in 8 Tensors and`output_bs`,`sharedInputWeight`,`sharedInputOffset` these 3 Golden scalar parameters.`group_list_values`,`row_index_values` and `deterministic` These parameters must not be passed directly to the Golden.

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `out` | `[output_bs,7168]` | FLOAT32 | The final aggregated results of the shared expert and routing expert |

### Constraints

- `1 <= M <= 131072`.
- `1 <= E <= 256`.
- Atlas A2 / A3 remain fixed for this path. `K=2048`,`N=7168`.
- All Tensors must be non-empty.
- `x1.shape == [M,2048]`.
- `x2` The logical shape is `[E,2048,7168]`; must be performed before the actual operator call `torch_npu.npu_format_cast(x2_npu, 29)` to FRACTAL_NZ.
- `scale.shape == [E,7168]`.
- `pertokenScaleOptional.shape == logit.shape == rowIndex.shape == [M]`.
- `groupList.shape == [E]`The values must be non-negative, monotonically non-decreasing, and the last value is M.
- `1 <= output_bs <= M`.
- `0 <= rowIndex[t] < output_bs`It is not required that the number of occurrences of each output row is the same.
- `sharedInput.shape == [L,7168]`,`L >= 1`.
- `sharedInputOffset >= 0` And `sharedInputOffset + L <= output_bs`.
- `x1` and `x2` No transposition is required.`groupListType` It is fixed at 0.

### The coverage of Cases

| Dimension / Parameter | Cases coverage | Remarks |
|---|---:|---|
| `K` | 2048 | Must satisfy the A2 / A3 path requirements. |
| `N` | 7168 | Must satisfy the A2 / A3 path requirements. |
| `E` | 2, 4, 8, 16, 32 | Covering fewer experts, typical MoE, and multiple experts. |
| `M` | 17~516 | Covering small batches, batch routing, and tiling boundaries. |
| `output_bs` | 1~258 | Covering single output rows,`output_bs=M` And common batch sizes |
| `M % output_bs` | 0, non-0 | Explicit coverage should not reshape into fixed Top-K inputs. |
| `rowIndex` Distribution | Uniform, non-uniform, sparse, single-row conflict, permutation | Cover general scatter-add |
| `groupList` Distribution | Balanced, long-tail, empty experts, extreme skewness | Cover expert grouping boundaries |
| `M/E` | 1.0625~257 | Explicit coverage of tiling thresholds 128, 129, 256, 257 |
| `sharedInputOffset` | 0, 3, 8, 12, 16, 47, 64 | Cover starting points, partial intervals, and tail alignment |
| `sharedInputWeight` | -0.5~1.25 | Covers zero, negative numbers, fractions, 1, and values greater than 1 |
| `deterministic` | false, true | Covers two runtime modes |

## 4. Accuracy Requirements

Use [CANN Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md).

### Floating-point output `out`

For FP32 `out` Statistical average relative error for MERE and maximum relative error for MARE:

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

`out` Although stored as FP32, finalize routing includes FP32 scatter/atomic aggregation
Therefore, it follows the repository accuracy specification `intermediate_dtype_inherited`The dominant intermediate dtype is FP32:

| Output | dtype | Threshold | Pass condition |
|---|---|---:|---|
| `out` | FLOAT32 | `2^-13` | `MERE < 2^-13` And `MARE < 10 * 2^-13` |

The dtype operations in Golden only retain the parts required for operator semantics

- `x1` and `x2` Converted to INT32 in PyTorch to express the hardware's INT8 x INT8, INT32 accumulation semantics; directly executing INT8 matmul will result in INT8 overflow
- `scale`,`pertokenScaleOptional` and `logit` Fixed by the input contract to FP32, no additional precision increase
- The INT32 accumulation result is naturally fed into the FP32 inverse quantization path after being multiplied by FP32 scale
- `sharedInput` are BF16. In multiplication `sharedInputWeight` The actual FP32 implementation uses parallel scatter/atomic add, while Golden uses
- `routed` and `out` All are FP32.

The actual implementation of AscendC uses parallel scatter/atomic add, while Golden uses `index_add_` to express the same mathematical semantics. The floating-point accumulation order may differ, so non-deterministic patterns do not need to be bit-for-bit consistent, but the final result must still meet the conditions of MERE and MARE in the above table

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
    x1: torch.Tensor,
    x2: torch.Tensor,
    scale: torch.Tensor,
    pertokenScaleOptional: torch.Tensor,
    groupList: torch.Tensor,
    sharedInput: torch.Tensor,
    logit: torch.Tensor,
    rowIndex: torch.Tensor,
    **attrs,
) -> list:
    """Reconstruct groupList and rowIndex tensors from attrs.group_list_values / row_index_values.

    cases.yaml places the definitive cumsum group boundary on the group_list_values attribute, and the row index
    the row_index_values attribute (reading them as golden), but the kernel being tested will only consider groupList / rowIndex
    tensors. If these tensors are not reconstructed from get_input, they will be randomly generated by value_range (possibly negative,
    troublesome monotonic), resulting in the kernel not matching the golden grouping/accumulation target. The return value will also replace both the golden
    and AI operator inputs, ensuring fair comparison.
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
        if values[-1] != x1.shape[0]:
            raise ValueError(
                f"group_list_values last value ({values[-1]}) must equal M ({x1.shape[0]})"
            )
        groupList = torch.tensor(values, dtype=torch.int64, device=x1.device)
    ri = attrs.get("row_index_values")
    if ri is not None:
        values = [int(value) for value in ri]
        if len(values) != rowIndex.numel():
            raise ValueError(
                f"row_index_values length ({len(values)}) must match "
                f"rowIndex length ({rowIndex.numel()})"
            )
        output_bs = attrs.get("output_bs")
        if output_bs is not None and any(
            value < 0 or value >= int(output_bs) for value in values
        ):
            raise ValueError("row_index_values must be in [0, output_bs)")
        rowIndex = torch.tensor(values, dtype=torch.int64, device=x1.device)
    return [x1, x2, scale, pertokenScaleOptional, groupList, sharedInput, logit, rowIndex]


def _cumsum_groups(groupList: torch.Tensor, total_m: int, expert_num: int):
    """Convert the cumsum groupList into [start, end) interval for each expert."""
    ends = [int(v) for v in groupList.detach().to(device="cpu").reshape(-1).tolist()]
    if len(ends) != expert_num:
        raise ValueError(
            f"groupList length ({len(ends)}) must match expert count ({expert_num})"
        )
    if not ends or ends[0] < 0:
        raise ValueError("groupList must be a non-empty non-negative cumsum")
    if any(ends[index] < ends[index - 1] for index in range(1, len(ends))):
        raise ValueError("groupList must be non-decreasing cumsum")
    if ends[-1] != total_m:
        raise ValueError(f"groupList last value ({ends[-1]}) must equal M ({total_m})")
    starts = [0] + ends[:-1]
    return list(zip(starts, ends))


def grouped_matmul_finalize_routing(
    x1: torch.Tensor,
    x2: torch.Tensor,
    scale: torch.Tensor,
    pertokenScaleOptional: torch.Tensor,
    groupList: torch.Tensor,
    sharedInput: torch.Tensor,
    logit: torch.Tensor,
    rowIndex: torch.Tensor,
    output_bs: int,
    sharedInputWeight: float = 1.0,
    sharedInputOffset: int = 0,
) -> torch.Tensor:
    """AscendC implements the target, and A2 / A3 A8W8 per-token/per-channel path Golden.

    Align the following fixed paths of aclnnGroupedMatmulFinalizeRoutingWeightNzV2:
    x1 / x2 becomes INT8, scale is FP32 per-channel, per-token scale is FP32,
    sharedInput becomes BF16, rowIndex becomes INT64, and the output is FP32; without bias.
    For offset and antiquant, the matrix is not transposed. groupListType = 0.

    The M rows of x1 are arranged in a continuous sequence of routing records. The cumsum of groupList divides the row intervals of each expert. For the i-th expert:

        acc_i = MatMul_INT32(x1[start_i:end_i, :], x2[i, :, :])
        routed_i = FP32(acc_i) * scale[i, None, :]
                   * pertokenScaleOptional[start_i:end_i, None]
                   * logit[start_i:end_i, None]
        out[rowIndex[t], :] += routed[t, :]

    sharedInput first multiplies with sharedInputWeight, and then adds out starting from the sharedInputOffset row.
    sharedInputOffset does not participate in the scatter-add index calculation of rowIndex. Logit is provided by the upstream, and this operator does not perform softmax or normalization.

    Input conventions:
        x1: [M, K], INT8
        x2: [E, K, N], INT8 are logical matrices; the transformation of the real operator's FRACTAL_NZ is handled by the adapter.
        scale: [E, N], FP32
        pertokenScaleOptional: [M], FP32
        groupList: [E], INT64 cumsum
        sharedInput: [L, N], BF16
        logit: [M], FP32
        rowIndex: [M], INT64, with values ranging from 0 to output_bs.

    The output is [output_bs, N] FP32. The accuracy path is INT8 x INT8 -> INT32, followed by accumulation -> FP32, inverse quantization, and aggregation.
    """
    # x1 has been sorted by experts, groupList provides the cumulative end positions for each expert
    m = x1.shape[0]
    n = x2.shape[2]
    groups = _cumsum_groups(groupList, m, x2.shape[0])
    shared_len = sharedInput.shape[0]
    shared_end = int(sharedInputOffset) + shared_len
    if output_bs < 1:
        raise ValueError("output_bs must be positive")
    if sharedInputOffset < 0 or shared_end > output_bs:
        raise ValueError("sharedInput range must fit within output_bs")

    row_values = [
        int(value) for value in rowIndex.detach().to(device="cpu").reshape(-1).tolist()
    ]
    if len(row_values) != m:
        raise ValueError(f"rowIndex length ({len(row_values)}) must equal M ({m})")
    if any(value < 0 or value >= output_bs for value in row_values):
        raise ValueError("rowIndex values must be in [0, output_bs)")

    route_scale = logit * pertokenScaleOptional

    routed = torch.empty((m, n), dtype=torch.float32, device=x1.device)
    for expert, (start, end) in enumerate(groups):
        # Explicitly converted to INT32 to express the INT8 x INT8 accumulation of INT32
        acc = torch.matmul(x1[start:end].to(torch.int32), x2[expert].to(torch.int32))
        expert_out = acc * scale[expert].reshape(1, n)
        routed[start:end] = expert_out * route_scale[start:end].reshape(-1, 1)

    # The kernel reads rowIndex from each routing record and atomically accumulates it into the corresponding output row
    out = torch.zeros((output_bs, n), dtype=torch.float32, device=x1.device)
    out[sharedInputOffset:shared_end] = sharedInput.to(torch.float32) * sharedInputWeight
    out.index_add_(0, rowIndex, routed)
    return out


if __name__ == "__main__":
    m, k, n, e = 1, 2048, 7168, 1
    result = grouped_matmul_finalize_routing(
        x1=torch.zeros((m, k), dtype=torch.int8),
        x2=torch.zeros((e, k, n), dtype=torch.int8),
        scale=torch.ones((e, n), dtype=torch.float32),
        pertokenScaleOptional=torch.ones((m,), dtype=torch.float32),
        groupList=torch.tensor([m], dtype=torch.int64),
        sharedInput=torch.zeros((m, n), dtype=torch.bfloat16),
        logit=torch.ones((m,), dtype=torch.float32),
        rowIndex=torch.tensor([0], dtype=torch.int64),
        output_bs=m,
        sharedInputWeight=1.0,
        sharedInputOffset=0
    )
    print(result.shape, result.dtype)
```

`grouped_matmul_finalize_routing` It is the only Golden entry and the only function that requires generating AscendC implementation. No requirement for reproducing AscendC's tiling, pipeline scheduling, or parallel accumulation order per instruction

## 6. Additional Information

### Case Design

`cases.yaml` and `cases.csv` One-to-one correspondence, includes 20 positive cases

| case | E | M | output_bs | shared L | offset | M/E | Covers key points |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 4 | 32 | 16 | 16 | 0 | 8 | Top- 2 Balanced Base Path |
| 2 | 8 | 64 | 32 | 32 | 0 | 8 | Top- 2 Deterministic Mode |
| 3 | 8 | 128 | 64 | 64 | 0 | 16 | Top- 2 Long-Tail Expert Distribution |
| 4 | 8 | 192 | 24 | 24 | 0 | 24 | Top- 8 High Aggregation Conflict |
| 5 | 16 | 192 | 96 | 96 | 0 | 12 | Top- 2 With Empty Experts |
| 6 | 32 | 256 | 128 | 128 | 0 | 8 | Multiple Experts |
| 7 | 8 | 256 | 64 | 64 | 0 | 32 | Top- 4 and INT8 Extreme Values |
| 8 | 8 | 192 | 96 | 64 | 16 | 24 | Some sharedInput with Non-Zero Offsets |
| 9 | 4 | 512 | 256 | 256 | 0 | 128 | Default Tiling Boundaries |
| 10 | 4 | 516 | 258 | 258 | 0 | 129 | Entering Special Tiling Intervals |
| 11 | 2 | 512 | 256 | 256 | 0 | 256 | Upper Bound of Special Tiling |
| 12 | 4 | 40 | 32 | 8 | 12 | 10 | Sparse Target Rows and Deterministic Aggregation |
| 13 | 8 | 64 | 32 | 16 | 8 | 8 | All Routes Aggregated to the Same Output Row |
| 14 | 8 | 65 | 33 | 17 | 16 | Empty Experts, Non-Uniform Routing, and Tail sharedInput |
| 15 | 4 | 48 | 48 | 1 | 47 | 12 | `output_bs=M`permutation indices and negative shared weights |
| 16 | 8 | 96 | 1 | 1 | 0 | `output_bs=1`deterministic maximum conflict and zero shared weights |
| 17 | 16 | 17 | 9 | 3 | 3 | 1.0625 | Multiple Empty Experts and Unequal Target Row Counts |
| 18 | 2 | 127 | 64 | 32 | 16 | 63.5 | M= 127 Tail Block and Non-Integer Scatter |
| 19 | 2 | 129 | 64 | 64 | 0 | 64.5 | M= 129, Extreme Expert Load and Deterministic |
| 20 | 4 | 257 | 128 | 64 | 64 | 64.25 | M= 257 Tail Block and Non-Uniform Deterministic Scatter |

All cases are fixed `K=2048`,`N=7168`And uses the same `GMMFR_A8W8_IMPL(int64_t, float, true, false)` Kernel Template. Host Tiling Uses the Default `baseM=128、baseN=256、baseK=128`; when `128 < M/E <= 256` When Used `baseM=256、baseN=128、baseK=128`.

Input Domain Set by Parameter:

- `x1/x2` Used in Regular Cases `[-16,16]`, case 7 usage `[-127,127]` Overrides INT8 Extreme Values.
- `scale` and `pertokenScaleOptional` Use Positive Values `[0.0001,0.02]`.
- `logit` Using `[0,1]`.
- `sharedInput` Using `[-1,1]`.
- `groupList` and `rowIndex` Use the explicitly injected fixed values in each case.

The above value range is for test data design, not a numerical range constraint for operator APIs.

### Implementation of alignment basis

- `docs/aclnnGroupedMatmulFinalizeRoutingWeightNzV2.md`: WeightNzV2 API, dtype, and shape constraints
- `op_kernel/grouped_matmul_finalize_routing.cpp`: A8W8 Kernel template mapping
- `op_host/grouped_matmul_finalize_routing_base_tiling.cpp`: A8W8 tiling selection
- `op_api/aclnn_grouped_matmul_finalize_routing.cpp`: No shape verification required `M/output_bs` Integer division or rowIndex uniform counting
- `op_kernel/grouped_matmul_finalize_routing.h`: By item `rowIndex` Semantic of finalize routing for scatter/atomic add execution
- `tests/assets/golden.py`: Reference implementation under fixed Top-K test data; it `argsort + reshape + sum` is not extended to API constraints

### References

- [CANN aclnnGroupedMatmulFinalizeRoutingWeightNzV2 documentation](https://gitcode.com/cann/ops-transformer/blob/master/gmm/grouped_matmul_finalize_routing/docs/aclnnGroupedMatmulFinalizeRoutingWeightNzV2_en.md)
- [Reference for FlatQuant benchmark desc.md structure](../flat_quant_pertoken_int4/desc_en.md)
