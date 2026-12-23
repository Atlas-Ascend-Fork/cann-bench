# AlltoAllvGroupedMatMul Operator API

## 1. Operator Overview

AlltoAllvGroupedMatMul integrates variable-length AllToAllv communication, expert dimension reordering, and grouped matrix multiplication. Each rank sends tokens according to the target rank and experts; the receiver reorders the data prioritized by the source rank into an expert-priority layout, then uses local expert weights for calculation. Independent shared expert matrix multiplications can be performed simultaneously, and the reorded intermediate input can be returned.

Corresponding calculation semantics `aclnnAlltoAllvGroupedMatMul`The following defines the FP16/BF16 APIs on Ascend 950DT (A5, arch35).

## 2. Operator Definition

Set `p=world_size`Each rank has `e` experts, with the source rank being `s`and the target rank being `r`.Let `C[s][r][j]` represent the source rank `s` sent to the target rank `r` experts `j` tokens.

The layout of the source input `X_s` is `[destination rank][local expert][token]`: First, select according to the target rank from 0 to `p-1` Arrange, and then follow the expert from 0 to `e-1` Arrangement. Record the ones sent to `(r,j)` are `B_{s,r,j}`.

$$
Q_{r,j}=\operatorname{Concat}_{s=0}^{p-1}B_{s,r,j},\qquad
Y_{r,j}=Q_{r,j}W_{r,j}
$$

$$
Q_r=\operatorname{Concat}_{j=0}^{e-1}Q_{r,j},\qquad
Y_r=\operatorname{Concat}_{j=0}^{e-1}Y_{r,j}
$$

concatenated along the row dimension. The initial result received by AllToAllv is `[source rank][expert][token]`, after rearrangement `[expert][source rank][token]`after rearrangement; the order of tokens within each block remains unchanged. This is a redistribution of row data, without token summation, replication, or weighting.

The number of rows sent by this rank is `T_r=sum(send_counts)`, receive number of rows `A_r=sum(recv_counts)`The effective expert weight is `[e,H1,N1]`Therefore `Q_r` is `[A_r,H1]`,`Y_r` is `[A_r,N1]`.`trans_gmm_weight=True` at the time of `[e,N1,H1]` the last two dimensions being transposed.

If shared expert input is provided simultaneously, it will be calculated separately `mm_y=mm_x @ W_mm`.`trans_mm_weight=True` when `W_mm=mm_weight.T`; otherwise, proceed directly `mm_weight`Shared expert results are not involved in communication, rearrangement, or routing of expert sums.

## 3. API Specification

### Prototype

```python
cann_bench.allto_allv_grouped_mat_mul(
    Tensor gmm_x, Tensor gmm_weight, str hcomm_info, int world_size,
    int[] send_counts, int[] recv_counts, Tensor? mm_x=None,
    Tensor? mm_weight=None, bool trans_gmm_weight=False,
    bool trans_mm_weight=False, bool permute_out_flag=False
) -> (Tensor gmm_y, Tensor? mm_y, Tensor? permute_out)
```

### Inputs and Attributes

| Parameter | Type / Shape | Description |
| --- | --- | --- |
| `gmm_x` | FP16/BF16 Tensor,`[T,H1]` | Send tokens based on target rank and continuous block division by experts. |
| `gmm_weight` | Tensor,`[e,H1,N1]` or `[e,N1,H1]` | Expert weights for the current rank; the subsequent layout is used for transpose mode. |
| `hcomm_info` | str | The name of the initialized HCCL communication domain. |
| `world_size` | int | Actual communication domain size. |
| `send_counts` | `list[int]`Length. `p*e` | `send_counts[r*e+j]=C[self][r][j]`Unit: token rows. |
| `recv_counts` | `list[int]`Length. `p*e` | `recv_counts[s*e+j]=C[s][self][j]`Unit: token rows. |
| `mm_x` | Optional Tensor`[BS,H2]` | Local shared expert inputs; Default. `None`. |
| `mm_weight` | Optional Tensor`[H2,N2]` or `[N2,H2]` | Local shared expert weights; Default. `None`. |
| `trans_gmm_weight` | bool | Whether to transpose the last two dimensions of expert weights; Default. `False`. |
| `trans_mm_weight` | bool | Whether to transpose the shared expert weights; Default. `False`. |
| `permute_out_flag` | bool | Whether to return the communication input with expert-prioritized arrangement; Default. `False`. |

### Output

Always return triples. `(gmm_y, mm_y, permute_out)`.

| Output | Shape | Data Types | Description |
| --- | --- | --- | --- |
| `gmm_y` | `[A,N1]` | and `gmm_x` same | Matrix multiplication results arranged by expert and source rank. |
| `mm_y` | `[BS,N2]` | and `gmm_x` same | When no shared expert input is provided `None`. |
| `permute_out` | `[A,H1]` | and `gmm_x` same | `permute_out_flag=False` At that time `None`Otherwise, it is the rearranged input before matrix multiplication. |

### Constraints

- Supports Ascend 950DT with communicator sizes 2, 4, 8, 16, 32, or 64. CCU communication is restricted to one UB domain on a single host. AI_CPU communication can interconnect hosts within the UB domain.
- This API specifies the following: `1<=e<=32` And `p*e<=256`The number of experts for each rank must be consistent, as well as the dtype and communication attributes. All ranks must participate in communication in the same order.`H1`,`N1`The dtype and communication attributes must be consistent, and all ranks participate in communication in the same order.
- `send_counts` and `recv_counts` All values are non-negative integers, allowing zero counts for certain edges or experts. Cumulative prefix counting is not used. `(s,r,j)`The count sent from the source must equal the corresponding count received by the receiver.
- `0<T<52428800`,`0<A<52428800`,`1<=H1,N1<=65535`.The number of input rows is equal to `sum(send_counts)`The number of output lines is equal to `sum(recv_counts)`; It is not allowed for the total input or total output of the entire card to be empty.
- All non-empty inputs must be of the same type, FP16 / BF16 format, ND format, and located on the same device for the current rank. This API uses continuous physical inputs; transposition is expressed through attributes.
- `mm_x` and `mm_weight` Both must be provided simultaneously or at the same time. `None`When providing shared experts,`BS>0`,`1<=H2<=12288`,`1<=N2<=65535`, And `T` It must be divisible by `BS` Integer division,`T/BS` Located at `[2,8]`.
- Tensor that does not support padding, activation functions, quantization parameters, or communication counts. Expert weights are not shared across ranks; each receiving rank uses its own weights.

Specification basis:`ops-transformer/mc2/allto_allv_grouped_mat_mul/README.md`,`op_host/op_tiling/arch35/allto_allv_grouped_mat_mul_tiling_a5.cpp` And common tiling parameter verification; rearrangement semantics also correspond. `mc2_test/op_class/aclnnAlltoAllvGroupedMatMul.py`.

## 4. Accuracy Requirements

All outputs of ranks must meet the requirements for shape, dtype, and optional outputs. When third-party comparisons are enabled, the results of CPU and FP32 with the same input are used as a reference: the maximum error of the candidate's large value range must not exceed 10 times the device cascade, while the average error, total error, and all RMSE must not exceed 2 times the cascade.

Finite values can also satisfy `abs(candidate-golden) <= atol + rtol*abs(golden)` elementwise, so a zero cascade error does not require bit-for-bit equality. Effective comparison types FP16 / BF16 / FP32 `rtol` respectively. `2^-10`,`2^-7`,`2^-23`,`atol` respectively. `1e-5`,`1e-5`,`1e-9`Explicit FP32 comparisons and FP8 auxiliary outputs use FP32 tolerances, and cannot be relaxed according to the input FP8 type.

The lower value range for FP16/BF16 is `1e-3`FP32 is `1e-6`When there are no fewer than 100000 small value elements, the number of small value overshooting cannot exceed 2 times the cascade level; the counting boundaries and absolute error thresholds remain unchanged. Structural, NaN / positive and negative infinity masks, and finite error statistical checks are always valid, and tolerance branches cannot bypass these checks.

Cascade reference accepts independent fixed-precision checks based on the actual output type; when the reference fails, the score is unavailable and does not count as a candidate compilation error. Historical cases without three-way comparison enabled retain the original relative error procedure. For complete judgment and comparison type rules, see [Three-Way Accuracy Guidelines](../../../../docs/guide/mc2_accuracy_en.md).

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


"""Ascend 950DT AlltoAllv -> Permute -> GroupedMatMul references."""

import torch


def _layout(ctx, attrs):
    p, rank, e = int(ctx["world_size"]), int(ctx["rank"]), int(attrs["e"])
    counts = attrs["token_counts"]
    if (
        p not in (2, 4, 8, 16, 32, 64)
        or int(attrs["world_size"]) != p
        or not 0 <= rank < p
    ):
        raise ValueError(
            "world_size and rank must match the Ascend 950DT communication group"
        )
    if not 1 <= e <= 32 or p * e > 256:
        raise ValueError(
            "this contract requires 1 <= e <= 32 and world_size * e <= 256"
        )
    if len(counts) != p or any(len(row) != p for row in counts):
        raise ValueError("token_counts must have shape [world_size, world_size, e]")
    for row in counts:
        for edge in row:
            if len(edge) != e or any(
                type(value) is not int or value < 0 for value in edge
            ):
                raise ValueError(
                    "token counts must be nonnegative integers, one per expert"
                )
    send = [value for edge in counts[rank] for value in edge]
    recv = [value for source in range(p) for value in counts[source][rank]]
    if not 0 < sum(send) < 52428800 or not 0 < sum(recv) < 52428800:
        raise ValueError("each rank must send and receive a nonempty token tensor")
    return p, rank, e, counts, send, recv


def _validate_inputs(ctx, inputs, attrs):
    p, rank, e, counts, send, recv = _layout(ctx, attrs)
    x, physical = inputs["gmm_x"], inputs["gmm_weight"]
    weight = (
        physical.transpose(1, 2)
        if bool(attrs.get("trans_gmm_weight", False))
        else physical
    )
    if x.ndim != 2 or weight.ndim != 3 or weight.shape[0] != e:
        raise ValueError("gmm_x must be 2D and gmm_weight must contain e matrices")
    if x.shape[0] != sum(send) or x.shape[1] != weight.shape[1]:
        raise ValueError(
            "gmm_x rows must equal sum(send_counts), with matching contraction dimensions"
        )
    if not 0 < x.shape[1] < 65536 or not 0 < weight.shape[2] < 65536:
        raise ValueError("H1 and N1 must be in [1,65535]")
    if list(inputs["send_counts"]) != send or list(inputs["recv_counts"]) != recv:
        raise ValueError(
            "rank-local counts disagree with token_counts[source][destination][expert]"
        )
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("this contract requires FP16 or BF16 inputs")
    mm_x, mm_weight = inputs.get("mm_x"), inputs.get("mm_weight")
    if (mm_x is not None) != bool(attrs.get("mm_out", False)) or (mm_x is None) != (
        mm_weight is None
    ):
        raise ValueError(
            "mm_x and mm_weight must both be present exactly when mm_out is enabled"
        )
    tensors = [x, physical]
    if mm_x is not None:
        effective_mm = (
            mm_weight.t() if bool(attrs.get("trans_mm_weight", False)) else mm_weight
        )
        if (
            mm_x.ndim != 2
            or effective_mm.ndim != 2
            or mm_x.shape[1] != effective_mm.shape[0]
        ):
            raise ValueError(
                "shared expert matrices must be 2D with matching contraction dimensions"
            )
        bs = mm_x.shape[0]
        if bs <= 0 or x.shape[0] % bs or not 2 <= x.shape[0] // bs <= 8:
            raise ValueError(
                "shared expert BS must divide sent token rows with a ratio in [2,8]"
            )
        if not 0 < mm_x.shape[1] <= 12288 or not 0 < effective_mm.shape[1] < 65536:
            raise ValueError("shared expert H2 and N2 exceed the supported range")
        tensors += [mm_x, mm_weight]
    if any(
        value.dtype != x.dtype or value.device != x.device or not value.is_contiguous()
        for value in tensors
    ):
        raise ValueError(
            "physical inputs must be contiguous tensors of the same dtype on one device"
        )
    return p, rank, e, counts, send, recv


def _make_tensor(shape, dtype, value_range, seed, device):
    if shape is None:
        return None
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    lo, hi = value_range or [-1.0, 1.0]
    return (
        torch.empty(shape, dtype=torch.float32)
        .uniform_(float(lo), float(hi), generator=generator)
        .to(dtype)
        .to(device)
    )


def mc2_make_rank_inputs(ctx, case_payload):
    attrs, shapes, dtypes = (
        case_payload["attrs"],
        case_payload["input_shapes"],
        case_payload["dtypes"],
    )
    ranges = case_payload.get("value_ranges") or [None] * 6
    _, rank, _, _, send, recv = _layout(ctx, attrs)
    seed = int(attrs.get("seed", 1)) + rank * 1000003
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[dtypes[0]]
    inputs = {
        "gmm_x": _make_tensor(shapes[0], dtype, ranges[0], seed, ctx["device"]),
        "gmm_weight": _make_tensor(
            shapes[1], dtype, ranges[1], seed + 101, ctx["device"]
        ),
        "send_counts": send,
        "recv_counts": recv,
        "mm_x": _make_tensor(shapes[4], dtype, ranges[4], seed + 211, ctx["device"]),
        "mm_weight": _make_tensor(
            shapes[5], dtype, ranges[5], seed + 307, ctx["device"]
        ),
    }
    _validate_inputs(ctx, inputs, attrs)
    return inputs


def mc2_distributed_golden(ctx, inputs, attrs):
    """Real AlltoAllv followed by a permutation and native-dtype matrix products."""
    p, rank, e, counts, send, recv = _validate_inputs(ctx, inputs, attrs)
    x = inputs["gmm_x"]
    received = x.new_empty((sum(recv), x.shape[1]))
    ctx["dist"].all_to_all_single(
        received,
        input=x,
        output_split_sizes=[sum(counts[s][rank]) for s in range(p)],
        input_split_sizes=[sum(edge) for edge in counts[rank]],
    )
    offsets, offset = [], 0
    for count in recv:
        offsets.append(offset)
        offset += count
    permutation = []
    for expert in range(e):
        for source in range(p):
            block = source * e + expert
            permutation.extend(range(offsets[block], offsets[block] + recv[block]))
    indices = torch.tensor(permutation, dtype=torch.int64, device=x.device)
    permuted = received.index_select(0, indices)
    weight = inputs["gmm_weight"]
    if bool(attrs.get("trans_gmm_weight", False)):
        weight = weight.transpose(1, 2)
    products, start = [], 0
    for expert in range(e):
        rows = sum(counts[source][rank][expert] for source in range(p))
        if rows:
            products.append(
                torch.matmul(permuted[start : start + rows], weight[expert])
            )
        start += rows
    y = torch.cat(products, dim=0)
    mm_y = None
    if inputs.get("mm_x") is not None:
        mm_weight = (
            inputs["mm_weight"].t()
            if bool(attrs.get("trans_mm_weight", False))
            else inputs["mm_weight"]
        )
        mm_y = torch.matmul(inputs["mm_x"], mm_weight)
    return y, mm_y, permuted if bool(attrs.get("permute_out_flag", False)) else None


def mc2_cpu_golden(ctx, inputs, attrs):
    """FP32 source/expert slices define the reference independently of the permutation."""
    p, rank, e, counts, send, recv = _validate_inputs(ctx, inputs, attrs)
    x, weight = inputs["gmm_x"].float(), inputs["gmm_weight"].float()
    if bool(attrs.get("trans_gmm_weight", False)):
        weight = weight.transpose(1, 2)
    received = torch.empty(
        (sum(recv), x.shape[1]), dtype=torch.float32, device=x.device
    )
    ctx["dist"].all_to_all_single(
        received,
        input=x,
        output_split_sizes=[sum(counts[source][rank]) for source in range(p)],
        input_split_sizes=[sum(edge) for edge in counts[rank]],
    )
    by_source = list(
        received.split([sum(counts[source][rank]) for source in range(p)], dim=0)
    )
    products, ordered_inputs = [], []
    for expert in range(e):
        for source in range(p):
            begin = sum(counts[source][rank][:expert])
            end = begin + counts[source][rank][expert]
            block = by_source[source][begin:end]
            ordered_inputs.append(block)
            products.append(torch.matmul(block, weight[expert]))
    mm_y = None
    if inputs.get("mm_x") is not None:
        mm_weight = inputs["mm_weight"].float()
        if bool(attrs.get("trans_mm_weight", False)):
            mm_weight = mm_weight.t()
        mm_y = torch.matmul(inputs["mm_x"].float(), mm_weight)
    permuted = (
        torch.cat(ordered_inputs, dim=0)
        if bool(attrs.get("permute_out_flag", False))
        else None
    )
    return torch.cat(products, dim=0), mm_y, permuted


def mc2_call_candidate(candidate, ctx, inputs, attrs):
    return candidate(
        inputs["gmm_x"],
        inputs["gmm_weight"],
        ctx["hcomm_info"],
        int(ctx["world_size"]),
        inputs["send_counts"],
        inputs["recv_counts"],
        mm_x=inputs.get("mm_x"),
        mm_weight=inputs.get("mm_weight"),
        trans_gmm_weight=bool(attrs.get("trans_gmm_weight", False)),
        trans_mm_weight=bool(attrs.get("trans_mm_weight", False)),
        permute_out_flag=bool(attrs.get("permute_out_flag", False)),
    )
```

## 6. Examples

The following examples are executed on Ascend 950DT. Assume that the dual-card communication domain has been initialized.`device` For the current rank's NPU,`hcomm_info` For the domain name,`world_size=2`Each rank has two experts. Each source, target, and expert edge sends 8 lines. All ranks perform this task.

```python
import torch
import cann_bench

gmm_x = torch.randn(32, 256, dtype=torch.float16, device=device)
gmm_weight = torch.randn(2, 256, 128, dtype=torch.float16, device=device)
gmm_y, mm_y, permute_out = cann_bench.allto_allv_grouped_mat_mul(
    gmm_x, gmm_weight, hcomm_info, world_size,
    [8, 8, 8, 8], [8, 8, 8, 8],
    mm_x=None, mm_weight=None,
    trans_gmm_weight=False, trans_mm_weight=False, permute_out_flag=True,
)
# gmm_y: [32,128], mm_y: None, permute_out: [32,256]
```
