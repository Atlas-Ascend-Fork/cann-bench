# GroupedMatMulAlltoAllv Operator API

## 1. Operator Overview

GroupedMatMulAlltoAllv first performs local grouping matrix multiplication, rearranges the results according to the target rank, and then sends them via AllToAllv. Optionally, a shared expert MatMul can perform calculations locally, returning independent outputs.

The following describes the non-quantitative FP16/BF16 APIs of Ascend 950DT (A5, arch35). The number of tokens for each segment is explicitly given; no selection of TopK or Dispatch/Combine routing is performed.

## 2. Operator Definition

Let p be the number of ranks, and each rank has e experts. The global tables C[source], [destination], and [expert] represent the number of rows sent from a local expert in the source rank to the target rank.

The gmm_x of the source rank s is stored according to [expert] and [destination]. The number of rows for the j-th expert is sum_d, C[s], [d], [j], multiplied by the local W[s,j], and then rearranged according to [destination] and [expert]. The target rank r receives the result concatenated according to [source] and [expert]:

$$
Y_r = \operatorname{Concat}_{s=0}^{p-1}\operatorname{Concat}_{j=0}^{e-1}(X_{s,j,r}W_{s,j})
$$

X[s,j,r] represents the consecutive segments sent from expert j to r. Each row is transmitted only once, and no summation across ranks is performed. A[s] = sum(d,j), C[s], [d], [j] represent the total number of rows in the input, BSK[r] = sum(s,j), C[s], [r], [j] represent the total number of output rows.

The shared output is mm_y = mm_x @ mm_weight, using the local data of the current rank. When the transpose attribute is true, the corresponding weights are restored to an effective matrix shape.

## 3. API Specification

### Prototype

```python
cann_bench.grouped_mat_mul_allto_allv(Tensor gmm_x, Tensor gmm_weight, str hcomm_info, int world_size, int[] send_counts, int[] recv_counts, Tensor? mm_x=None, Tensor? mm_weight=None, bool trans_gmm_weight=False, bool trans_mm_weight=False) -> (Tensor y, Tensor? mm_y)
```

### Inputs and Attributes

| Parameter | Type / Shape | Description |
| --- | --- | --- |
| `gmm_x` | FP16/BF16 Tensor, [A,H1] | Grouped by local experts, and arranged within each group according to the target rank. |
| `gmm_weight` | Tensor, [e,H1,N1] or [e,N1,H1] | Each expert receives a weight, identical to the type of gmm_x. |
| `hcomm_info` | str | The communication domain name for HCCL has been initialized. |
| `world_size` | int | Must equal the number of ranks in the actual communication domain. |
| `send_counts` | int[], length p*e | Flatten C[current rank] according to [destination] and [expert], with the total sum being A. |
| `recv_counts` | int[], length p*e | Expand C[source] [current rank] according to [source] and [expert], resulting in a total of BSK. |
| `mm_x` | Optional Tensor, [BS,H2] | Provided simultaneously with mm_weight or both with None. |
| `mm_weight` | Optional Tensor, either [H2,N2] or [N2,H2] | Shared weights, with the same type as gmm_x. |
| `trans_gmm_weight` | bool | Default is False; True indicates that the weights are stored as [e,N1,H1]. |
| `trans_mm_weight` | bool | Default is False; True indicates that the shared weights are stored as [N2,H2]. |

### Output

Always return a pair (y, mm_y). The shape of y is [BSK,N1], with the same type as gmm_x; the shape of mm_y is [BS,N2], with the same type as mm_x. When there is no shared input, mm_y must be None.

### Constraints

- This set of A5 is only applicable to Ascend 950DT. It supports cards with 2, 4, 8, 16, 32, and 64; this set uses 2 cards. All ranks participate in communication in the same order.
- Data tensors use ND format, all of which are the same as FP16 or BF16. The number of experts 1 <= e <= 32, and p*e <= 256.
- 0 < A, BSK < 52428800, 0 < H1, N1, N2 < 65536; when shared input is enabled, 0 < H2 <= 12288.
- The send_counts on each communication edge must be consistent with the counterpart recv_counts. Individual counts can be zero. Inputs are grouped by experts and cannot be directly sent as data grouped by target rank.
- When sharing inputs is enabled, BSK must be divisible by BS, and BSK / BS must be within [2,8]. Shared outputs are not included in AllToAllv.
- Different weights, data, and counts can be used for each rank. This set maintains the same total number of sending and receiving lines for each rank, accommodating uneven distributions and zero counts.
- A5 supports communication with AI_CPU and CCU; CCU only supports interconnection within a single UB domain, while AI_CPU can support interconnection across UB domains.
- Source: ops-transformer/mc2/grouped_mat_mul_allto_allv/README.md; registration of ascend950 in op_host/grouped_mat_mul_allto_allv_def.cpp, as well as platform verification for op_host/op_tiling/grouped_mat_mul_allto_allv_tiling.cpp.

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


from typing import Any, Dict, List

import torch


def grouped_mat_mul_allto_allv(
    gmm_x,
    gmm_weight,
    hcomm_info: str = "",
    world_size: int = 1,
    send_counts: List[int] = None,
    recv_counts: List[int] = None,
    mm_x=None,
    mm_weight=None,
    trans_gmm_weight: bool = False,
    trans_mm_weight: bool = False,
):
    """Single-process smoke golden.

    Distributed cases use ``mc2_distributed_golden`` because the real semantics
    include all-to-all communication.
    """
    del hcomm_info, world_size, send_counts, recv_counts
    weight = gmm_weight.transpose(1, 2) if trans_gmm_weight else gmm_weight
    y = torch.matmul(gmm_x.float(), weight[0].float())
    mm_y = None
    if mm_x is not None and mm_weight is not None:
        w = mm_weight.t() if trans_mm_weight else mm_weight
        mm_y = torch.matmul(mm_x.float(), w.float())
    return y, mm_y


def mc2_make_rank_inputs(
    ctx: Dict[str, Any], case_payload: Dict[str, Any]
) -> Dict[str, Any]:
    if case_payload["attrs"].get("mc2_accuracy_mode") == "three_way":
        return _make_a5_rank_inputs(ctx, case_payload)
    rank = int(ctx["rank"])
    device = ctx["device"]
    attrs = case_payload["attrs"]
    shapes = case_payload["input_shapes"]
    dtypes = case_payload["dtypes"]
    ranges = case_payload["value_ranges"]
    world_size = int(ctx["world_size"])
    exp_per_card = int(attrs.get("e", shapes[1][0]))
    seed = int(attrs.get("seed", 1))

    rank_rows = _generate_positive_integers(world_size, int(shapes[0][0]), seed)
    exp_token_nums, _ = _generate_gmm_alltoallv_matrix(
        rank_rows, exp_per_card, seed=seed
    )
    send_counts = _get_send_counts(exp_token_nums, rank, exp_per_card, world_size)
    recv_counts = [int(x) for x in exp_token_nums[rank]]
    input_splits = _gen_output_splits(exp_token_nums, rank, exp_per_card, world_size)
    output_splits = _gen_input_splits(exp_token_nums, rank, exp_per_card, world_size)
    group_list = _get_group_list(exp_token_nums, rank, exp_per_card, world_size)

    gmm_x_shape = [sum(send_counts), int(shapes[0][1])]
    gmm_x = _make_tensor(gmm_x_shape, dtypes[0], ranges[0], seed, device)
    gmm_weight = _make_tensor(shapes[1], dtypes[1], ranges[1], seed, device)

    mm_out = bool(attrs.get("mm_out", False))
    mm_x = (
        _make_tensor(shapes[4], dtypes[4], ranges[4], seed, device) if mm_out else None
    )
    mm_weight = (
        _make_tensor(shapes[5], dtypes[5], ranges[5], seed, device) if mm_out else None
    )

    return {
        "gmm_x": gmm_x,
        "gmm_weight": gmm_weight,
        "send_counts": send_counts,
        "recv_counts": recv_counts,
        "input_splits": input_splits,
        "output_splits": output_splits,
        "group_list": group_list,
        "exp_token_nums": exp_token_nums,
        "mm_x": mm_x,
        "mm_weight": mm_weight,
    }


def mc2_call_candidate(
    candidate, ctx: Dict[str, Any], inputs: Dict[str, Any], attrs: Dict[str, Any]
):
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
    )


def mc2_distributed_golden(
    ctx: Dict[str, Any], inputs: Dict[str, Any], attrs: Dict[str, Any]
):
    if attrs.get("mc2_accuracy_mode") == "three_way":
        return _a5_gmm_alltoallv(ctx, inputs, attrs, cpu_reference=False)
    return _legacy_distributed_golden(ctx, inputs, attrs)


def mc2_cpu_golden(ctx, inputs, attrs):
    """A5 FP32 reference: grouped matmul, reorder and real variable all-to-all."""
    return _a5_gmm_alltoallv(ctx, inputs, attrs, cpu_reference=True)


def _make_a5_rank_inputs(ctx, case_payload):
    """C[source][destination][expert] determines all static communication counts."""
    attrs = case_payload["attrs"]
    shapes, dtypes = case_payload["input_shapes"], case_payload["dtypes"]
    ranges = case_payload["value_ranges"]
    counts = attrs["token_counts"]
    rank, world_size, experts = (
        int(ctx["rank"]),
        int(ctx["world_size"]),
        int(attrs["e"]),
    )
    send_counts = [
        int(counts[rank][dest][expert])
        for dest in range(world_size)
        for expert in range(experts)
    ]
    recv_counts = [
        int(counts[source][rank][expert])
        for source in range(world_size)
        for expert in range(experts)
    ]
    if sum(send_counts) != int(shapes[0][0]):
        raise ValueError("token_counts must match the declared local gmm_x row count")
    group_list = [
        sum(counts[rank][dest][expert] for dest in range(world_size))
        for expert in range(experts)
    ]
    seed, device = int(attrs["seed"]) + rank * 1000003, ctx["device"]
    return {
        "gmm_x": _make_tensor(shapes[0], dtypes[0], ranges[0], seed, device),
        "gmm_weight": _make_tensor(
            shapes[1], dtypes[1], ranges[1], seed + 1009, device
        ),
        "send_counts": send_counts,
        "recv_counts": recv_counts,
        "group_list": group_list,
        "input_splits": [sum(counts[rank][dest]) for dest in range(world_size)],
        "output_splits": [sum(counts[source][rank]) for source in range(world_size)],
        "mm_x": (
            _make_tensor(shapes[4], dtypes[4], ranges[4], seed + 2017, device)
            if attrs.get("mm_out", False)
            else None
        ),
        "mm_weight": (
            _make_tensor(shapes[5], dtypes[5], ranges[5], seed + 3011, device)
            if attrs.get("mm_out", False)
            else None
        ),
    }


def _a5_unpermute(gmm_out, send_counts, world_size, experts):
    """Convert [expert][destination] rows into [destination][expert] rows."""
    by_expert = []
    offset = 0
    for expert in range(experts):
        chunks = []
        for dest in range(world_size):
            rows = int(send_counts[dest * experts + expert])
            chunks.append(gmm_out[offset : offset + rows])
            offset += rows
        by_expert.append(chunks)
    return torch.cat(
        [
            by_expert[expert][dest]
            for dest in range(world_size)
            for expert in range(experts)
        ],
        dim=0,
    ).contiguous()


def _a5_gmm_alltoallv(ctx, inputs, attrs, cpu_reference):
    """Compute using input precision on NPU and unrounded FP32 on CPU."""
    gmm_x, weights = inputs["gmm_x"], inputs["gmm_weight"]
    if cpu_reference:
        gmm_x, weights = gmm_x.float(), weights.float()
    if attrs.get("trans_gmm_weight", False):
        weights = weights.transpose(1, 2)
    gmm_out = _grouped_matmul(gmm_x, weights, inputs["group_list"])
    sent = _a5_unpermute(
        gmm_out, inputs["send_counts"], int(ctx["world_size"]), int(attrs["e"])
    )
    y = torch.empty(
        (sum(inputs["recv_counts"]), weights.shape[-1]),
        dtype=gmm_out.dtype,
        device=gmm_out.device,
    )
    ctx["dist"].all_to_all_single(
        y,
        input=sent,
        input_split_sizes=inputs["input_splits"],
        output_split_sizes=inputs["output_splits"],
    )
    mm_y = None
    if inputs.get("mm_x") is not None and inputs.get("mm_weight") is not None:
        mm_x, mm_weight = inputs["mm_x"], inputs["mm_weight"]
        if cpu_reference:
            mm_x, mm_weight = mm_x.float(), mm_weight.float()
        if attrs.get("trans_mm_weight", False):
            mm_weight = mm_weight.t()
        mm_y = torch.matmul(mm_x, mm_weight)
    return y, mm_y


def _legacy_distributed_golden(
    ctx: Dict[str, Any], inputs: Dict[str, Any], attrs: Dict[str, Any]
):
    dist = ctx["dist"]
    gmm_x = inputs["gmm_x"]
    gmm_weight = inputs["gmm_weight"]
    if bool(attrs.get("trans_gmm_weight", False)):
        gmm_weight = gmm_weight.transpose(1, 2)

    gmm_out = _grouped_matmul(gmm_x.float(), gmm_weight.float(), inputs["group_list"])
    unpermuted = _unpermute(
        gmm_out,
        int(ctx["world_size"]),
        int(attrs.get("e", gmm_weight.shape[0])),
        inputs["exp_token_nums"],
        int(ctx["rank"]),
        gmm_out.device,
    )
    y = torch.empty(
        (sum(inputs["output_splits"]), gmm_out.shape[-1]),
        dtype=torch.float32,
        device=gmm_out.device,
    )
    dist.all_to_all_single(
        y,
        input=unpermuted,
        output_split_sizes=inputs["output_splits"],
        input_split_sizes=inputs["input_splits"],
    )

    mm_y = None
    mm_x = inputs.get("mm_x")
    mm_weight = inputs.get("mm_weight")
    if mm_x is not None and mm_weight is not None:
        if bool(attrs.get("trans_mm_weight", False)):
            mm_weight = mm_weight.t()
        mm_y = torch.matmul(mm_x.float(), mm_weight.float())
    return y, mm_y


def _make_tensor(shape, dtype_name: str, value_range, seed: int, device):
    torch.manual_seed(int(seed))
    dtype_map = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "int32": torch.int32,
        "int64": torch.int64,
    }
    dtype = dtype_map.get(str(dtype_name).lower(), torch.float32)
    lo, hi = value_range if value_range is not None else [0, 1]
    if dtype.is_floating_point:
        tensor = (
            torch.empty(shape, dtype=torch.float32)
            .uniform_(float(lo), float(hi))
            .to(dtype)
        )
    else:
        tensor = torch.randint(int(lo), int(hi) + 1, shape, dtype=dtype)
    return tensor.to(device)


def _grouped_matmul(gmm_x, gmm_weight, group_list):
    parts = torch.split(gmm_x, [int(x) for x in group_list], dim=0)
    outputs = []
    for idx, part in enumerate(parts):
        if part.numel() == 0:
            continue
        outputs.append(torch.matmul(part, gmm_weight[idx]))
    return (
        torch.cat(outputs, dim=0)
        if outputs
        else gmm_x.new_empty((0, gmm_weight.shape[-1]))
    )


def _unpermute(
    tokens, world_size: int, exp_per_card: int, exp_token_nums, rank: int, device
):
    counts = torch.zeros(world_size, exp_per_card, dtype=torch.int64, device="cpu")
    for src in range(world_size):
        counts[src] = torch.tensor(
            exp_token_nums[src][rank * exp_per_card : (rank + 1) * exp_per_card],
            dtype=torch.int64,
        )
    by_expert = counts.t()
    offsets = [0] + torch.cumsum(by_expert.sum(dim=1), dim=0).long().tolist()[:-1]
    cumsums = torch.cumsum(by_expert, dim=1)
    selected = []
    for src in range(world_size):
        for expert in range(exp_per_card):
            start = 0 if src == 0 else int(cumsums[expert][src - 1])
            end = int(cumsums[expert][src])
            indices = torch.arange(
                start + offsets[expert],
                end + offsets[expert],
                dtype=torch.long,
                device=device,
            )
            selected.append(tokens.index_select(dim=0, index=indices))
    return torch.cat(selected, dim=0) if selected else tokens


def _get_send_counts(
    exp_token_nums, rank: int, exp_per_card: int, world_size: int
) -> List[int]:
    counts = []
    for src in range(world_size):
        counts.extend(
            int(x)
            for x in exp_token_nums[src][
                rank * exp_per_card : (rank + 1) * exp_per_card
            ]
        )
    return counts


def _gen_input_splits(
    exp_token_nums, rank: int, exp_per_card: int, world_size: int
) -> List[int]:
    row = exp_token_nums[rank]
    return [
        sum(int(x) for x in row[i * exp_per_card : (i + 1) * exp_per_card])
        for i in range(world_size)
    ]


def _gen_output_splits(
    exp_token_nums, rank: int, exp_per_card: int, world_size: int
) -> List[int]:
    return [
        sum(
            int(x)
            for x in exp_token_nums[i][rank * exp_per_card : (rank + 1) * exp_per_card]
        )
        for i in range(world_size)
    ]


def _get_group_list(
    exp_token_nums, rank: int, exp_per_card: int, world_size: int
) -> List[int]:
    counts = torch.zeros(world_size, exp_per_card, dtype=torch.int64, device="cpu")
    for src in range(world_size):
        counts[src] = torch.tensor(
            exp_token_nums[src][rank * exp_per_card : (rank + 1) * exp_per_card],
            dtype=torch.int64,
        )
    return counts.sum(dim=0).long().tolist()


def _generate_positive_integers(n: int, sum_total: int, seed: int):
    if sum_total % n != 0:
        raise ValueError(f"sum_total={sum_total} must be divisible by n={n}")
    quotient = sum_total // n
    if quotient < n:
        raise ValueError(f"sum_total must satisfy sum_total >= n^2, got {sum_total}")
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)
    remain = quotient - n
    if remain == 0:
        return torch.full((n,), n, dtype=torch.int64)
    probs = torch.ones(n, dtype=torch.float32) / n
    samples = torch.multinomial(
        probs, num_samples=remain, replacement=True, generator=rng
    )
    counts = torch.bincount(samples, minlength=n).long()
    return (counts + 1) * n


def _generate_gmm_alltoallv_matrix(
    a_array, exp_per_card: int, recv_count_zero_rank_list=None, seed: int = 1
):
    del recv_count_zero_rank_list
    world_size = len(a_array)
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)
    k_values = [int(a) // world_size for a in a_array]
    blocks = []
    special = any(
        k < exp_per_card or int(a) % world_size != 0 for a, k in zip(a_array, k_values)
    )
    probs = torch.ones(exp_per_card, dtype=torch.float32) / exp_per_card
    for k in k_values:
        block = torch.zeros(exp_per_card, world_size, dtype=torch.int64)
        for col in range(world_size):
            if special:
                n_samples = max(k, 0)
                if n_samples == 0:
                    block[:, col] = 0
                else:
                    samples = torch.multinomial(
                        probs, num_samples=n_samples, replacement=True, generator=rng
                    )
                    block[:, col] = torch.bincount(
                        samples, minlength=exp_per_card
                    ).long()
            elif k == 0:
                block[:, col] = 1
            else:
                n_samples = k - exp_per_card
                samples = torch.multinomial(
                    probs, num_samples=n_samples, replacement=True, generator=rng
                )
                block[:, col] = (
                    torch.bincount(samples, minlength=exp_per_card).long() + 1
                )
        blocks.append(block)
    matrix = torch.cat(blocks, dim=0)
    return matrix.t().tolist(), matrix.t().to(torch.int64)
```

## 6. Examples

Assuming the current rank device device in Ascend 950DT and the communication domain are initialized, world_size = 2; both ranks use the same counting and calling order.

```python
import torch
import cann_bench

# Each expert has 8 lines, which are sent to rank 0 and rank 1, with 4 lines for each.
gmm_x = torch.randn(16, 128, dtype=torch.float16, device=device)
gmm_weight = torch.randn(2, 128, 64, dtype=torch.float16, device=device)
send_counts = [4, 4, 4, 4]
recv_counts = [4, 4, 4, 4]
y, mm_y = cann_bench.grouped_mat_mul_allto_allv(
    gmm_x, gmm_weight, hcomm_info, world_size, send_counts, recv_counts,
    mm_x=None, mm_weight=None, trans_gmm_weight=False, trans_mm_weight=False,
)
# y: [16,64] FP16；mm_y: None
```
