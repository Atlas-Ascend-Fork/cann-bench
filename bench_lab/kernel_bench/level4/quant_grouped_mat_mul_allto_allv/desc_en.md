# QuantGroupedMatMulAlltoAllv Operator API

## 1. Operator Overview

QuantGroupedMatMulAlltoAllv multiplies the MXFP8 grouping matrix, rearranges according to the target rank, and integrates with AllToAllv communication, supporting optional local shared experts MX and MatMul. The number of rows sent by each expert is specified by an explicit count, without executing Dispatch/Combine or TopK routing processes.

This API corresponds to the native aclnnQuantGroupedMatMulAlltoAllv on Ascend 950DT (A5, arch35), selecting the FLOAT8_E4M3FN/FLOAT8_E5M2 data and the E8M0 scaling factor subset of MX. The native per-token/per-channel mode is currently not supported; the pertensor mode uses HIFLOAT8; these modes are not within the scope of this API.

## 2. Operator Definition

Let p = world_size. For each rank, there are e experts. The numbers of rows sent from local expert j of rank s to target rank r are C[s], [r], [j]. The input is stored in the order of [expert], [destination]. The number of rows in the j-th group is sum_r, C[s], [r], [j].

For every K elements in the 32 axis, a E8M0 scaling value is shared. The encoding byte c represents 2^(c - 127). This set uses a finite normal exponent. The subscript of gmm_x_scale is [row, floor(k/64), floor((k%64)/32)]. The weight scale is determined separately for experts, K groups, and output columns. The physical layout changes with the transpose attribute, as shown in the table below.

For expert j of source rank s, the FP8 input is first precisely dequantized according to the corresponding K32 scale, and then matrix multiplication is performed. The resulting FP32 is converted to out_dtype, and [expert], [destination] are rearranged to [destination], [expert], and then sent. The target rank r is concatenated according to [source], [expert]:

$$
Y_r = \operatorname{Concat}_{s=0}^{p-1}\operatorname{Concat}_{j=0}^{e-1}
\left(\operatorname{Cast}_{out\_dtype}(D(X_{s,j,r})D(W_{s,j}))\right)
$$

D represents the dequantization grouped by K32. The output is not summed across ranks; communication is not quantized, and the transmitted result is FP16/BF16. The shared branch is mm_y = Cast(D(mm_x)@D(mm_weight)), using only the input of the current rank.

## 3. API Specification

### Prototype

```python
cann_bench.quant_grouped_mat_mul_allto_allv(Tensor gmm_x, Tensor gmm_weight, Tensor gmm_x_scale, Tensor gmm_weight_scale, str hcomm_info, int world_size, int[] send_counts, int[] recv_counts, Tensor? mm_x=None, Tensor? mm_weight=None, Tensor? mm_x_scale=None, Tensor? mm_weight_scale=None, bool trans_gmm_weight=False, bool trans_mm_weight=False, str out_dtype="bfloat16", int gmm_x_quant_mode=6, int gmm_weight_quant_mode=6, int mm_x_quant_mode=0, int mm_weight_quant_mode=0, int comm_quant_mode=0, int group_size=4295032864, int scale_dtype=293) -> (Tensor y, Tensor? mm_y)
```

### Inputs and Attributes

| Parameter | Type / Shape | Description |
| --- | --- | --- |
| `gmm_x` | FP8 Tensor, [A,K] | Continuous inputs, arranged according to local experts and target rank. |
| `gmm_weight` | FP8 Tensor, [e,K,N] or [e,N,K] | Continuous physical weights, the latter used for trans_gmm_weight = True. |
| `gmm_x_scale` | uint8 Tensor, [A,ceil(K/64),2] | E8M0 is encoded exponentially, with each last-dimensional element corresponding to 32 K elements. |
| `gmm_weight_scale` | uint8 Tensor | The non-transpose is [e,ceil(K/64),N,2]; the transpose is [e,N,ceil(K/64),2]. |
| `hcomm_info` | str | The name of the initialized HCCL communication domain. |
| `world_size` | int | This collection uses dual cards, which must be consistent with the actual communication domain. |
| `send_counts` | int[], length p*e | C[Current rank] is flattened according to [destination] and [expert]; the elements are direct row counts. |
| `recv_counts` | int[], length p*e | C[source] [Current rank] is flattened according to [source] and [expert]. |
| `mm_x` | Optional FP8 Tensor, [BS,H2] | Shared input, dtype is the same as gmm_x. |
| `mm_weight` | Optional FP8 Tensor, [H2,N2] or [N2,H2] | Shared weights, dtype is the same as gmm_weight. |
| `mm_x_scale` | Optional uint8 Tensor, [BS,ceil(H2/64),2] | E8M0 scale for shared input. |
| `mm_weight_scale` | Optional uint8 Tensor | The non-transpose is [ceil(H2/64),N2,2]; the transpose is [N2,ceil(H2/64),2]. |
| `trans_gmm_weight` | bool | Default False; simultaneously determines the physical layout of expert weights and weight scale. |
| `trans_mm_weight` | bool | Default False; simultaneously determines the layout of shared weights and weight scale. |
| `out_dtype` | str | float16 or bfloat16, default bfloat16; used for both y and mm_y. |
| `gmm_x_quant_mode` | int | Fixed as 6, indicating MX. |
| `gmm_weight_quant_mode` | int | It is fixed at 6. |
| `mm_x_quant_mode` | int | 0 when there are no shared branches; 6 when shared branches are enabled. |
| `mm_weight_quant_mode` | int | Same as mm_x_quant_mode. |
| `comm_quant_mode` | int | Fixed as 0, no compression of communication results. |
| `group_size` | int | Fixed 4295032864, i.e., 32 + (1 << 16) + (1 << 32), representing [1,1,32]. |
| `scale_dtype` | int | Fixed 293, interpreting all uint8 scales as FLOAT8_E8M0. |

### Output

Always returns a pair (y, mm_y). If y is [sum(recv_counts),N], it is arranged according to the source rank and local source experts, with a dtype of out_dtype. When the shared branch is enabled, mm_y becomes [BS,N2], with the same dtype as y; otherwise, mm_y must be None.

### Constraints

- Applicable only to the subset of dual-card MXFP8 for Ascend 950DT. gmm_x/gmm_weight can be E4M3FN or E5M2, or a combination of both; HIFLOAT8, FP4, or INT8 are not accepted.
- The input is a continuous ND physical tensor, with weight transposes expressed by attributes. The weight and scale must be used together in the corresponding layout; the old scale axes cannot be retained if only the weight is transposed.
- 1 <=e<= 32, p*e<= 256; 0 <A,sum(recv_counts)< 52428800; 0 <K,N< 65536. The count of each communication edge is non-negative, and the sending and receiving ends are completely matched, with zero counts allowed. This set maintains the same total sending and receiving rows for each rank.
- The four shared tensors must exist simultaneously or be None at the same time. When enabled, 0 < H2 <= 12288, 0 < N2 < 65536, and sum(recv_counts) must be divisible by BS, with the quotient within [2,8]. Both branches use the same quantization mode and output type.
- E8M0 bytes refer to index coding, not numerical scale. scale_dtype = 293 is an API adaptation attribute; when calling the native ACLNN, the corresponding storage must be described as ACL_FLOAT8_E8M0, and cannot be treated as a regular UINT8 numerical conversion.
- The sendCountsTensorOptional, recvCountsTensorOptional, and commQuantScaleOptional of the native API are empty in this task suite; the commQuantDtypeOptional uses an unspecified value, and commQuantMode equals 0. The basic ACLNN API uses AI_CPU for communication.
- The scale layout is based on the mx_quant_grouped_mat_mul_allto_allv_tiling in the CheckMxQuantGmmScaleShapes and CheckMxQuantMmScaleShapes sections of the source code arch35.cpp. The text regarding the transpose scale in README is opposite to these two checks, and this API follows the actual verification process.
- Source: ops-transformer/mc2/quant_grouped_mat_mul_allto_allv/op_api/aclnn_quant_grouped_mat_mul_allto_allv.cpp and op_host/op_tiling/arch35/mx_quant_grouped_mat_mul_allto_allv_tiling.cpp.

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


"""Ascend 950DT MXFP8 grouped matmul, unpermute and AlltoAllv."""

import torch


def _dtype(name):
    return {
        "float8_e4m3fn": torch.float8_e4m3fn,
        "float8_e5m2": torch.float8_e5m2,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "uint8": torch.uint8,
    }[name]


def _layout(ctx, attrs):
    p, rank, e = int(ctx["world_size"]), int(ctx["rank"]), int(attrs["e"])
    counts = attrs["token_counts"]
    if p != 2 or attrs["world_size"] != p or not 0 <= rank < p or not 1 <= e <= 32:
        raise ValueError(
            "This A5 MXFP8 suite requires two ranks and 1..32 local experts"
        )
    if len(counts) != p or any(len(row) != p for row in counts):
        raise ValueError("token_counts must be C[source][destination][expert]")
    if any(
        len(edge) != e or any(type(v) is not int or v < 0 for v in edge)
        for row in counts
        for edge in row
    ):
        raise ValueError("token_counts must contain nonnegative integer counts")
    send = [v for edge in counts[rank] for v in edge]
    recv = [v for source in range(p) for v in counts[source][rank]]
    if not 0 < sum(send) < 52428800 or not 0 < sum(recv) < 52428800:
        raise ValueError("Each rank must send and receive nonempty token tensors")
    return p, rank, e, counts, send, recv


def mc2_make_rank_inputs(ctx, case_payload):
    attrs = case_payload["attrs"]
    shapes, dtypes, ranges = (
        case_payload["input_shapes"],
        case_payload["dtypes"],
        case_payload["value_ranges"],
    )
    _, rank, _, _, send, recv = _layout(ctx, attrs)
    names = (
        "gmm_x",
        "gmm_weight",
        "send_counts",
        "recv_counts",
        "mm_x",
        "mm_weight",
        "gmm_x_scale",
        "gmm_weight_scale",
        "mm_x_scale",
        "mm_weight_scale",
    )
    result = {"send_counts": send, "recv_counts": recv}
    for index, name in enumerate(names):
        if index in (2, 3):
            continue
        shape = shapes[index]
        if shape is None:
            result[name] = None
            continue
        low, high = ranges[index]
        seed = int(attrs["seed"]) + rank * 1000003 + index * 1009
        if name.endswith("_scale"):
            if not 1 <= low <= high <= 254:
                raise ValueError("Scale codes must be finite normal E8M0 exponents")
            count = 1
            for dimension in shape:
                count *= dimension
            codes = torch.arange(count, dtype=torch.int64)
            value = (
                (int(low) + (codes + seed) % (int(high) - int(low) + 1))
                .reshape(shape)
                .to(torch.uint8)
            )
        else:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            value = (
                torch.empty(shape, dtype=torch.float32)
                .uniform_(low, high, generator=generator)
                .to(_dtype(dtypes[index]))
            )
        result[name] = value.to(ctx["device"])
    if result["gmm_x"].shape[0] != sum(send):
        raise ValueError("gmm_x row count must equal sum(send_counts)")
    return result


def _mx_rows(values, codes):
    """Values are [...,rows,K]; E8M0 codes are [...,rows,ceil(K/64),2]."""
    k = values.shape[-1]
    if codes.dtype != torch.uint8 or tuple(codes.shape) != tuple(values.shape[:-1]) + (
        (k + 63) // 64,
        2,
    ):
        raise ValueError("MX row scales must be uint8 [...,rows,ceil(K/64),2]")
    scales = (
        torch.exp2(codes.float() - 127.0)
        .flatten(-2)
        .repeat_interleave(32, dim=-1)[..., :k]
    )
    return values.float() * scales


def _mx_weight(weight, scale, transposed):
    # Physical NT: [e,K,N], [e,ceil(K/64),N,2]; T: [e,N,K], [e,N,ceil(K/64),2].
    # The same last-axis rule handles the optional 2D shared weight.
    rows = weight if transposed else weight.transpose(-2, -1)
    codes = scale if transposed else scale.transpose(-3, -2)
    return _mx_rows(rows, codes).transpose(-2, -1)


def _reference(ctx, inputs, attrs, round_output):
    p, rank, e, counts, send, recv = _layout(ctx, attrs)
    if list(inputs["send_counts"]) != send or list(inputs["recv_counts"]) != recv:
        raise ValueError("Local counts must match C[source][destination][expert]")
    if attrs["gmm_x_quant_mode"] != 6 or attrs["gmm_weight_quant_mode"] != 6:
        raise ValueError("This contract supports MX quant mode 6 only")
    if attrs["group_size"] != 4295032864 or attrs["comm_quant_mode"] != 0:
        raise ValueError("MX groups are [1,1,32] and communication is not quantized")
    x = _mx_rows(inputs["gmm_x"], inputs["gmm_x_scale"])
    weight = _mx_weight(
        inputs["gmm_weight"], inputs["gmm_weight_scale"], attrs["trans_gmm_weight"]
    )
    output_dtype = _dtype(attrs["out_dtype"]) if round_output else torch.float32
    by_expert, offset = [], 0
    for expert in range(e):
        rows = sum(counts[rank][destination][expert] for destination in range(p))
        product = torch.matmul(x[offset : offset + rows], weight[expert]).to(
            output_dtype
        )
        by_expert.append(
            list(
                product.split(
                    [counts[rank][destination][expert] for destination in range(p)],
                    dim=0,
                )
            )
        )
        offset += rows
    sent = torch.cat(
        [
            by_expert[expert][destination]
            for destination in range(p)
            for expert in range(e)
        ],
        dim=0,
    ).contiguous()
    y = torch.empty((sum(recv), weight.shape[-1]), dtype=output_dtype, device=x.device)
    ctx["dist"].all_to_all_single(
        y,
        input=sent,
        input_split_sizes=[sum(edge) for edge in counts[rank]],
        output_split_sizes=[sum(counts[source][rank]) for source in range(p)],
    )
    mm_y = None
    if attrs["mm_out"]:
        mm_x = _mx_rows(inputs["mm_x"], inputs["mm_x_scale"])
        mm_weight = _mx_weight(
            inputs["mm_weight"], inputs["mm_weight_scale"], attrs["trans_mm_weight"]
        )
        mm_y = torch.matmul(mm_x, mm_weight).to(output_dtype)
    return y, mm_y


def mc2_distributed_golden(ctx, inputs, attrs):
    """NPU cascade: exact MX dequantization, FP32 matmul, then output rounding before communication."""
    return _reference(ctx, inputs, attrs, round_output=True)


def mc2_cpu_golden(ctx, inputs, attrs):
    """CPU reference communicates FP32 results and does not round the outputs."""
    return _reference(ctx, inputs, attrs, round_output=False)


def mc2_call_candidate(candidate, ctx, inputs, attrs):
    return candidate(
        inputs["gmm_x"],
        inputs["gmm_weight"],
        inputs["gmm_x_scale"],
        inputs["gmm_weight_scale"],
        ctx["hcomm_info"],
        int(ctx["world_size"]),
        inputs["send_counts"],
        inputs["recv_counts"],
        mm_x=inputs.get("mm_x"),
        mm_weight=inputs.get("mm_weight"),
        mm_x_scale=inputs.get("mm_x_scale"),
        mm_weight_scale=inputs.get("mm_weight_scale"),
        trans_gmm_weight=attrs["trans_gmm_weight"],
        trans_mm_weight=attrs["trans_mm_weight"],
        out_dtype=attrs["out_dtype"],
        gmm_x_quant_mode=attrs["gmm_x_quant_mode"],
        gmm_weight_quant_mode=attrs["gmm_weight_quant_mode"],
        mm_x_quant_mode=attrs["mm_x_quant_mode"],
        mm_weight_quant_mode=attrs["mm_weight_quant_mode"],
        comm_quant_mode=attrs["comm_quant_mode"],
        group_size=attrs["group_size"],
        scale_dtype=attrs["scale_dtype"],
    )
```

## 6. Examples

Assume that the device and dual-card communication domain of the Ascend 950DT have been initialized. Each expert in each rank sends 4 lines to two targets, with the input arranged in the order of [expert] and [destination].

```python
import torch
import cann_bench

x = torch.randn(16, 128, device=device).to(torch.float8_e4m3fn)
w = torch.randn(2, 128, 64, device=device).to(torch.float8_e5m2)
xs = torch.full((16, 2, 2), 126, dtype=torch.uint8, device=device)
ws = torch.full((2, 2, 64, 2), 127, dtype=torch.uint8, device=device)
y, mm_y = cann_bench.quant_grouped_mat_mul_allto_allv(
    x, w, xs, ws, hcomm_info, world_size, [4, 4, 4, 4], [4, 4, 4, 4],
    out_dtype="bfloat16", gmm_x_quant_mode=6, gmm_weight_quant_mode=6,
    group_size=4295032864, scale_dtype=293,
)
# y: [16,64] BF16；mm_y: None
```
