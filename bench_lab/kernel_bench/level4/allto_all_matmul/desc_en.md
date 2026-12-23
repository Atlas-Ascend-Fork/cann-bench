# AlltoAllMatmul Operator API

## 1. Operator Overview

AlltoAllMatmul integrates communication with AllToAll and matrix multiplication: first distributes the input split by rows to the target rank, then concatenates the received data along the columns, and finally multiplies it with the local weights. Supports FP16/BF16 non-quantized matrix multiplication, MXFP8 quantized matrix multiplication, optional bias, weight transpose, and AllToAll intermediate result output.

Corresponding calculation semantics `aclnnAlltoAllMatmul` and `aclnnAlltoAllQuantMatmul`The following describes the Python API on Ascend 950PR/950DT (A5).

## 2. Operator Definition

Assume the communication domain contains `p = world_size` Each rank`r` Is the current rank`s` Is the source rank. The input for each rank `X_s` is `[M, K]`, valid weight `W_r` is `[p*K, N]`.

$$
A_r = \operatorname{Concat}_{\mathrm{dim}=1}\left(
X_0[rM/p:(r+1)M/p,:],\ldots,X_{p-1}[rM/p:(r+1)M/p,:]
\right)
$$

$$
Y_r = A_r W_r + b_r
$$

Each source rank is divided along `M` The input is equally divided along the dimension, and the `r` block is sent to the rank `r`; received end follows the source rank order along `K` The dimension.`A_r` is `[M/p, p*K]`,`Y_r` is `[M/p, N]`.

`is_trans_x2=True` when `W_r = x2_r.T`Otherwise `W_r = x2_r`. Optional offset `b_r` Is added column by column after local matrix multiplication and does not participate in AllToAll. This communication is data redistribution, not a sum reduction.

In MXFP8 mode,`x1_scale` Communicate and concatenate according to the same source rank order as the input. Each E8M0 byte represents a scaling factor. `e` Represents the scaling factor. `2**(e-127)`, along the K-dimensional space, each consecutive 32 element shares one factor; the last dimension of the shape, 2, stores two adjacent blocks. `A_r` The weights stored in the transpose are inversely quantized to FP32 according to their respective scales, and then multiplied together. After that, a FP32 bias is added, and finally, the result is converted. `out_dtype`.`alltoall_y` Returns the original FP8 value after communication, not the inverse quantization result.

## 3. API Specification

### Prototype

```python
cann_bench.all_to_all_matmul(
    Tensor x1, Tensor x2, str hcomm_info, int world_size,
    Tensor? bias=None, bool is_trans_x2=False, bool alltoall_out_flag=False,
    bool is_quant=False, Tensor? x1_scale=None, Tensor? x2_scale=None,
    int x1_quant_mode=6, int x2_quant_mode=6, int group_size=4295032864,
    int scale_dtype=293, str out_dtype="bfloat16"
) -> (Tensor y, Tensor? alltoall_y)
```

### Inputs and Attributes

| Parameter | Type / Shape | Description |
| --- | --- | --- |
| `x1` | Tensor,`[M, K]` | The local input of AllToAll; non-quantized to FP16 / BF16, where MX is FP8, E4M3FN / E5M2. |
| `x2` | Tensor,`[p*K, N]` or `[N, p*K]` | Matrix multiplication with weights; non-quantized types and `x1` Similarly, MX can be independently selected with FP8, E4M3FN, or E5M2; the latter shape is used in the transpose mode. |
| `hcomm_info` | str | The name of the initialized HCCL communication domain. |
| `world_size` | int | The number of ranks in the communication domain must be consistent with the actual size of the communication domain. |
| `bias` | Optional Tensor`[N]` | The column offset of the current rank, default `None`; For type constraints, see below. |
| `is_trans_x2` | bool | Whether to transpose during matrix multiplication, default value `x2`, default `False`. |
| `alltoall_out_flag` | bool | Whether to return intermediate results of AllToAll, default. `False`. |
| `is_quant` | bool | default `False`For... `True` Execute MXFP8 before AlltoAllQuantMatmul. |
| `x1_scale` | Optional uint8 Tensor,`[M,K/64,2]` | Original left input scale of E8M0, default. `None`Required for MX. |
| `x2_scale` | Optional uint8 Tensor,`[N,p*K/64,2]` | Original E8M0 scale of transpose weights, default `None`Required for MX. |
| `x1_quant_mode` | int | MX Left input quantization mode, default and fixed `6`. |
| `x2_quant_mode` | int | Weighting mode of MX, default and fixed. `6`. |
| `group_size` | int | default `4295032864`Representing the group size, `[1,1,32]`. |
| `scale_dtype` | int | default `293`The adaptation layer interprets the uint8 scale as E8M0. |
| `out_dtype` | str | MX output type `float16` or `bfloat16`, default `bfloat16`Ignored in non-weighting cases. |

### Output

| Output | Shape | Data Types | Description |
| --- | --- | --- | --- |
| `y` | `[M/p, N]` | Same as non-weighting. `x1` MX consists of `out_dtype` Specify | The matrix multiplication result of the current rank. |
| `alltoall_y` | `[M/p, p*K]` | and `x1` same | The redistribution result of AllToAll, not multiplied by a matrix. |

Always returns a pair of values.`alltoall_out_flag=False` The second item is as follows: `None`, is `True` The second item is as follows: `alltoall_y`.

### Constraints

- The input is a two-dimensional ND tensor.`M` It must be divisible by `p` It is divisible; the valid contraction dimension of the weights is `p*K`, is not `K`.
- The input shape, data type, and communication attributes for each rank must be consistent; all ranks must participate in collective communication in the same order.
- When not quantized `x1`,`x2`,`y` and not empty `alltoall_y` The data types are consistent; for MX, the left and right matrices can be `float8_e4m3fn` or `float8_e5m2`, the offset is `float32`, output is `float16`/`bfloat16`, intermediate results and `x1` of the same type.
- When not quantized:`2 <= p*K <= 65535`,`0 <= M <= INT32_MAX`,`1 <= N <= INT32_MAX`; only allowed `M=0` empty tensor scenarios.
- When MX:`M>=2` and can be `p` evenly divided by`K` divisible by 64, does not support empty tensors; it must be set to`p*K<=65535`, does not support empty tensors; it is necessary to set `is_trans_x2=True`, weights are based on `[N,p*K]` Stored continuously, with the left and right scales matching the token rows and output columns respectively. The scale code cannot represent NaN. `255`.
- The quantization mode of MX is fixed at `(6,6)`Communication additional quantization is disabled; no communication scale or quantization offset is provided.
- On Ascend 950PR/950DT: The bias for FP16 input can be FP16/FP32, and the bias for BF16 input can be BF16/FP32.`x1` The bias must be continuous,`x2` and non-continuous layouts formed by transposes are supported.
- Ascend 950PR/950DT supports cards with 2, 4, 8, and 16. It uses AI_CPU for communication and only supports communication within super nodes. The native API does not support concurrent calls to the fusion operator.
- The bias types, continuity, and shape constraints of Atlas A2/A3 are different, and the above A5 constraints cannot be directly applied.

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


"""A5 AlltoAllMatmul distributed golden, following mc2_test semantics."""

import torch


def _dtype(name):
    return {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "float8_e4m3fn": torch.float8_e4m3fn,
        "float8_e5m2": torch.float8_e5m2,
        "uint8": torch.uint8,
    }[str(name).lower()]


def _tensor(shape, dtype_name, value_range, seed, device):
    if shape is None:
        return None
    torch.manual_seed(int(seed))
    lo, hi = value_range or [-1.0, 1.0]
    return (
        torch.empty(shape, dtype=torch.float32)
        .uniform_(float(lo), float(hi))
        .to(_dtype(dtype_name))
        .to(device)
    )


def mc2_make_rank_inputs(ctx, case_payload):
    shapes, dtypes = case_payload["input_shapes"], case_payload["dtypes"]
    ranges, attrs = case_payload.get("value_ranges") or [], case_payload["attrs"]
    seed, device = int(attrs.get("seed", 1)), ctx["device"]
    # Different senders must remain distinguishable after the all-to-all permutation.
    x1_seed = seed + int(ctx["rank"]) * 1000003
    bias = None
    if bool(attrs.get("is_bias", False)):
        bias = _tensor(
            shapes[2],
            dtypes[2],
            ranges[2] if len(ranges) > 2 else None,
            seed * 7,
            device,
        )
    inputs = {
        "x1": _tensor(
            shapes[0], dtypes[0], ranges[0] if ranges else None, x1_seed, device
        ),
        "x2": _tensor(
            shapes[1], dtypes[1], ranges[1] if len(ranges) > 1 else None, seed, device
        ),
        "bias": bias,
    }
    if bool(attrs.get("is_quant", False)):
        for name, index, scale_seed in (
            ("x1_scale", 3, x1_seed + 17),
            ("x2_scale", 4, seed + 29),
        ):
            torch.manual_seed(scale_seed)
            lo, hi = ranges[index]
            inputs[name] = torch.randint(
                int(lo), int(hi) + 1, shapes[index], dtype=torch.uint8
            ).to(device)
        _validate_mx(inputs, attrs, int(ctx["world_size"]))
    return inputs


def _validate_mx(inputs, attrs, world_size):
    x1, x2 = inputs["x1"], inputs["x2"]
    m, k = x1.shape
    if (
        m < world_size
        or m % world_size
        or k % 64
        or not 1 <= k * world_size <= 65535
        or not bool(attrs.get("is_trans_x2", False))
    ):
        raise ValueError(
            "MX requires M divisible by world_size, K divisible by 64 and transposed x2"
        )
    if x2.ndim != 2 or x2.shape[1] != k * world_size:
        raise ValueError("MX x2 must be stored as [N, world_size*K]")
    if (int(attrs.get("x1_quant_mode", 6)), int(attrs.get("x2_quant_mode", 6))) != (
        6,
        6,
    ):
        raise ValueError("Only MX quantization modes (6, 6) are supported")
    if (
        int(attrs.get("group_size", 4295032864)) != 4295032864
        or int(attrs.get("scale_dtype", 293)) != 293
    ):
        raise ValueError("MX requires group_size=[1,1,32] and E8M0 scale encoding 293")
    for name, shape in (
        ("x1_scale", (m, k // 64, 2)),
        ("x2_scale", (x2.shape[0], k * world_size // 64, 2)),
    ):
        scale = inputs.get(name)
        if scale is None or tuple(scale.shape) != shape or scale.dtype != torch.uint8:
            raise ValueError(f"{name} must contain raw E8M0 bytes with shape {shape}")


def _alltoall_columns(ctx, tensor):
    world_size = int(ctx["world_size"])
    m = tensor.shape[0]
    columns = tensor.numel() // m
    # Transport FP8 bit patterns; HCCL/Gloo do not need a native FP8 wire type.
    is_fp8 = tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    wire = tensor.contiguous().view(torch.uint8) if is_fp8 else tensor
    sent = wire.reshape(world_size, m // world_size, columns).contiguous()
    received = torch.empty_like(sent)
    ctx["dist"].all_to_all_single(received, sent)
    result = (
        received.permute(1, 0, 2)
        .contiguous()
        .reshape(m // world_size, world_size * columns)
    )
    return result.view(tensor.dtype) if is_fp8 else result


def _mx_dequant(tensor, scales):
    # Two E8M0 bytes describe consecutive 32-element K blocks.
    expanded = torch.exp2(scales.float().reshape(scales.shape[0], -1) - 127)
    return tensor.float() * expanded.repeat_interleave(32, dim=-1)


def _mx_golden(ctx, inputs, attrs, round_output):
    _validate_mx(inputs, attrs, int(ctx["world_size"]))
    alltoall_out = _alltoall_columns(ctx, inputs["x1"])
    received_scale = _alltoall_columns(ctx, inputs["x1_scale"])
    left = _mx_dequant(alltoall_out, received_scale)
    right = _mx_dequant(inputs["x2"], inputs["x2_scale"]).t()
    out = torch.matmul(left, right)
    if inputs.get("bias") is not None:
        out = out + inputs["bias"].float()
    if round_output:
        out = out.to(_dtype(attrs.get("out_dtype", "bfloat16")))
    return out, alltoall_out if bool(attrs.get("alltoall_out_flag", False)) else None


def mc2_distributed_golden(ctx, inputs, attrs):
    """All-to-all x1 on NPU, then local matmul, matching the documented formula."""
    if bool(attrs.get("is_quant", False)):
        return _mx_golden(ctx, inputs, attrs, round_output=True)
    x1, x2 = inputs["x1"], inputs["x2"]
    world_size = int(ctx["world_size"])
    m, k = x1.shape[-2:]
    if m % world_size:
        raise ValueError(f"M={m} must be divisible by world_size={world_size}")
    sent = x1.reshape(world_size, m // world_size, k).contiguous()
    received = torch.empty_like(sent)
    ctx["dist"].all_to_all_single(received, sent)
    alltoall_out = (
        received.permute(1, 0, 2).contiguous().reshape(m // world_size, k * world_size)
    )
    x2_eff = x2.t() if bool(attrs.get("is_trans_x2", False)) else x2
    out = torch.matmul(alltoall_out, x2_eff)
    bias = inputs.get("bias")
    if bias is not None:
        out = (
            (out.to(torch.float32) + bias.float()).to(out.dtype)
            if bias.dtype == torch.float32
            else out + bias
        )
    return out, alltoall_out if bool(attrs.get("alltoall_out_flag", False)) else None


def mc2_cpu_golden(ctx, inputs, attrs):
    """Independent FP32 math and CPU communication, with no output rounding."""
    if bool(attrs.get("is_quant", False)):
        fp32_inputs = {
            key: value.float()
            if value is not None and key not in ("x1_scale", "x2_scale")
            else value
            for key, value in inputs.items()
        }
        return _mx_golden(ctx, fp32_inputs, attrs, round_output=False)
    fp32_inputs = {
        key: value.float() if value is not None else None
        for key, value in inputs.items()
    }
    return mc2_distributed_golden(ctx, fp32_inputs, attrs)


def mc2_cpu_references(ctx, inputs, attrs):
    """Return mathematical G and a CPU model of the NPU rounding stages.

    All-to-all only permutes the already-rounded input, so one FP32 CPU
    exchange feeds both paths exactly. Matmul rounds before optional bias.
    """
    if bool(attrs.get("is_quant", False)):
        mathematical = mc2_cpu_golden(ctx, inputs, attrs)
        output, exchanged = mathematical
        # MX dequantization and matmul stay FP32; only the final matrix is cast.
        rounded = output.to(_dtype(attrs.get("out_dtype", "bfloat16"))).float()
        return mathematical, (rounded, exchanged)
    if int(ctx["world_size"]) != 2:
        return mc2_cpu_golden(ctx, inputs, attrs), None

    received = _alltoall_columns(ctx, inputs["x1"].float())
    x2 = inputs["x2"].float()
    x2_eff = x2.t() if bool(attrs.get("is_trans_x2", False)) else x2
    mathematical = torch.matmul(received, x2_eff)
    dtype = inputs["x1"].dtype
    rounded = mathematical.to(dtype).float()
    bias = inputs.get("bias")
    if bias is not None:
        mathematical = mathematical + bias.float()
        rounded = (rounded + bias.float()).to(dtype).float()
    exchanged = received if bool(attrs.get("alltoall_out_flag", False)) else None
    return (mathematical, exchanged), (rounded, exchanged)


def mc2_call_candidate(candidate, ctx, inputs, attrs):
    if bool(attrs.get("is_quant", False)):
        return candidate(
            inputs["x1"],
            inputs["x2"],
            ctx["hcomm_info"],
            int(ctx["world_size"]),
            bias=inputs.get("bias"),
            is_trans_x2=bool(attrs.get("is_trans_x2", False)),
            alltoall_out_flag=bool(attrs.get("alltoall_out_flag", False)),
            is_quant=True,
            x1_scale=inputs["x1_scale"],
            x2_scale=inputs["x2_scale"],
            x1_quant_mode=int(attrs.get("x1_quant_mode", 6)),
            x2_quant_mode=int(attrs.get("x2_quant_mode", 6)),
            group_size=int(attrs.get("group_size", 4295032864)),
            scale_dtype=int(attrs.get("scale_dtype", 293)),
            out_dtype=attrs.get("out_dtype", "bfloat16"),
        )
    return candidate(
        inputs["x1"],
        inputs["x2"],
        ctx["hcomm_info"],
        int(ctx["world_size"]),
        bias=inputs.get("bias"),
        is_trans_x2=bool(attrs.get("is_trans_x2", False)),
        alltoall_out_flag=bool(attrs.get("alltoall_out_flag", False)),
    )
```

## 6. Examples

The following examples are called on the Ascend 950PR/950DT. Assume the communication domain has been initialized,`device` For the current rank of the NPU device,`hcomm_info` For the domain name,`world_size=2`; The same shape and calling order are used for all ranks.

```python
import torch
import cann_bench

x1 = torch.randn(16, 256, dtype=torch.float16, device=device)
x2 = torch.randn(world_size * 256, 128, dtype=torch.float16, device=device)
y, alltoall_y = cann_bench.all_to_all_matmul(
    x1, x2, hcomm_info, world_size,
    bias=None, is_trans_x2=False, alltoall_out_flag=True,
)
# y: [16 // world_size, 128]
# alltoall_y: [16 // world_size, world_size * 256]
```
