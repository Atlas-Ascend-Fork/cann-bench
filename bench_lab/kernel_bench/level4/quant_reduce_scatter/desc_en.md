# QuantReduceScatter Operator API

## 1. Operator Overview

QuantReduceScatter inversely quantizes the INT8 data during communication, and sums the results of each rank before splitting them by line. In the same token, every consecutive 128 channels share one FP32 coefficient.

Corresponding calculation semantics `aclnnQuantReduceScatter` The pertoken-pergroup mode defines the INT8/FP32 APIs on Ascend 950DT (A5, arch35).

## 2. Operator Definition

The communication domain size is set as follows: `p=world_size`The source rank is [value], the current rank is [value], and the input is [value]. `s`, the current rank is `r`.Input `x_s` is `[BS,H]` or `[B,S,H]`The leading dimensions are merged in row-major order to [value]. `T=BS` or `T=B*S`:

$$
D_s[t,h] = \operatorname{FP32}(x_s[t,h])\,scales_s[t,\lfloor h/128\rfloor]
$$

$$
Z[t,h] = \sum_{s=0}^{p-1} D_s[t,h]
$$

The current rank returns $Y_r=\operatorname{Cast}_{out\_dtype}(Z[rT/p:(r+1)T/p,:])$The shape is always `[T/p,H]`For three-dimensional inputs, they are first merged `B*S` Then split, without separate splitting `B` or `S`.

Each rank may have different inputs and scales. Multiply the INT8 values from each rank by that rank's own scale, then compute the FP32 sum. Do not sum INT8 first or combine the scales from different ranks. Convert to the output dtype only after the reduction; do not convert the scales or a rank's dequantized results to FP16 / BF16 beforehand. The reduction uses SUM with a fixed group size of 128.

## 3. API Specification

### Prototype

```python
cann_bench.quant_reduce_scatter(
    Tensor x, Tensor scales, str hcomm_info, int world_size,
    str out_dtype="float16"
) -> Tensor
```

### Inputs and Attributes

| Parameter | Type / Shape | Description |
| --- | --- | --- |
| `x` | INT8 Tensor,`[BS,H]` or `[B,S,H]` | The low-bit input of the current rank has a valid value within a closed interval. `[-128,127]`. |
| `scales` | FP32 Tensor,`[BS,H/128]` or `[B,S,H/128]` | A coefficient is shared for each token and each consecutive 128 channels. |
| `hcomm_info` | str | The initialized dedicated HCCL communication domain name; candidate host layers must create their own channel context based on this name and cannot use the default domain. |
| `world_size` | int | The actual size of the communication domain, supporting 2, 4, 8. |
| `out_dtype` | str | `float16`,`bfloat16` or `float32`; Default `float16`. |

### Output

Only returns one Tensor `y`The dtype is specified by `out_dtype` is specified. The output shape is always two-dimensional `[T/world_size,H]`Continuous rows are sliced and arranged according to the rank number, starting from 0.

### Constraints

- Only supports Ascend 950DT (A5, arch35), using UB-Memory communication.
- `x` and `scales` Must be continuous ND tensors, located on the same device; empty tensors are not supported.
- `1024<=H<=8192`, And `H%128==0`two-dimensional input `BS` or three-dimensional inputs `B*S` It must be divisible by `world_size` Integer division.
- the shape, dtype, output type, and communication attributes of each rank must be consistent, and they must be called in the same order.
- One scale applies only to the continuous 128 channels of the same token, cross-token broadcasting is not allowed. INT8 inputs must be scaled with FP32.
- The same communication domain only allows continuous execution of `aclnnQuantAllReduce` and `aclnnQuantReduceScatter`Other communication operators are not allowed to be mixed in.
- Let `X=align32(x.nbytes)`,`S=align32(scales.nbytes)`.The current native Python buffer implementations for QuantAllReduce and QuantReduceScatter are both based on `B=2*((X+S)*world_size+1 MiB)` bytes. This API uses this conservative capacity.`HCCL_BUFFSIZE` The unit is MiB, and it should be set to at least before initializing the communication domain. `ceil(B/1 MiB)`before initializing the communication domain; this also meets the lower limit for shared tiling checks. `2*(X+S+1 MiB)`.
- This API does not include FP8, MX scaling, offsets, or other reduction types.

### Candidate communication resource initialization

`hcomm_info` is the name of the communication domain. Candidate host layers must establish channel context and communication buffers based on the provided dedicated name. Refer to the source code `CommContextManager(hcomm_info, world_size, backend={"Ascend950":"channel"}, opName=..., customCclBufferSize=B)` and `create_context()` process, or implement equivalent communication resource initialization in the candidate host. No ops-transformer Python package is required. Each rank `opName` Keeping the capacity consistent, adjust the context and actual values of this field. `ccl_buffer_size` Pass the generated custom AscendC kernel. It is recommended to cache communication resources by communication domain; context, manager, and buffer must remain active until the corresponding device's work is completed. Synchronize them before releasing or rebuilding.

Current Native Low-Level Signature `npu_quant_reduce_scatter(context, x, scales, hccl_buffer_size, world_size, ...)` Used solely for verifying communication resources and output type contracts `output_dtype` Listed as `float16=5`,`bfloat16=15`,`float32=6`The actual computation is completed by the generated AscendC kernel. The host layer follows this API `out_dtype` Allocation output.

Cannot be simply forwarded to the current `ops-transformer` higher level `quant_reduce_scatter(x, scales, hcom, ...)`: It obtains the value internally. `_get_default_group()`Then, the buffer retrieves a name from the default group and passes it in as a dedicated value. `hcom` actually does not determine the domain to which the context belongs, which could disrupt the isolation of the communication domain. The candidate host layer should directly create and cache communication resources using the aforementioned dedicated names.

Specification basis:`ops-transformer/mc2/quant_reduce_scatter/README.md`The input and scale verification are located in the shared area. `quant_reduce_scatter_util_tiling.cpp`The inverse quantization and summation of FP32 are also in the shared area. `vec_comp.h`.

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


"""Ascend 950DT INT8 per-token/per-group QuantReduceScatter references."""

import torch


def _dtype(name):
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[str(name).lower()]


def _validate(ctx, inputs, attrs):
    x, scales = inputs["x"], inputs["scales"]
    p = int(ctx["world_size"])
    if p not in (2, 4, 8) or int(attrs.get("world_size", p)) != p:
        raise ValueError("world_size must match the 2-, 4-, or 8-rank group")
    if x.ndim not in (2, 3) or any(dim <= 0 for dim in x.shape):
        raise ValueError("x must be a nonempty 2D or 3D tensor")
    h = x.shape[-1]
    if not 1024 <= h <= 8192 or h % 128 or (x.numel() // h) % p:
        raise ValueError(
            "H must be 128-aligned in [1024,8192]; BS must be divisible by world_size"
        )
    if tuple(scales.shape) != tuple(x.shape[:-1]) + (h // 128,):
        raise ValueError(
            "scales must contain one FP32 value per token and 128 channels"
        )
    if x.dtype != torch.int8 or scales.dtype != torch.float32:
        raise ValueError("this contract requires INT8 x and FP32 scales")
    if not x.is_contiguous() or not scales.is_contiguous() or x.device != scales.device:
        raise ValueError("x and scales must be contiguous on the same device")
    if (
        attrs.get("x_dtype", "int8") != "int8"
        or attrs.get("scales_dtype", "float32") != "float32"
    ):
        raise ValueError("only INT8 x and FP32 scales are supported by this contract")
    if attrs.get("group_size", 128) != 128 or attrs.get("reduce_op", "sum") != "sum":
        raise ValueError("group_size=128 and reduce_op=sum are required")
    _dtype(attrs.get("out_dtype", "float16"))
    return p


def mc2_make_rank_inputs(ctx, case_payload):
    shapes, attrs = case_payload["input_shapes"], case_payload["attrs"]
    ranges = case_payload.get("value_ranges") or [[-128, 127], [0.001, 0.25]]
    seed = int(attrs.get("seed", 1)) + int(ctx["rank"]) * 1000003
    x_generator = torch.Generator(device="cpu").manual_seed(seed)
    scale_generator = torch.Generator(device="cpu").manual_seed(seed + 101)
    x = torch.randint(
        int(ranges[0][0]),
        int(ranges[0][1]) + 1,
        shapes[0],
        dtype=torch.int8,
        generator=x_generator,
    )
    scales = torch.empty(shapes[1], dtype=torch.float32).uniform_(
        float(ranges[1][0]), float(ranges[1][1]), generator=scale_generator
    )
    inputs = {"x": x.to(ctx["device"]), "scales": scales.to(ctx["device"])}
    _validate(ctx, inputs, attrs)
    return inputs


def mc2_distributed_golden(ctx, inputs, attrs):
    """Dequantize in FP32, perform a real reduce-scatter, then cast once."""
    p = _validate(ctx, inputs, attrs)
    x, scales = inputs["x"], inputs["scales"]
    local = (x.float() * scales.repeat_interleave(128, dim=-1)).reshape(-1, x.shape[-1])
    output = torch.empty(
        (local.shape[0] // p, local.shape[1]), dtype=torch.float32, device=local.device
    )
    ctx["dist"]._reduce_scatter_base(
        output, local.contiguous(), op=ctx["dist"].ReduceOp.SUM
    )
    return output.to(_dtype(attrs.get("out_dtype", "float16")))


def mc2_cpu_golden(ctx, inputs, attrs):
    """Independent FP32 reference: sum all rows, then select this rank's contiguous slice."""
    p = _validate(ctx, inputs, attrs)
    x, scales = inputs["x"], inputs["scales"]
    groups = x.float().reshape(*scales.shape, 128)
    total = (groups * scales.unsqueeze(-1)).reshape(-1, x.shape[-1])
    ctx["dist"].all_reduce(total, op=ctx["dist"].ReduceOp.SUM)
    rows, rank = total.shape[0] // p, int(ctx["rank"])
    return total[rank * rows : (rank + 1) * rows].contiguous()


def mc2_cpu_references(ctx, inputs, attrs):
    """Model the one final output cast after FP32 dequantization and reduction."""
    mathematical = mc2_cpu_golden(ctx, inputs, attrs)
    return mathematical, mathematical.to(
        _dtype(attrs.get("out_dtype", "float16"))
    ).float()


def mc2_call_candidate(candidate, ctx, inputs, attrs):
    return candidate(
        inputs["x"],
        inputs["scales"],
        ctx["hcomm_info"],
        int(ctx["world_size"]),
        out_dtype=attrs.get("out_dtype", "float16"),
    )
```

## 6. Examples

On Ascend 950DT, assuming the dedicated communication domain has been initialized,`device` For the device of the current rank,`hcomm_info` For the domain name,`world_size=2`Each rank is processed as follows:

```python
import torch
import cann_bench

x = torch.randint(-128, 128, (2, 16, 1024), dtype=torch.int8, device=device)
scales = torch.rand((2, 16, 8), dtype=torch.float32, device=device) * 0.25
y = cann_bench.quant_reduce_scatter(
    x, scales, hcomm_info, world_size, out_dtype="bfloat16",
)
# y: [32 // world_size, 1024], bfloat16
```
