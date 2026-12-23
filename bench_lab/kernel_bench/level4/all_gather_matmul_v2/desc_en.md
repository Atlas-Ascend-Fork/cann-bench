# AllGatherMatmulV2 Operator API

## 1. Operator Overview

AllGatherMatmulV2 integrates communication, matrix multiplication, and inverse quantization for AllGather, suitable for input aggregation and linear transformation in low-precision tensor parallelism. First, the inputs of each rank are aggregated along the row dimension, and then the output is calculated using local weights and inverse quantization parameters. The aggregated original input can be returned at the same time.

Corresponding calculation semantics `aclnnAllGatherMatmulV2`The following Python API describes two quantization forms of INT8: per-token/per-channel, and FP8: per-tensor. It does not include the native API's per-block, MX, output quantization, and amax output.

## 2. Operator Definition

Assume the communication domain contains `p = world_size` ranks, numbered as `0` to `p-1`Local inputs `X_r` is `[M, K]`, valid weight `W_r` is `[K, N]`.`is_trans_b=True` when `W_r = x2_r.T`Otherwise `W_r = x2_r`.

$$
G = \operatorname{Concat}_{\mathrm{dim}=0}(X_0, X_1, \ldots, X_{p-1})
$$

### INT8 per-token/per-channel

`x1_scale` The scale for each local input row,`x2_scale` The scale for each output column. The input scale must be aggregated in the same rank order as the input:

$$
S = \operatorname{Concat}_{\mathrm{dim}=0}(s_0, s_1, \ldots, s_{p-1})
$$

$$
Y_r = \operatorname{Cast}_{D}\left((G W_r) \odot S[:,\mathrm{None}] \odot t_r[\mathrm{None},:]\right)
$$

`G W_r` Represents the integer accumulation result of the INT8 matrix multiplication;`S` is `[p*M]`,`t_r` is `[N]`This form `bias` is `None`.

### FP8 per-tensor

`x1_scale`,`x2_scale` Is all `[1]` is the scalar scale. What is aggregated is the input of FP8, not the scale itself. The two scales of the current rank are applied to the multiplication result of the entire aggregated matrix:

$$
Y_r = \operatorname{Cast}_{D}\left((G W_r + b_r)\,s_r t_r\right)
$$

`bias` Optional FP32 column offsets, which are added to the accumulation result before inverse quantization scaling; zero is taken when omitted. The matrix elements of FP8 participate in multiplication based on their actual values, rather than interpreting the stored bytes as INT8.`D` Derived from… `out_dtype` Specified.

Two forms `Y_r` Is all `[p*M, N]`. Aggregation result `G` is `[p*M, K]`, maintaining `x1` The original low-precision data type, without inverse quantization.

## 3. API Specification

### Prototype

```python
cann_bench.all_gather_matmul_v2(
    Tensor x1, Tensor x2, str hcomm_info, int world_size,
    Tensor? bias=None, Tensor? x1_scale=None, Tensor? x2_scale=None,
    bool gather_output=True, bool is_trans_b=False, str out_dtype="float16",
    str x1_dtype="int8", str x2_dtype="int8",
    str x1_scale_dtype="float32", str x2_scale_dtype="float32",
    int block_size=128, int[] group_sizes=[]
) -> Tensor | (Tensor y, Tensor gather_out)
```

### Inputs and Attributes

| Parameter | Type / Shape | Description |
| --- | --- | --- |
| `x1` | Tensor,`[M, K]` | Local low-precision inputs, with the combination of types as shown in the table below. |
| `x2` | Tensor,`[K, N]` or `[N, K]` | Local weights, where the latter shape is used for transpose mode. |
| `hcomm_info` | str | The name of the initialized HCCL communication domain. |
| `world_size` | int | The number of ranks in the communication domain must be consistent with the actual size. |
| `bias` | Optional Tensor`[N]` | FP8 per-tensor has an additional FP32 bias; INT8 is in the form of `None`. |
| `x1_scale` | FP32 Tensor | INT8 is `[M]`, FP8 per-tensor is `[1]`; must be provided during quantization. |
| `x2_scale` | FP32 Tensor | INT8 is `[N]`, FP8 per-tensor is `[1]`; must be provided during quantization. |
| `gather_output` | bool | Whether to return the original aggregated input, default `True`. |
| `is_trans_b` | bool | Whether to transpose during matrix multiplication, default value `x2`, default `False`. |
| `out_dtype` | str | Output type, default `float16`The allowed combinations are shown in the table below. |
| `x1_dtype` | str | `x1` The logical type must match the actual type of the tensor. |
| `x2_dtype` | str | `x2` The logical type must match the actual type of the tensor. |
| `x1_scale_dtype` | str | `x1_scale` Type, both forms in this document are `float32`. |
| `x2_scale_dtype` | str | `x2_scale` Type, both forms in this document are `float32`. |
| `block_size` | int | The quantization block attributes reserved by the API, with the default value declared as 128; A5 per-tensor form must explicitly pass 0, which does not represent the communication splitting size. |
| `group_sizes` | int[] | Quantization group attributes, both forms in this document use an empty list `[]`Do not enable block quantization. |

### Data type and output

| Quantization form | `x1` / `x2` | `out_dtype` | Corresponding product |
| --- | --- | --- | --- |
| INT8 per-token/per-channel | Is all `int8` | `float16`,`bfloat16` | Atlas A2/A3 |
| FP8 per-tensor | Each can be `float8_e4m3fn` or `float8_e5m2`, allows mixing | `float16`,`bfloat16`,`float32` | Ascend 950PR/950DT |

`gather_output=True` Return when... `(y, gather_out)`, with shapes being respectively `[p*M, N]`,`[p*M, K]`For... `False` Only return when... `y`.`gather_out.dtype` and `x1.dtype` Consistent, unaffected by `out_dtype` affecting.

### Constraints

- `x1`,`x2` All are two-dimensional ND tensors;`x1` No transposition is required.`x2` Transpose is supported. The contraction dimension of valid weights must be equal to `K`, And `256 <= K < 65535`.
- The shape and data type of each rank must be the same; all ranks must participate in communication in the same order. `x1` Shapes and data types are consistent, and the collection communication call order is consistent.`M` The number of rows per rank, not required to be divisible by... `p` Integer division.
- The row scale of INT8 varies with the input aggregation; the scalar scale of FP8 per-tensor is not aggregated. Neither can be mixed, nor can low-precision inputs be used directly as the quantized values.
- The INT8 row scale and column scale used by native ACLNN are respectively `[M, 1]`,`[1, N]`This Python API uses a one-dimensional vector to express the same broadcasting semantics.
- Requirements for the API format of Ascend 950PR/950DT `x1_dtype`,`x2_dtype` Explicitly designated as type FP8`block_size=0`The default value of INT8 in the signature cannot be used.
- Ascend 950PR/950DT supports communication with cards of types 2, 4, 8, 16, 32, 64, as well as CCU/AICPU. In CCU mode, the total data volume of AllGather `p*M*K*sizeof(x1.dtype)` must not exceed `63*256 MB`The actual usable upper limit is also affected by the shape.
- Atlas A2/A3 supports INT8 forms for cards of types 2, 4, 8. It does not support empty tensors, and the communication buffer should be at least 200 MB. The types and communication constraints between products are not interchangeable.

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


from typing import Any, Dict, Optional, Tuple, Union

import torch


def all_gather_matmul_v2(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    x1_scale: Optional[torch.Tensor] = None,
    x2_scale: Optional[torch.Tensor] = None,
    hcomm_info: str = "",
    world_size: int = 1,
    gather_output: bool = True,
    is_trans_b: bool = False,
    out_dtype: str = "float16",
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Single-process reference for metadata and smoke checks."""
    del hcomm_info
    x2_eff = x2.t() if is_trans_b else x2
    gathered = torch.cat([x1] * int(world_size), dim=0).float()
    out = torch.matmul(gathered, x2_eff.float())
    is_fp8 = x1.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    if is_fp8:
        if (
            x1_scale is None
            or x2_scale is None
            or x1_scale.numel() != 1
            or x2_scale.numel() != 1
        ):
            raise ValueError("FP8 AllGatherMatmulV2 requires per-tensor scalar scales")
        # Match the A5 distributed contract: accumulator bias is scaled too.
        if bias is not None:
            out = out + bias.float()
        scale = x1_scale.float() * x2_scale.float()
        scale = (scale.contiguous().view(torch.int32) & -8192).view(torch.float32)
        out = out * scale.reshape(1)
    else:
        if x1_scale is not None:
            scale = (
                torch.cat([x1_scale] * int(world_size), dim=0).float().reshape(-1, 1)
            )
            out = out * scale
        if x2_scale is not None:
            out = out * x2_scale.float().reshape(1, -1)
        if bias is not None:
            out = out + bias.float()
    out = out.to(_torch_dtype(out_dtype))
    if gather_output:
        return out, gathered.to(x1.dtype)
    return out


def mc2_make_rank_inputs(
    ctx: Dict[str, Any], case_payload: Dict[str, Any]
) -> Dict[str, Any]:
    device = ctx["device"]
    shapes = case_payload["input_shapes"]
    dtypes = case_payload["dtypes"]
    ranges = case_payload["value_ranges"]
    attrs = case_payload["attrs"]
    seed = int(attrs.get("seed", 1))
    weight_same = int(attrs.get("weight_same", 1))
    rank = int(ctx["rank"])

    a5 = attrs.get("mc2_accuracy_mode") == "three_way"
    # Distinct shards make a missing all-gather observable; preserve legacy seeds.
    x1_seed = seed + rank * 1000003 if a5 else seed
    x1 = _make_tensor(shapes[0], dtypes[0], ranges[0], x1_seed, device)
    x2_seed = seed + rank * 2 if weight_same else seed
    x2 = _make_tensor(shapes[1], dtypes[1], ranges[1], x2_seed, device)

    bias = None
    if (
        attrs.get("mc2_accuracy_mode") != "three_way"
        and bool(attrs.get("is_bias", False))
        and len(shapes) > 2
        and shapes[2] is not None
    ):
        bias = _make_tensor(shapes[2], dtypes[2], ranges[2], rank * 3, device)

    x1_scale_index = 2 if a5 else (3 if bool(attrs.get("is_bias", False)) else 2)
    x2_scale_index = x1_scale_index + 1
    if a5:
        bias = (
            _make_tensor(shapes[4], dtypes[4], ranges[4], rank * 3, device)
            if attrs.get("is_bias", False)
            else None
        )
    x1_scale = _make_tensor(
        shapes[x1_scale_index],
        dtypes[x1_scale_index],
        ranges[x1_scale_index],
        rank * 11,
        device,
    )
    x2_scale = _make_tensor(
        shapes[x2_scale_index],
        dtypes[x2_scale_index],
        ranges[x2_scale_index],
        rank * 11,
        device,
    )
    return {
        "x1": x1,
        "x2": x2,
        "bias": bias,
        "x1_scale": x1_scale,
        "x2_scale": x2_scale,
    }


def mc2_call_candidate(
    candidate, ctx: Dict[str, Any], inputs: Dict[str, Any], attrs: Dict[str, Any]
):
    return candidate(
        inputs["x1"],
        inputs["x2"],
        ctx["hcomm_info"],
        int(ctx["world_size"]),
        bias=inputs.get("bias"),
        x1_scale=inputs.get("x1_scale"),
        x2_scale=inputs.get("x2_scale"),
        gather_output=bool(attrs.get("gather_output", True)),
        is_trans_b=bool(attrs.get("is_trans_b", False)),
        out_dtype=str(attrs.get("out_dtype", "float16")),
        x1_dtype=str(attrs.get("x1_dtype", "int8")),
        x2_dtype=str(attrs.get("x2_dtype", "int8")),
        x1_scale_dtype=str(attrs.get("x1_scale_dtype", "float32")),
        x2_scale_dtype=str(attrs.get("x2_scale_dtype", "float32")),
        block_size=int(attrs.get("block_size", 128)),
        group_sizes=list(attrs.get("group_sizes", [])),
    )


def mc2_distributed_golden(
    ctx: Dict[str, Any], inputs: Dict[str, Any], attrs: Dict[str, Any]
):
    """Distributed golden following mc2_test's hccl_mm reference path."""
    torch_npu = ctx["torch_npu"]
    dist = ctx["dist"]
    world_size = int(ctx["world_size"])
    gather_shape = [inputs["x1"].shape[0] * world_size] + list(inputs["x1"].shape[1:])
    gathered = torch.empty(
        gather_shape, dtype=inputs["x1"].dtype, device=inputs["x1"].device
    )
    dist._all_gather_base(gathered, inputs["x1"])
    gathered_x1_scale = inputs.get("x1_scale")
    if gathered_x1_scale is not None and attrs.get("mc2_accuracy_mode") != "three_way":
        scale_shape = [gathered_x1_scale.shape[0] * world_size] + list(
            gathered_x1_scale.shape[1:]
        )
        gathered_scale = torch.empty(
            scale_shape, dtype=gathered_x1_scale.dtype, device=gathered_x1_scale.device
        )
        dist._all_gather_base(gathered_scale, gathered_x1_scale)
        gathered_x1_scale = gathered_scale
    x2_eff = inputs["x2"].t() if bool(attrs.get("is_trans_b", False)) else inputs["x2"]
    out_dtype = _torch_dtype(str(attrs.get("out_dtype", "float16")))
    if str(attrs.get("x1_dtype", "int8")).lower() in (
        "fp16",
        "float16",
        "bf16",
        "bfloat16",
    ):
        output = torch.matmul(gathered, x2_eff)
        if inputs.get("bias") is not None:
            output = output + inputs["bias"]
    else:
        scale = inputs.get("x2_scale")
        if attrs.get("mc2_accuracy_mode") == "three_way":
            # FP8 per-tensor MC2 uses (G @ W + bias) * trunc19(s1*s2).
            # Two FP32 scales select the dynamic quant-matmul path, whose
            # FP32 bias is added AFTER dequantization. Encode the product to
            # select static T-T quantization and keep accumulator-bias semantics.
            scale = torch_npu.npu_trans_quant_param(
                (inputs["x1_scale"].float() * inputs["x2_scale"].float())
                .reshape(1)
                .contiguous()
            )
            gathered_x1_scale = None
        output = torch_npu.npu_quant_matmul(
            gathered,
            x2_eff,
            scale,
            offset=None,
            pertoken_scale=gathered_x1_scale,
            bias=inputs.get("bias"),
            output_dtype=out_dtype,
            group_sizes=list(attrs.get("group_sizes", [])),
        )
    if bool(attrs.get("gather_output", True)):
        return output, gathered
    return output


def mc2_cpu_golden(ctx, inputs, attrs):
    """AllGatherMatmulV2.get_cpu per-tensor FP8 reference."""
    x1 = inputs["x1"].float()
    gathered = torch.empty(
        (x1.shape[0] * ctx["world_size"], x1.shape[1]), dtype=torch.float32
    )
    ctx["dist"]._all_gather_base(gathered, x1)
    x2 = inputs["x2"].t() if attrs.get("is_trans_b", False) else inputs["x2"]
    out = torch.matmul(gathered, x2.float())
    if inputs.get("bias") is not None:
        out = out + inputs["bias"].float()
    # mc2_test scale_generate: truncate the product's low 13 mantissa bits.
    scale = inputs["x1_scale"].float() * inputs["x2_scale"].float()
    scale = (scale.contiguous().view(torch.int32) & -8192).view(torch.float32)
    out = out * scale.reshape(1)
    return (out, gathered) if attrs.get("gather_output", True) else out


def mc2_cpu_references(ctx, inputs, attrs):
    """Keep FP32 G and independently model the quantized cascade's final cast.

    Static per-tensor quant-matmul applies accumulator bias and the truncated
    scale before casting. All-gather itself only transports input values.
    """
    mathematical = mc2_cpu_golden(ctx, inputs, attrs)
    if attrs.get("mc2_accuracy_mode") != "three_way":
        return mathematical, None
    dtype = _torch_dtype(str(attrs.get("out_dtype", "float16")))
    if attrs.get("gather_output", True):
        output, gathered = mathematical
        return mathematical, (output.to(dtype).float(), gathered)
    return mathematical, mathematical.to(dtype).float()


def _make_tensor(shape, dtype_name: str, value_range, seed: int, device):
    torch.manual_seed(int(seed))
    dtype = _torch_dtype(dtype_name)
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


def _torch_dtype(dtype_name: str):
    dtype = str(dtype_name).lower()
    if dtype in ("fp8_e4m3fn", "float8_e4m3fn"):
        return torch.float8_e4m3fn
    if dtype in ("fp8_e5m2", "float8_e5m2"):
        return torch.float8_e5m2
    mapping = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "int8": torch.int8,
        "int32": torch.int32,
        "int64": torch.int64,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return mapping[dtype]
```

## 6. Examples

The following examples are called on the Ascend 950PR/950DT. Assume the communication domain has been initialized,`device` For the current rank of the NPU device,`hcomm_info` For the domain name,`world_size=2`; The same shape and calling order are used for all ranks.

```python
import torch
import cann_bench

x1 = torch.randn(16, 256, device=device).to(torch.float8_e4m3fn)
x2 = torch.randn(256, 128, device=device).to(torch.float8_e4m3fn)
x1_scale = torch.ones(1, dtype=torch.float32, device=device)
x2_scale = torch.ones(1, dtype=torch.float32, device=device)
y, gather_out = cann_bench.all_gather_matmul_v2(
    x1, x2, hcomm_info, world_size,
    bias=None, x1_scale=x1_scale, x2_scale=x2_scale,
    gather_output=True, is_trans_b=False, out_dtype="float16",
    x1_dtype="float8_e4m3fn", x2_dtype="float8_e4m3fn",
    x1_scale_dtype="float32", x2_scale_dtype="float32",
    block_size=0, group_sizes=[],
)
# y: [world_size * 16, 128]; gather_out: [world_size * 16, 256]
```
