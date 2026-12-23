# MatmulAlltoAll Operator API

## 1. Operator Overview

MatmulAlltoAll performs matrix multiplication with AllToAll in a collection communication fusion manner: first, perform matrix multiplication using local inputs and weights, then split the result by columns and distribute it to the target rank. The receiver concatenates along the row dimension to obtain the final result. This method is suitable for linear transformations and data redistribution in tensor parallelism. It supports FP16/BF16 non-quantization and MXFP8 quantization, with optional bias and weight transposition.

The semantic correspondence for non-quantization computation is as follows: `aclnnMatmulAlltoAll`For MXFP8 quantization, the correspondence is as follows: `aclnnQuantMatmulAlltoAll`The following describes the Python API on Ascend 950PR/950DT (A5).

## 2. Operator Definition

Assume the communication domain contains `p = world_size` Each rank`r` Is the current rank`s` Is the source rank. The input for each rank `X_s` is `[M, K]`, valid weight `W_s` is `[K, N]`.

$$
Z_s = X_s W_s + b_s
$$

$$
Y_r = \operatorname{Concat}_{\mathrm{dim}=0}\left(
Z_0[:,rN/p:(r+1)N/p],\ldots,Z_{p-1}[:,rN/p:(r+1)N/p]
\right)
$$

The result of local matrix multiplication `Z_s` is `[M, N]`. Each source rank distributes the result equally along `N` dimensions, with the `r` block is sent to the rank `r`result for each source rank being concatenated along the row dimension by the receiver to obtain the final result. `[p*M, N/p]` of `Y_r`.

`is_trans_x2=True` when `W_s = x2_s.T`Otherwise `W_s = x2_s`Optional bias is added to the local matrix multiplication result by columns before communication, and is distributed together with the result. It is not possible to add only the complete bias for the current rank after communication. AllToAll does not perform summation reduction.

The MXFP8 mode is represented by `x1_quant_mode=x2_quant_mode=6` . Each consecutive 32 elements share one E8M0 scale, with encoding `e` Corresponding to `2**(e-127)`; first, dequantize according to their respective scales `x1`,`x2` , then perform matrix multiplication and add FP32 bias, and finally convert to `out_dtype` for AllToAll. Weights must be stored and transposed according to `[N,K]` . The Dequant in the non-quantization mode is an identity transformation.

## 3. API Specification

### Prototype

```python
cann_bench.matmul_all_to_all(
    Tensor x1, Tensor x2, str hcomm_info, int world_size,
    Tensor? bias=None, bool is_trans_x2=False,
    Tensor? x1_scale=None, Tensor? x2_scale=None,
    int x1_quant_mode=0, int x2_quant_mode=0, int group_size=0,
    int scale_dtype=293, str? out_dtype=None
) -> Tensor y
```

### Inputs and Attributes

| Parameter | Type / Shape | Description |
| --- | --- | --- |
| `x1` | Tensor,`[M, K]` | Local matrix multiplication takes the left input, FP16/BF16 or FP8 E4M3FN/E5M2. |
| `x2` | Tensor,`[K, N]` or `[N, K]` | Local weights, non-quantization type is the same as `x1` ; MX can be independently selected as FP8/E4M3FN/E5M2, and the latter shape must be used. |
| `hcomm_info` | str | The name of the initialized HCCL communication domain. |
| `world_size` | int | The number of ranks in the communication domain must be consistent with the actual size of the communication domain. |
| `bias` | Optional Tensor`[N]` | Local column bias, default is `None`; For type constraints, see below. |
| `is_trans_x2` | bool | Whether to transpose during matrix multiplication, default value `x2`, default `False`; MX must be `True`. |
| `x1_scale` | Optional uint8 Tensor,`[M,ceil(K/64),2]` | MX left input E8M0 original exponential code, default is `None`. |
| `x2_scale` | Optional uint8 Tensor,`[N,ceil(K/64),2]` | MX transposed weight E8M0 original exponential code, default is `None`. |
| `x1_quant_mode` | int | By default, 0 represents non-quantization, while 6 represents MX. |
| `x2_quant_mode` | int | By default, 0 represents non-quantization, and MX is set to 6 simultaneously with the left input. |
| `group_size` | int | Default: 0; MX uses 4295032864. `32 + (1<<16) + (1<<32)`This corresponds to [1,1,32]. |
| `scale_dtype` | int | The default is 293. The scale of uint8 is interpreted as ACL and FLOAT8_E8M0; it is not a numerical scale. |
| `out_dtype` | str | default `None` The non-quantized input type should be used; MX must be... `float16` or `bfloat16`. |

### Output

| Output | Shape | Data Types | Description |
| --- | --- | --- | --- |
| `y` | `[p*M, N/p]` | Same as non-weighting. `x1` The same; MX consists of... `out_dtype` Specify | The matrix multiplication results received by the current rank and concatenated in the order of the source rank. |

### Data Types

| Input | Supported Types |
| --- | --- |
| `x1`,`x2` | float16, bfloat16, float8_e4m3fn, float8_e5m2 |
| `bias` | float16, bfloat16, float32; MX only float32 |
| `x1_scale`,`x2_scale` | uint8 (original exponential code of E8M0) |
| `y` | float16, bfloat16 |

### Constraints

- The quantization branch of this API is MXFP8, excluding K-C, FP4, or low-bit communication. The quantization mode must be configured in pairs as (6, 6), and both scales must be provided simultaneously.
- MX input does not allow empty tensors.`M >= 1`The formats of FP8 on both sides can be different. The offset is only supported for FP32. The last dimension of the scale is 2, and each element corresponds to 32 K elements. The tail group that is less than 64 still retains two scale slots.
- MX only supports `is_trans_x2=True`The output is converted to FP16/BF16 before communication. No quantization or reduction is performed during communication.

- The input is a two-dimensional ND tensor.`x1` No transposition is required.`x2` The effective reduced dimension must be equal to `K`.
- `N` It must be divisible by `p` Integer division;`M` It is not required that... `p` Integer division. Communication at the front end is split, and at the back end, it is concatenated.
- The input shape, data type, and communication attributes for each rank must be consistent; all ranks must participate in collective communication in the same order.
- On Ascend 950PR/950DT:`1 <= K <= 65535`,`2 <= N <= INT32_MAX`,`0 <= p*M <= INT32_MAX`; only allowed `M=0` empty tensor scenarios.
- In non-quantized mode. `x1`,`x2` and `y` Data types must be consistent. On Ascend 950PR/950DT, the bias input for FP16 can be FP16/FP32, and the bias input for BF16 can be BF16/FP32. `x2` and non-continuous layouts formed by transposes are supported.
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


"""A5 MatmulAlltoAll distributed golden, following mc2_test semantics."""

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
    if dtype_name == "uint8":
        return torch.randint(int(lo), int(hi) + 1, shape, dtype=torch.uint8).to(device)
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
    if attrs.get("is_quant", False):
        rank_seed = seed + 1009 * int(ctx["rank"])
        names = ("x1", "x2", "bias", "x1_scale", "x2_scale")
        inputs = {
            name: _tensor(shape, dtype, bounds, rank_seed + i * 37, device)
            for i, (name, shape, dtype, bounds) in enumerate(
                zip(names, shapes, dtypes, ranges)
            )
        }
        _validate_quant(ctx, inputs, attrs)
        return inputs
    # Distinct senders expose omitted peers and incorrect receive ordering.
    x1_seed = seed
    if attrs.get("mc2_accuracy_mode") == "three_way":
        x1_seed += int(ctx["rank"]) * 1000003
    bias = None
    if bool(attrs.get("is_bias", False)):
        bias = _tensor(
            shapes[2],
            dtypes[2],
            ranges[2] if len(ranges) > 2 else None,
            seed * 7,
            device,
        )
    return {
        "x1": _tensor(
            shapes[0], dtypes[0], ranges[0] if ranges else None, x1_seed, device
        ),
        "x2": _tensor(
            shapes[1], dtypes[1], ranges[1] if len(ranges) > 1 else None, seed, device
        ),
        "bias": bias,
    }


def _validate_quant(ctx, inputs, attrs):
    """Validate the supported A5 MXFP8 interface, including packed scale layout."""
    if (attrs.get("x1_quant_mode"), attrs.get("x2_quant_mode")) != (6, 6):
        raise ValueError("QuantMatmulAlltoAll requires MX quantization modes (6, 6)")
    if not attrs.get("is_trans_x2", False):
        raise ValueError("MX quantization requires is_trans_x2=True")
    if attrs.get("group_size") != 4295032864 or attrs.get("scale_dtype") != 293:
        raise ValueError("MX requires group_size=[1,1,32] and E8M0 scale_dtype=293")
    if attrs.get("out_dtype") not in ("float16", "bfloat16"):
        raise ValueError("out_dtype must be float16 or bfloat16")
    x1, x2 = inputs["x1"], inputs["x2"]
    allowed = (torch.float8_e4m3fn, torch.float8_e5m2)
    if x1.dtype not in allowed or x2.dtype not in allowed:
        raise ValueError("MX operands must use FP8 E4M3FN or E5M2")
    if x1.ndim != 2 or x2.ndim != 2:
        raise ValueError("MX operands must be two-dimensional")
    m, k = x1.shape
    n, weight_k = x2.shape
    p = int(ctx["world_size"])
    if p not in (2, 4, 8, 16) or m < 1 or not 1 <= k <= 65535 or weight_k != k:
        raise ValueError("Invalid MX operand dimensions or world_size")
    if n < 2 or n % p or p * m > 2147483647 or n > 2147483647:
        raise ValueError(
            "N must be divisible by world_size and output dimensions must fit INT32"
        )
    q = (k + 63) // 64
    for name, expected in (("x1_scale", (m, q, 2)), ("x2_scale", (n, q, 2))):
        value = inputs.get(name)
        if (
            value is None
            or value.dtype != torch.uint8
            or tuple(value.shape) != expected
        ):
            raise ValueError(f"{name} must be uint8 E8M0 codes of shape {expected}")
    bias = inputs.get("bias")
    if bias is not None and (bias.dtype != torch.float32 or tuple(bias.shape) != (n,)):
        raise ValueError("MX bias must be float32 of shape [N]")


def _mx_rows(values, codes):
    """Decode the two E8M0 bytes per 64 elements, each covering 32 K elements."""
    scales = torch.exp2(codes.float() - 127.0).flatten(-2).repeat_interleave(32, dim=-1)
    return values.float() * scales[..., : values.shape[-1]]


def _alltoall(ctx, out):
    world_size = int(ctx["world_size"])
    m, n = out.shape
    if n % world_size:
        raise ValueError(f"N={n} must be divisible by world_size={world_size}")
    sent = out.reshape(m, world_size, n // world_size).permute(1, 0, 2).contiguous()
    received = torch.empty_like(sent)
    ctx["dist"].all_to_all_single(received, sent)
    return received.reshape(m * world_size, n // world_size)


def _quant_matmul(inputs):
    x1 = _mx_rows(inputs["x1"], inputs["x1_scale"])
    weight = _mx_rows(inputs["x2"], inputs["x2_scale"]).t()
    out = torch.matmul(x1, weight)
    if inputs.get("bias") is not None:
        out = out + inputs["bias"].float()
    return out


def mc2_distributed_golden(ctx, inputs, attrs):
    """Local matmul followed by documented N-split/M-concat all-to-all."""
    if attrs.get("is_quant", False):
        _validate_quant(ctx, inputs, attrs)
        return _alltoall(ctx, _quant_matmul(inputs).to(_dtype(attrs["out_dtype"])))
    x2 = inputs["x2"].t() if bool(attrs.get("is_trans_x2", False)) else inputs["x2"]
    out = torch.matmul(inputs["x1"], x2)
    bias = inputs.get("bias")
    if bias is not None:
        out = (
            (out.to(torch.float32) + bias.float()).to(out.dtype)
            if bias.dtype == torch.float32
            else out + bias
        )
    world_size = int(ctx["world_size"])
    m, n = out.shape[-2:]
    if n % world_size:
        raise ValueError(f"N={n} must be divisible by world_size={world_size}")
    sent = out.reshape(m, world_size, n // world_size).permute(1, 0, 2).contiguous()
    received = torch.empty_like(sent)
    ctx["dist"].all_to_all_single(received, sent)
    return received.reshape(m * world_size, n // world_size)


def mc2_cpu_golden(ctx, inputs, attrs):
    """Independent FP32 math and CPU communication, with no output rounding."""
    if attrs.get("is_quant", False):
        _validate_quant(ctx, inputs, attrs)
        return _alltoall(ctx, _quant_matmul(inputs))
    fp32_inputs = {
        key: value.float() if value is not None else None
        for key, value in inputs.items()
    }
    return mc2_distributed_golden(ctx, fp32_inputs, attrs)


def mc2_cpu_references(ctx, inputs, attrs):
    """Return FP32 G and a separately communicated low-precision stage model.

    The native cascade rounds matmul, optionally adds bias and rounds again,
    then performs an exact all-to-all permutation. Neither CPU path depends
    on the candidate or the NPU cascade output.
    """
    if bool(attrs.get("is_quant", False)):
        mathematical = mc2_cpu_golden(ctx, inputs, attrs)
        # A final elementwise cast commutes with the exact all-to-all permutation.
        # This preserves the NPU order (cast before exchange) without a second
        # CPU collective or any dependence on the NPU/candidate output.
        return mathematical, mathematical.to(_dtype(attrs["out_dtype"])).float()
    if int(ctx["world_size"]) != 2:
        return mc2_cpu_golden(ctx, inputs, attrs), None

    x2 = inputs["x2"].float()
    x2_eff = x2.t() if bool(attrs.get("is_trans_x2", False)) else x2
    local = torch.matmul(inputs["x1"].float(), x2_eff)
    dtype = inputs["x1"].dtype
    rounded = local.to(dtype).float()
    bias = inputs.get("bias")
    if bias is not None:
        local = local + bias.float()
        rounded = (rounded + bias.float()).to(dtype).float()
    mathematical = _alltoall(ctx, local)
    stage_rounded = _alltoall(ctx, rounded)
    return mathematical, stage_rounded


def mc2_call_candidate(candidate, ctx, inputs, attrs):
    if attrs.get("is_quant", False):
        _validate_quant(ctx, inputs, attrs)
        return candidate(
            inputs["x1"],
            inputs["x2"],
            ctx["hcomm_info"],
            int(ctx["world_size"]),
            bias=inputs.get("bias"),
            is_trans_x2=True,
            x1_scale=inputs["x1_scale"],
            x2_scale=inputs["x2_scale"],
            x1_quant_mode=6,
            x2_quant_mode=6,
            group_size=attrs["group_size"],
            scale_dtype=attrs["scale_dtype"],
            out_dtype=attrs["out_dtype"],
        )
    return candidate(
        inputs["x1"],
        inputs["x2"],
        ctx["hcomm_info"],
        int(ctx["world_size"]),
        bias=inputs.get("bias"),
        is_trans_x2=bool(attrs.get("is_trans_x2", False)),
    )
```

## 6. Examples

The following examples are called on the Ascend 950PR/950DT. Assume the communication domain has been initialized,`device` For the current rank of the NPU device,`hcomm_info` For the domain name,`world_size=2`; The same shape and calling order are used for all ranks.

```python
import torch
import cann_bench

x1 = torch.randn(16, 256, dtype=torch.float16, device=device)
x2 = torch.randn(256, 128, dtype=torch.float16, device=device)
y = cann_bench.matmul_all_to_all(
    x1, x2, hcomm_info, world_size, bias=None, is_trans_x2=False,
)
# y: [world_size * 16, 128 // world_size]
```
