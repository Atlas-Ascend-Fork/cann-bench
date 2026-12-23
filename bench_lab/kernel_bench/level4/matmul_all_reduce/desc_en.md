# MatmulAllReduce Operator API

## 1. Operator Overview

MatmulAllReduce combines local matrix multiplication with AllReduce collective communication for parallel tensor computation and aggregation of results for each rank. Supports FP16 / BF16 non-quantized matrix multiplication, as well as INT8 per-token/per-channel quantized matrix multiplication; output is summed within the communication domain and distributed to all ranks

Non-quantized semantic correspondence `aclnnMatmulAllReduce`, INT8 semantic correspondence `aclnnQuantMatmulAllReduceV4`The following describes the Python API, excluding low-bit communication quantization

## 2. Operator Definition

Assume the communication domain contains `p = world_size` ranks, numbered as `0` to `p-1`.`X_r` Left input for the current rank, last dimension is `K`; valid weights `W_r` is `[K, N]`.`is_trans_b=True` when `W_r = x2_r.T`Otherwise `W_r = x2_r`.

### Non-quantization.

$$
L_r = X_r W_r + b_r, \qquad Y_r = \sum_{s=0}^{p-1} L_s
$$

Bias values are added after matrix multiplication for each rank, and then used in AllReduce. When the bias is omitted, it is set to zero. When the same non-zero bias is provided for all ranks, it will be accumulated during the reduction process. `p` Bias values cannot be equivalent to adding them only once during the reduction process.

### INT8 per-token/per-channel

$$
Q_r = \operatorname{INT32}(X_r)\operatorname{INT32}(W_r) + b_r
$$

$$
L_r = Q_r \odot s_r[:,\mathrm{None}] \odot t_r[\mathrm{None},:] + x3_r,
\qquad Y_r^{\mathrm{math}} = \sum_{s=0}^{p-1}L_s
$$

Here, the left input is flattened into row dimensions, excluding the last dimension:`s_r` For the per-token scale,`t_r` For the per-channel scale. The INT32 bias is added before inverse quantization, with optional residual `x3` Added after inverse quantization and before collective communication; omitted biases or residuals are treated as zero.`D` Derived from… `out_dtype` Specified, communication is not quantized additionally to INT8.

The above mathematical expressions correspond to the FP32 reference G. In actual low-precision cascading, the result of the inverse quantization matrix multiplication is first converted to D,
then the optional x3 addition is performed and converted to D, and finally AllReduce and SUM are processed using D. The two cards independent CPU stage is referenced in H.
These rounding boundaries are simulated (inverse quantization scales by channel and token), and cannot be replaced by a single conversion at the final output.

Two-dimensional input `[M, K]` The output of is `[M, N]`; three-dimensional input `[B, S, K]` The output of is `[B, S, N]`AllReduce does not change the output shape, and all ranks obtain the same summation result.

## 3. API Specification

### Prototype

```python
cann_bench.matmul_all_reduce(
    Tensor x1, Tensor x2, str hcomm_info, int world_size,
    str reduce_op="sum", Tensor? bias=None, bool is_trans_b=False,
    Tensor? dequant_scale=None, Tensor? pertoken_scale=None,
    Tensor? x3=None, str out_dtype="float16"
) -> Tensor y
```

### Inputs and Attributes

| Parameter | Type / Shape | Description |
| --- | --- | --- |
| `x1` | Tensor,`[M, K]` or `[B, S, K]` | Local matrix multiplied by left input. |
| `x2` | Tensor,`[K, N]` or `[N, K]` | Local weights, where the latter shape is used for transpose mode. |
| `hcomm_info` | str | The name of the initialized HCCL communication domain. |
| `world_size` | int | The number of ranks in the communication domain must be consistent with the actual size of the communication domain. |
| `reduce_op` | str | Reduction operation, only supported `"sum"`. |
| `bias` | Optional Tensor`[N]` | Unquantized versus `x1` Type consistency; when INT8 is quantized, it becomes INT32. Default. `None`. |
| `is_trans_b` | bool | Whether to transpose during matrix multiplication, default value `x2`, default `False`. |
| `dequant_scale` | Optional Tensor`[N]` | The per-channel scale of INT8 is FP32 / BF16; when not quantized `None`. |
| `pertoken_scale` | Optional FP32 Tensor,`[M]` or `[B*S]` | The per-token scale of INT8; non-quantified `None`. |
| `x3` | Optional Tensor, same shape as `y` Same shape | INT8 is the locally residual after inverse quantization, consistent with the output data type; not used for the non-quantization API. |
| `out_dtype` | str | Output type of INT8,`float16` or `bfloat16`, default `float16`; Non-quantized output is consistent with `x1` type. |

### Data type and output

| Pattern | `x1` / `x2` | `bias` | `y` |
| --- | --- | --- | --- |
| Last dimension of non-quantized FP16 is | Is all `float16` | `float16` or `None` | `float16` |
| Last dimension of non-quantized BF16 is | Is all `bfloat16` | `bfloat16` or `None` | `bfloat16` |
| INT8 per-token/per-channel | Is all `int8` | `int32` or `None` | `float16` or `bfloat16` |

Output `y` The last dimension of is `N`, and the remaining dimensions are `x1` Consistent.

### Constraints

- The input should be in ND format.`x1` If it is two-dimensional or three-dimensional, no transposing is required.`x2` It should be two-dimensional, support transposition, and the effective contraction dimension must be equal to... `K`.
- The results of matrix multiplication for each rank must have the same shape and data type; all ranks must be arranged in the same order in AllReduce. The values of local input, weights, bias, and residual do not need to be the same.
- INT8 must be provided in per-token/per-channel format. `pertoken_scale` and `dequant_scale`The former is broadcasted row by row, while the latter is broadcasted column by column.`x3` It has the exact same shape as the output, without broadcasting.
- Non-quantified forms do not use quantization scales or residual parameters.`M`,`B*S`,`K`,`N` must not exceed `INT32_MAX`.
- INT8 format does not support empty tensors.`x1` and `x2` The size of the last physical dimension must not exceed 65535.
- The above native APIs are supported on Ascend 950PR/950DT for cards with 1, 2, 4, 8, 16, 32, 64. On Atlas A2, 1, 2, 4, 8 cards are supported, requiring HCCS all mesh networking. Other data types or quantization modes of different products are not defined by this Python API.

## 4. Accuracy Requirements

All outputs of ranks must meet the requirements for shape, dtype, and optional outputs. When third-party comparisons are enabled, the results of CPU and FP32 with the same input are used as a reference: the maximum error of the candidate's large value range must not exceed 10 times the device cascade, while the average error, total error, and all RMSE must not exceed 2 times the cascade.

Finite values can also satisfy `abs(candidate-golden) <= atol + rtol*abs(golden)` elementwise, so a zero cascade error does not require bit-for-bit equality. Effective comparison types FP16 / BF16 / FP32 `rtol` respectively. `2^-10`,`2^-7`,`2^-23`,`atol` respectively. `1e-5`,`1e-5`,`1e-9`Explicit FP32 comparisons and FP8 auxiliary outputs use FP32 tolerances, and cannot be relaxed according to the input FP8 type.

The lower value range for FP16/BF16 is `1e-3`FP32 is `1e-6`When there are no fewer than 100000 small value elements, the number of small value overshooting cannot exceed 2 times the cascade level; the counting boundaries and absolute error thresholds remain unchanged. Structural, NaN / positive and negative infinity masks, and finite error statistical checks are always valid, and tolerance branches cannot bypass these checks.

Cascade reference accepts independent fixed-precision checks based on the actual output type; when the reference fails, the score is unavailable and does not count as a candidate compilation error. Historical cases without three-way comparison enabled retain the original relative error procedure. For complete judgment and comparison type rules, see [Three-Way Accuracy Guidelines](../../../../docs/guide/mc2_accuracy_en.md).

For non-quantified cards, the path from INT8 to FP16/BF16 uses a separate CPU stage. Reference H checks for cascaded reference health.
H does not read the candidate or NPU output, does not replace the mathematical G, and does not change the candidate error ratio, threshold, or scoring rules.
Other card numbers or unmodeled dtype retain their original reference checks. If the reference gating fails, no candidate is executed, and it cannot be recorded as a candidate accuracy failure.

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


from typing import Optional

import torch


def _dtype_from_name(dtype_name: str):
    dtype = str(dtype_name).lower()
    if dtype in ("fp16", "float16"):
        return torch.float16
    if dtype in ("bf16", "bfloat16"):
        return torch.bfloat16
    if dtype in ("fp32", "float32"):
        return torch.float32
    if dtype in ("int32",):
        return torch.int32
    if dtype == "int8":
        return torch.int8
    if dtype in ("int64",):
        return torch.int64
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def _make_tensor(shape, dtype_name: str, value_range, seed: int, device):
    if shape is None:
        return None
    torch.manual_seed(int(seed))
    dtype = _dtype_from_name(dtype_name)
    if value_range is None:
        value_range = [0, 1]
    lo, hi = value_range
    if dtype.is_floating_point:
        tensor = (
            torch.empty(shape, dtype=torch.float32)
            .uniform_(float(lo), float(hi))
            .to(dtype)
        )
    else:
        tensor = torch.randint(int(lo), int(hi) + 1, shape, dtype=dtype)
    return tensor.to(device)


def mc2_make_rank_inputs(ctx, case_payload):
    """Preserve legacy seeds; distinguish A5 rank inputs for communication checks."""
    shapes = case_payload["input_shapes"]
    dtypes = case_payload["dtypes"]
    ranges = case_payload.get("value_ranges") or []
    attrs = case_payload["attrs"]
    rank = int(ctx["rank"])
    device = ctx["device"]
    seed = int(attrs.get("seed", 1))
    if attrs.get("quantized", False):
        seed += rank

    x1_seed = seed
    if (
        not attrs.get("quantized", False)
        and attrs.get("mc2_accuracy_mode") == "three_way"
    ):
        x1_seed += rank * 1000003
    x1 = _make_tensor(
        shapes[0], dtypes[0], ranges[0] if ranges else None, x1_seed, device
    )
    x2 = _make_tensor(
        shapes[1], dtypes[1], ranges[1] if len(ranges) > 1 else None, seed, device
    )
    bias = None
    if bool(attrs.get("is_bias", False)) and len(shapes) > 2 and shapes[2] is not None:
        bias = _make_tensor(
            shapes[2],
            dtypes[2],
            ranges[2] if len(ranges) > 2 else None,
            seed * 7,
            device,
        )
    inputs = {"x1": x1, "x2": x2, "bias": bias}
    if attrs.get("quantized", False):
        for index, name in ((3, "dequant_scale"), (4, "pertoken_scale"), (5, "x3")):
            inputs[name] = _make_tensor(
                shapes[index], dtypes[index], ranges[index], seed * (index + 3), device
            )
    return inputs


def matmul_all_reduce(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    hcomm_info: str = "",
    world_size: int = 1,
    reduce_op: str = "sum",
    is_trans_b: bool = False,
) -> torch.Tensor:
    """Single-process CPU reference for the MC2 matmul all-reduce task."""
    del hcomm_info
    if reduce_op != "sum":
        raise ValueError(f"Unsupported reduce_op: {reduce_op}")
    x2_eff = x2.t() if is_trans_b else x2
    out = torch.matmul(x1.float(), x2_eff.float())
    if bias is not None:
        out = out + bias.float()
    # Single-process fallback assumes all ranks have identical seeded inputs.
    return out * int(world_size)


def mc2_distributed_golden(ctx, inputs, attrs):
    """Distributed HCCL baseline for MatmulAllReduce.

    Use torch.addmm for fused matmul+bias to match the MC2 kernel's
    cube-unit behavior (bias added in fp32 accumulator before truncation).
    """
    x2 = inputs["x2"]
    x2_eff = x2.t() if bool(attrs.get("is_trans_b", False)) else x2
    bias = inputs.get("bias")
    if attrs.get("quantized", False):
        shape = inputs["x1"].shape
        out = (
            ctx["torch_npu"]
            .npu_quant_matmul(
                inputs["x1"].reshape(-1, shape[-1]),
                x2_eff,
                inputs["dequant_scale"].reshape(-1),
                pertoken_scale=inputs["pertoken_scale"].reshape(-1),
                bias=bias,
                output_dtype=_dtype_from_name(attrs["out_dtype"]),
            )
            .reshape(*shape[:-1], x2_eff.shape[-1])
        )
        if inputs.get("x3") is not None:
            out = out + inputs["x3"]
        _all_reduce_sum(ctx, out, attrs)
        return out
    if bias is not None:
        out = torch.addmm(bias, inputs["x1"], x2_eff)
    else:
        out = torch.matmul(inputs["x1"], x2_eff)
    _all_reduce_sum(ctx, out, attrs)
    return out


def _all_reduce_sum(ctx, tensor: torch.Tensor, attrs):
    reduce_op = str(attrs.get("reduce_op", "sum")).lower()
    if reduce_op != "sum":
        raise ValueError(f"Unsupported reduce_op: {reduce_op}")
    ctx["dist"].all_reduce(tensor, op=ctx["dist"].ReduceOp.SUM)


def _quant_matmul_int32(inputs, attrs):
    """Accumulate integer bias before dequantization, shared by G and H."""
    x2 = inputs["x2"].t() if attrs.get("is_trans_b", False) else inputs["x2"]
    out = torch.matmul(inputs["x1"].to(torch.int32), x2.to(torch.int32))
    if inputs.get("bias") is not None:
        out = out + inputs["bias"]
    return out


def _quant_math_local(accumulator, inputs):
    """Preserve the mathematical golden's FP32 token-then-channel order."""
    out = accumulator
    shape = out.shape
    out = (
        out.float().reshape(-1, shape[-1])
        * inputs["pertoken_scale"].float().reshape(-1, 1)
    ).reshape(shape)
    out = out * inputs["dequant_scale"].float().reshape(-1)
    if inputs.get("x3") is not None:
        out = out + inputs["x3"].float()
    return out


def mc2_cpu_golden(ctx, inputs, attrs):
    """QuantMatmulAllReduceV4.get_cpu INT8 path: INT32 GEMM then FP32 scales."""
    if not attrs.get("quantized", False):
        fp32 = {
            key: value.float() if value is not None else None
            for key, value in inputs.items()
        }
        return mc2_distributed_golden(ctx, fp32, attrs)
    out = _quant_math_local(_quant_matmul_int32(inputs, attrs), inputs)
    _all_reduce_sum(ctx, out, attrs)
    return out


def mc2_cpu_references(ctx, inputs, attrs):
    """Return FP32 math and an independent two-rank, stage-rounded cascade.

    Native addmm fuses bias before rounding. INT8 quant matmul instead rounds
    after dequantization and again after optional x3 addition. HCCL SUM rounds
    the two low-precision local outputs once more. H is computed only from
    CPU inputs for reference health; candidate scoring still uses unchanged G.
    More than two ranks require a separately verified reduction-tree model.
    """
    if int(ctx["world_size"]) != 2:
        return mc2_cpu_golden(ctx, inputs, attrs), None

    if attrs.get("quantized", False):
        dtype = _dtype_from_name(attrs["out_dtype"])
        if dtype not in (torch.float16, torch.bfloat16) or any(
            inputs[name].dtype != torch.int8 for name in ("x1", "x2")
        ):
            return mc2_cpu_golden(ctx, inputs, attrs), None
        accumulator = _quant_matmul_int32(inputs, attrs)
        local = _quant_math_local(accumulator, inputs)
        # Quant matmul scales channels before tokens and materializes D output.
        shape = accumulator.shape
        rounded = accumulator.float() * inputs["dequant_scale"].float().reshape(-1)
        rounded = (
            rounded.reshape(-1, shape[-1])
            * inputs["pertoken_scale"].float().reshape(-1, 1)
        ).reshape(shape)
        rounded = rounded.to(dtype).float()
        if inputs.get("x3") is not None:
            rounded = (rounded + inputs["x3"].float()).to(dtype).float()
        _all_reduce_sum(ctx, local, attrs)
        _all_reduce_sum(ctx, rounded, attrs)
        return local, rounded.to(dtype).float()

    x2_eff = inputs["x2"].t() if bool(attrs.get("is_trans_b", False)) else inputs["x2"]
    local = torch.matmul(inputs["x1"].float(), x2_eff.float())
    bias = inputs.get("bias")
    if bias is not None:
        local = local + bias.float()
    dtype = inputs["x1"].dtype
    rounded = local.to(dtype).float()
    _all_reduce_sum(ctx, local, attrs)
    _all_reduce_sum(ctx, rounded, attrs)
    return local, rounded.to(dtype).float()


def mc2_call_candidate(candidate, ctx, inputs, attrs):
    """Call task candidate with the MatmulAllReduce argument contract."""
    if attrs.get("quantized", False):
        return candidate(
            inputs["x1"],
            inputs["x2"],
            ctx["hcomm_info"],
            ctx["world_size"],
            reduce_op=attrs.get("reduce_op", "sum"),
            bias=inputs.get("bias"),
            is_trans_b=bool(attrs.get("is_trans_b", False)),
            dequant_scale=inputs["dequant_scale"],
            pertoken_scale=inputs["pertoken_scale"],
            x3=inputs.get("x3"),
            out_dtype=attrs["out_dtype"],
        )
    try:
        return candidate(
            inputs["x1"],
            inputs["x2"],
            ctx["hcomm_info"],
            ctx["world_size"],
            reduce_op=attrs.get("reduce_op", "sum"),
            bias=inputs.get("bias"),
            is_trans_b=bool(attrs.get("is_trans_b", False)),
        )
    except TypeError:
        return candidate(
            inputs["x1"],
            inputs["x2"],
            ctx["hcomm_info"],
            ctx["world_size"],
            attrs.get("reduce_op", "sum"),
            inputs.get("bias"),
            bool(attrs.get("is_trans_b", False)),
        )
```

## 6. Examples

The following examples are called on the Ascend 950PR/950DT. Assume the communication domain has been initialized,`device` For the current rank of the NPU device,`hcomm_info` For the domain name,`world_size=2`; The same shape and calling order are used for all ranks.

```python
import torch
import cann_bench

x1 = torch.randint(-8, 8, (16, 256), dtype=torch.int8).to(device)
x2 = torch.randint(-8, 8, (256, 128), dtype=torch.int8).to(device)
bias = torch.zeros(128, dtype=torch.int32, device=device)
pertoken_scale = torch.full((16,), 0.01, dtype=torch.float32, device=device)
dequant_scale = torch.full((128,), 0.01, dtype=torch.float32, device=device)
x3 = torch.zeros(16, 128, dtype=torch.float16, device=device)
y = cann_bench.matmul_all_reduce(
    x1, x2, hcomm_info, world_size,
    reduce_op="sum", bias=bias, is_trans_b=False,
    dequant_scale=dequant_scale, pertoken_scale=pertoken_scale,
    x3=x3, out_dtype="float16",
)
# y: [16, 128], all ranks obtain the same reduced results.
```
