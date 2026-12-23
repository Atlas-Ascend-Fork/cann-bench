# AllGatherMatmul Operator API

## 1. Operator Overview

AllGatherMatmul integrates collection communication and matrix multiplication with AllGather. This is suitable for scenarios where parallel tensor processing involves aggregating inputs of different ranks first, followed by linear transformation using local weights. Supports FP16/BF16 inputs, optional bias, weight transposition, and output of aggregated results.

Corresponding calculation semantics `aclnnAllGatherMatmul`The following describes the Python API.

## 2. Operator Definition

Assume the communication domain contains `p = world_size` ranks, numbered as `0` to `p-1`. Inputs for each rank `X_r` is `[M, K]`, valid weight `W_r` is `[K, N]`.`is_trans_b=True` When,`W_r = x2_r.T`Otherwise `W_r = x2_r`.

$$
G = \operatorname{Concat}_{\mathrm{dim}=0}(X_0, X_1, \ldots, X_{p-1})
$$

$$
Y_r = G W_r + b_r
$$

`G` concatenated along the row dimension according to the order of the communication domain ranks, with a shape of `[p*M, K]`;`Y_r` is `[p*M, N]`.Omitted `bias` Bias is not applied when omitted. Bias is broadcasted column by column and added after local matrix multiplication, not participating in AllGather.

Each rank gets the same `G`The weights and biases can be different, so there is no requirement for them to be the same for each rank. `Y_r` The same.

## 3. API Specification

### Prototype

```python
cann_bench.all_gather_matmul(
    Tensor x1, Tensor x2, str hcomm_info, int world_size,
    Tensor? bias=None, bool gather_output=True, bool is_trans_b=False
) -> Tensor | (Tensor y, Tensor gather_out)
```

### Inputs and Attributes

| Parameter | Type / Shape | Description |
| --- | --- | --- |
| `x1` | Tensor,`[M, K]` | The input for the current rank, either FP16 or BF16. |
| `x2` | Tensor,`[K, N]` or `[N, K]` | Local weights, with the same type as... `x1` The latter shape is used for transpose mode. |
| `hcomm_info` | str | The name of the initialized HCCL communication domain. |
| `world_size` | int | The number of ranks in the communication domain must be consistent with the actual size of the communication domain. |
| `bias` | Optional Tensor`[N]` | Column bias, with the same type as... `x1` The same, default value `None`. |
| `gather_output` | bool | Whether to return the aggregate result of AllGather at the same time, default value `True`. |
| `is_trans_b` | bool | Whether to transpose during matrix multiplication, default value `x2`, default `False`Do not transpose `x1`. |

### Output

| Output | Shape | Data Types | Description |
| --- | --- | --- | --- |
| `y` | `[p*M, N]` | and `x1` same | The matrix multiplication result calculated using the weights of the current rank. |
| `gather_out` | `[p*M, K]` | and `x1` same | The original input aggregated in rank order, without matrix multiplication or bias. |

`gather_output=True` Return when... `(y, gather_out)`For... `False` Only return when... `y`.

### Constraints

- `x1`,`x2` All are two-dimensional ND tensors;`x1` Transpose is not supported;`x2` Two-axis transpose is supported.
- The shape and data type of each rank must be the same; all ranks must participate in communication in the same order. `x1` The shape and data type must be the same; all ranks must participate in collective communication in the same order.
- The contraction dimension of valid weights must equal... `K`, And `256 <= K < 65535`.`M` The number of rows per rank, not required to be divisible by... `p` Integer division.
- Ascend 950PR/950DT supports non-zero offsets; the native API for Atlas A2 / A3 does not support non-zero offsets yet.
- Ascend 950PR/950DT is supported for `p` 2, 4, 8, 16, 32, 64. Only HCCS with all-mesh networking is supported. The total data volume for AllGather `p*M*K*sizeof(x1.dtype)` must not exceed `63*256 MB`The actual usable upper limit is also affected by the shape.
- Atlas A2 supports 2, 4, and 8 cards. Atlas A3 supports 2, 4, 8, 16, and 32 cards. The communication topology constraints of different products cannot be substituted for each other.

## 4. Accuracy Requirements

All outputs of ranks must meet the requirements for shape, dtype, and optional outputs. When third-party comparisons are enabled, the results of CPU and FP32 with the same input are used as a reference: the maximum error of the candidate's large value range must not exceed 10 times the device cascade, while the average error, total error, and all RMSE must not exceed 2 times the cascade.

Finite values can also satisfy `abs(candidate-golden) <= atol + rtol*abs(golden)` elementwise, so a zero cascade error does not require bit-for-bit equality. Effective comparison types FP16 / BF16 / FP32 `rtol` respectively. `2^-10`,`2^-7`,`2^-23`,`atol` respectively. `1e-5`,`1e-5`,`1e-9`Explicit FP32 comparisons and FP8 auxiliary outputs use FP32 tolerances, and cannot be relaxed according to the input FP8 type.

The lower value range for FP16/BF16 is `1e-3`FP32 is `1e-6`When there are no fewer than 100000 small value elements, the number of small value overshooting cannot exceed 2 times the cascade level; the counting boundaries and absolute error thresholds remain unchanged. Structural, NaN / positive and negative infinity masks, and finite error statistical checks are always valid, and tolerance branches cannot bypass these checks.

The cascaded reference models for two cards FP16 / BF16 accept an independent CPU phased rounding model verification: the matrix multiplication output is converted back to the input type, and after adding a bias, rounding is performed. This model is only used for reference health checks. The candidate error remains relative to the unrounded CPU and FP32 mathematical references, without widening the global threshold. Scoring is not available when the reference becomes invalid, and it is not considered a candidate compilation error. The relative error process for historical cases where the third-party mode is not enabled remains unchanged. For complete judgment and comparison type rules, see [Three-Way Accuracy Guidelines](../../../../docs/guide/mc2_accuracy_en.md).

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
from typing import Optional, Union, Tuple


def all_gather_matmul(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    hcomm_info: str = "",
    world_size: int = 1,
    gather_output: bool = True,
    is_trans_b: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Single-process CPU reference for the MC2 all-gather matmul task.

    The real benchmark path for cases with ``mc2_distributed: true`` uses
    ``MC2DistributedEvaluator`` and HCCL. This function keeps the task usable
    for metadata inspection and golden-only smoke checks.
    """
    del hcomm_info
    x2_eff = x2.t() if is_trans_b else x2
    gathered = torch.cat([x1] * int(world_size), dim=0)
    out = torch.matmul(gathered.float(), x2_eff.float())
    if bias is not None:
        out = out + bias.float()
    out = out.to(x1.dtype)
    if gather_output:
        return out, gathered
    return out


def mc2_distributed_golden(ctx, inputs, attrs):
    """Distributed golden hook used by MC2DistributedEvaluator."""
    dist = ctx["dist"]
    x1 = inputs["x1"]
    x2 = inputs["x2"]
    bias = inputs.get("bias")
    world_size = int(ctx["world_size"])
    gather_shape = [x1.shape[0] * world_size] + list(x1.shape[1:])
    gathered = torch.empty(gather_shape, dtype=x1.dtype, device=x1.device)
    dist._all_gather_base(gathered, x1)
    x2_eff = x2.t() if bool(attrs.get("is_trans_b", False)) else x2
    out = torch.matmul(gathered, x2_eff)
    if bias is not None:
        out = out + bias
    if bool(attrs.get("gather_output", False)):
        return out, gathered
    return out


def mc2_cpu_golden(ctx, inputs, attrs):
    """CPU/Gloo FP32 reference, without intermediate output rounding."""
    fp32 = {
        key: value.float() if value is not None else None
        for key, value in inputs.items()
    }
    return mc2_distributed_golden(ctx, fp32, attrs)


def mc2_cpu_references(ctx, inputs, attrs):
    """Return FP32 math and an independent model of the native rounding stages.

    AllGather copies the input exactly. The native cascade rounds the matmul
    output to the input dtype, then rounds again after optional bias addition.
    Only reference health uses this second result; candidate error metrics
    retain the unrounded FP32 mathematical reference.
    """
    dtype = inputs["x1"].dtype
    if int(ctx["world_size"]) != 2 or dtype not in (torch.float16, torch.bfloat16):
        return mc2_cpu_golden(ctx, inputs, attrs), None

    x1 = inputs["x1"].float()
    gathered = torch.empty(
        (x1.shape[0] * int(ctx["world_size"]), x1.shape[1]),
        dtype=torch.float32,
        device=x1.device,
    )
    ctx["dist"]._all_gather_base(gathered, x1)
    weight = inputs["x2"].float()
    if bool(attrs.get("is_trans_b", False)):
        weight = weight.t()
    mathematical = torch.matmul(gathered, weight)
    staged = mathematical.to(dtype).float()
    bias = inputs.get("bias")
    if bias is not None:
        mathematical = mathematical + bias.float()
        staged = (staged + bias.float()).to(dtype).float()
    if bool(attrs.get("gather_output", False)):
        return (mathematical, gathered), (staged, gathered)
    return mathematical, staged
```

## 6. Examples

The following examples are called on the Ascend 950PR/950DT. Assume the communication domain has been initialized,`device` For the current rank of the NPU device,`hcomm_info` For the domain name,`world_size=2`; The same shape and calling order are used for all ranks.

```python
import torch
import cann_bench

x1 = torch.randn(16, 256, dtype=torch.float16, device=device)
x2 = torch.randn(256, 128, dtype=torch.float16, device=device)
y, gather_out = cann_bench.all_gather_matmul(
    x1, x2, hcomm_info, world_size,
    bias=None, gather_output=True, is_trans_b=False,
)
# y: [world_size * 16, 128]; gather_out: [world_size * 16, 256]
```
