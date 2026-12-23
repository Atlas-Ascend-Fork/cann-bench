# RotateQuant Operator API

## 1. Operator Overview

`rotate_quant` for the input tensor `x` rotation transformation, followed by symmetric dynamic quantization. This benchmark selects `float16/bfloat16 -> int8 + float32 scale` the path as the C->V operator benchmark: AIC performs rotation matrix multiplication, AIV performs dynamic quantization step by step and writes back to the output; V2C is used synchronously only for workspace/ping-pong flow control.

Applicable Products:

| Product | Whether it supports |
|------|----------|
| Ascend 950PR/Ascend 950DT | Not supported |
| Atlas A3 training series products / Atlas A3 inference series products | Supported |
| Atlas A2 training series products / Atlas A2 inference series products | Supported |
| Atlas 200I / 500 A2 inference products | Not supported |
| Atlas Inference Series Products | Not supported |
| Atlas Training Series Products | Not supported |

## 2. Operator Definition

Set `x` shape to `[m, n]`,`rotation` shape to `[k, k]`The rotation transformation is as follows:

$$
Y_{fp32} = (\operatorname{FP32}(x).\text{reshape}(*, k) @ \operatorname{FP32}(\text{rotation})).\text{reshape}(m, n),
\qquad Y = \operatorname{FP32}(\operatorname{cast}_{dtype(x)}(Y_{fp32}))
$$

Symmetric dynamic quantization per row:

$$
s_i = \frac{\max_{j \in [0,\ n-1]} |Y_{i,j}|}{C_{\text{MAX}}}, \qquad
y_{i,j} = \begin{cases}
\operatorname{round}(Y_{i,j}/s_i), & s_i > 0 \\
0, & s_i = 0
\end{cases}
$$

`C_MAX` In the int8 scenario, take 127; in the quint4x2 scenario, take 7. This benchmark fixes the int8 path, and the CPU golden version is executed with round and `[-127, 127]` cropping after normalization. The current benchmark fixes `alpha=0.0`No clamping is performed.

## 3. API Specification

### aclnn two-stage API

The first stage API retrieves the workspace size and executor:

```cpp
aclnnStatus aclnnRotateQuantGetWorkspaceSize(
  const aclTensor   *x,
  const aclTensor   *rotation,
  float              alpha,
  aclTensor         *yOut,
  aclTensor         *scaleOut,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

The second stage API executes the operator:

```cpp
aclnnStatus aclnnRotateQuant(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

### Parameters

| Parameter | Input/Output | dtype | format | shape | Description |
|------|-----------|-------|--------|-------|----------|
| `x` | Input | `BFLOAT16`,`FLOAT16` | `ND` | 2D | Input tensor to be quantized with rotation, supports discontinuous Tensors, does not support empty Tensors |
| `rotation` | Input | `BFLOAT16`,`FLOAT16` | `ND` | 2D | Rotation matrix, supports discontinuous Tensors, does not support empty Tensors |
| `alpha` | Input | `float` | - | Scalar | The clamping scale factor of the actual API; this benchmark fixes it to `0.0`Indicates no clamping. |
| `yOut` | Output | `INT8`,`INT32`,`FLOAT4_E2M1` | `ND` | 2D | Quantized output tensor, needs to be allocated in advance |
| `scaleOut` | Output | `FLOAT32`,`FLOAT8_E8M0` | `ND` | 1D | Scaling factor calculated by dynamic quantization, needs to be allocated in advance |

Benchmark abstract API:

```python
rotate_quant(x, rotation, alpha=0.0, y_dtype="int8") -> (y, scale)
```

## 4. Constraints

Atlas A2 / A3 product constraints are as follows:

- `x` The shape be `(M, N)`,`rotation` The shape be `(K, K)`, And `rotation` It must be a square matrix.
- `N` It must be a permutation of `K` An integer multiple of the `N` and must be divisible by 8.
- `x` and `rotation` The data types must be the same.
- `scaleOut` The shape must be `(M)`.
- `N` The range is `[128, 16000]`,`K` The range is `[16, 1024]`.
- When `yOut` is `INT8` When it is `(M, N)`; when `yOut` is `INT32` When it is `(M, N // 8)`.

This benchmark only covers `yOut=INT8`,`scaleOut=FLOAT32`,`x/rotation=BFLOAT16/FLOAT16`and fixes `alpha=0.0`.

## 5. Accuracy Requirements

This operator's accuracy determination follows [`benchmark_spec.md` §4.4](../../../docs/spec/benchmark_spec_en.md) It is defined in the same directory through conditional and threshold parameters. `proto.yaml` of `precision` Nodes, here are only specific considerations for this operator.

### Specific instructions for 5.1 operator

- **`scale` Threshold attribution**: Rules `input_dtype_inherited`.`scale` Its own dtype is FLOAT32, but its values are derived from NPU on BF16 / FP16 rotation matmul. The accuracy limit is constrained by the input dtype; directly using the FLOAT32 threshold `2^-13` will result in false negatives. The specific threshold can be found in `proto.yaml.precision.outputs[scale].threshold_per_input_dtype`(BF16→2^-7, FP16→2^-10).
- **`y` Threshold attribution**: Rules `int8_three_tier`Using default parameters (fatal = 2 / tolerance = 1 / bit_exact_ratio = 0.99).
- **`scale = 0` Boundaries**(All zeros input or amax= 0 in a certain line): Special handling by SPEC § 5 with smaller values. actual is fp32 noise. `~1e-5` Now switch to absolute error determination. No operator-specific logic.

## 6. Standard Golden Code

`golden.py` Use PyTorch to describe the int8 path of this benchmark. For complete implementation, see the same directory. `golden.py`The core logic is as follows:

```python
y_rot = torch.matmul(
    x.to(torch.float32).reshape(m, n // k, k),
    rotation.to(torch.float32),
).reshape(m, n)

c_max = 127.0
max_abs = torch.abs(y_rot).amax(dim=-1, keepdim=True)
scale = max_abs / c_max
normalized = torch.where(scale > 0, y_rot / scale, torch.zeros_like(y_rot))
y = torch.round(normalized).clamp(-c_max, c_max).to(torch.int8)
```

## 7. Additional Information

### Corresponding data for testing

- `tests/ut/op_host/test_rotate_quant_tiling.cpp`Covers the input of BF16 / FP16, and the output of INT8.`K=16/64/256/1024`,`N=128/256/1024` and other tiling scenarios, and include `N` cannot be `K` cannot be divided evenly.
- `tests/ut/op_kernel/test_rotate_quant.cpp`Includes two kernel UT paths: BF16 + INT8 and FP16 + INT8.

### Design of this benchmark case

`cases.yaml` Currently, there are 20 forward cases, covering: `bfloat16/float16` Input,`K=16/32/64/128/256/512/800/1000/1024`,`N=128` to `16000`, both meet `N % K == 0` and `N % 8 == 0`Among them, `M=1`powers of non-2 `M`,`N=K`,`N=2K`Multiple blocks.`N=16000` upper bounds and other scenarios are used to cover the tiling boundaries;`M=4, N=256, K=64` Align with small-scale BF16 / INT8 kernel UT paths. The large `N/K` case is controlled at a smaller `M`Avoid slow performance of CPU golden during agent debugging phase.

## Standard Golden Code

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


def rotate_quant(
    x: torch.Tensor,
    rotation: torch.Tensor,
    alpha: float = 0.0,
    y_dtype: str = "int8",
):
    """Torch golden for the selected rotate_quant int8 path."""
    if str(y_dtype).lower() != "int8":
        raise ValueError("This benchmark fixes rotate_quant y_dtype=int8")
    if alpha != 0.0:
        raise ValueError("This benchmark fixes rotate_quant alpha=0.0")
    if x.dim() != 2:
        raise ValueError(f"rotate_quant expects x to be 2D, got shape {list(x.shape)}")
    if rotation.dim() != 2 or rotation.shape[0] != rotation.shape[1]:
        raise ValueError(f"rotation must be square, got shape {list(rotation.shape)}")
    if rotation.dtype != x.dtype:
        raise ValueError(f"rotation dtype ({rotation.dtype}) must match x dtype ({x.dtype})")

    m, n = x.shape
    k = rotation.shape[0]
    if n % k != 0:
        raise ValueError(f"N ({n}) must be divisible by K ({k})")
    if n % 8 != 0:
        raise ValueError(f"N ({n}) must be divisible by 8")
    if n < 128 or n > 16000:
        raise ValueError(f"N ({n}) must be in [128, 16000]")
    if k < 16 or k > 1024:
        raise ValueError(f"K ({k}) must be in [16, 1024]")

    # AIC computes the rotation matmul with the cube unit's internal fp32
    # accumulator, but MatmulImpl's C tensor is typed DTYPE_X (see
    # op_kernel/rotate_quant.cpp: `using cType = MatmulType<..., DTYPE_X>`),
    # so the rotated result is truncated to x.dtype (fp16/bf16) when written
    # to the workspace GM buffer. The AIV quant stage then reads it back and
    # up-casts to fp32 with RoundMode::CAST_NONE (op_kernel/rotate_quant.h
    # `CopyInVector`). Skipping this fp16/bf16 round-trip overstates the
    # precision of the rotated activations before quantization.
    x_fp32 = x.to(torch.float32)
    rot_fp32 = rotation.to(torch.float32)
    y_rot_fp32 = torch.matmul(x_fp32.reshape(m, n // k, k), rot_fp32).reshape(m, n)
    y_rot = y_rot_fp32.to(x.dtype).to(torch.float32)

    # Per-row symmetric dynamic quant, matching op_kernel/rotate_quant.h AIV stage:
    #   scaleTmp      = amax_j |Y[i, j]|                       (ComputeReduceMax)
    #   quantScaleTmp = 127.0 / scaleTmp                        (Div constScale/scaleTmp)
    #   normalized    = Y * quantScaleTmp                       (Mul, broadcast)
    #   y             = round-to-nearest-even(normalized)       (Cast CAST_RINT)
    #   scaleOut      = scaleTmp * (1/127)                      (Mul constInvScale)
    # The reciprocal-multiply form (not Y / (amax/127)) and the 1/127 constant
    # are reproduced so fp32 rounding matches the kernel rather than an
    # algebraically-equal but numerically-different division.
    c_max = 127.0
    inv_c_max = float(1.0) / c_max
    max_abs = torch.abs(y_rot).amax(dim=-1, keepdim=True)
    quant_scale = torch.where(max_abs > 0, c_max / max_abs, torch.zeros_like(max_abs))
    normalized = y_rot * quant_scale
    # CAST_RINT is round-half-to-even; the symmetric scale keeps values within
    # [-127, 127] by construction, so the clamp is a defensive no-op.
    y = torch.round(normalized).clamp(-c_max, c_max).to(torch.int8)
    scale = (max_abs * inv_c_max).reshape(m).to(torch.float32)
    return y, scale
```
