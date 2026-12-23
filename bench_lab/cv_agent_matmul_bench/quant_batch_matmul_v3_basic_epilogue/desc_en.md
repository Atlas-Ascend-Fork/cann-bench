# QuantBatchMatmulV3 Operator API

## 1. Operator Overview

`quant_batch_matmul_v3` After completing the matrix multiplication, inverse quantization and floating-point output. This benchmark is aligned with the source code directory `ops-nn/matmul/quant_batch_matmul_v3`, selection `quant_batch_matmul_v3_bf16_basic.h` and `quant_batch_matmul_v3_pertoken_basic.h` Two basic C->V kernel paths: AIC performs matrix multiplication on the write workspace of int8, while AIV waits for C2V to synchronize before executing scale operations, optional per-token scale, floating-point bias, and write-back.

This benchmark only covers the floating-point bias path, not the INT32 bias path. The reason is that their mathematical order is different: floating-point bias is `matmul * scale + bias`, INT32 bias is `(matmul + bias) * scale`.

## 2. Operator Definition

Set `x1` shape to `[M, K]`,`x2` shape to `[K, N]`.

Basic floating-point bias path:

$$
Y = (x1_{\text{int8}} @ x2_{\text{int8}}) \odot scale + bias
$$

Per-token path:

$$
Y = (x1_{\text{int8}} @ x2_{\text{int8}}) \odot scale \odot perTokenScale[:, None] + bias
$$

where `scale` and `bias` Both are broadcasted in N dimensions.`perTokenScale` Only effective when `pertoken_basic` Path is used, broadcasted in M dimensions.

## 3. API Specification

Benchmark abstract API:

```python
quant_batch_matmul_v3(
    x1, x2, scale, bias, perTokenScale=None,
    variant="bf16_basic", y_dtype="bfloat16"
) -> y
```

Parameters:

| Parameter | Input/Output | dtype | shape | Description |
|------|-----------|-------|-------|------|
| `x1` | Input | `INT8` | `[M, K]` | Quantized activation matrix |
| `x2` | Input | `INT8` | `[K, N]` | Quantized weight matrix |
| `scale` | Input | `BFLOAT16`,`FLOAT32` | `[N]` | Per-channel inverse quantization scale |
| `bias` | Input | `BFLOAT16`,`FLOAT32` | `[N]` | Floating-point bias; this benchmark fixedly uses the floating-point bias path |
| `perTokenScale` | Input | `FLOAT32` | `[M]` | Per-token scale, only `pertoken_basic` Using |
| `y` | Output | `BFLOAT16`,`FLOAT16`,`FLOAT32` | `[M, N]` | Matrix multiplication output after inverse quantization |

## 4. Constraints

- This benchmark fixedly uses 2D ND input, does not cover batch, transpose, int4, fp8, per-tensor scale, offset, and fusion activation paths.
- `variant` Only supports `bf16_basic` and `pertoken_basic`.
- `bf16_basic` Input is `x1/x2/scale/bias` Four tensors.
- `pertoken_basic` Input is `x1/x2/scale/bias/perTokenScale` Five tensors.
- `scale.shape == bias.shape == [N]`.
- `pertoken_basic` must satisfy `perTokenScale.shape == [M]`.

## 5. Accuracy Requirements

This operator's accuracy determination follows [`benchmark_spec.md` §4.4](../../../docs/spec/benchmark_spec_en.md) It is defined in the same directory through conditional and threshold parameters. `proto.yaml` of `precision` Nodes, here are only specific considerations for this operator.

### Specific instructions for 5.1 operator

- **`y` Threshold attribution**: Rules `output_dtype`The output of int8 matmul is int32 → multiply by fp32 scale(+ optional perTokenScale) + fp32 bias → cast to the target format `y_dtype`;The final precision upper limit means the output has the same dtype as the original, eliminating the risk of intermediate precision loss.
- **Multi-dtype output**:`y_dtype` Variable (BF16 / FP16 / FP32), the evaluation script checks the dtype output according to the current case, referring to the SPEC § 3 threshold table (BF16 → 2 ^ -7, FP16 → 2 ^ -10, FP32 → 2 ^ -13).
- **Do not override the INT32 bias path**: INT32 bias formula `(matmul + bias) * scale`, and the floating-point bias path of this benchmark `matmul * scale + bias` The mathematical order is different; if further expansion is needed, it should be handled as a separate case with independent accuracy constraints.

## 6. Standard Golden Code

`golden.py` Use PyTorch to describe the selected C->V path of this benchmark. The complete implementation can be found in the same directory. `golden.py`The core logic is as follows:

```python
out = torch.matmul(x1.to(torch.float32), x2.to(torch.float32))
out = out * scale.to(torch.float32).reshape(1, -1)
if variant == "pertoken_basic":
    out = out * perTokenScale.to(torch.float32).reshape(-1, 1)
out = out + bias.to(torch.float32).reshape(1, -1)
```

## 7. Additional Information

### Corresponding data for testing

- `docs/aclnnQuantMatmulV3.md`: Explain that the formula for the floating-point bias path is `out = x1@x2 * scale + bias`.
- `op_kernel/quant_batch_matmul_v3_bf16_basic.h`: Basic C->V inverse quantization path.
- `op_kernel/quant_batch_matmul_v3_pertoken_basic.h`: A C->V inverse quantization path with per-token scaling.

### Design of this benchmark case

`cases.yaml` Currently, there are 20 forward cases, covering: `bf16_basic/pertoken_basic`,`bfloat16/float16/float32` Output,`BFLOAT16/FLOAT32` Scale, bias, tail M, single token, medium K/N, and large N. All cases are controlled within the CPU golden scale, which is suitable for quick execution.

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


def quant_batch_matmul_v3(
    x1: torch.Tensor,
    x2: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    perTokenScale: torch.Tensor = None,
    variant: str = "bf16_basic",
    y_dtype: str = "bfloat16",
) -> torch.Tensor:
    """Torch golden for selected quant_batch_matmul_v3 C->V paths."""
    if variant not in ("bf16_basic", "pertoken_basic"):
        raise ValueError(f"Unsupported quant_batch_matmul_v3 variant: {variant}")
    if x1.dim() != 2 or x2.dim() != 2:
        raise ValueError(f"quant_batch_matmul_v3 expects 2D x1/x2, got {list(x1.shape)} and {list(x2.shape)}")
    m, k = x1.shape
    k2, n = x2.shape
    if k != k2:
        raise ValueError(f"x1 K ({k}) must match x2 K ({k2})")
    if scale.numel() != n:
        raise ValueError(f"scale length ({scale.numel()}) must match N ({n})")
    if bias is None:
        raise ValueError("This benchmark fixes the floating-point bias path and requires bias")
    if bias.numel() != n:
        raise ValueError(f"bias length ({bias.numel()}) must match N ({n})")
    if variant == "bf16_basic" and perTokenScale is not None:
        raise ValueError("bf16_basic does not use perTokenScale in this benchmark")
    if variant == "pertoken_basic":
        if perTokenScale is None:
            raise ValueError("pertoken_basic requires perTokenScale")
        if perTokenScale.numel() != m:
            raise ValueError(f"perTokenScale length ({perTokenScale.numel()}) must match M ({m})")

    out = torch.matmul(x1.to(torch.float32), x2.to(torch.float32))
    out = out * scale.to(torch.float32).reshape(1, n)
    if variant == "pertoken_basic":
        out = out * perTokenScale.to(torch.float32).reshape(m, 1)
    out = out + bias.to(torch.float32).reshape(1, n)
    return _cast_output(out, y_dtype)


def _cast_output(out: torch.Tensor, y_dtype: str) -> torch.Tensor:
    name = str(y_dtype).split(".")[-1].lower()
    if name in ("bf16", "bfloat16"):
        return out.to(torch.bfloat16)
    if name in ("fp16", "float16", "half"):
        return out.to(torch.float16)
    if name in ("fp32", "float32", "float"):
        return out.to(torch.float32)
    raise ValueError(f"Unsupported y_dtype: {y_dtype}")
```
