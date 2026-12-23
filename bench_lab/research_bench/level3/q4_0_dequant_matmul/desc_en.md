# q4_0_dequant_matmul Operator API

## 1. Operator Overview

`q4_0_dequant_matmul` For GGUF quantization model inference, the weight inverse quantization and matrix multiplication are strictly performed according to the Q4_0 32 element block format. The API receives packed codes and block scales extracted from the GGUF file, and is not responsible for parsing GGUF containers.

**Main Use Cases**:
- GGUF LLM linear layer inference
- Online inverse quantization of Q4_0 weight format
- Dequantization + matmul fusion optimization

**Operator Characteristics**:
- Difficulty level: L3 (Contraction)
- Only supported in the first version `quant_type="q4_0"`
- Use 16 for each block `uint8` Represents 32 code; `j` The lower 4 bits correspond to elements. `j`The elements corresponding to the high 4 bit `j+16`
- Decodes Q4_0 code as `code - 8`, then multiply by block scale
- The scale for each block is stored using GGUF Q4_0-defined FP16

## 2. Operator Definition

### Formula

```text
W = dequant_q4_0(qweight, scales, block_size)
y = x @ W.T
```

where `x.shape[-1] = K`,`W.shape = [N, K]`.

## 3. API Specification

### Prototype

```python
cann_bench.q4_0_dequant_matmul(
    Tensor x,
    Tensor qweight,
    Tensor scales,
    int out_features,
    int in_features,
    int block_size=32,
    str quant_type="q4_0",
) -> Tensor y
```

### Input Parameters

| Parameter | Type | Shape | dtype | Description |
|------|------|-------|-------|------|
| `x` | Tensor | `[..., K]` | float16 / bfloat16 / float32 | Activation input |
| `qweight` | Tensor | `[N*K/2]` | uint8 | By `[N, K/32, 16]` Flattened Q4_0 packed codes |
| `scales` | Tensor | `[N, K/32]` | float16 | Scale extracted from Q4_0 block |
| `out_features` | int | - | - | Output features `N` |
| `in_features` | int | - | - | Input features `K` |
| `block_size` | int | - | - | Q4_0 block size |
| `quant_type` | str | - | - | Only supported in the first version `"q4_0"` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| `y` | `[..., N]` | and `x` same | Matmul output |

### Constraints

- `quant_type` Must be `"q4_0"`.
- `x.shape[-1] == in_features`.
- `in_features` Must be divisible by 32
- `qweight` Must include `out_features * in_features / 2` uint8.
- `scales.dtype == float16` And `scales.shape == [out_features, in_features / 32]`.
- `block_size` Must be 32; this attribute is used to explicitly declare fixed Q4_0 block specifications

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `M` | 1 ~ 128 | `x` Can be 1D/2D/3D, with the last dimension being K |
| `K` | 32 ~ 512 | Must be a multiple of 32 |
| `N` | 16 ~ 512 | Output features |
| `block_size` | 32 | Fixed value for GGUF and Q4_0 |

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**:

1. Mean relative error (MERE): The mean relative error across the sampling points.

   $$
   \text{MERE} = \text{avg}(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

2. Maximum relative error (MARE): The maximum relative error across the sampling points.

   $$
   \text{MARE} = \max(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

**Pass Criteria**:

| Data Types | FLOAT16 | BFLOAT16 | FLOAT32 | HiFLOAT32 | FLOAT8 E4M3 | FLOAT8 E5M2 |
|----------|---------|----------|---------|-----------|-------------|-------------|
| **Pass Threshold** | 2^-10 | 2^-7 | 2^-13 | 2^-11 | 2^-3 | 2^-2 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

## 5. Standard Golden Code

```python
#!/usr/bin/python3
# coding=utf-8

import torch


def _unpack_q4_0(
    qweight: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    blocks_per_row = in_features // 32
    packed = qweight.to(torch.uint8).reshape(out_features, blocks_per_row, 16)
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    codes = torch.cat((low, high), dim=-1).reshape(out_features, in_features).to(torch.int16)
    return (codes - 8).to(torch.float32)


def q4_0_dequant_matmul(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    out_features: int,
    in_features: int,
    block_size: int = 32,
    quant_type: str = "q4_0",
) -> torch.Tensor:
    if quant_type != "q4_0":
        raise ValueError("first version only supports q4_0")
    if x.shape[-1] != in_features:
        raise ValueError("x.shape[-1] must equal in_features")
    if block_size != 32:
        raise ValueError("GGUF Q4_0 requires block_size=32")
    if in_features % block_size != 0:
        raise ValueError("in_features must be divisible by 32 for GGUF Q4_0")
    expected_packed = out_features * in_features // 2
    if qweight.numel() != expected_packed:
        raise ValueError("qweight must contain exactly out_features * in_features / 2 bytes")
    expected_scale_shape = (out_features, in_features // block_size)
    if tuple(scales.shape) != expected_scale_shape:
        raise ValueError("scales must have shape [out_features, in_features / 32]")

    q = _unpack_q4_0(qweight, out_features, in_features).to(x.device)
    expanded_scales = scales.float().repeat_interleave(block_size, dim=1)
    weight = q * expanded_scales.to(q.device)
    out = torch.matmul(x.float(), weight.t())
    return out.to(x.dtype)
```
