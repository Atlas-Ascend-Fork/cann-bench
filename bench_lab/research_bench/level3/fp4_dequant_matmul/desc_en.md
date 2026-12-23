# Fp4DequantMatmul Operator API

## 1. Operator Overview

`Fp4DequantMatmul` For general FP4 and E2M1, low-bit weight inference is completed. 4 -bit weight unpacking, inverse quantization by block scale, and matrix multiplication are performed. This API uses `uint8` Packing encoding, without declaring the native FP4 Tensor dtype.

**Main Use Cases**:
- Inference of FP4, E2M1, and LLM linear layers
- Online inverse quantization of low-bit weight compression
- Dequantization + matmul fusion optimization

**Operator Characteristics**:
- Difficulty level: L3 (Contraction)
- First version fixed FP4, E2M1 codebook
- One `uint8` Store two 4 -bit codes, with lower 4 bits first
- `scales` is `[N, ceil(K / block_size)]`

## 2. Operator Definition

### Formula

```text
W = dequant_fp4_e2m1(w_packed, scales, block_size)
y = x @ W.T
```

where `x.shape[-1] = K`,`W.shape = [N, K]`The first edition of FP4 and E2M1 codebooks is as follows:

```text
[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]
```

## 3. API Specification

### Prototype

```python
cann_bench.fp4_dequant_matmul(
    Tensor x,
    Tensor w_packed,
    Tensor scales,
    int out_features,
    int in_features,
    int block_size=16,
) -> Tensor y
```

### Input Parameters

| Parameter | Type | Shape | dtype | Description |
|------|------|-------|-------|------|
| `x` | Tensor | `[..., K]` | float16 / bfloat16 / float32 | Activation input |
| `w_packed` | Tensor | `[ceil(N*K/2)]` | uint8 | Packed FP4 code |
| `scales` | Tensor | `[N, ceil(K/block_size)]` | float16 / bfloat16 / float32 | block scale |
| `out_features` | int | - | - | Output features `N` |
| `in_features` | int | - | - | Input features `K` |
| `block_size` | int | - | - | scale block size |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| `y` | `[..., N]` | and `x` same | Matmul output |

### Data Types

| x dtype | w_packed dtype | scales dtype | Output dtype |
|---------|----------------|--------------|-----------|
| float16 | uint8 | float16 / bfloat16 / float32 | float16 |
| bfloat16 | uint8 | float16 / bfloat16 / float32 | bfloat16 |
| float32 | uint8 | float16 / bfloat16 / float32 | float32 |

### Constraints

- `x.shape[-1] == in_features`.
- `w_packed` At least contains `ceil(out_features * in_features / 2)` uint8.
- `scales.shape == [out_features, ceil(in_features / block_size)]`.
- `block_size > 0`.
- The first version only covers the fixed FP4, E2M1 codebook, and does not cover the hierarchical scaling conventions of NVFP4, or the E8M0 scale of CANN, MXFP4, or FP8.
- Ascend 910 is implemented through `uint8` Compatible path implemented by unpacking; Ascend 950 can use FP4 capabilities for optimization while maintaining the same API semantics. This API does not indicate that Ascend 910 natively supports FP4 dtype.

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `M` | 1 ~ 128 | `x` Can be 1D/2D/3D, with the last dimension being K |
| `K` | 16 ~ 512 | Covers block alignment and non-alignment |
| `N` | 16 ~ 512 | Output features |
| `block_size` | 16 / 32 | Coverage of first public case |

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


_FP4_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _unpack_nibbles(packed: torch.Tensor, n_values: int) -> torch.Tensor:
    values = packed.to(torch.uint8).reshape(-1)
    low = values & 0x0F
    high = (values >> 4) & 0x0F
    codes = torch.stack((low, high), dim=1).reshape(-1)
    return codes[:n_values].to(torch.long)


def fp4_dequant_matmul(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    out_features: int,
    in_features: int,
    block_size: int = 16,
) -> torch.Tensor:
    if x.shape[-1] != in_features:
        raise ValueError("x.shape[-1] must equal in_features")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if scales.dim() != 2 or scales.shape[0] != out_features:
        raise ValueError("scales must be [out_features, ceil(in_features / block_size)]")

    total = out_features * in_features
    codes = _unpack_nibbles(w_packed, total)
    table = _FP4_E2M1_TABLE.to(device=x.device)
    weight = table.index_select(0, codes.to(x.device)).reshape(out_features, in_features)

    scale_blocks = scales.float()
    expanded_scales = scale_blocks.repeat_interleave(block_size, dim=1)[:, :in_features]
    weight = weight * expanded_scales.to(weight.device)

    out = torch.matmul(x.float(), weight.t())
    return out.to(x.dtype)
```
