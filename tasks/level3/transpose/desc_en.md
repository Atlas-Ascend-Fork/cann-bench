# Transpose Operator API

## 1. Operator Overview

Swap any dimension of the tensor.

**Main Use Cases**:
- Data format conversion in deep learning (e.g., conversion between NCHW and NHWC)
- Dimension swapping of Q, K, V matrices in attention mechanism
- Dimension adjustment before matrix operations (e.g., matrix transposition)

**Operator Characteristics**:
- Difficulty level: L3 (LayoutTransform)
- Single input single output, supports input with no more than 8 dimensions, dimension permutation order specified by perm parameter

## 2. Operator Definition

### Formula

$$
y[i_0, ..., i_{n-1}] = x[j_0, ..., j_{n-1}], \quad j_{\text{perm}[k]} = i_k
$$

Where perm is an array of dimension permutation order, specifying which dimension of the output tensor corresponds to each dimension of the input tensor. Input indices must follow `j[perm[k]] = i[k]` Return to the corresponding dimension; for example `perm=[2, 0, 1]` When,`y[i0, i1, i2] = x[i1, i2, i0]`.

## 3. API Specification

### Prototype

```python
cann_bench.transpose(Tensor x, int[] perm) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensor, with dimensions not exceeding 8 |
| perm | int[] | Required | Dimension permutation order |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Input shape after permuation | Same as input x | Output tensor, result after transposition |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |
| int8 | int8 |
| int16 | int16 |
| int32 | int32 |
| int64 | int64 |

### Constraints

- Input dimensions not exceeding 8
- The length of the perm array must be equal to the number of input dimensions, and it should be a permutation of [0, ndim).
- The output shape is the result of rearranging the input shape according to the perm array. That is, output_shape[i] = input_shape [perm[i]].
- The output dtype is the same as the input dtype

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `x.ndim`(Number of input dimensions) | 2 ~ 8 | cases.csv measured for 2 to 5 |
| `x.shape[i]`(Size of each dimension) | 1 ~ 16384 | cases.csv has measured 2 ~ 8193 (including 1009/1021/4001/1013 and other prime numbers that are not aligned). |
| `x.numel()`(Total number of elements) | 1 ~ 2 ^ 27 (approximately 128M) | The maximum measured [64, 32, 512, 128] for cases.csv = 128M (case of 1) |
| `perm`(Order of dimension permutation) | Length = `x.ndim` An integer permutation of [0, ndim) | cases.csv has measured coverage of 2D transposition, `[1, 0]`, 4D `[0, 2, 1, 3]` / `[0, 2, 3, 1]` / `[0, 3, 1, 2]` / `[0, 1, 3, 2]`, 3D cyclic permutation `[2, 0, 1]`, 3D/5D full inversion `[2, 1, 0]` / `[4, 3, 2, 1, 0]` |

Constraints:`perm` It must be a permutation of `[0, x.ndim)` (i.e., the length is equal to `x.ndim`and each value is `[0, x.ndim)` and does not repeat); the output shape satisfies `y.shape[i] = x.shape[perm[i]]`.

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
import torch

"""
PyTorch golden reference implementation of Transpose.

Reordering any dimension of the tensor
Formula: y[i0,...,in-1] = x[j0,...,jn-1], j[perm[k]] = i[k]
"""
def transpose(
    x: torch.Tensor, perm: list
) -> torch.Tensor:
    """
    Reordering any dimension of the tensor

    Formula: y[i0,...,in-1] = x[j0,...,jn-1], j[perm[k]] = i[k]

    Args:
        x: Input tensor
        perm: Order of dimension permutation

    Returns:
        Output tensor, the result after transposing
    """

    y = torch.permute(x, perm)
    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# 2D matrix transposition
x = torch.randn(1024, 1024, dtype=torch.float16, device="npu")
y = cann_bench.transpose(x, [1, 0])

# 4D NCHW to NHWC
x = torch.randn(2, 8, 256, 256, dtype=torch.float32, device="npu")
y = cann_bench.transpose(x, [0, 2, 3, 1])
```
