# Gather Operator API

## 1. Operator Overview

Along specified dimensions `dim` By `index` Extracting hidden states from input elements of a tensor `x` Extracting values from the middle. Semantics is [PyTorch `torch.gather`](https://pytorch.org/docs/stable/generated/torch.gather.html) Exactly the same.

**Main Use Cases**:
- In sequence models, extracting hidden states by token position (e.g., `output_hidden_states.gather(1, lengths-1)` Taking the last token of each sequence)
- In reinforcement learning, extracting Q values along the action dimension`q_values.gather(1, actions)`)
- TopK followed by indices to obtain corresponding probability values
- Scenarios where it is necessary to "take values position by position along an index in an N-D tensor"

> **Note**: This operator is PyTorch `torch.gather` Style (output has the same shape as the index, element-wise indexing)**No** TensorFlow `tf.gather` Style (rounding along axes). The semantics are different; do not confuse them.

**Operator Characteristics**:
- Difficulty level: L2 (IndexGather)
- Dual input (`x` Data source + `index` Index), single output `y`
- Supports N-D tensors of any dimension`x` and `index` Must have the same number of dimensions

## 2. Operator Definition

### Formula

Define the input tensor `x` With dimensions of `n`, `dim` Normalized to a non-negative dimension `k` (`dim >= 0` when `k = dim`Otherwise `k = dim + n`Then:

$$
y[i_0, i_1, \ldots, i_{n-1}] = x[i_0, \ldots, i_{k-1},\; index[i_0, i_1, \ldots, i_{n-1}],\; i_{k+1}, \ldots, i_{n-1}]
$$

That is: Except for the `k` dimension, which is given the actual index by `index` The actual subscript is given, and the index positions of the remaining dimensions remain unchanged.

**Example (2D, dim=0)**:`x` shape `[H, W]`,`index` shape `[H', W]`, output shape `[H', W]`, then `y[i, j] = x[index[i, j], j]`.

## 3. API Specification

### Prototype

```python
cann_bench.gather(Tensor x, Tensor index, int dim=0) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensor (data source) |
| index | Tensor | Required | Indexed tensor (integer; same number of dimensions as `x` Number of dimensions is the same) |
| dim | int64 | 0 | Gather dimension index (supporting negative indices, following the dim parameter semantics of torch.gather) |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | **and `index.shape` Exactly consistent** | Same as the input `x` same | Gather result |

### Data Types

| x dtype | index dtype | Output dtype |
|---------|------------|-----------|
| float16 | int8 / int32 / int64 | float16 |
| float32 | int8 / int32 / int64 | float32 |
| bfloat16 | int8 / int32 / int64 | bfloat16 |
| int8 | int8 / int32 / int64 | int8 |
| int32 | int8 / int32 / int64 | int32 |
| int64 | int8 / int32 / int64 | int64 |

> `index` Only integer types are supported; floating-point indices have no meaning under the semantic of index-based retrieval.

### Constraints

- `x` and `index` The number of dimensions must be the same.
- `index` In `dim` The size of each dimension other than the base dimension must not exceed... `x` Corresponding dimensions; within... `dim` The dimension size is determined by the user (i.e., the output shape).
- `index` The element values must be within the specified range. `[0, x.shape[dim])` The output dtype must be consistent with...
- Output `y.shape == index.shape`; Output dtype is `x` The output dtype must be consistent with...
- Special value behavior: Gather only transfers data, without arithmetic operations; NaN /±Inf appears in the output as is; comparisons are based on NaN == NaN, with Inf matching the same sign.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `x.ndim` / `index.ndim`(Number of tensor dimensions) | 1 ~ 8 | cases.csv measured against 1 to 5; the two must be equal. |
| `x.shape[i]`(Size of each dimension of x) | 1 ~ 2^20 | cases.csv measured for 2 to 1000003 |
| `x.shape[dim]`(Size of gather axis) | 1 ~ 2^20 | cases.csv measured against 7 to 1000003; determines the upper limit of valid index values. |
| `x.numel`(Total number of elements of x) | 1 ~ 2^27 | cases.csv measured at approximately 1.0M to 128M (i.e., 1, 000, 003, 134, 217, 728) |
| `index.shape[i]`(Size of each dimension of index, i ≠ dim) | 1 ~ x.shape[i] | cases.csv measured against 2 to 8193; constraints apply. `index.shape[i] ≤ x.shape[i]` |
| `index.shape[dim]`(Size of index on the gather axis) | 1 ~ 2^20 | cases.csv measured against 7 to 8192; determined by the user (i.e., output shape). |
| `index.numel`(Total number of elements of index = number of output elements) | 1 ~ 2^26 | cases.csv measured against 1, 000 to 67, 108, 864 |
| `dim`(Dimension index of gather) | -x.ndim ~ x.ndim-1 | Support for negative indices; negative numbers `dim` are equivalent to being added `x.ndim` Subsequent non-negative dimensions, cases.csv measured against 0 / 1 / 2 |
| `index` Element values | 0 ~ x.shape[dim]-1 | cases.csv measured against 0 to 1, 000, 002; out-of-bound values are undefined. |
| `x` Element values (floating point) | Full range (including ±inf / NaN) | Actual coverage of cases.csv `[-0.1, 0.1]` ~ `[-65504, 65504]` And ±inf / NaN / All zeros |
| `x` Element values (integer type) | Complete representation range for each dtype | cases.csv and int8 cover the full range `[-128, 127]`; int32 takes `[-1000, 1000]`, Take int64 `[-100000, 100000]`(Gather only carries data and does not participate in arithmetic operations; Cases take the smaller range to facilitate index design; The complete range of integer types is guaranteed by the dtype itself) |

Constraints:
- `x.ndim == index.ndim`, And `-x.ndim ≤ dim < x.ndim`; negative numbers `dim` Count from the end according to the Python/PyTorch rules (for example `dim=-1` (indicating the last dimension)
- Normalize negative numbers `dim` After normalization, divide by this dimension`index.shape[i] ≤ x.shape[i]`
- `index` Element values must fall within `[0, x.shape[dim])`, Otherwise the result is undefined
- `index` Only supports integer types (int8 / int32 / int64);`x` Consistent with the output dtype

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
PyTorch golden reference implementation of Gather (torch.gather semantics).

Gather elements along dim using index. The output shape is index.shape.
Formula: output[i_0,...,i_{n-1}] = x[..., index[i_0,...,i_{n-1}], ...]
      (Dim D to replace the subscript given by index, keep index position for the rest of the dimensions)
"""
def gather(
    x: torch.Tensor, index: torch.Tensor, dim: int = 0
) -> torch.Tensor:
    """
    Extract elements by index along the dim dimension (torch.gather semantics)

    Args:
        x: Input tensor (data source)
        index: Indexed tensor, must have the same number of dimensions as x; all dimensions of shape should not exceed x except for the dim dimension
        dim: Gather dimension index, default is 0

    Returns:
        Output tensor, with exactly the same shape as the index, and dtype matching x
    """

    # Not using.long(): PyTorch and 2.1 + torch.gather already accept any integer idx;
    # Using.long() on NPU will trigger redundant Cast (int32 → int64) + backend Cast back to int32.
    y = torch.gather(x, dim, index)
    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# 2D dim=0：output[i, j] = x[index[i, j], j]
x = torch.randn(1024, 1024, dtype=torch.float32, device="npu")
index = torch.randint(0, 1024, (512, 1024), dtype=torch.int32, device="npu")
y = cann_bench.gather(x, index, dim=0)   # y.shape == (512, 1024)

# 3D dim=1：output[i, j, k] = x[i, index[i, j, k], k]
x = torch.randn(128, 128, 64, dtype=torch.float16, device="npu")
index = torch.randint(0, 128, (128, 64, 64), dtype=torch.int64, device="npu")
y = cann_bench.gather(x, index, dim=1)   # y.shape == (128, 64, 64)

# Negative dim: dim=-1 indicates gathering along the last dimension, with index element values must be less than the size of that dimension, 64
index = torch.randint(0, 64, (128, 64, 64), dtype=torch.int64, device="npu")
y = cann_bench.gather(x, index, dim=-1)  # Equivalent to dim=2, y.shape == (128, 64, 64)
```
