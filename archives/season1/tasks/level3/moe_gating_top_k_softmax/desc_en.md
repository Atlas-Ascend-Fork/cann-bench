# MoeGatingTopKSoftmax Operator API

## 1. Operator Overview

In the MoE gating network, the fusion operator of Softmax and TopK. First, perform Softmax normalization on the input, then take the TopK maximum values, and at the same time output the expert index and row position index.

**Main Use Cases**:
- Gating routing selection in the Mixture of Experts (MoE) model
- Expert selection strategy in Sparse Activation Transformer
- Routing assignment of tokens to experts in the MoE layer

**Operator Characteristics**:
- Difficulty level: L3 (LayoutTransform)
- Support 2D or 3D input, output TopK results, expert index, and row index

## 2. Operator Definition

### Formula

$$
softmaxOut = softmax(x, axis=-1)
$$

$$
yOut, expertIdxOut = topK(softmaxOut, k)
$$

$$
rowIdxRange = arange(expertIdxOut.shape[0] \times expertIdxOut.shape[1])
$$

$$
rowIdxOut = rowIdxRange.reshape([expertIdxOut.shape[1], expertIdxOut.shape[0]]).transpose(1, 0)
$$

### Processing flow

1. For input $x$ Perform Softmax along the last dimension:$\text{softmaxOut}[i] = \frac{e^{x_i}}{\sum_j e^{x_j}}$
2. Select the first $k$ maximum value as output $yOut$, Corresponding index is $expertIdxOut$
3. Calculation $rowIdxOut$indicates the flattened global position index (used to indicate the position of each output position in the flattened array)
4. If `finished` The corresponding row is True, then $expertIdxOut$ Fill in $num\_expert$(i.e., the last dimension size of $x$ of the last dimension size)

## 3. API Specification

### Prototype

```python
cann_bench.moe_gating_top_k_softmax(Tensor x, Tensor? finished=None, int k=1) -> (Tensor y, Tensor expert_idx, Tensor row_idx)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensor, supports 2D or 3D, shape is (..., E), where E is the number of experts |
| finished | Tensor? | None | Optional, marks which rows are involved in the calculation, dtype is bool, shape is x_shape[:-1] |
| k | int | 1 | Number of topK, requirement is that 0 < k <= the last dimension size of x, and k <= 1024 |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | (..., k) | Same as input x | Output tensor, topK result values |
| expert_idx | (..., k) | int32 | Expert index corresponding to topK |
| row_idx | (..., k) | int32 | Flattened global position index |

### Data Types

| Input x dtype | Output y dtype | Output expert_idx dtype | Output row_idx dtype |
|-------------|-------------|---------------------|-------------------|
| float16 | float16 | int32 | int32 |
| bfloat16 | bfloat16 | int32 | int32 |
| float32 | float32 | int32 | int32 |

### Constraints

- Input `x` Supports 2D or 3D tensors
- `k` Must be a positive integer, and satisfy 0 < k <= the last dimension size of x, k <= 1024
- `finished` Optional parameter, if provided, shape must be x_shape[:-1], dtype must be bool
- Softmax and TopK are both calculated along the last dimension (dim= -1)
- When `finished` When a row is True, the value corresponding to that row will be set to `expert_idx` The value will be set to `num_expert`

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B`(batch, for 3D input) | 1 ~ 64 | x is 3D `(B, N, E)` Used when; cases.csv measured 4 ~ 8 |
| `N` (tokens) | 1 ~ 262144 | cases.csv measured for 64 to 131072 |
| `E`(Number of experts, last dimension of x) | 1 ~ 2048 | cases.csv measured for 4 to 1024 |
| `k` (topK) | 1 ~ 1024 | Must satisfy 0 < k ≤ E; cases.csv measured 1 ~ 128 |
| `finished` | shape = x_shape[:-1] | Optional; dtype must be bool; when present, the corresponding row's `expert_idx` will be set to E |

Constraints:
- `x` rank ∈ { 2, 3 }; shape for 2D `(N, E)`shape for 3D cases `(B, N, E)`Softmax and TopK are calculated along the last dimension (axis=-1).
- `0 < k ≤ E` And `k ≤ 1024`;`y`,`expert_idx`,`row_idx` The size of the last dimension is always `k`.
- `finished.shape == x_shape[:-1]` And `finished.dtype == bool`; when `finished[i] == True` corresponding to the row `expert_idx` is filled in with `E`(total number of experts), indicating that this token does not participate in routing.
- Output dtype:`y` and `x` Consistency;`expert_idx` and `row_idx` All are int32.
- `x` Elements must be finite and not NaN. NaN disrupts softmax normalization, leaving TopK sorting undefined. The benchmark cases do not introduce NaN.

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
PyTorch golden reference implementation of MoeGatingTopKSoftmax.

Formula:
  softmaxOut = softmax(x, axis=-1)
  yOut, expertIdxOut = topK(softmaxOut, k)
  rowIdxRange = arange(expertIdxOut.shape[0] * expertIdxOut.shape[1])
  rowIdxOut = rowIdxRange.reshape([expertIdxOut.shape[1], expertIdxOut.shape[0]]).transpose(1, 0)

Note: row_idx is a global location index after display, not a line number
"""
def moe_gating_top_k_softmax(
    x: torch.Tensor,
    finished: torch.Tensor = None,
    k: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fusion of Softmax in MoE and TopK in the gating network

    Args:
        x: Input tensor, shape (..., E)
        finished: Optional, indicates which rows participate in the calculation, boolean type, shape x_shape[:-1]
        k: Quantity of topK

    Returns:
        y: Value of topK, shape (..., k)
        expert_idx: topK Index (expert serial number), shape (..., k), int32
        row_idx: Line position index (global position after flattening), shape (..., k), int32
    """
    # Softmax along the last dimension
    softmax_out = torch.nn.functional.softmax(x, dim=-1)

    # TopK along the last dimension
    values, indices = torch.topk(softmax_out, k, dim=-1)

    # Calculate row_idx, strictly following the op-plugin test code
    # Formula: rowIdxRange = arange(shape[0] * shape[1])
    #       rowIdxOut = rowIdxRange.reshape([shape[1], shape[0]]).transpose(1, 0)
    # Note: row_idx is the flattened global position index
    output_shape = indices.shape

    if len(output_shape) == 2:
        # 2D: (N, k)
        # row_idx = arange(N*k).reshape(k, N).transpose(1, 0) -> (N, k)
        row_idx_range = torch.arange(output_shape[0] * output_shape[1], dtype=torch.int32)
        row_idx = row_idx_range.reshape(output_shape[1], output_shape[0]).transpose(0, 1)
    else:
        # 3D: (B, N, k)
        # First, consider (B, N) as a whole, calculate the flattened index
        # row_idx_range = arange(B*N*k)
        # Reshape it to (k, B*N), transpose it to (B*N, k)
        # Then reshape it to (B, N, k)
        row_idx_range = torch.arange(output_shape[0] * output_shape[1] * output_shape[2], dtype=torch.int32)
        row_idx = row_idx_range.reshape(output_shape[2], output_shape[0] * output_shape[1]).transpose(0, 1)
        row_idx = row_idx.reshape(output_shape)

    # Process the finished parameter
    # F510: `num_expert` (== E) is an out-of-range SENTINEL marking finished
    # tokens — downstream consumers MUST treat `expert_id == num_expert` as
    # "skip routing", NOT as a valid expert index. `moe_finalize_routing`
    # golden bounds-checks before `bias[expert_id, :]` to honor this contract;
    # any non-golden consumer of `indices` must do the same.
    if finished is not None:
        num_expert = x.shape[-1]
        finished_expanded = finished.unsqueeze(-1).expand_as(indices)
        indices = torch.where(finished_expanded, num_expert, indices)

    # row_idx is constructed by transpose, leaving a view, while the output contract requires contiguity (issue #146)
    return values, indices.to(torch.int32), row_idx.to(torch.int32).contiguous()
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# 2D input
x = torch.randn(1024, 64, dtype=torch.float16, device="npu")
y, expert_idx, row_idx = cann_bench.moe_gating_top_k_softmax(x, k=8)

# With the finished parameter
finished = torch.randint(0, 2, (1024,), dtype=torch.bool, device="npu")
y, expert_idx, row_idx = cann_bench.moe_gating_top_k_softmax(x, finished=finished, k=8)

# 3D input
x_3d = torch.randn(4, 1024, 64, dtype=torch.float32, device="npu")
y, expert_idx, row_idx = cann_bench.moe_gating_top_k_softmax(x_3d, k=4)
```
