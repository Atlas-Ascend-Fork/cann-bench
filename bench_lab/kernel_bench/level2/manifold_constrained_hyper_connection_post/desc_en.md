# manifold_constrained_hyper_connection_post Operator API

## 1. Operator Overview

Manifold Constrained Hyper Connection post-processing operator. Combines the weighted h_out of h_post with the weighted x of h_res to obtain the final output. This operator is a key component of the Hyper Connection structure, used for multi-stream information fusion under manifold constraints.

**Main Use Cases**:
- Post-processing of Hyper Connection for DeepSeek and other MoE models.
- Constrained fusion of multi-stream attention outputs.
- Unified calculation of residual connection and output weighting under manifold constraints.

**Operator Characteristics**:
- Difficulty level: L2 (Attention)
- Input of 4, output of 1, no attribute parameters.
- Supports input in ND format
- x and h_out support FLOAT16 / BFLOAT16. h_res and h_post are fixed to FLOAT32.

## 2. Operator Definition

### Formula

Input x, h_res, h_out, h_post, and calculate the output:

$$
y = h\_post.unsqueeze(-1) \cdot h\_out.unsqueeze(-2) + \sum_{n} h\_res.unsqueeze(-1) \cdot x.unsqueeze(-2)
$$

Specifically, given x is [..., S, n, D], h_res is [..., S, n, n], h_out is [..., S, D], and h_post is [..., S, n]:

$$
output_{...,S,n,D} = h\_post_{...,S,n,1} \cdot h\_out_{...,S,1,D} + \sum_{k} h\_res_{...,S,n,k} \cdot x_{...,S,k,D}
$$

## 3. API Specification

### Prototype

```python
cann_bench.manifold_constrained_hyper_connection_post(Tensor x, Tensor h_res, Tensor h_out, Tensor h_post) -> Tensor output
```

### Input Parameters

| Parameter | Input/Output | Description | Data Types | Data format |
|--------|----------|------|---------|---------|
| x | Input | Input tensor, [..., S, n, D] | FLOAT16 / BFLOAT16 | ND |
| h_res | Input | Residual weight, [..., S, n, n] | FLOAT32 | ND |
| h_out | Input | Output weight, [..., S, D] | FLOAT16 / BFLOAT16 | ND |
| h_post | Input | Post-processing weight, [..., S, n] | FLOAT32 | ND |

### Output

| Parameter | Input/Output | Description | Data Types | Data format |
|--------|----------|------|---------|---------|
| output | Output | Output tensor, [..., S, n, D] | Consistent with x | ND |

### Constraints

- The dtype of x and h_out must be the same (both should be FLOAT16 or BFLOAT16).
- h_res and h_post are fixed to FLOAT32.
- The prefix dimensions of all inputs must be the same.
- The second last dimension of x = the last dimension of h_post = the second last dimension of h_res = the last dimension of h_res = n.
- The last dimension of x = the last dimension of h_out = D.
- The value range of n is from 4 to 8.
- D supports 384, 2560, 3264, 4368, 5120, and 6544.

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| x dtype | float16 / bfloat16 | Consistent with h_out. |
| h_res dtype | float32 | Fixed float32 |
| h_out dtype | float16 / bfloat16 | Consistent with x |
| h_post dtype | float32 | Fixed float32 |
| n | 4 ~ 8 | Number of super-connected flows. |
| D | 384 ~ 6544 | Dimension of head_dim. |
| S | 1 ~ 2048 | Sequence dimension. |
| Prefix batch dimension. | 1 ~ 64 | Batch dimension. |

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
from typing import Optional
import random
import numpy as np


def get_input(x: torch.Tensor, h_res: torch.Tensor,
              h_out: torch.Tensor, h_post: torch.Tensor, **kwargs):
    """
    Preprocess the input to ensure it meets the semantic constraints of the operator:
    - h_res: Generate double random matrices using the Sinkhorn algorithm (sum of rows = sum of columns = 1).
    - h_post: Apply sigmoid to range (0, 1)
    """
    # h_res → doubly stochastic matrix via Sinkhorn
    h_res = _generate_dsmat_sinkhorn(h_res)

    # h_post → sigmoid normalization
    h_post = torch.sigmoid(h_post)

    return (x, h_res, h_out, h_post)


def _generate_dsmat_sinkhorn(orig_tsr: torch.Tensor,
                              max_iter: int = 100,
                              tol: float = 1e-8):
    """Generate double random matrices using the Sinkhorn algorithm (sum of rows = sum of columns = 1)."""
    shape_list = list(orig_tsr.shape)
    orig_device = orig_tsr.device
    orig_dtype = orig_tsr.dtype

    # Create a random positive matrix.
    random_tensor = torch.rand(shape_list, dtype=torch.float32, device=orig_device) + 1e-10

    # Sinkhorn iterative normalization.
    for _ in range(max_iter):
        # Row normalization.
        row_sum = random_tensor.sum(dim=-1, keepdim=True)
        random_tensor = random_tensor / (row_sum + 1e-10)

        # Column normalization.
        col_sum = random_tensor.sum(dim=-2, keepdim=True)
        random_tensor = random_tensor / (col_sum + 1e-10)

        # Check convergence.
        row_check = torch.abs(random_tensor.sum(dim=-1) - 1).max()
        col_check = torch.abs(random_tensor.sum(dim=-2) - 1).max()
        if row_check < tol and col_check < tol:
            break

    return random_tensor.to(orig_dtype).to(orig_device)


def manifold_constrained_hyper_connection_post(
        x: torch.Tensor, h_res: torch.Tensor,
        h_out: torch.Tensor, h_post: torch.Tensor):
    """
    Post-processing operator for Manifold Constrained Hyper Connection.

    Formula:
        y = h_post.unsqueeze(-1) * h_out.unsqueeze(-2)
            + sum(h_res.unsqueeze(-1) * x.unsqueeze(-2), dim=-3)

    Args:
        x: [..., S, n, D] float16/bfloat16
        h_res: [..., S, n, n] float32 — Double random matrices
        h_out: [..., S, D] float16 / bfloat16, data type consistent with x
        h_post: [..., S, n] float32 — Sigmoid normalization applied

    Returns:
        output: [..., S, n, D], data type consistent with x
    """
    orig_dtype = x.dtype

    x_fp32 = x.float()
    h_out_fp32 = h_out.float()
    h_res_fp32 = h_res.float()
    h_post_fp32 = h_post.float()

    y = (h_post_fp32.unsqueeze(-1) * h_out_fp32.unsqueeze(-2) +
         torch.sum(h_res_fp32.unsqueeze(-1) * x_fp32.unsqueeze(-2), dim=-3))

    return y.to(orig_dtype)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# Examples: batch= 1, S= 1024, n= 4, D= 5120
x = torch.randn(1, 1024, 4, 5120, dtype=torch.float16, device="npu")
h_res = torch.randn(1, 1024, 4, 4, dtype=torch.float32, device="npu")
h_out = torch.randn(1, 1024, 5120, dtype=torch.float16, device="npu")
h_post = torch.randn(1, 1024, 4, dtype=torch.float32, device="npu")

output = cann_bench.manifold_constrained_hyper_connection_post(
    x, h_res, h_out, h_post
)
```
