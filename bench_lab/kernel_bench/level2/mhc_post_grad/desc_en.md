# mhc_post_grad Operator API

## 1. Operator Overview

The reverse gradient operator for Manifold Constrained Hyper Connection Post. Calculate the gradients of each input based on the upstream gradient grad_output and the intermediate results saved from the forward pass (x, h_res, h_out, h_post).

**Main Use Cases**:
- Post-processing of hyperconnections for models like DeepSeek and MoE, including backpropagation
- Gradient calculation for multi-stream information fusion under manifold constraints

**Operator Characteristics**:
- Difficulty level: L2 (Attention)
- Input of 5, output of 4, no attribute parameters.
- Supports input in ND format
- x / grad_output / h_out supports FLOAT16 / BFLOAT16, h_res / h_post fixed at FLOAT32
- Reverse operator, the golden value needs to be implemented using a combination of small operators

## 2. Operator Definition

### Formula

Forward formula:
$$
y_{i,j} = h\_post_i \cdot h\_out_j + \sum_k h\_res_{k,i} \cdot x_{k,j}
$$

Derivation of reverse gradient (combination of small operators):

**grad_h_post** — dy multiplied element by element with h_out and then summed over D dimensions:
$$
grad\_h\_post_i = \sum_j dy_{i,j} \cdot h\_out_j
$$

**grad_h_out** — dy multiplied element by element with h_post and then summed over n dimensions:
$$
grad\_h\_out_j = \sum_i dy_{i,j} \cdot h\_post_i
$$

**grad_h_res** — Matrix multiplication of x and dy^T:
$$
grad\_h\_res_{k,i} = \sum_j x_{k,j} \cdot dy_{i,j} = (x \cdot dy^T)_{k,i}
$$

**grad_x** — Matrix multiplication of h_res and dy:
$$
grad\_x_{k,j} = \sum_i h\_res_{k,i} \cdot dy_{i,j} = (h\_res \cdot dy)_{k,j}
$$

## 3. API Specification

### Prototype

```python
cann_bench.mhc_post_grad(
    Tensor grad_output, Tensor x, Tensor h_res, Tensor h_out, Tensor h_post
) -> (Tensor grad_x, Tensor grad_h_res, Tensor grad_h_out, Tensor grad_h_post)
```

### Input Parameters

| Parameter | Input/Output | Description | Data Types | Data format |
|--------|----------|------|---------|---------|
| grad_output | Input | Upstream gradient, [..., S, n, D] | FLOAT16 / BFLOAT16 | ND |
| x | Input | Forward input x, [..., S, n, D] | FLOAT16 / BFLOAT16 | ND |
| h_res | Input | Forward residual weights, [..., S, n, n] | FLOAT32 | ND |
| h_out | Input | Forward output weights, [..., S, D] | FLOAT16 / BFLOAT16 | ND |
| h_post | Input | Forward and reverse processing weights, [..., S, n] | FLOAT32 | ND |

### Output

| Parameter | Input/Output | Description | Data Types | Data format |
|--------|----------|------|---------|---------|
| grad_x | Output | Gradient of x, [..., S, n, D] | Consistent with grad_output. | ND |
| grad_h_res | Output | Gradient of h_res, [..., S, n, n] | FLOAT32 | ND |
| grad_h_out | Output | Gradient of h_out, [..., S, D] | Consistent with grad_output. | ND |
| grad_h_post | Output | Gradient of h_post, [..., S, n] | FLOAT32 | ND |

### Constraints

- The dtype of grad_output, x, and h_out must be consistent
- h_res and h_post are fixed to FLOAT32.
- The prefix dimensions of all inputs must be the same.
- The value range of n is from 4 to 8.
- D supports 384, 2560, 3264, 4368, 5120, and 6544.

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| grad_output / x dtype | float16 / bfloat16 | Consistent with h_out. |
| h_res / h_post dtype | float32 | Fixed |
| n | 4 ~ 8 | Number of super-connected flows. |
| D | 384 ~ 6544 | Dimension of head_dim. |
| S | 1 ~ 2048 | Sequence dimension. |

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


def get_input(grad_output: torch.Tensor, x: torch.Tensor,
              h_res: torch.Tensor, h_out: torch.Tensor,
              h_post: torch.Tensor, **kwargs):
    """
    Preprocess the input to ensure it meets the semantic constraints of the operator:
    - h_res: Generate double random matrices using the Sinkhorn algorithm (sum of rows = sum of columns = 1).
    """
    h_res = _generate_dsmat_sinkhorn(h_res)
    return (grad_output, x, h_res, h_out, h_post)


def _generate_dsmat_sinkhorn(orig_tsr: torch.Tensor,
                              max_iter: int = 100,
                              tol: float = 1e-8):
    """Generate double random matrices using the Sinkhorn algorithm (sum of rows = sum of columns = 1)."""
    shape_list = list(orig_tsr.shape)
    orig_device = orig_tsr.device
    orig_dtype = orig_tsr.dtype

    random_tensor = torch.rand(shape_list, dtype=torch.float32, device=orig_device) + 1e-10

    for _ in range(max_iter):
        row_sum = random_tensor.sum(dim=-1, keepdim=True)
        random_tensor = random_tensor / (row_sum + 1e-10)
        col_sum = random_tensor.sum(dim=-2, keepdim=True)
        random_tensor = random_tensor / (col_sum + 1e-10)
        row_check = torch.abs(random_tensor.sum(dim=-1) - 1).max()
        col_check = torch.abs(random_tensor.sum(dim=-2) - 1).max()
        if row_check < tol and col_check < tol:
            break

    return random_tensor.to(orig_dtype).to(orig_device)


def mhc_post_grad(
        grad_output: torch.Tensor, x: torch.Tensor,
        h_res: torch.Tensor, h_out: torch.Tensor,
        h_post: torch.Tensor):
    """
    Manifold Constrained Hyper Connection Post: Backward gradient operator implemented through small operators concatenated together
    Use float64 for high-precision calculations to avoid accuracy jitter caused by large reduction values of float32

    Forward: y[i,j] = h_post[i] * h_out[j] + sum_k * h_res[k,i] * x[k,j]

    Derivation of backward gradient:
        grad_h_post[i] = sum_j dy[i,j] * h_out[j]      → elementwise mul + sum
        grad_h_out[j]  = sum_i dy[i,j] * h_post[i]     → elementwise mul + sum
        grad_h_res     = x @ dy^T                      → matmul
        grad_x         = h_res @ dy                    → matmul

    Args:
        grad_output: [..., S, n, D] float16 / bfloat16 — Upstream gradient
        x: [..., S, n, D] float16 / bfloat16 — Forward input
        h_res: [..., S, n, n] float32 — Double random matrices
        h_out: [..., S, D] float16 / bfloat16 — Forward output weights
        h_post: [..., S, n] float32 — Forward and backward processing weights

    Returns:
        (grad_x, grad_h_res, grad_h_out, grad_h_post)
    """
    orig_dtype = grad_output.dtype
    orig_h_res_dtype = h_res.dtype

    # Use float64 for high-precision calculation of the golden value
    dy = grad_output.double()
    x_fp64 = x.double()
    h_res_fp64 = h_res.double()
    h_out_fp64 = h_out.double()
    h_post_fp64 = h_post.double()

    # grad_h_post[i] = sum_j dy[i,j] * h_out[j]
    grad_h_post = (dy * h_out_fp64.unsqueeze(-2)).sum(dim=-1)

    # grad_h_out[j] = sum_i dy[i,j] * h_post[i]
    grad_h_out = (dy * h_post_fp64.unsqueeze(-1)).sum(dim=-2)

    # grad_h_res[k,i] = sum_j x[k,j] * dy[i,j] = x @ dy^T
    grad_h_res = torch.matmul(x_fp64, dy.transpose(-2, -1))

    # grad_x[k,j] = sum_i h_res[k,i] * dy[i,j] = h_res @ dy
    grad_x = torch.matmul(h_res_fp64, dy)

    return (grad_x.to(orig_dtype), grad_h_res.to(orig_h_res_dtype),
            grad_h_out.to(orig_dtype), grad_h_post.to(orig_h_res_dtype))
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# Examples: batch= 1, S= 1024, n= 4, D= 5120
grad_output = torch.randn(1, 1024, 4, 5120, dtype=torch.float16, device="npu")
x = torch.randn(1, 1024, 4, 5120, dtype=torch.float16, device="npu")
h_res = torch.randn(1, 1024, 4, 4, dtype=torch.float32, device="npu")
h_out = torch.randn(1, 1024, 5120, dtype=torch.float16, device="npu")
h_post = torch.randn(1, 1024, 4, dtype=torch.float32, device="npu")

grad_x, grad_h_res, grad_h_out, grad_h_post = cann_bench.mhc_post_grad(
    grad_output, x, h_res, h_out, h_post
)
```
