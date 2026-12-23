# JaggedJaggedBmmBwd Operator API

## 1. Operator Overview

JaggedJaggedBmmBwd is a variable-length sequence batch matrix multiplication `Z_b = X_b^T @ Y_b` Reverse operator.`x`,`y` For forward variable-length matrix concatenation,`x_offsets` Provide the start and end positions of each sequence,`grad_output` For upstream gradients `dZ`; operator returns `x`,`y` gradient, exceeding `max_seq_len` row gradient is 0.

**Main Use Cases**:
- FBGEMM in variable-length attention backpropagation `X^T @ Y` gradient calculation
- Recommendation system for variable-length sequences: bilinear/covariance statistics backpropagation
- Implementation of batch matrix multiplication backpropagation in variable-length sequence scenarios

**Operator Characteristics**:
- Difficulty level: L4 (Contraction)
- Four-input, two-output:`x`,`y`,`x_offsets` (int32),`grad_output` → `(grad_x, grad_y)`
- Each sequence is calculated only in the front `max_seq_len` within the row
- Inside `tl.dot` Semantic: Input dtype + fp32 accumulation

## 2. Operator Definition

### Formula

$$
L_b = \min(\text{offsets}[b+1] - \text{offsets}[b],\ \text{max\_seq\_len})
$$

$$
dX_b = Y_b\, dZ_b^\top, \qquad dY_b = X_b\, dZ_b
$$

where $X_b = x[\text{start}_b : \text{start}_b + L_b]$,$Y_b$ Similarly,$dZ_b = \text{grad\_output}[b]$. Out-of-bounds rows$i \ge L_b$) of $dX$,$dY$ All are 0.

Implementation suggestion: Extract the first row of each sequence according to offsets. $L_b$ rows, after upgrading to fp32, perform the following operations respectively `bmm(Y_b, dZ_b^T)` and `bmm(X_b, dZ_b)`, and then scatter the results back to their original positions (write 0 for out-of-bounds rows). Equal-length batch`sum_L == B * max_seq_len`) can be directly reshaped into `[B, max_seq_len, *]`.

## 3. API Specification

### Prototype

```python
cann_bench.jagged_jagged_bmm_bwd(Tensor x, Tensor y, Tensor x_offsets, Tensor grad_output, int max_seq_len) -> (Tensor grad_x, Tensor grad_y)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | a left-front matrix, shape = `[sum_L, D]` |
| y | Tensor | Required | Forward-right matrix, shape = `[sum_L, T]` |
| x_offsets | Tensor | Required | Start and end offsets of each sequence, shape = `[B+1]`int32, monotonically non-decreasing |
| grad_output | Tensor | Required | Upstream gradient dZ, shape = `[B, D, T]` |
| max_seq_len | int | Required | Maximum number of rows involved in each sequence calculation |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| grad_x | `[sum_L, D]` | Same as input x | Gradient of x; exceeds `max_seq_len` The row remains as 0 |
| grad_y | `[sum_L, T]` | Same as input y | Gradient of y; exceeds `max_seq_len` The row remains as 0 |

### Data Types

| Input x / y / grad_output dtype | x_offsets dtype | Output grad_x / grad_y dtype |
|--------------------------------|-----------------|----------------------------|
| float16 | int32 | float16 |
| float32 | int32 | float32 |
| bfloat16 | int32 | bfloat16 |

### Constraints

- `x`,`y` The 0 dimension must be the same (/`sum_L`),`grad_output` is `[B, D, T]`.
- `x_offsets` The length must be `B+1`Elements are monotonically non-decreasing`x_offsets[0] == 0`,`x_offsets[-1] == sum_L`.
- The length of each sequence does not exceed `max_seq_len`The excess gradient is 0.
- `D`,`T` It can be any positive integer (no requirement for 64 alignment).
- When `sum_L == B * max_seq_len` Follow the equal-length branch if possible; otherwise, follow the variable-length assembly branch.
- Calculation is completed in fp32, output back to input dtype.

## 4. Standard Golden Code

```python
import torch

"""
PyTorch golden reference implementation of JaggedJaggedBmmBwd.

Longer series batch matrix multiplied by Z[b] = X_b ^T @Y_b
    dX_b = Y_b @ dZ_b^T
    dY_b = X_b @ dZ_b
Only L_b =min (len, max_seq_len) rows are involved in each sequence, and the gradient beyond the line is maintained at 0.
The cumulative full fp32, final cast-in dtype.

Formula:
    L_b = min(offsets[b+1] - offsets[b], max_seq_len)
    dX_b = Y_b @ dZ_b^T
    dY_b = X_b @ dZ_b
"""


def _build_offsets(seed_offsets: torch.Tensor, total: int, batch: int,
                   max_seq_len: int, device: torch.device) -> torch.Tensor:
    """Make random positions legal and undefeated. int32 offsets。

    value_range of cases.yaml cannot express the unmodernity and length of offsets above, so press
    (Total, watch, max_seq_len) Rebuild:
      - total = *max_seq_len: long, offsets = [0, msl, 2*msl,...]
      - Otherwise total rows allocated to a bit bit length for the tremors segment of the bat < = max_seq_len
    """
    if batch <= 0:
        return torch.zeros(1, dtype=torch.int32, device=device)
    if total == batch * max_seq_len:
        return (torch.arange(batch + 1, dtype=torch.int64, device=device) * max_seq_len).to(torch.int32)

    total_eff = min(total, batch * max_seq_len)
    weights = [int(v) % 1024 + 1 for v in seed_offsets.reshape(-1).to(torch.int64).abs().tolist()]
    if len(weights) < batch:
        weights.extend([1] * (batch - len(weights)))

    lengths = [0] * batch
    remaining = total_eff
    for i in range(batch):
        segs_left = batch - i - 1
        if total_eff >= batch:
            lo = max(1, remaining - segs_left * max_seq_len)
            hi = min(max_seq_len, remaining - segs_left)
        else:
            lo = max(0, remaining - segs_left * max_seq_len)
            hi = min(max_seq_len, remaining)
        take = lo if hi <= lo else lo + weights[i] % (hi - lo + 1)
        lengths[i] = take
        remaining -= take

    offsets = [0] * (batch + 1)
    acc = 0
    for i, length in enumerate(lengths):
        acc += length
        offsets[i + 1] = acc
    return torch.tensor(offsets, dtype=torch.int32, device=device)


def jagged_jagged_bmm_bwd(x: torch.Tensor, y: torch.Tensor, x_offsets: torch.Tensor,
                          grad_output: torch.Tensor, max_seq_len: int):
    """
    Long Serial Batch Matrix Multiplication Reverse

    Formula:
        L_b = min(offsets[b+1] - offsets[b], max_seq_len)
        dX_b = Y_b @ dZ_b^T      # [L_b, T] @ [T, D] -> [L_b, D]
        dY_b = X_b @ dZ_b        # [L_b, D] @ [D, T] -> [L_b, T]

    Args:
        x: Forward Left Matrix [sum_L, D]
        y: Forward right matrix [sum_L, T]
        x_offsets: Offset of [B+1], int32 from sequence to sequence
        grad_output: Upstream gradient dZ [B, D, T]
        max_seq_len: Maximum number of rows involved in each sequence calculation

    Returns:
        (grad_x, grad_y): Gradient x, y, shape [sum_L, D], [sum_L, T]
    """
    total, dim = x.shape
    cols = y.shape[1]
    batch = x_offsets.shape[0] - 1
    rows = max_seq_len
    grad_z = grad_output.to(torch.float32)

    if total == batch * rows:
        # Equal-length batch: no need for padding and masking
        x_pad = x.reshape(batch, rows, dim).to(torch.float32)
        y_pad = y.reshape(batch, rows, cols).to(torch.float32)
        grad_x = torch.bmm(y_pad, grad_z.transpose(1, 2)).reshape(total, dim)
        grad_y = torch.bmm(x_pad, grad_z).reshape(total, cols)
        return grad_x.to(x.dtype), grad_y.to(y.dtype)

    pos = torch.arange(rows, dtype=torch.int64)
    lengths = (x_offsets[1:] - x_offsets[:-1]).to(torch.int64)
    valid = pos.reshape(1, rows) < lengths.reshape(batch, 1)
    idx = (x_offsets[:-1].reshape(batch, 1).to(torch.int64) + pos.reshape(1, rows)).clamp(min=0, max=total - 1)

    x_pad = torch.index_select(x, 0, idx.reshape(-1)).to(torch.float32).reshape(batch, rows, dim)
    y_pad = torch.index_select(y, 0, idx.reshape(-1)).to(torch.float32).reshape(batch, rows, cols)
    grad_x = torch.bmm(y_pad, grad_z.transpose(1, 2))
    grad_y = torch.bmm(x_pad, grad_z)

    flat_idx = torch.where(valid.reshape(-1), idx.reshape(-1),
                           torch.full_like(idx.reshape(-1), total))
    buf_x = torch.zeros(total + 1, dim, dtype=torch.float32, device=x.device)
    buf_y = torch.zeros(total + 1, cols, dtype=torch.float32, device=x.device)
    buf_x.index_copy_(0, flat_idx, grad_x.reshape(-1, dim))
    buf_y.index_copy_(0, flat_idx, grad_y.reshape(-1, cols))
    return buf_x[:total].to(x.dtype), buf_y[:total].to(y.dtype)


def get_input(x: torch.Tensor, y: torch.Tensor, x_offsets: torch.Tensor,
              grad_output: torch.Tensor, max_seq_len: int = 1, **kwargs) -> list:
    """Sets randomly generated offsets to a legal single-tangular range (cases.yaml cannot express this constraint)."""
    batch = x_offsets.reshape(-1).numel() - 1
    total = x.shape[0]
    return [x, y, _build_offsets(x_offsets, total, batch, max_seq_len, x.device), grad_output]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

sum_l, dim, cols, batch, max_seq_len = 4096, 128, 64, 8, 512
x = torch.randn(sum_l, dim, dtype=torch.bfloat16, device="npu")
y = torch.rand(sum_l, cols, dtype=torch.bfloat16, device="npu")
x_offsets = torch.tensor([0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096],
                         dtype=torch.int32, device="npu")
grad_output = torch.randn(batch, dim, cols, dtype=torch.bfloat16, device="npu")
grad_x, grad_y = cann_bench.jagged_jagged_bmm_bwd(x, y, x_offsets, grad_output, max_seq_len)
```
