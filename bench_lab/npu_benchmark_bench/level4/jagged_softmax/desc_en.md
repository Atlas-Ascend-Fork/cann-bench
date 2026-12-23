# JaggedSoftmax Operator API

## 1. Operator Overview

JaggedSoftmax is a variable-length (jagged) softmax for recommendation systems / variable-length sequences. Input `x` Composed of multiple sequences of different lengths along the 0 dimension,`x_offsets` Provides the start and end positions of each sequence; the operator processes the first `max_seq_len` rows along**Sequence dimension**Perform softmax, exceed and output as 0.

**Main Use Cases**:
- Scoring normalization in FBGEMM variable-length attention
- Calculation of attention weights for variable-length feature sequences in recommendation models
- Replace "padding + mask + softmax" in variable-length sequence scenarios

**Operator Characteristics**:
- Difficulty level: L4 (NumericalStable)
- Dual input single output:`x`,`x_offsets` (int32)→ `y`
- Normalization is performed along the variable-length sequence dimension (dim= 0),`H` For parallel heads / feature columns
- Internal accumulation uses fp32, output back to input dtype

## 2. Operator Definition

### Formula

$$
N_b = \min(\text{offsets}[b+1] - \text{offsets}[b],\ \text{max\_seq\_len})
$$

$$
y[start_b + i, h] =
\begin{cases}
\dfrac{\exp(x[start_b + i, h] - m_b)}{\sum_{j=0}^{N_b-1}\exp(x[start_b + j, h] - m_b)}, & i < N_b \\[6pt]
0, & i \ge N_b
\end{cases}
$$

where $start_b = \text{offsets}[b]$,$m_b = \max_{j<N_b} x[start_b+j, h]$ As a numerically stable item.

Implementation suggestion: Take the first row of each sequence $N_b$ On the sequence dimension, perform fp32 softmax; if it exceeds... $N_b$ The line remains as 0 (only write the kernel part at the beginning of this line). `max_seq_len` When... `sum_L == B * max_seq_len` If all sequences are of equal length, they can be directly reshaped into... `[B, max_seq_len, H]` Then perform softmax.

## 3. API Specification

### Prototype

```python
cann_bench.jagged_softmax(Tensor x, Tensor x_offsets, int max_seq_len) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | The scoring/features after concatenating variable-length sequences have a shape of... `[sum_L, H]` |
| x_offsets | Tensor | Required | The start and end offsets of each sequence in the... dimension have a shape of... `sum_L` The start and end offsets in dimension, shape = `[B+1]`int32, monotonically non-decreasing |
| max_seq_len | int | Required | The maximum number of rows for each sequence to participate in normalization is... |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[sum_L, H]` | Same as input x | The softmax result; if it exceeds... `max_seq_len` The row remains as 0 |

### Data Types

| Input x dtype | x_offsets dtype | Output y dtype |
|--------------|-----------------|--------------|
| float16 | int32 | float16 |
| float32 | int32 | float32 |
| bfloat16 | int32 | bfloat16 |

### Constraints

- `x` It becomes a 2D ND tensor.`H` It can be any positive integer (no requirement for 64 alignment).
- `x_offsets` The length must be `B+1`Elements are monotonically non-decreasing`x_offsets[0] == 0`,`x_offsets[-1] == sum_L`.
- The length of each sequence `x_offsets[b+1] - x_offsets[b]` Does not exceed `max_seq_len`The excess part does not participate in the calculation, and the output is still 0.
- `max_seq_len >= 1`.
- When `sum_L == B * max_seq_len` In this case, follow the equal-length branch (all sequence lengths are equal to...), otherwise, follow the variable-length concatenation branch. `max_seq_len`), otherwise proceed to the variable-length assembly branch.
- Normalization is completed within fp32, and the output is cast back. `x.dtype`.

## 4. Standard Golden Code

```python
import torch

"""
PyTorch golden reference implementation of JaggedSoftmax.

Longer sequences (jagged)softmax: before each sequence is on the fusion dimension, the max_seq_len rows are harmonized along the sequences.
The line output 0 that goes beyond max_seq_len. The cumulative full fp32, and the final casting input dtype.

Formula:
    N_b = min(offsets[b+1] - offsets[b], max_seq_len)
    y[start_b + i, h] = exp(x[start_b + i, h] - m_b) / sum_{j=0}^{N_b-1} exp(x[start_b + j, h] - m_b),  i < N_b
    y[start_b + i, h] = 0,  i >= N_b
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


def jagged_softmax(x: torch.Tensor, x_offsets: torch.Tensor, max_seq_len: int) -> torch.Tensor:
    """
    Long Sequences

    Formula:
        N_b = min(offsets[b+1] - offsets[b], max_seq_len)
        y[start_b + i, h] = softmax(x[start_b : start_b + N_b], dim=0)[i, h],  i < N_b
        y[start_b + i, h] = 0,  i >= N_b

    Args:
        x: [sum_L, H]
        x_offsets: Offset of [B+1], int32 from sequence to sequence
        max_seq_len: The maximum number of rows for each sequence to participate in normalization is...

    Returns:
        Softmax result [sum_L, H] equal to x
    """
    total, heads = x.shape
    batch = x_offsets.shape[0] - 1
    rows = max_seq_len

    if total == batch * rows:
        # Equal-length batch: x itself is a continuous layout of [B, rows, H].
        padded = x.reshape(batch, rows, heads).to(torch.float32)
        return torch.softmax(padded, dim=1).reshape(total, heads).to(x.dtype)

    pos = torch.arange(rows, dtype=torch.int64)
    lengths = (x_offsets[1:] - x_offsets[:-1]).to(torch.int64)
    valid = pos.reshape(1, rows) < lengths.reshape(batch, 1)
    idx = (x_offsets[:-1].reshape(batch, 1).to(torch.int64) + pos.reshape(1, rows)).clamp(min=0, max=total - 1)

    padded = torch.index_select(x, 0, idx.reshape(-1)).to(torch.float32).reshape(batch, rows, heads)
    padded = padded.masked_fill(~valid[:, :, None], float("-inf"))
    probs = torch.softmax(padded, dim=1)

    flat_idx = torch.where(valid.reshape(-1), idx.reshape(-1),
                           torch.full_like(idx.reshape(-1), total))
    buf = torch.zeros(total + 1, heads, dtype=torch.float32, device=x.device)
    buf.index_copy_(0, flat_idx, probs.reshape(-1, heads))
    return buf[:total].to(x.dtype)


def get_input(x: torch.Tensor, x_offsets: torch.Tensor, max_seq_len: int = 1, **kwargs) -> list:
    """Sets randomly generated offsets to a legal single-tangular range (cases.yaml cannot express this constraint)."""
    batch = x_offsets.reshape(-1).numel() - 1
    total = x.shape[0]
    return [x, _build_offsets(x_offsets, total, batch, max_seq_len, x.device)]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

sum_l, heads, batch, max_seq_len = 4096, 64, 8, 512
x = torch.randn(sum_l, heads, dtype=torch.float16, device="npu")
x_offsets = torch.tensor([0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096],
                         dtype=torch.int32, device="npu")
y = cann_bench.jagged_softmax(x, x_offsets, max_seq_len)
```
