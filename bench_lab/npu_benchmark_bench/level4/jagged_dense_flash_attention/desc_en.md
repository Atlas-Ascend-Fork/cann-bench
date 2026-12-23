# JaggedDenseFlashAttention Operator API

## 1. Operator Overview

JaggedDenseFlashAttention is the variable-length attention forward in FBGEMM recommendation system scenarios: The query / value are variable-length (jagged) sequences concatenated along the 0 dimension, and the key is a dense matrix for each batch. The operator calculates for each batch `Q_b @ K_b^T + bias`And...**Along the jagged sequence dimension**Performs softmax, and then multiplies it with the value.

**Main Use Cases**:
- Attention for variable-length user behavior sequences in recommendation systems
- Variable-length attention forward for FBGEMM / DLRM type models
- Replace variable-length sequences with 「padding + mask + SDPA」

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- Five-input single-output:`q`,`k`,`v`,`attn_bias`,`jagged_offsets` (int32)→ `out`
- Softmax along the sequence dimension (dim= 0), not along the key's slot dimension
- Inside `tl.dot` The batch output follows fp32 (allow_tf32 = False).

## 2. Operator Definition

### Formula

$$
L_b = \min(\text{offsets}[b+1] - \text{offsets}[b],\ \text{max\_seq\_len})
$$

$$
S_b = Q_b K_b^\top + \text{attn\_bias}[b, :L_b], \qquad
P_b = \operatorname{softmax}(S_b, \text{dim}=0)
$$

$$
\text{out}[b] = P_b^\top V_b \in \mathbb{R}^{T \times D}
$$

where $Q_b = q[\text{start}_b : \text{start}_b + L_b]$,$V_b$ Same applies.$L_b = 0$ The batch output maintains 0 (corresponding to the early return of the kernel).

Implementation suggestion: Extract the first row of each sequence according to offsets. $L_b$ Calculate... `baddbmm(attn_bias[b], Q_b, K_b^T)`Mask out the out-of-bounds rows. $-\infty$ Apply softmax on the trailing sequence dimensions, and then multiply with... $V_b$ Equal-length batches can omit mask/scattering.`sum_L == B * max_seq_len`The excess parts are not included in the calculation.

## 3. API Specification

### Prototype

```python
cann_bench.jagged_dense_flash_attention(Tensor q, Tensor k, Tensor v, Tensor attn_bias, Tensor jagged_offsets, int max_seq_len) -> Tensor out
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| q | Tensor | Required | Variable-length query, shape = `[sum_L, D]` |
| k | Tensor | Required | dense key, shape = `[B, D, T]` |
| v | Tensor | Required | Variable-length value, shape = `[sum_L, D]` |
| attn_bias | Tensor | Required | Additive bias for each batch, shape = `[B, max_seq_len, T]` |
| jagged_offsets | Tensor | Required | Start and end offsets for each batch, shape = `[B+1]`int32, monotonically non-decreasing |
| max_seq_len | int | Required | Maximum number of rows involved in each sequence calculation |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| out | `[B, T, D]` | Same as input q | Attention output for each batch |

### Data Types

| Input q / k / v / attn_bias data type | jagged_offsets dtype | Output out data type |
|----------------------------------|----------------------|----------------|
| float16 | int32 | float16 |
| float32 | int32 | float32 |
| bfloat16 | int32 | bfloat16 |

### Constraints

- `q`,`v`,`attn_bias` The number of batches must match `attn_bias.shape[0]`,`k.shape[0]`,`len(jagged_offsets)-1` Consistent.
- `jagged_offsets` The length must be `B+1`Elements are monotonically non-decreasing`jagged_offsets[0] == 0`,`jagged_offsets[-1] == sum_L`.
- The length of each sequence does not exceed `max_seq_len`The excess part is not included in the calculation.
- `attn_bias.shape[1] == max_seq_len`.
- `D`,`T` It can be any positive integer (no requirement for 64 alignment).
- When `sum_L == B * max_seq_len` Follow the equal-length branch if possible; otherwise, follow the variable-length assembly branch.
- Calculation completed in fp32, output backcasted `q.dtype`.

## 4. Standard Golden Code

```python
import torch

"""
PyTorch golden reference implementation of JaggedDenseFlashAttention.

Longer query (jagged) x dense key/value forward:
    logits = Q_b @ K_b^T + attn_bias[b, :L_b]
    P_b = softmax (logits, dim = 0)
    out[b] = P_b^T @ V_b                     # [T, D]
Full fp32 (allow_tf32 = False), final remix of q.dtype.

Formula:
    L_b = min(jagged_offsets[b+1] - jagged_offsets[b], max_seq_len)
    S_b = Q_b @ K_b^T + attn_bias[b, :L_b]
    out[b] = softmax(S_b, dim=0)^T @ V_b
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


def jagged_dense_flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                 attn_bias: torch.Tensor, jagged_offsets: torch.Tensor,
                                 max_seq_len: int) -> torch.Tensor:
    """
    Query x dense key/value approach forward

    Formula:
        L_b = min(jagged_offsets[b+1] - jagged_offsets[b], max_seq_len)
        S_b = Q_b @ K_b^T + attn_bias[b, :L_b]
        out[b] = softmax(S_b, dim=0)^T @ V_b

    Args:
        q: Longer query [sum_L, D]
        k: dense key [B, D, T]
        v: Long value [sum_L, D]
        attn_bias: Added bias [B, max_seq_len, T] for each watch
        jagged_offsets: Watches each of the sum_L dimensions offsets the [B+1], int32, uncut
        max_seq_len: Maximum number of rows involved in each sequence calculation

    Returns:
        [B, T, D], dtype and q
    """
    batch, dim, slots = k.shape
    total = q.shape[0]
    rows = max_seq_len

    if total == batch * rows:
        # Equal-length batch: q / v itself is the continuous layout of [B, rows, D]
        q_pad = q.reshape(batch, rows, dim).to(torch.float32)
        v_pad = v.reshape(batch, rows, dim).to(torch.float32)
        logits = torch.baddbmm(attn_bias[:, :rows, :].to(torch.float32), q_pad, k.to(torch.float32))
        probs = torch.softmax(logits, dim=1)
        return torch.bmm(probs.transpose(1, 2), v_pad).to(q.dtype)

    pos = torch.arange(rows, dtype=torch.int64)
    lengths = (jagged_offsets[1:] - jagged_offsets[:-1]).to(torch.int64)
    valid = pos.reshape(1, rows) < lengths.reshape(batch, 1)
    idx = (jagged_offsets[:-1].reshape(batch, 1).to(torch.int64) + pos.reshape(1, rows)).clamp(min=0, max=total - 1)

    q_pad = torch.index_select(q, 0, idx.reshape(-1)).to(torch.float32).reshape(batch, rows, dim)
    v_pad = torch.index_select(v, 0, idx.reshape(-1)).to(torch.float32).reshape(batch, rows, dim)

    logits = torch.baddbmm(attn_bias[:, :rows, :].to(torch.float32), q_pad, k.to(torch.float32))
    logits = logits.masked_fill(~valid[:, :, None], float("-inf"))
    probs = torch.softmax(logits, dim=1)
    return torch.bmm(probs.transpose(1, 2), v_pad).to(q.dtype)


def get_input(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_bias: torch.Tensor,
              jagged_offsets: torch.Tensor, max_seq_len: int = 1, **kwargs) -> list:
    """Sets randomly generated offsets to a legal single-tangular range (cases.yaml cannot express this constraint)."""
    batch = jagged_offsets.reshape(-1).numel() - 1
    total = q.shape[0]
    return [q, k, v, attn_bias, _build_offsets(jagged_offsets, total, batch, max_seq_len, q.device)]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

batch, dim, slots, max_seq_len = 8, 64, 32, 512
sum_l = batch * max_seq_len
q = torch.randn(sum_l, dim, dtype=torch.bfloat16, device="npu")
k = torch.randn(batch, dim, slots, dtype=torch.bfloat16, device="npu")
v = torch.rand(sum_l, dim, dtype=torch.bfloat16, device="npu")
attn_bias = torch.randn(batch, max_seq_len, slots, dtype=torch.bfloat16, device="npu")
offsets = torch.arange(0, sum_l + 1, max_seq_len, dtype=torch.int32, device="npu")
out = cann_bench.jagged_dense_flash_attention(q, k, v, attn_bias, offsets, max_seq_len)
```
