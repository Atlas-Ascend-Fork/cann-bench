# MobaAttention Operator API

## 1. Operator Overview

MoBA (Block Sparse Attention Operator), derived from the long context attention work of Moonshot AI (arXiv: 2502.13189). It applies the routing concept of MoE to the attention block of KV: the KV sequence is processed in... `block_size` blocks, where each query uses the "dot product of the average of the query and the keys within the block" as the gate score, calculating causal attention only for the selected `top_k` blocks. The prefill and training bottleneck of long context LLM have O(S²) computational complexity; MoBA reduces the attention work set of each query from S to approximately `top_k · block_size` positions, and which blocks to select is determined by the data during runtime.

**Main Use Cases**:
- Prefill and training acceleration of long context LLM (million token level), block sparsity attention layer of Kimi series models
- Switchable Attention in Dense/Sparse Hybrid Architecture (Compatible and Interchangeable with Dense Attention Parameters, MoBA)
- flash-linear-attention (FLA) Ecosystem 2026 - Operator semantics corresponding to FlashMoBA kernel added by 04

**Operator Characteristics**:
- Difficulty level: L5 (FusedComposite)
- Three-input (query/key/value, BSND, MHA) + three attributes (block_size, top_k, scaleValue), two-output (y + block_indices)
- Fusion block mean pooling, gate top-k block selection with precise parallel rules, block sparsity causal softmax attention
- Dependency on sparse structured data: The visible KV set for each (b, t, n) is determined at runtime based on the input data.
- block_indices is the output of the int32 structure, with exact comparison element by element (zero tolerance).

**Why L5**:
- **Performance barriers, not mathematical barriers**This document provides the complete mathematical definitions and required identities. The naive dense implementation (first calculating the [S, S] scores and then setting them to −∞ based on the selected results) is mathematically correct. However, its computational complexity is the same as that of dense causal attention. The block sparsity benefits are not fully utilized for long sequences, and it can only match the baseline performance. To significantly outperform the baseline, it is necessary to truly skip the unselected blocks. Moreover, the KV working set for each query row is determined by the gate mechanism at runtime, making static segmentation no longer applicable. The imbalance in load caused by the cur+ 1 number of optional blocks increasing with position and the top_k truncation requires the scheduling to be determined by the data dependency structure.
- **Selection semantics have zero tolerance.**block_indices is the structural output of int32, with exact element-by-element comparison. The rules for selecting the top-k items (choosing the smaller block index in case of equal scores), mandatory inclusion of the current block and its contribution to the quota, and filling in by 1 if the optional blocks are insufficient must all be completely consistent with this specification. Ambiguous implementations such as unstable sorting will directly fail.
- **Two-level numerical path interweaving**The gating process uses "mean pooling + dot product + top-k", while the attention mechanism employs "scaled dot product + softmax + weighted sum". Both processes consume the same key through different reduction methods. The hybrid mask pattern, which allows causal relationships within the current block while making all previous blocks visible, makes it impossible to directly apply the standard FlashAttention template (§ 2 provides an accurately mergeable piecewise softmax identity).
- **Hidden test set**: The evaluation includes undisclosed use cases (last block is incomplete, top_k ≥ nb, block_size = 1, prime numbers S, D = 96, etc.). The implementation must be based on these specifications, not on visible use cases.

## 2. Operator Definition

### Notation and block division

The positions 0..S− and 1 are divided into nb = ⌈S / block_size ⌉ blocks. Block j covers the position range [j·bs, min((j+1)·bs, S)). The last block may be incomplete (length S − (nb−1)·bs). Let block(p) = ⌊p / bs⌋ represent the block containing position p, and cur = block(t) represent the current block of the query position t. Each (b, n) is completely independent (MHA, no group sharing with KV). The subscripts b and n are omitted.

### Formula

**The (1) block represents the key.**(The key within the block is averaged along the position, and the last block is of actual length):

$$
\bar{k}_j = \frac{1}{|\text{block } j|} \sum_{p \in \text{block } j} k_p
$$

**(2) Gating score**(Not multiplied by scaleValue):

$$
s_{t,j} = \begin{cases} q_t \cdot \bar{k}_j & j < \text{cur} \\ +\infty & j = \text{cur (the current block must be selected and counts toward top\_k)} \\ -\infty & j > \text{cur (not eligible for selection)} \end{cases}
$$

**(3) Block selection**:

$$
B_t = \operatorname{top\_k}\left(s_{t,\cdot}\right)
$$

If the number of optional blocks cur+1 < top_k, select all (|B_t| = cur+1); if scores are tied, choose the block with the smaller index. Equivalent deterministic description: Sort in ascending order according to dictionary order (−s_{t,j}, j), and select the first min(top_k, cur+1) j's.

**(4) Set of key positions and attention**:

$$
P_t = \{\, p : \operatorname{block}(p) \in B_t \ \wedge\ p \le t \,\}
$$

(Causal relationship within the current block, fully visible in previous blocks; p = t always belongs to P_t, softmax has at least one valid position per line)

$$
y_t = \sum_{p \in P_t} \operatorname{softmax}_{p \in P_t}\left(\text{scaleValue} \cdot q_t \cdot k_p\right) \, v_p
$$

**(5) Structural output**:

$$
\text{block\_indices}[b, t, n, :] = \operatorname{sorted}(B_t) \text{ in ascending order, padded with } -1 \text{ to top\_k entries (int32)}
$$

### Mathematical reference: Combined identity of block-wise softmax

The weighted sum of the softmax on the selected blocks can be calculated independently for local statistics**Exact**Combine (mathematical identity, consistent with the one-shot softmax of P_t bit by bit). Let s_p = scaleValue · q_t · k_p. The local statistics of block j (p taken from positions ≤ t in block j):

$$
m_j = \max_p s_p, \qquad l_j = \sum_p e^{s_p - m_j}, \qquad o_j = \sum_p e^{s_p - m_j} \, v_p
$$

One-shot combination:

$$
m = \max_j m_j, \qquad l = \sum_j l_j e^{m_j - m}, \qquad y_t = \frac{\sum_j o_j e^{m_j - m}}{l}
$$

Online combination between pairs $(m_1, l_1, o_1) \oplus (m_2, l_2, o_2)$:

$$
m = \max(m_1, m_2), \quad l = l_1 e^{m_1 - m} + l_2 e^{m_2 - m}, \quad o = o_1 e^{m_1 - m} + o_2 e^{m_2 - m}
$$

Merging ensures commutative and associative properties; any merging order yields consistent results. The above identity has been numerically verified (the maximum deviation under fp64 compared to direct softmax is < 1e−12); any computationally equivalent order is acceptable.

## 3. API Specification

### Prototype

```python
moba_attention(Tensor query, Tensor key, Tensor value, int block_size, int top_k, float scaleValue) -> (Tensor y, Tensor block_indices)
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| query | Tensor | Yes | bfloat16/float16/float32 | [B, S, N, D] | Query tensor (BSND, block selection is independent for each head) |
| key | Tensor | Yes | bfloat16/float16/float32 | [B, S, N, D] | Key tensor, used both as block representatives (block-wise mean) and for attention |
| value | Tensor | Yes | bfloat16/float16/float32 | [B, S, N, D] | Value tensor |
| block_size | int | Yes | - | Scalar | Block size in KV (≥1); S does not need to be divisible; the last block is processed based on its actual length |
| top_k | int | Yes | - | Scalar | Number of blocks selected for each query (≥1); the current block is mandatory and counts towards the quota |
| scaleValue | float | Yes | - | Scalar | Attention scaling factor, typically 1 /sqrt(D); applies only to attention scores, not to gating scores |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| y | Consistent with query | [B, S, N, D] | Block-sparse attention output |
| block_indices | int32 | [B, S, N, top_k] | Selected block indices are sorted in ascending order; if less than top_k, −1 is used for padding (structural output, exact matching) |

### Data Types

| query/key/value dtype | y dtype | block_indices dtype | Internal calculations. |
|----------------------|---------|---------------------|----------|
| bfloat16 | bfloat16 | int32 | fp32 (both gating and attention reductions must have ≥fp32 accuracy) |
| float16 | float16 | int32 | fp32 |
| float32 | float32 | int32 | fp32 |

### Constraints

- The dtype and shape of query/key/value must be consistent
- `block_size ≥ 1`S does not need to be divisible by block_size (the last block participates in mean and attention based on its actual length);`block_size ≥ S` When nb = 1, it degenerates to standard causal attention
- `top_k ≥ 1`;`top_k ≥ nb` When all past and current blocks are selected, it also degenerates to standard causal attention;`top_k = 1` When only the current block is selected (block-diagonal causal attention)
- Gating scores**Not multiplied** scaleValue, attention scores multiplied by scaleValue
- The current block is mandatory and counts towards the top_k quota; blocks with j > cur cannot be selected
- Parallel rule: Blocks with the same gating score are selected based on the smaller index (deterministic selection)
- Effective indices in block_indices are sorted in ascending order, with −1 used for padding
- Gating reduction (mean, dot product) and attention reduction (softmax, weighted sum of PV) must be performed with fp32 or higher precision. This is a necessary condition for achieving satisfactory accuracy of y with low-precision inputs and for accurately reproducing block_indices (see § 4).

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 8 | cases.csv measured for 1 to 4 |
| `S`(Sequence length) | 1 ~ 32768 | cases.csv was measured against 512 ~ 16384, including prime numbers / non-aligned cases. |
| `N`(Header) | 1 ~ 64 | cases.csv measured for 1 to 32 |
| `D` (head dim) | {32, 64, 96, 128, 256} | cases.csv was measured primarily using 128 (paper configuration for MoBA). |
| `block_size` | 1 ~ 2048 | cases.csv was measured against 1 ~ 2048; the default value in the paper is 512. |
| `top_k` | 1 ~ 16 | The default value in the paper is 3 (including the current block). |
| dtype | bfloat16 / float16 / float32 | cases.csv measures coverage of all three types |
| `query/key/value` Value range. | [-1, 1] | Regular random ranges; boundary scenarios include [-8, 8] / [-0.001, 0.001]. |
| `scaleValue` | Commonly used 1 / sqrt(D). | Boundary scenarios such as 0.5 / 1.0 include non-standard values. |

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Output y (float type).**——Error metrics:

1. Mean relative error (MERE): The mean relative error across the sampling points.

   $$
   \text{MERE} = \text{avg}(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

2. Maximum relative error (MARE): The maximum relative error across the sampling points.

   $$
   \text{MARE} = \max(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

**Pass Criteria**(Using default thresholds of the ecosystem, no relaxation):

| Data Types | FLOAT32 | FLOAT16 | BFLOAT16 |
|----------|---------|---------|----------|
| **Pass Threshold** | 2^-13 | 2^-10 | 2^-7 |

If MERE < Threshold and MARE < 10 * Threshold, it is considered passed. Measurement basis (repository checker, public case 1 with scale B1S8192N16D128 - bs512 - tk3, plain golden fp32 calculation path vs fp64 true value): bfloat16 MERE 1.7e-6, MARE 7.4e-2 < 10 × 2 ^ -7; float16 MERE 1.4e-7, MARE 9.8e-4 < 10 × 2 ^ -10; float32 MERE 3.1e-7, MARE 1.5e-5 < 10 × 2 ^ -13 ——Default thresholds for all three dtype are met, no relaxation; compliance requires reduction to fp32 or higher precision. Small value ranges and elimination scenarios are handled by the evaluation framework's default standards.

**Output block_indices (structure of int32 output).**——Zero tolerance: Threshold 0, exactly equal for each element, failure if any inequality. Feasibility basis: Calculate gating with bf16 as input, and separately with fp32 and fp64. Select zero flipping for tens of thousands of queries (including S = 8192 / 16384 maximum public size) under 52. Implementation requires calculating gating with accuracy ≥ fp32 and adhering to the parallel rules of § 2 for accurate reproduction.

## 5. Standard Golden Code

```python
import torch
from typing import Tuple


def _moba_attention_core(query, key, value, block_size, top_k, scaleValue, compute_dtype):
    """Core Calculation: Block Gating Top-K Selection + Block Sparse Attention with Accuracy of compute_dtype

    Loop over (b, n) and Split into Query Blocks, Controlling Peak Memory Consumption of Intermediate Variables of [Q, S]
    """
    B, S, N, D = query.shape
    device = query.device
    nb = (S + block_size - 1) // block_size

    q_all = query.permute(0, 2, 1, 3).to(compute_dtype)   # [B, N, S, D]
    k_all = key.permute(0, 2, 1, 3).to(compute_dtype)     # [B, N, S, D]
    v_all = value.permute(0, 2, 1, 3).to(compute_dtype)   # [B, N, S, D]

    pos = torch.arange(S, device=device)                  # [S]
    blk_of_pos = pos // block_size                        # [S]: Block belonging to each position
    blk_ids = torch.arange(nb, device=device)             # [nb]
    # Actual length of each block (last block may be incomplete): len_j = min((j + 1)·bs, S) - j·bs
    blk_len = torch.clamp((blk_ids + 1) * block_size, max=S) - blk_ids * block_size

    y = torch.empty(B, S, N, D, dtype=compute_dtype, device=device)
    block_indices = torch.empty(B, S, N, top_k, dtype=torch.int32, device=device)

    q_chunk = 2048                                        # Query block size (only controls memory, does not affect results)
    arange_k = torch.arange(top_k, device=device)         # [top_k]
    k_take = min(top_k, nb)

    for b in range(B):
        for n in range(N):
            q = q_all[b, n]                               # [S, D]
            k = k_all[b, n]                               # [S, D]
            v = v_all[b, n]                               # [S, D]

            # Block represents key k̄_j = average of keys within the block (zero-filled to nb·bs before summing blocks, divided by actual length)
            k_pad = torch.zeros(nb * block_size, D, dtype=compute_dtype, device=device)
            k_pad[:S] = k
            k_mean = k_pad.reshape(nb, block_size, D).sum(dim=1) / blk_len.unsqueeze(-1)  # [nb, D]

            for qs in range(0, S, q_chunk):
                qe = min(qs + q_chunk, S)
                qt = q[qs:qe]                             # [Q, D]
                t_pos = pos[qs:qe]                        # [Q]
                cur = blk_of_pos[qs:qe]                   # [Q]: Current block index

                # ===Gating score (not multiplied by scaleValue)===
                gate = qt @ k_mean.T                      # [Q, nb]
                gate = gate.masked_fill(blk_ids.unsqueeze(0) > cur.unsqueeze(-1), float('-inf'))
                gate = gate.masked_fill(blk_ids.unsqueeze(0) == cur.unsqueeze(-1), float('inf'))

                # ===Selection of top_k: Descending stable sorting (base order is ascending block index → smaller index for parallel cases)===
                order = torch.sort(gate, dim=-1, descending=True, stable=True).indices  # [Q, nb]
                sel = order[:, :k_take]                   # [Q, k_take]
                if k_take < top_k:                        # top_k > nb: Select all and add a sentinel
                    pad = torch.full((qe - qs, top_k - k_take), nb, dtype=sel.dtype, device=device)
                    sel = torch.cat([sel, pad], dim=-1)   # [Q, top_k]
                # Number of optional blocks = cur + 1 (current block + previous blocks), excess set as sentinel nb
                n_valid = torch.clamp(cur + 1, max=top_k)                     # [Q]
                sel = sel.masked_fill(arange_k.unsqueeze(0) >= n_valid.unsqueeze(-1), nb)

                # ===Output of block_indices: Ascending order, sentinels (at the end) replaced with -1 ===
                sel_sorted = sel.sort(dim=-1).values                          # [Q, top_k]
                block_indices[b, qs:qe, n] = torch.where(
                    sel_sorted == nb, torch.full_like(sel_sorted, -1), sel_sorted
                ).to(torch.int32)

                # ===Block-level selection mask → Position-level mask ===
                sel_mask = torch.zeros(qe - qs, nb + 1, dtype=torch.bool, device=device)
                sel_mask.scatter_(1, sel.long(), True)
                sel_mask = sel_mask[:, :nb]                                   # [Q, nb]: Sentinel column discarded
                pos_mask = sel_mask[:, blk_of_pos]                            # [Q, S]: Position belonging to the selected block
                pos_mask &= pos.unsqueeze(0) <= t_pos.unsqueeze(-1)           # Causal relationship within the current block (p ≤ t)

                # ===Block sparse attention (p = t is always visible, softmax has at least one valid position per line)===
                scores = (qt @ k.T) * scaleValue                              # [Q, S]
                scores.masked_fill_(~pos_mask, float('-inf'))
                y[b, qs:qe, n] = torch.softmax(scores, dim=-1) @ v

    return y, block_indices


def moba_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_size: int,
    top_k: int,
    scaleValue: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    MoBA Block Sparse Attention Golden Reference (Plain Golden = Bench: Internal fp32 Calculation)

    Args:
        query: Query [B, S, N, D] for tensors (BSND, MHA, N heads share the same top-k semantics; each head selects independently)
        key: [B, S, N, D] key tensor
        value: [B, S, N, D] value tensor
        block_size: KV block size (positive integer; S does not need to be divisible; last block handled according to actual length)
        top_k: Number of blocks selected per query (≥ 1; current block is required and occupies one slot)
        scaleValue: Attention scaling factor (applies only to attention scores; gating scores are not multiplied)

    Returns:
        y: [B, S, N, D] attention output, dtype consistent with query
        block_indices: [B, S, N, top_k] int32; selected block indices sorted in ascending order; if less than top_k, fill with -1
    """
    original_dtype = query.dtype
    y, block_indices = _moba_attention_core(
        query, key, value, block_size, top_k, scaleValue, torch.float32)
    return y.to(original_dtype), block_indices


def moba_attention_oracle(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_size: int,
    top_k: int,
    scaleValue: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _moba_attention_core(query, key, value, block_size, top_k, scaleValue, query.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

B, S, N, D = 1, 8192, 16, 128
block_size, top_k = 512, 3
scaleValue = 1.0 / (D ** 0.5)

query = torch.randn(B, S, N, D, dtype=torch.bfloat16, device="npu")
key = torch.randn(B, S, N, D, dtype=torch.bfloat16, device="npu")
value = torch.randn(B, S, N, D, dtype=torch.bfloat16, device="npu")

y, block_indices = moba_attention(query, key, value, block_size, top_k, scaleValue)
# y.shape: [B, S, N, D]；block_indices.shape: [B, S, N, top_k]，int32
```

### References

- Lu, E. et al. (2025). "MoBA: Mixture of Block Attention for Long-Context LLMs". arXiv: 2502.13189 (Moonshot AI, source of the algorithm)
- flash-linear-attention (FLA) project. FlashMoBA kernel (2026 - 04 added; this operator corresponds to the open-source implementation in GPU)
- Dao, T. et al. (2022). "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness". NeurIPS 2022 (§ 2 is one of the sources of the block-wise softmax combination identity)
