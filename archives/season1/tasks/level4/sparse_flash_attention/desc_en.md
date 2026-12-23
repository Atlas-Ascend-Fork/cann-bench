# SparseFlashAttention Operator API

## 1. Operator Overview

An efficient sparse attention calculation operator for large sequence length inference scenarios. Unlike the standard FlashAttention which calculates attention for all KV positions, SparseFlashAttention does so by... `sparseIndices` Specify the KV subset that needs to be considered for each query position. Only the KV positions are subjected to scale dot product attention, thereby reducing computational and memory overhead.

Supports Grouped Query Attention (GQA): The number of query heads in N1 can be greater than the number of KV heads in N2 (requiring N1 to be divisible by N2). Each N1/N2 of query heads shares the same set of KV heads and their sparse indices. Also supports different head dimensions (Dk and Dv) for query/key and value.

**Main Use Cases**:
- Efficient attention calculation in long-sequence reasoning of large language models
- Reducing the complexity of attention calculation in long text understanding and generation tasks (from O(S1 × S2) to O(S1 × topK))
- Requires acceleration of Transformer inference with sparse attention patterns
- Sparse attention under GQA/MLA architecture

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Four-input (query, key, value, sparseIndices) single-output
- Fusion of sparse index gathering, scaled dot product attention, and softmax calculation
- Supports GQA (N1 ≥ N2, N1% N2 == 0) and different head dimensions (Dk, Dv)
- Supports two tensor layouts: BSND and BNSD
- Supported `is_causal` Causal mask: A mask from the lower right diagonal of the [S1, S2] attention matrix is applied over the sparse gather. For sparseIndices, entries that are selected but lie above the diagonal (i.e., those in the KV sequence position that satisfy idx > s1 + (S2 - S1)) will have a value of -inf before the softmax function.
- **The value and key are numerically identical.**(Reasoning based on the latent KV cache semantics of MLA):
  - When `Dk == Dv` When,`value == key`(K and V are exactly the same)
  - When `Dk > Dv`(Typical MLA: Dk = 576 = 512_nope+64_rope, Dv = 512),`value == key[..., :Dv]`(V is a prefix slice of the first Dv dimensions of K)
  - The API retains the value as an independent input parameter to be compatible with the general attention API. The caller must ensure this relationship.

## 2. Operator Definition

### Sparse mechanism

For each KV head group `(b, n2, s1)`,`sparseIndices` At the corresponding position in the text, indicate the topK sequence position indices (value range) of KV that need to be considered for this query. `[0, S2)`). The N1 / N2 query headers within this group share the same sparse index. Attention calculation is performed only at these topK selected KV positions.

`sparseIndices` The three-dimensional layout of `inputLayout` Consistent:
- BSND layout: The sparseIndices shape is `[B, S1, N2, topK]`
- BNSD layout: The sparseIndices shape is `[B, N2, S1, topK]`

### Formula

$$
K_{sel} = \text{gather}(K, \text{sparseIndices}) \quad V_{sel} = \text{gather}(V, \text{sparseIndices})
$$

$$
y = \text{softmax}\left(Q \times K_{sel}^T \times \text{scaleValue}\right) \times V_{sel}
$$

Specific substeps:
1. **Sparse Gather**: According to `sparseIndices` Extracting the selected KV subset from key/value
   - Taking BNSD as an example:$K_{sel}[b, n2, s1, i, :] = K[b, n2, \text{sparseIndices}[b, n2, s1, i], :]$, shape `[B, N2, S1, topK, Dk]`
   - $V_{sel}$ Similarly, shape `[B, N2, S1, topK, Dv]`
2. **Expand GQA**: Translate it into English. Just provide the translated text, no additional explanations needed. `K_sel` and `V_sel` Copy G= N1/N2 times along the head dimension, expanding to `[B, N1, S1, topK, ...]`
3. **Scale dot product**:$\text{scores} = Q \cdot K_{sel}^T \times \text{scaleValue}$, shape `[B, N1, S1, topK]`
4. **Causal mask (optional)**: When `is_causal=True` When doing so, for each query position `s1` and each topK slot `i`, if `sparseIndices[..., s1, i] > s1 + (S2 - S1)`If the selected KV location lies above the diagonal of the [S1, S2] attention matrix, then set the scores for that location to $-\infty$
5. **Softmax normalization**:$\text{attn\_weights} = \text{softmax}(\text{scores}, \text{dim}=-1)$Normalize on the topK dimension
6. **Weighted summation**:$y = \text{attn\_weights} \times V_{sel}$

### Layout description

| inputLayout | query | key | value | sparseIndices | output |
|-------------|-------|-----|-------|---------------|--------|
| BSND | [B, S1, N1, Dk] | [B, S2, N2, Dk] | [B, S2, N2, Dv] | [B, S1, N2, topK] | [B, S1, N1, Dv] |
| BNSD | [B, N1, S1, Dk] | [B, N2, S2, Dk] | [B, N2, S2, Dv] | [B, N2, S1, topK] | [B, N1, S1, Dv] |

### Differences from the standard FlashAttention

| Items | FlashAttention | SparseFlashAttention |
|------|---------------|---------------------|
| Attention range | All S2 KV positions | sparseIndices, designated as topK, located at KV. |
| Computational complexity | O(S1 × S2 × D) | O(S1 × topK × D), topK << S2 |
| Additional inputs | None | sparseIndices |
| Softmax range | S2 dimension | topK dimension (only for selected KV locations) |
| Support for GQA | Yes | Yes (N1% N2 == 0) |
| head dim | Q/K shares Dk, V can use different Dv | Same left |

## 3. API Specification

### Prototype

```python
sparse_flash_attention(Tensor query, Tensor key, Tensor value, Tensor sparseIndices, float scaleValue, str inputLayout="BSND", bool is_causal=False) -> Tensor y
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| query | Tensor | Yes | float16/bfloat16 | BSND: [B, S1, N1, Dk]; BNSD: [B, N1, S1, Dk] | Query tensor |
| key | Tensor | Yes | float16/bfloat16 | BSND: [B, S2, N2, Dk]; BNSD: [B, N2, S2, Dk] | Key tensor, head dim consistent with query |
| value | Tensor | Yes | float16/bfloat16 | BSND: [B, S2, N2, Dv]; BNSD: [B, N2, S2, Dv] | Value tensor, head dim can be different from key. Semantically required `value == key[..., :Dv]`(Prefix view of the same latent KV cache, when Dk==Dv, it degenerates to) `value == key`) |
| sparseIndices | Tensor | Yes | int32 | BSND: [B, S1, N2, topK]; BNSD: [B, N2, S1, topK] | Sparse index grouped by KV heads, first three dimensions consistent with inputLayout |
| scaleValue | float | Yes | - | Scalar | Scaling factor, usually 1 /sqrt(Dk) |
| inputLayout | str | No | - | - | Tensor layout format, "BSND" (default) or "BNSD" |
| is_causal | bool | No | - | - | Whether to enable causal mask (aligned in the lower right corner), default is False. When True, additional masking of KV sequence positions is applied on top of the sparse selection `idx > s1 + (S2 - S1)` Entries |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| y | Consistent with query | BSND: [B, S1, N1, Dv]; BNSD: [B, N1, S1, Dv] | Sparse attention output, layout consistent with input |

### Data Types

| query/key/value dtype | sparseIndices dtype | Output dtype |
|----------------------|--------------------|-----------|
| bfloat16 | int32 | bfloat16 |
| float16 | int32 | float16 |

### Constraints

- The dtype of query, key, and value must be consistent
- The head dim of query and key must be the same (Dk), while the head dim of value can be different (Dv).
- N1 must be divisible by N2 (grouping constraint for GQA), and when N1 == N2, it degenerates to MHA.
- The range of sparseIndices is `[0, S2)`That is, the valid index within the sequence length range of KV
- The indices under the same `(b, n2, s1)` The following topK indices must be unique. Golden uses scatter to convert the indices into a bool mask.
  Then, the scores are masked, which is equivalent to gather item by item when there are no duplicates. If a duplicate index appears, it is only counted once.
  The result is different from the semantics of "accumulating item by item according to topK slots."
- topK (the number of KV each query focuses on) can take any value, with 1 ≤ topK ≤ S2
- scaleValue is usually set to $1/\sqrt{Dk}$
- inputLayout must be "BSND" or "BNSD," and the layout of all tensors (including sparseIndices and output) must be consistent.
- `is_causal=True` Time requirements $S1 \le S2$; If all topK slots in a query row are masked by the causal mask (extreme case), the softmax output of that row will be processed according to all 0
- **Semantic constraints `value == key[..., :Dv]`**: The value must be the Dv-dimensional prefix of the key (different views of the same latent KV cache). When `Dk == Dv` it degenerates to `value == key`; when `Dk == Dv + 64`When value is key_nope, for example, in the case of MLA typical Dk= 576 /Dv= 512. The operator API retains value as an independent input parameter to be compatible with the general attention API. The caller is responsible for ensuring this relationship; the Golden implementation in this specification does not enforce this check.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 64 | cases.csv measured for 1 to 32 |
| `S1`(Query sequence length) | 1 ~ 2048 | cases.csv is measured against 1 ~ 1024; S1 = 1 corresponds to decode, S1 = 2 / 4 corresponds to MTP, S1 is larger and corresponds to prefill. |
| `S2`(Length of KV sequence) | 1 ~ 16384 | cases.csv is measured against 1024 ~ 8192.`is_causal=True` Time requirements `S1 ≤ S2` |
| `N1`(Number of heads of query) | 1 ~ 256 | cases.csv measured for 32 to 128 |
| `N2`(Number of heads of KV) | 1 ~ 64 | cases.csv is measured against 1 / 8; it must meet certain conditions. `N1 % N2 == 0`(Group constraints for GQA),`N1 == N2` which degenerates to MHA. |
| `Dk` (query/key head dim) | 64 must be aligned. | cases.csv is measured against 128 / 192 / 512 / 576; typical MHA / GQA Dk= 128 or 192, typical MLA Dk= 512 (no) or Dk= 576 (no= 512 +rope= 64). |
| `Dv` (value head dim) | 64 must be aligned, Dv ≤ Dk. | cases.csv is measured against 128 / 512; semantically. `value == key[..., :Dv]` |
| `topK`(Number of sparsely selected items) | 1 ~ 2048 | cases.csv is measured against 512 / 1024; requirements are met. `1 ≤ topK ≤ S2` |
| `sparseIndices` Value range. | [0, S2) | int32 must be a valid index within the sequence length range of KV. |
| `scaleValue` | Any positive floating point number. | cases.csv is measured against 0.04167 ~ 0.08838, approximately. `1/sqrt(Dk)` |
| `inputLayout` | {"BSND", "BNSD"} | cases.csv is measured against both; the layout of all tensors (including sparseIndices and output) must be consistent. |
| `is_causal` | {True, False} | cases.csv covers both values. True masks positions where `sparseIndices[..., s1, i] > s1 + (S2 - S1)`. |
| dtype | float16 / bfloat16 | cases.csv is measured against both; the query/key/value dtype must be consistent; sparseIndices is fixed for int32. |

Constraints:`N1 % N2 == 0`;`Dv ≤ Dk` And semantically required. `value == key[..., :Dv]`;`is_causal=True` Time requirements `S1 ≤ S2`If all slots in a query row of topK are masked by a causal mask, the softmax output of that row is processed according to all 0.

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
PyTorch golden reference implementation of SparseFlashAttention.

Sparse attention supports GQA (N1 != N2), different head dimensions (Dk != Dv),
and the BSND and BNSD layouts. Each query attends only to the KV entries selected by sparseIndices.

Semantic constraints:
    value and key share the same underlying MLA latent KV cache:
      - Dk == Dv: value == key.
      - Dk > Dv: value == key[..., :Dv] (a prefix slice; typical MLA uses Dk=576 and Dv=512).
    The operator retains a separate input for compatibility with the general attention API.
    The caller must ensure this relationship; this golden implementation does not enforce it.

Formula: mask = scatter(sparseIndices) -> bool[B, N2, S1, S2]
      scores = Q @ K^T * scaleValue; set scores outside the mask to -inf
      y = softmax(scores) @ V (V is semantically equivalent to K[..., :Dv])
Assume that sparseIndices contains no duplicates for a given (b, n2, s1).
"""


def sparse_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparseIndices: torch.Tensor,
    scaleValue: float,
    inputLayout: str = "BSND",
    is_causal: bool = False,
) -> torch.Tensor:
    """
    Sparse FlashAttention, supports GQA, different head dim and BSND/BNSD layouts

    Semantic constraints: Value and key share the same underlying MLA latent KV cache:
        - When Dk == Dv: value == key
        - When Dk > Dv: value == key[...,:Dv] (typical MLA: Dk = 576, Dv = 512)
        This Golden does not perform mandatory checks; the caller must ensure this relationship.

    Args:
        query: Query tensor, BSND: [B, S1, N1, Dk], BNSD: [B, N1, S1, Dk]
        key: Key tensor, BSND: [B, S2, N2, Dk], BNSD: [B, N2, S2, Dk]
        value: Value tensor, BSND: [B, S2, N2, Dv], BNSD: [B, N2, S2, Dv]; semantically equal to key[...,:Dv]
        sparseIndices: Sparse indices (int32), BSND: [B, S1, N2, topK], BNSD: [B, N2, S1, topK]
        scaleValue: Scaling factor
        inputLayout: Tensor layout, "BSND" or "BNSD"
        is_causal: Whether to apply the bottom-right-aligned causal mask in addition to sparse selection.
            If True, KV positions idx > s1 + (S2 - S1) are masked out. Requires S1 <= S2.

    Returns:
        Attention output, layout consistent with input
    """
    # Unified conversion to BNSD for internal calculations
    if inputLayout == "BSND":
        q = query.permute(0, 2, 1, 3)              # [B, N1, S1, Dk]
        k = key.permute(0, 2, 1, 3)                 # [B, N2, S2, Dk]
        v = value.permute(0, 2, 1, 3)               # [B, N2, S2, Dv]
        si = sparseIndices.permute(0, 2, 1, 3)      # [B, N2, S1, topK]
    else:  # BNSD
        q, k, v, si = query, key, value, sparseIndices

    B, N1, S1, Dk = q.shape
    N2 = k.shape[1]
    S2 = k.shape[2]
    G = N1 // N2

    # Convert sparse indices to bool masks using scatter: [B, N2, S1, S2]
    mask = torch.zeros(B, N2, S1, S2, dtype=torch.bool, device=q.device)
    mask.scatter_(-1, si.long(), True)

    # Causal mask (aligned in the lower right corner): Remove columns where j > i + (S2 - S1) from the optional set
    if is_causal:
        s1_idx = torch.arange(S1, device=q.device).unsqueeze(-1)  # [S1, 1]
        s2_idx = torch.arange(S2, device=q.device).unsqueeze(0)   # [1, S2]
        causal_keep = s2_idx <= (s1_idx + (S2 - S1))               # [S1, S2]
        mask = mask & causal_keep  # Broadcast to [B, N2, S1, S2]

    # GQA: Split N1 into (N2, G) using reshape to avoid head expansion of K/V materialization
    q_g = q.reshape(B, N2, G, S1, Dk)

    # After calculating the complete scores, mask unselected positions: [B, N2, G, S1, S2]
    # Within the same (b, n2, s1), sparseIndices has no duplicates; the semantics of mask and gather are equivalent
    scores = torch.einsum('bngsd,bnkd->bngsk', q_g, k) * scaleValue
    scores.masked_fill_(~mask.unsqueeze(2), float('-inf'))

    # In-place softmax to avoid holding two tensors, scores and attn_weights, simultaneously
    # Handle rows with a full mask: When a row is fully masked, max is -inf, requiring special handling
    scores_max = scores.max(dim=-1, keepdim=True).values
    all_masked = torch.isinf(scores_max) & (scores_max < 0)  # Detect rows with all values being -inf
    scores -= scores_max
    scores.exp_()
    scores_sum = scores.sum(dim=-1, keepdim=True)
    # Keep rows with a full mask as 0; do not perform division
    scores = torch.where(all_masked, torch.zeros_like(scores), scores / scores_sum)

    # Weighted summation: [B, N2, G, S1, Dv] -> [B, N1, S1, Dv]
    out = torch.einsum('bngsk,bnkd->bngsd', scores, v)
    out = out.reshape(B, N1, S1, -1)

    # Return to the original layout
    if inputLayout == "BSND":
        out = out.permute(0, 2, 1, 3)   # [B, S1, N1, Dv]

    # Permute only stride; the output contract requires continuity (issue # 146);
    # The einsum output of the BNSD path is already continuous;.contiguous() returns the original value without additional copying
    return out.contiguous()
```

## 6. Additional Information

### Examples

```python
import torch

B, S1, S2, N1, N2, Dk, Dv, topK = 2, 1024, 8192, 32, 8, 128, 128, 512

# BSND layout
query = torch.randn(B, S1, N1, Dk, dtype=torch.float16, device="npu")
key = torch.randn(B, S2, N2, Dk, dtype=torch.float16, device="npu")
value = torch.randn(B, S2, N2, Dv, dtype=torch.float16, device="npu")
sparseIndices = torch.stack([
    torch.randperm(S2)[:topK] for _ in range(B * N2 * S1)
]).reshape(B, S1, N2, topK).to(dtype=torch.int32, device="npu")
y = sparse_flash_attention(query, key, value, sparseIndices,
                            scaleValue=1.0 / (Dk ** 0.5),
                            inputLayout="BSND",
                            is_causal=False)
# y.shape: [B, S1, N1, Dv]
```
