# SparseFlashAttention Operator API

## 1. Operator Overview

An efficient sparse attention calculation operator for large sequence length inference scenarios. Unlike the standard FlashAttention which calculates attention for all KV positions, SparseFlashAttention does so by... `sparseIndices` Specify the KV subset that needs to be considered for each query position. Only the KV positions are subjected to scale dot product attention, thereby reducing computational and memory overhead.

Supports Grouped Query Attention (GQA): The number of query heads N1 can be greater than or equal to the number of KV heads N2 (with the requirement that N1 must be divisible by N2). Each N1/N2 group of query heads shares the same KV head and its sparse indices. It also supports different head dimensions (Dk and Dv) for query/key and value.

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
| is_causal | bool | No | - | - | Whether to enable causal masking (aligned in the lower right corner), default is False. When True, additional masking is applied on top of the sparse gather. `sparseIndices[..., s1, i] > s1 + (S2 - S1)` Position. |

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
- N1 must be divisible by N2 (GQA grouping constraint). When N1 == N2, it degenerates to MHA.
- The range of sparseIndices is `[0, S2)`That is, valid indices within the sequence length range of KV; each `(b, n2, s1)` Should not have duplicates within the line.
- topK (the number of KV items per query) must satisfy 1 ≤ topK ≤ min(2048, S2).
- scaleValue must be a finite positive number, usually set to $1/\sqrt{Dk}$
- inputLayout must be "BSND" or "BNSD," and the layout of all tensors (including sparseIndices and output) must be consistent.
- `is_causal=True` Time requirements $S1 \le S2$; If all topK slots in a query row are masked by the causal mask (extreme case), the softmax output of that row will be processed according to all 0
- **Semantic constraints `value == key[..., :Dv]`**: The value must be the Dv-dimensional prefix of the key (different views of the same latent KV cache). When `Dk == Dv` it degenerates to `value == key`; when `Dk == Dv + 64`When value is key_nope, for example, in the case of MLA typical Dk= 576 /Dv= 512. The operator API retains value as an independent input parameter to be compatible with the general attention API. The caller is responsible for ensuring this relationship; the Golden implementation in this specification does not enforce this check.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 64 | Calculated independently for each batch. |
| `S1`(Query sequence length) | 1 ~ 2048 | Supports decode, MTP, and prefill scenarios. |
| `S2`(Length of KV sequence) | 1 ~ 16384 | The causal pattern requires S1 ≤ S2. |
| `N1`(Number of heads of query) | 1 ~ 256 | It is necessary that N1% N2 == 0. |
| `N2`(Number of heads of KV) | 1 ~ 64 | The same group of query heads shares KV head; when N1 == N2, it becomes MHA. |
| `Dk` (query/key head dim) | 64 must be aligned. | The last dimension of query and key must be consistent. |
| `Dv` (value head dim) | 64 must be aligned, Dv ≤ Dk. | Value equals the first Dv dimensions of key prefix. |
| `topK`(Number of sparsely selected items) | 1 ~ min(2048, S2) | The sparse indices corresponding to the same query must be distinct. |
| `sparseIndices` Value range. | [0, S2) | int32 must be a valid index within the sequence length range of KV. |
| `scaleValue` | Finite positive floating point numbers | Usually set to $1/\sqrt{Dk}$ |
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



Golden numerical path: For float16 / bfloat16, the dot products, softmax, and weighted sums are accumulated in float32, and finally converted to the input dtype. For FP64 oracle, the converted float64 is received, and the complete float64 operation is performed before returning float64. The outputs of BSND / BNSD are continuous. The reference implementation follows KV and query tile gathering, without allocating the complete S1 × S2 scores, nor copying the KV header of GQA. get_input performs stable hashing on the 256 index samples and the 32 query and key samples, deriving local random seeds, without relying on the global RNG or case number. The random priority block contains at most 1, 048, 576 elements, with topK > S2 for error handling.

## 5. Standard Golden Code

```python

import hashlib
import math

import torch


def _as_bnsd(query, key, value, sparse_indices, layout):
    if layout == "BSND":
        return tuple(x.permute(0, 2, 1, 3) for x in (query, key, value, sparse_indices))
    if layout == "BNSD":
        return query, key, value, sparse_indices
    raise ValueError("inputLayout must be BSND or BNSD")


def _validate(q, k, v, indices, scale, causal):
    if any(x.ndim != 4 for x in (q, k, v, indices)):
        raise ValueError("all four inputs must have rank four")
    b, n1, s1, dk = q.shape
    if min(q.shape) <= 0 or min(k.shape) <= 0 or min(v.shape) <= 0:
        raise ValueError("tensor dimensions must be positive")
    n2, s2, dv = k.shape[1], k.shape[2], v.shape[-1]
    if b > 64 or s1 > 2048 or s2 > 16384 or n1 > 256 or n2 > 64:
        raise ValueError("B/S1/S2/N1/N2 exceed the documented support range")
    if k.shape[0] != b or k.shape[-1] != dk or v.shape[:3] != k.shape[:3]:
        raise ValueError("query/key/value shapes are inconsistent")
    if n1 % n2 or dv > dk or dk % 64 or dv % 64:
        raise ValueError(
            "N1 must be divisible by N2; Dk/Dv must be 64-aligned, Dv <= Dk"
        )
    if indices.shape[:3] != (b, n2, s1) or not 1 <= indices.shape[-1] <= min(2048, s2):
        raise ValueError(
            "sparseIndices must have shape [B,N2,S1,topK], 1 <= topK <= min(2048,S2)"
        )
    if causal and s1 > s2:
        raise ValueError("causal attention requires S1 <= S2")
    if not math.isfinite(float(scale)) or scale <= 0:
        raise ValueError("scaleValue must be positive and finite")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("query/key/value dtypes must match")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("sparseIndices must be integer")
    if bool((indices < 0).any()) or bool((indices >= s2).any()):
        raise ValueError("sparseIndices entries must lie in [0,S2)")


def _attention(
    query,
    key,
    value,
    sparse_indices,
    scale,
    layout,
    causal,
    force_fp64=False,
    native_precision=False,
):
    q, k, v, indices = _as_bnsd(query, key, value, sparse_indices, layout)
    _validate(q, k, v, indices, scale, causal)
    b, n1, s1, dk = q.shape
    n2, s2, dv, topk = k.shape[1], k.shape[2], v.shape[-1], indices.shape[-1]
    group = n1 // n2
    if force_fp64 or q.dtype == torch.float64:
        work_dtype = torch.float64
    else:
        # The compatibility bench stores each arithmetic stage in the input
        # dtype, as the historical reference did. Public/FP64 paths keep their
        # existing arithmetic policy; all paths retain sparse bounded gathers.
        work_dtype = q.dtype if native_precision else torch.float32
    out = torch.empty((b, n1, s1, dv), device=q.device, dtype=work_dtype)
    # Bound selected-KV tensors plus scores to about 16 MiB. Tile size follows
    # shape/dtype only and never changes the attention definition.
    bytes_per_row = (topk * (dk + dv) + group * (dk + topk + dv)) * torch.empty(
        (), dtype=work_dtype
    ).element_size()
    rows_per_tile = max(1, min(64, (16 * 1024 * 1024) // bytes_per_row))
    for batch in range(b):
        for head in range(n2):
            # Convert each KV source head once, rather than repeating it G times.
            key_head = k[batch, head].to(work_dtype)
            value_head = v[batch, head].to(work_dtype)
            head_start = head * group
            for start in range(0, s1, rows_per_tile):
                stop = min(s1, start + rows_per_tile)
                ids = indices[batch, head, start:stop].long()
                selected_key = key_head.index_select(0, ids.reshape(-1)).reshape(
                    stop - start, topk, dk
                )
                selected_value = value_head.index_select(0, ids.reshape(-1)).reshape(
                    stop - start, topk, dv
                )
                query_tile = (
                    q[batch, head_start : head_start + group, start:stop]
                    .transpose(0, 1)
                    .to(work_dtype)
                )
                scores = torch.bmm(query_tile, selected_key.transpose(1, 2)) * scale
                if causal:
                    limit = (
                        torch.arange(start, stop, device=q.device).unsqueeze(-1)
                        + s2
                        - s1
                    )
                    scores.masked_fill_(~(ids <= limit).unsqueeze(1), float("-inf"))
                # Avoid -inf - -inf and zero division for fully masked rows.
                row_max = scores.amax(-1, keepdim=True)
                empty = torch.isneginf(row_max)
                scores.sub_(
                    torch.where(empty, torch.zeros_like(row_max), row_max)
                ).exp_()
                denominator = scores.sum(-1, keepdim=True)
                scores.div_(
                    torch.where(empty, torch.ones_like(denominator), denominator)
                )
                output_tile = torch.bmm(scores, selected_value)
                out[batch, head_start : head_start + group, start:stop] = (
                    output_tile.transpose(0, 1)
                )
    if layout == "BSND":
        out = out.permute(0, 2, 1, 3)
    return out.to(torch.float64 if force_fp64 else query.dtype).contiguous()


def sparse_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparseIndices: torch.Tensor,
    scaleValue: float,
    inputLayout: str = "BSND",
    is_causal: bool = False,
) -> torch.Tensor:
    """Sparse GQA/MLA attention; value must equal key[..., :Dv].

    Indices must be unique within each (batch, KV head, query row). Causal
    masking is bottom-right aligned; fully masked rows return exact zeros.
    The output has the input layout, query dtype, and contiguous storage.
    """
    return _attention(
        query, key, value, sparseIndices, scaleValue, inputLayout, is_causal
    )


def sparse_flash_attention_oracle(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparseIndices: torch.Tensor,
    scaleValue: float,
    inputLayout: str = "BSND",
    is_causal: bool = False,
) -> torch.Tensor:
    """CPU audit entry point: float64 arithmetic and float64 output."""
    return _attention(
        query,
        key,
        value,
        sparseIndices,
        scaleValue,
        inputLayout,
        is_causal,
        force_fp64=True,
    )


def sparse_flash_attention_bench(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparseIndices: torch.Tensor,
    scaleValue: float,
    inputLayout: str = "BSND",
    is_causal: bool = False,
) -> torch.Tensor:
    """Historical native-stage precision, with bounded sparse storage.

    This is a compatibility reference for the existing three-input checker,
    not a requirement that NPU implementations use an identical reduction
    tree. It does not change thresholds or the FP64 mathematical oracle.
    """
    return _attention(
        query,
        key,
        value,
        sparseIndices,
        scaleValue,
        inputLayout,
        is_causal,
        native_precision=True,
    )


def _structural_seed(query, key, sparse_indices):
    """Hash bounded samples, independent of the caller's global RNG state.

    Only 256 source indices and 32 Q/K elements each are copied to CPU. The
    coordinates address the original tensor directly, including strided input,
    so sampling never flattens/copies a complete noncontiguous payload.
    """
    digest = hashlib.sha256()
    for tensor, sample_count in ((sparse_indices, 256), (query, 32), (key, 32)):
        count = min(sample_count, tensor.numel())
        positions = torch.arange(count, device=tensor.device, dtype=torch.int64)
        if count > 1:
            positions = positions * (tensor.numel() - 1) // (count - 1)
        coordinates = []
        for size in reversed(tensor.shape):
            coordinates.insert(0, positions.remainder(size))
            positions = positions.div(size, rounding_mode="floor")
        sample = tensor[tuple(coordinates)].detach().cpu().contiguous()
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode("ascii"))
        digest.update(bytes(sample.view(torch.uint8).tolist()))
    return int.from_bytes(digest.digest()[:8], "little") % (2**63)


def get_input(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparseIndices: torch.Tensor,
    scaleValue: float = 1.0,
    inputLayout: str = "BSND",
    is_causal: bool = False,
    **kwargs,
):
    """Construct V=K prefix and reproducible, unique sparse index sets.

    A stable hash of bounded input samples controls the structural input. A
    local generator avoids global RNG dependence or consuming its stream; a
    bounded random-priority block uses topk rather than sorting all groups.
    No duplicate padding is permitted when topK exceeds S2: that is invalid.
    """
    if inputLayout not in ("BSND", "BNSD"):
        raise ValueError("inputLayout must be BSND or BNSD")
    s2 = int(key.shape[1] if inputLayout == "BSND" else key.shape[2])
    topk = int(sparseIndices.shape[-1])
    if not 1 <= topk <= min(2048, s2):
        raise ValueError("unique sparse indices require 1 <= topK <= min(2048,S2)")
    if value.shape[-1] > key.shape[-1]:
        raise ValueError("Dv must not exceed Dk")
    new_value = (
        key[..., : value.shape[-1]].clone().to(dtype=value.dtype, device=value.device)
    )
    groups = math.prod(sparseIndices.shape[:-1])
    selection = torch.empty((groups, topk), dtype=sparseIndices.dtype, device="cpu")
    generator = torch.Generator(device="cpu").manual_seed(
        _structural_seed(query, key, sparseIndices)
    )
    groups_per_block = max(1, (1024 * 1024) // s2)
    for start in range(0, groups, groups_per_block):
        stop = min(groups, start + groups_per_block)
        priorities = torch.rand((stop - start, s2), generator=generator)
        # Every returned column index is distinct, even when priorities tie.
        selection[start:stop] = priorities.topk(
            topk, dim=-1, largest=False, sorted=False
        ).indices
    new_indices = selection.reshape(sparseIndices.shape).to(sparseIndices.device)
    return [query, key, new_value, new_indices]
```

## 6. Additional Information

### Examples

```python
import torch

B, S1, S2, N1, N2, Dk, Dv, topK = 2, 1024, 8192, 32, 8, 128, 128, 512

# BSND layout
query = torch.randn(B, S1, N1, Dk, dtype=torch.float16, device="npu")
key = torch.randn(B, S2, N2, Dk, dtype=torch.float16, device="npu")
value = key[..., :Dv].clone()  # Prefix for the same-origin latent KV cache
sparseIndices = torch.stack([
    torch.randperm(S2)[:topK] for _ in range(B * N2 * S1)
]).reshape(B, S1, N2, topK).to(dtype=torch.int32, device="npu")
y = sparse_flash_attention(query, key, value, sparseIndices,
                            scaleValue=1.0 / (Dk ** 0.5),
                            inputLayout="BSND",
                            is_causal=False)
# y.shape: [B, S1, N1, Dv]
```
