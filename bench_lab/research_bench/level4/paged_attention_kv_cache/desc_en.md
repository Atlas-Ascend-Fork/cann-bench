# PagedAttentionKvCache Operator API

## 1. Operator Overview

`PagedAttentionKvCache` For the LLM decode / prefill scenario, retrieve from the pagination K/V cache in accordance with `page_table` Reconstruct the effective context for each batch and perform attention that supports GQA.

**Main Use Cases**:
- LLM paged attention decoding
- Management of multi-request KV cache blocks
- Reuse the KV cache in GQA/MQA inference.

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Input `q` is `[B, Sq, Hq, D]`
- Input `k_cache` / `v_cache` is `[num_blocks, page_block_size, Hkv, D]`
- `page_table` Describe the mapping from logical blocks to physical blocks.
- Supported `Hq / Hkv` Expand the GQA head.

## 2. Operator Definition

### Formula

For each batch, `b`First, based on `cache_seqlens[b]` and `page_table[b]` Reconstructing continuous KV from the pagination cache:

```text
K_b = reconstruct(k_cache, cache_seqlens[b], page_table[b])
V_b = reconstruct(v_cache, cache_seqlens[b], page_table[b])
```

If `Hq > Hkv`Each KV head is shared by `Hq / Hkv` query heads. Then calculate:

```text
scores = Q_b @ K_b^T / sqrt(D)
Y_b = softmax(scores + causal_mask) @ V_b
```

`causal=True` Use a right-aligned causal mask. For `Sq <= Skv`, the `i` queries, only the key `j <= i + Skv - Sq` can be accessed.

## 3. API Specification

### Prototype

```python
cann_bench.paged_attention_kv_cache(
    Tensor q,
    Tensor k_cache,
    Tensor v_cache,
    Tensor cache_seqlens,
    Tensor page_table,
    bool causal=True,
) -> Tensor output
```

### Input Parameters

| Parameter | Type | Shape | dtype | Description |
|------|------|-------|-------|------|
| `q` | Tensor | `[B, Sq, Hq, D]` | float16 / bfloat16 / float32 | Query tensor |
| `k_cache` | Tensor | `[num_blocks, page_block_size, Hkv, D]` | and `q` same | Paginated K cache |
| `v_cache` | Tensor | `[num_blocks, page_block_size, Hkv, D]` | and `q` same | Paginated V cache |
| `cache_seqlens` | Tensor | `[B]` | int32 / int64 | The effective length of KV for each batch |
| `page_table` | Tensor | `[B, max_blocks_per_seq]` | int32 / int64 | Mapping from logical pages to physical pages for each batch |
| `causal` | bool | - | - | Whether right-aligned causal mask is applied |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| `output` | `[B, Sq, Hq, D]` | and `q` same | Attention output |

### Data Types

| q/k_cache/v_cache dtype | cache_seqlens/page_table dtype | Output dtype |
|-------------------------|--------------------------------|-----------|
| float16 | int32 / int64 | float16 |
| bfloat16 | int32 / int64 | bfloat16 |
| float32 | int32 / int64 | float32 |

### Constraints

- `q` Must be 4D,`k_cache` and `v_cache` Must be 4D.
- `k_cache.shape == v_cache.shape`.
- `q.shape[-1] == k_cache.shape[-1] == v_cache.shape[-1]`.
- `Hq` It must be divisible by `Hkv` Integer division.
- `cache_seqlens[b]` must satisfy `1 <= cache_seqlens[b] <= page_table.shape[1] * page_block_size`.
- `page_table` The physical block ID involved in reconstruction must be located `[0, num_blocks)`.
- `causal=True` Time requirements `Sq <= cache_seqlens[b]`to avoid masking all query rows.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` | 1 ~ 8 | Cover single requests and small batch decoding |
| `Sq` | 1 ~ 128 | Cover decoding and short prefill |
| `num_blocks` | 8 ~ 128 | Public cases are controlled within the CPU golden executable range |
| `page_block_size` | 8 / 16 / 32 | Common cache block sizes |
| `Hq` | 4 ~ 32 | It must be divisible by `Hkv` Spatial dimensions |
| `Hkv` | 1 ~ 16 | Cover MQA/GQA/MHA |
| `D` | 32 / 64 / 128 | head dim |
| `causal` | {False, True} | Both are covered |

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
#!/usr/bin/python3
# coding=utf-8

import torch


def _reconstruct_cache(cache: torch.Tensor, cache_seqlen: int, page_table_row: torch.Tensor) -> torch.Tensor:
    page_block_size = cache.shape[1]
    num_blocks = cache.shape[0]
    table_width = page_table_row.numel()
    max_len = table_width * page_block_size
    seq_len = max(1, min(int(cache_seqlen), max_len))
    blocks_needed = (seq_len + page_block_size - 1) // page_block_size

    parts = []
    for block_idx in range(blocks_needed):
        physical_block = int(page_table_row[block_idx].item()) % num_blocks
        start = block_idx * page_block_size
        remaining = seq_len - start
        take = min(page_block_size, remaining)
        parts.append(cache[physical_block, :take])
    return torch.cat(parts, dim=0)


def paged_attention_kv_cache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    page_table: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    if q.dim() != 4 or k_cache.dim() != 4 or v_cache.dim() != 4:
        raise ValueError("q, k_cache and v_cache must be 4D tensors")
    if k_cache.shape != v_cache.shape:
        raise ValueError("k_cache and v_cache must have the same shape")
    if cache_seqlens.dim() != 1 or page_table.dim() != 2:
        raise ValueError("cache_seqlens must be [B] and page_table must be [B, MaxBlocks]")

    batch, seqlen_q, nheads_q, headdim = q.shape
    if cache_seqlens.shape[0] != batch or page_table.shape[0] != batch:
        raise ValueError("cache_seqlens/page_table batch dimension must match q")
    nheads_kv = k_cache.shape[2]
    if k_cache.shape[-1] != headdim:
        raise ValueError("q and cache head dimensions must match")
    if nheads_q % nheads_kv != 0:
        raise ValueError("Hq must be divisible by Hkv")

    out_dtype = q.dtype
    scale = headdim ** -0.5
    group = nheads_q // nheads_kv
    outputs = []

    for b in range(batch):
        seq_len = int(cache_seqlens[b].item())
        if causal and seq_len < seqlen_q:
            seq_len = seqlen_q
        k = _reconstruct_cache(k_cache, seq_len, page_table[b])
        v = _reconstruct_cache(v_cache, seq_len, page_table[b])
        seq_len = k.shape[0]

        k = k.transpose(0, 1).unsqueeze(0).float()
        v = v.transpose(0, 1).unsqueeze(0).float()
        if group > 1:
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)

        q_b = q[b:b + 1].transpose(1, 2).float()
        scores = torch.matmul(q_b, k.transpose(-2, -1)) * scale

        if causal:
            row_idx = torch.arange(seqlen_q, device=scores.device).unsqueeze(1)
            col_idx = torch.arange(seq_len, device=scores.device).unsqueeze(0)
            mask = col_idx > (row_idx + seq_len - seqlen_q)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        out_b = torch.matmul(attn, v).transpose(1, 2).contiguous()
        outputs.append(out_b.to(out_dtype))

    return torch.cat(outputs, dim=0)
```
