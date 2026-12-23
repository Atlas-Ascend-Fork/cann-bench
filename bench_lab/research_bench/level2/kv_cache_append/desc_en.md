# kv_cache_append Operator API

## 1. Operator Overview

`KvCacheAppend` Write K/V cache for each step of LLM decode. The new K/V tokens generated in this step are written into `slot_mapping` Paged cache.

**Main Use Cases**:
- Append KV cache for each step of decode
- Out-of-order slot writing for multi-request batch
- Update cache before paged attention

**Operator Characteristics**:
- Difficulty level: L2 (Transform)
- Input cache shape is `[num_blocks, page_block_size, Hkv, D]`
- New token shape is `[T, Hkv, D]`
- `slot_mapping[t]` Represents the log-probability at position `t` The cache slot is flattened after writing the tokens
- Output the updated version `(k_cache_out, v_cache_out)`

## 2. Operator Definition

Treat the first two dimensions of the cache as linear slots:

```text
flat_k = reshape(k_cache, [num_blocks * page_block_size, Hkv, D])
flat_v = reshape(v_cache, [num_blocks * page_block_size, Hkv, D])
flat_k[slot_mapping[t]] = new_k[t]
flat_v[slot_mapping[t]] = new_v[t]
```

If `slot_mapping` There are duplicate slots. Write them in the order of the input tokens. The token written later will overwrite the one written earlier.

## 3. API Specification

### Prototype

```python
cann_bench.kv_cache_append(
    Tensor k_cache,
    Tensor v_cache,
    Tensor new_k,
    Tensor new_v,
    Tensor slot_mapping,
) -> (Tensor k_cache_out, Tensor v_cache_out)
```

### Input Parameters

| Parameter | Type | Shape | dtype | Description |
|------|------|-------|-------|------|
| `k_cache` | Tensor | `[num_blocks, page_block_size, Hkv, D]` | float16 / bfloat16 / float32 | Original K cache |
| `v_cache` | Tensor | `[num_blocks, page_block_size, Hkv, D]` | and `k_cache` same | Original V cache |
| `new_k` | Tensor | `[T, Hkv, D]` | and `k_cache` same | Tokens to be written into K cache |
| `new_v` | Tensor | `[T, Hkv, D]` | and `k_cache` same | Tokens to be written into V cache |
| `slot_mapping` | Tensor | `[T]` | int32 / int64 | Linear cache slots corresponding to each token |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| `k_cache_out` | and `k_cache` same | and `k_cache` same | K cache after writing |
| `v_cache_out` | and `v_cache` same | and `v_cache` same | V cache after writing |

### Data Types

| cache/new token dtype | slot_mapping dtype | Output dtype |
|-----------------------|--------------------|-----------|
| float16 | int32 / int64 | float16 |
| bfloat16 | int32 / int64 | bfloat16 |
| float32 | int32 / int64 | float32 |

### Constraints

- `k_cache.shape == v_cache.shape`.
- `new_k.shape == new_v.shape == [T, Hkv, D]`.
- `new_k.shape[1:] == k_cache.shape[2:]`.
- `slot_mapping.shape == [T]`.
- `slot_mapping` The valid slot range is `[0, num_blocks * page_block_size)`.
- Duplicate slots are overwritten in the order of tokens.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `num_blocks` | 4 ~ 128 | Overwriting small caches and medium caches |
| `page_block_size` | 8 / 16 / 32 | Common block sizes |
| `T` | 1 ~ 256 | Overwriting single token decoding and batch appending |
| `Hkv` | 1 ~ 16 | Number of KV heads |
| `D` | 32 / 64 / 128 | head dim |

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


def kv_cache_append(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    if k_cache.dim() != 4 or v_cache.dim() != 4:
        raise ValueError("k_cache and v_cache must be 4D tensors")
    if new_k.dim() != 3 or new_v.dim() != 3:
        raise ValueError("new_k and new_v must be 3D tensors")
    if k_cache.shape != v_cache.shape:
        raise ValueError("k_cache and v_cache must have the same shape")
    if new_k.shape != new_v.shape:
        raise ValueError("new_k and new_v must have the same shape")
    if new_k.shape[1:] != k_cache.shape[2:]:
        raise ValueError("new token H/D dimensions must match cache")
    if slot_mapping.dim() != 1 or slot_mapping.shape[0] != new_k.shape[0]:
        raise ValueError("slot_mapping must be [T]")

    k_out = k_cache.clone()
    v_out = v_cache.clone()
    total_slots = k_cache.shape[0] * k_cache.shape[1]
    slots = torch.remainder(slot_mapping.to(torch.long), total_slots)

    flat_k = k_out.reshape(total_slots, *k_cache.shape[2:])
    flat_v = v_out.reshape(total_slots, *v_cache.shape[2:])
    for i in range(new_k.shape[0]):
        slot = int(slots[i].item())
        flat_k[slot] = new_k[i]
        flat_v[slot] = new_v[i]

    return k_out, v_out
```
