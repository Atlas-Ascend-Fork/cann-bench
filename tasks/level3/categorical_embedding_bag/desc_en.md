# CategoricalEmbeddingBag Operator API

## 1. Operator Overview

`CategoricalEmbeddingBag` Performs embedding lookup and sum/mean pooling on the bag dimensions of tabular category features, to complement the model preprocessing and table feature path coverage in the research benchmark.

**Operator Characteristics**:

- Difficulty level: L3 (Index)
- indices: [B,F,K], embedding_table: [V,D], bias: [F,D] or null, tokens: [B,F,D]
- Fixed output shape for accuracy comparison

## 2. Operator Definition

```text
tokens[b,f,:] = sum_or_mean(embedding_table[indices[b,f,:]]) + optional bias[f,:]   # Bias is [F,D], with each dimension being added together.
```

## 3. API Specification

```python
cann_bench.categorical_embedding_bag(Tensor indices, Tensor embedding_table, Tensor? bias=None, bool mean_pool=False, int padding_idx=-1) -> Tensor tokens
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `indices` | `[B,F,K]` | int32 / int64 | Category id bag |
| `embedding_table` | `[V,D]` | float16 / bfloat16 / float32 | Embedding Table |
| `bias` | `[F,D] or null` | float16 / bfloat16 / float32 / None | Optional per-feature bias |
| `mean_pool` | Scalar | bool | Perform mean pooling on bags when true, otherwise perform sum pooling |
| `padding_idx` | Scalar | int | Positions equal to this ID do not participate in pooling |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `tokens` | `[B,F,D]` | Same as the main floating-point input | Category token output |

### Data Types

| Input dtype | Output dtype |
|---|---|
| float16 | float16 |
| bfloat16 | bfloat16 |
| float32 | float32 |

### Constraints

- `indices` Must be `[B,F,K]`,`embedding_table` Must be `[V,D]`Optional `bias` Must be `[F,D]`.
- `indices` The elements must be equal to `padding_idx`, or located `[0,V)`The out-of-bounds ID does not belong to the valid input domain.
- `embedding_table` And optional `bias` Elements must be finite values.
- Output dtype is consistent with `embedding_table` Consistent.

### Supported Scope

Support range for each dimension of the input tensor and parameters (score cases do not exceed this table):

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 512 | |
| `F`(Number of features/bags) | 1 ~ 64 | `bias` is `[F,D]` |
| `K`(Number of IDs within the bag) | 1 ~ 128 | |
| `V`(Number of table rows) | 16 ~ 1048576 | Large word lists covering the actual recommended/ NLP scale |
| `D`(Embedding dimension) | 8 ~ 1024 | |
| Total number of lookups `B·F·K` | ≤ 16777216 (2^24) | The scale of large cases is the main factor to consider. |
| `padding_idx` | -1, or `[0, V)` Integer within | -1 indicates not enabling |

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**: MERE / MARE; bool output is processed by exact matching.

## 5. Standard Golden Code

```python
#!/usr/bin/python3
# coding=utf-8

import torch


def categorical_embedding_bag(
    indices: torch.Tensor,
    embedding_table: torch.Tensor,
    bias: torch.Tensor = None,
    mean_pool: bool = False,
    padding_idx: int = -1,
) -> torch.Tensor:
    if indices.dim() != 3 or embedding_table.dim() != 2:
        raise ValueError("indices must be [B,F,K], embedding_table must be [V,D]")
    batch, features, bag = indices.shape
    vocab, dim = embedding_table.shape
    if bias is not None and bias.shape != (features, dim):
        raise ValueError("bias must be [F,D]")
    idx = indices.to(torch.long)
    valid = idx != int(padding_idx)
    if valid.any() and ((idx[valid] < 0) | (idx[valid] >= vocab)).any():
        raise ValueError("indices must equal padding_idx or be in [0,V)")
    if not torch.isfinite(embedding_table).all() or (bias is not None and not torch.isfinite(bias).all()):
        raise ValueError("embedding_table and bias must contain finite values")
    safe_idx = idx.masked_fill(~valid, 0)
    emb = embedding_table[safe_idx].float() * valid.unsqueeze(-1).float()
    pooled = emb.sum(dim=2)
    if mean_pool:
        denom = valid.sum(dim=2, keepdim=True).clamp_min(1).float()
        pooled = pooled / denom
    if bias is not None:
        pooled = pooled + bias.float().unsqueeze(0)
    return pooled.to(embedding_table.dtype)
```
