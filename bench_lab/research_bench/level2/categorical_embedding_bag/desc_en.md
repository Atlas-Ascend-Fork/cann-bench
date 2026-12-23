# categorical_embedding_bag Operator API

## 1. Operator Overview

`CategoricalEmbeddingBag` Performs embedding lookup and sum/mean pooling on the bag dimensions of tabular category features, to complement the model preprocessing and table feature path coverage in the research benchmark.

**Operator Characteristics**:

- Difficulty level: L2 (Index)
- indices: [B,F,K], embedding_table: [V,D], bias: [F,D] or null, tokens: [B,F,D]
- Fixed output shape for accuracy comparison

## 2. Operator Definition

```text
tokens[b,f] = sum_or_mean(embedding_table[indices[b,f,:]]) + optional bias[f]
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

- Input shape must meet requirements `proto.yaml` Dimension relationships stated in the middle
- All integer attributes must be within valid ranges
- Reference implementation relies only on PyTorch, output dtype consistent with operator definition

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**: MERE / MARE; bool output is processed by exact matching.

## 5. Standard Golden Code

```python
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
    _, features, _ = indices.shape
    vocab, dim = embedding_table.shape
    if bias is not None and bias.shape != (features, dim):
        raise ValueError("bias must be [F,D]")
    idx = indices.to(torch.long)
    valid = idx != int(padding_idx)
    idx = torch.remainder(idx, vocab)
    emb = embedding_table[idx].float().masked_fill(~valid.unsqueeze(-1), 0.0)
    pooled = emb.sum(dim=2)
    if mean_pool:
        denom = valid.sum(dim=2, keepdim=True).clamp_min(1).float()
        pooled = pooled / denom
    if bias is not None:
        pooled = pooled + bias.float().unsqueeze(0)
    return pooled.to(embedding_table.dtype)
```
