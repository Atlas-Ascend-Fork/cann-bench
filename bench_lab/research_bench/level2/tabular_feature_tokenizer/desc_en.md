# TabularFeatureTokenizer Operator API

## 1. Operator Overview

`TabularFeatureTokenizer` For TabFM/tabular foundation model input layer, convert numerical and categorical features into token sequences.

**Operator Characteristics**:

- Difficulty level: L2 (FusedComposite)
- Numerical features are projected into tokens through feature-wise weighting.
- Category features are gathered using a shared embedding table.
- Output `[B, F_num + F_cat, D]`

## 2. Operator Definition

```text
num_tokens[b, i, :] = x_num[b, i] * num_weight[i, :] + bias[i, :]
cat_tokens[b, j, :] = cat_table[x_cat[b, j]]
tokens = concat(num_tokens, cat_tokens, dim=1)
```

`bias` Skipped for None.

## 3. API Specification

```python
cann_bench.tabular_feature_tokenizer(
    Tensor x_num,
    Tensor x_cat,
    Tensor num_weight,
    Tensor cat_table,
    Tensor? bias=None,
    int unknown_id=0,
) -> Tensor tokens
```

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `x_num` | `[B, F_num]` | float16 / bfloat16 / float32 | Numerical features |
| `x_cat` | `[B, F_cat]` | int32 / int64 | Category ID |
| `num_weight` | `[F_num, D]` | and `x_num` same | Weighting for numerical features projection |
| `cat_table` | `[Cardinality, D]` | and `x_num` same | Category embedding table |
| `bias` | `[F_num, D]` Or None | and `x_num` same | Bias for numerical features |
| `unknown_id` | Scalar | int | Alternative value for illegal category IDs |

### Output

| Parameter | Shape | dtype |
|---|---|---|
| `tokens` | `[B, F_num + F_cat, D]` | and `x_num` same |

### Constraints

- `x_cat` If the ID is not present, it will be replaced with `[0, Cardinality)`will be replaced with `unknown_id`.
- `unknown_id` Must be within the `[0, Cardinality)`.
- A single shared component was used in the initial version. `cat_table`Each category feature is not covered separately in the table.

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


def tabular_feature_tokenizer(
    x_num: torch.Tensor,
    x_cat: torch.Tensor,
    num_weight: torch.Tensor,
    cat_table: torch.Tensor,
    bias: torch.Tensor = None,
    unknown_id: int = 0,
) -> torch.Tensor:
    if x_num.dim() != 2 or x_cat.dim() != 2:
        raise ValueError("x_num and x_cat must be 2D")
    if num_weight.dim() != 2 or cat_table.dim() != 2:
        raise ValueError("num_weight and cat_table must be 2D")
    if x_num.shape[1] != num_weight.shape[0]:
        raise ValueError("num_weight first dim must match number of numerical features")
    if not (0 <= unknown_id < cat_table.shape[0]):
        raise ValueError("unknown_id out of cat_table range")

    out_dtype = x_num.dtype
    num_tokens = x_num.float().unsqueeze(-1) * num_weight.float().unsqueeze(0)
    if bias is not None:
        num_tokens = num_tokens + bias.float().unsqueeze(0)

    ids = x_cat.to(torch.long)
    valid = (ids >= 0) & (ids < cat_table.shape[0])
    ids = torch.where(valid, ids, torch.full_like(ids, int(unknown_id)))
    cat_tokens = cat_table.float().index_select(0, ids.reshape(-1))
    cat_tokens = cat_tokens.reshape(*ids.shape, cat_table.shape[1])

    return torch.cat([num_tokens, cat_tokens], dim=1).to(out_dtype)
```
