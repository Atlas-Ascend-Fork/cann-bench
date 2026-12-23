# LightningIndexerEnhance Operator API

## 1. Operator Overview

LightningIndexerEnhance is a sparse attention index operator. The operator calculates the importance score based on the index representation of query/key and token weights, and returns the most important key token/block index and its score for each query token.

**Main Use Cases**:
- Selection of sparse KV in long context models
- Preprocessing index generation for Lightning Attention/Sparse Attention
- Top-k sparse index calculation under the PageAttention KV cache scenario

**Operator Characteristics**:
- Difficulty level: L3 (SortSelect)
- Supported `BSND`,`TND` query layout
- Supported `BSND`,`TND`,`PA_BSND` key layout
- Output `sparse_indices` and `sparse_values`

## 2. Operator Definition

### Formula

For each query token, KV head, and candidate key token, calculate by grouping according to GQA:

$$
I(q, k) = \sum_{h \in group} ReLU(Q_{index,h}K_{index}^T) \times W_h
$$

Then select the top-k in the key dimension:

$$
sparse\_indices, sparse\_values = TopK(I, sparse\_count)
$$

### Procedure

1. By `layout_query` and `actual_seq_lengths_query` Normalize query/weights to the sequence within the batch.
2. By `layout_key`,`actual_seq_lengths_key` And optional `block_table` Parse the key;`PA_BSND` Restore the logical KV order through the PageAttention block table.
3. Group the query head according to the number of KV heads to form GQA groups.
4. Calculation `ReLU(query @ key^T) * weights`Aggregate within the GQA groups.
5. When `sparse_mode=3` Apply the rightDownCausal mask at this time.
6. Select in the key dimension `sparse_count` Return the index and score for the maximum value; invalid positions are filled with -1 / 0.

## 3. API Specification

### Prototype

```python
cann_bench.lightning_indexer_enhance(
    Tensor query,
    Tensor key,
    Tensor weights,
    Tensor|list|None actual_seq_lengths_query=None,
    Tensor|list|None actual_seq_lengths_key=None,
    Tensor? block_table=None,
    str layout_query="BSND",
    str layout_key="BSND",
    int sparse_count=2048,
    int sparse_mode=3,
    int pre_tokens=9223372036854775807,
    int next_tokens=9223372036854775807,
    bool return_value=False,
    int sparse_block_size=1,
    int sparse_block_mode=0,
) -> (Tensor sparse_indices, Tensor sparse_values)
```

### Input Parameters

| Parameter | Type | Required or default value | dtype | shape | Description |
|------|------|--------------|-------|-------|------|
| query | Tensor | Required | float16 / bfloat16 | `BSND: [B,Sq,Nq,D]`;`TND: [Tq,Nq,D]` | Query index representation |
| key | Tensor | Required | float16 / bfloat16 | `BSND: [B,Skv,Nkv,D]`;`TND: [Tkv,Nkv,D]`;`PA_BSND: [block_num,block_size,Nkv,D]` | Key index representation |
| weights | Tensor | Required | float16 / bfloat16 | `[B,Sq,Nq]` or `[Tq,Nq]` | Query head weights |
| actual_seq_lengths_query | Tensor/list? | default `None` | int32 / int64 | `[B]` | Actual length of the query; can be a prefix when using TND |
| actual_seq_lengths_key | Tensor/list? | default `None` | int32 / int64 | `[B]` | Actual length of the key; can be a prefix when using TND/PA_BSND |
| block_table | Tensor? | default `None` | int32 | `[B,max_block_num]` | Mapping from physical blocks of PageAttention to logical sequences |
| layout_query | str | default `BSND` | - | - | Query layout, supported `BSND` or `TND` |
| layout_key | str | default `BSND` | - | - | Key layout, support `BSND`,`TND` or `PA_BSND` |
| sparse_count | int | default `2048` | - | Scalar | The number of top-k returned for each query token, KV head |
| sparse_mode | int | default `3` | - | Scalar | 0 refers to the case without a causal mask, while 3 refers to rightDownCausal. |
| pre_tokens | int | default `9223372036854775807` | - | Scalar | The number of tokens visible on the left side of the sliding window is retained in the API. |
| next_tokens | int | default `9223372036854775807` | - | Scalar | The number of tokens visible on the right side of the sliding window is retained in the API. |
| return_value | bool | default `False` | - | Scalar | Controls the semantic output of sparse values; this API returns indices and values. |
| sparse_block_size | int | default `1` | - | Scalar | Sparse block size |
| sparse_block_mode | int | default `0` | - | Scalar | Sparse block pattern |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| sparse_indices | int32 | `[B,Sq,Nkv,sparse_count]` or `[Tq,Nkv,sparse_count]` | Top-k key token/block indices, invalid positions are -1 |
| sparse_values | float16 / bfloat16 | and `sparse_indices` The output dtype must be consistent with... | top-k importance score |

### Constraints

- `Nq` Must be able to... `Nkv` Grouping; the grouping size of GQA is... `Nq / Nkv`.
- `weights` The prefix dimension and head dimension should be consistent with... `query` Consistent.
- `layout_key="PA_BSND"` Valid values must be provided. `block_table`The key shape is explained according to the PageAttention block layout.
- `sparse_count` When the valid key length is greater than... the excess positions are filled with -1, and the score is 0.
- `sparse_mode=3` Future key positions will be masked, suitable for causal decode/prefill.

## 4. Accuracy Requirements

Validate accuracy against the open-source ecosystem operator accuracy standard.`sparse_indices` Discrete output, should be consistent element by element;`sparse_values` Verified according to floating-point error standards.

**Error Metrics**:

1. Average relative error (MERE)

   $$
   \text{MERE} = \text{avg}(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

2. Maximum relative error (MARE)

   $$
   \text{MARE} = \max(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

**Pass Criteria**:

| Data Types | FLOAT16 | BFLOAT16 | FLOAT32 |
|----------|---------|----------|---------|
| Threshold | 2^-10 | 2^-7 | 2^-13 |

When the average relative error is MERE < Threshold, the maximum relative error is MARE < 10 * Threshold, and the index output is consistent, it is considered passed.

## 5. Standard Golden Code

The standard Golden reference implementation is located in the same directory. `golden.py` of `lightning_indexer_enhance` Function, uses Torch to simulate BSND/TND/PA_BSND layout conversion, GQA grouping, rightDownCausal mask, and top-k index selection.

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

b, sq, skv, nq, nkv, d = 1, 4, 1024, 32, 1, 128
query = torch.randn(b, sq, nq, d, dtype=torch.float16, device="npu")
key = torch.randn(b, skv, nkv, d, dtype=torch.float16, device="npu")
weights = torch.randn(b, sq, nq, dtype=torch.float16, device="npu")

sparse_indices, sparse_values = cann_bench.lightning_indexer_enhance(
    query,
    key,
    weights,
    actual_seq_lengths_query=[sq],
    actual_seq_lengths_key=[skv],
    layout_query="BSND",
    layout_key="BSND",
    sparse_count=128,
    sparse_mode=3,
    sparse_block_size=1,
)
```
