# SparseFlashAttentionGradEnhance Operator API

## 1. Operator Overview

SparseFlashAttentionGradEnhance is the inverse operator of the sparse FlashAttention. The operator operates based on `topk_indices` / `sparse_indices` The selected KV block only calculates the attention backward on the selected subset of key/value pairs, outputting the gradients of query, key, value, and optional rope branches.

**Main Use Cases**:
- Long context sparse attention training inverse
- Inverse calculation after generating the top-k block by LightningIndexer / ESA
- MLA separates the input sparse attention gradients into rope segments

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Supported `BSND` and `TND` layout
- Supported `sparse_mode=0` and `sparse_mode=3`
- Output `dquery`,`dkey`,`dvalue`,`dquery_rope`,`dkey_rope`

## 2. Operator Definition

### Formula

For each query token, gather KV based on the sparse block index:

$$
\tilde{K}, \tilde{V} = Gather(K,V,topk\_indices,sparse\_block\_size)
$$

The sparse forward is:

$$
O = Softmax(Mask(scale\_value \cdot Q\tilde{K}^T))\tilde{V}
$$

The inverse is based on `dy = dL/dO` Calculation:

$$
dQ,\quad dK,\quad dV
$$

When rope is provided, use it `[Q,Q_{rope}]` and `[K,K_{rope}]` Participate in score calculation and additionally output the rope gradient.

### Procedure

1. By `layout` Restore the batch's query/key/value with the actual sequence field.
2. Divide `topk_indices` The block id is expanded to the key/value token position; invalid block id is -1.
3. For each query token, gather the selected KV subsequence from the KV head.
4. If [input condition] is provided: `query_rope` and `key_rope`Concatenate and participate in score calculation.
5. When `sparse_mode=3` Apply rightDownCausal mask to the selected positions.
6. Execute the inverse of sparse attention and accumulate to get the dense form `dkey` / `dvalue`.

## 3. API Specification

### Prototype

```python
cann_bench.sparse_flash_attention_grad_enhance(
    Tensor query,
    Tensor key,
    Tensor value,
    Tensor topk_indices,
    Tensor dy,
    Tensor attention_out,
    Tensor softmax_max,
    Tensor softmax_sum,
    Tensor? query_rope=None,
    Tensor? key_rope=None,
    Tensor|list|None actual_seq_qlen=None,
    Tensor|list|None actual_seq_kvlen=None,
    float scale_value=1.0,
    int sparse_block_size=1,
    str layout="TND",
    int sparse_mode=3,
    int pre_tokens=2147483647,
    int next_tokens=2147483647,
    bool deterministic=False,
) -> (Tensor dquery, Tensor dkey, Tensor dvalue, Tensor dquery_rope, Tensor dkey_rope)
```

### Input Parameters

| Parameter | Type | Required or default value | dtype | shape | Description |
|------|------|--------------|-------|-------|------|
| query | Tensor | Required | float16 / bfloat16 | `TND: [Tq,Nq,D]`;`BSND: [B,Sq,Nq,D]` | Forward Query input |
| key | Tensor | Required | float16 / bfloat16 | `TND: [Tkv,Nkv,D]`;`BSND: [B,Skv,Nkv,D]` | Forward Key input |
| value | Tensor | Required | float16 / bfloat16 | `TND: [Tkv,Nkv,Dv]`;`BSND: [B,Skv,Nkv,Dv]` | Forward Value input |
| topk_indices | Tensor | Required | int32 | `[Tq,Nkv,K]` or `[B,Sq,Nkv,K]` | Sparse KV block indexing, invalid value is -1 |
| dy | Tensor | Required | float16 / bfloat16 | The output is consistent with the forward attention | Upstream gradient |
| attention_out | Tensor | Required | float16 / bfloat16 | Consistent with dy | Reserved fields for forward attention output |
| softmax_max | Tensor | Required | float32 | Consistent with the forward direction statistical output | Forward softmax max, standard Golden reconstructed according to equivalent forward logic |
| softmax_sum | Tensor | Required | float32 | Consistent with the forward direction statistical output | Forward softmax sum, standard Golden reconstructed according to equivalent forward logic |
| query_rope | Tensor? | default `None` | float16 / bfloat16 | Consistent with the query prefix dimension | Query rope input |
| key_rope | Tensor? | default `None` | float16 / bfloat16 | Consistent with the key prefix dimension | Key rope input |
| actual_seq_qlen | Tensor/list? | default `None` | int32 / int64 | `[B]` | Actual length of the query; can be a prefix when using TND |
| actual_seq_kvlen | Tensor/list? | default `None` | int32 / int64 | `[B]` | Actual length of key/value; can be prefix when using TND |
| scale_value | float | default `1.0` | - | Scalar | Scaling factor for QK. |
| sparse_block_size | int | default `1` | - | Scalar | `topk_indices` The number of KV tokens covered by each block. |
| layout | str | default `TND` | - | - | Input layout, supported `TND` or `BSND` |
| sparse_mode | int | default `3` | - | Scalar | 0 refers to the case without a causal mask, while 3 refers to rightDownCausal. |
| pre_tokens | int | default `2147483647` | - | Scalar | Number of tokens visible on the left side of the sliding window |
| next_tokens | int | default `2147483647` | - | Scalar | Number of tokens visible on the right side of the sliding window |
| deterministic | bool | default `False` | - | Scalar | Deterministic computation switch, standard Golden without branching processing. |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| dquery | float16 / bfloat16 | Consistent with query | Query gradient |
| dkey | float16 / bfloat16 | Consistent with key | Key gradient |
| dvalue | float16 / bfloat16 | Consistent with value | Value gradient |
| dquery_rope | float16 / bfloat16 | Consistent with query_rope or empty tensor. | Query rope gradient. |
| dkey_rope | float16 / bfloat16 | Consistent with key_rope or empty tensor. | Key rope gradient. |

### Constraints

- `topk_indices` The valid block id should be within the range. `[0, ceil(kv_len / sparse_block_size))` Within the specified range.
- For invalid block ids in each row, use -1, and place them after the valid values.
- `sparse_mode=3` The rightDownCausal mask will continue to be applied to the positions after gathering.
- `query_rope` and `key_rope` Must be passed in pairs; otherwise, the rope gradient returns an empty tensor.
- `attention_out`,`softmax_max`,`softmax_sum` Should correspond to the same sparse forward output.

## 4. Accuracy Requirements

Validate accuracy against the open-source ecosystem operator accuracy standard.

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

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

## 5. Standard Golden Code

The standard Golden reference implementation is located in the same directory. `golden.py` of `sparse_flash_attention_grad_enhance` Function uses Torch autograd to simulate sparse KV block gathering, rightDownCausal mask, rope splitting, and gradient accumulation.

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

b, sq, skv, nq, nkv, d = 1, 4, 128, 8, 1, 128
query = torch.randn(b, sq, nq, d, dtype=torch.float16, device="npu")
key = torch.randn(b, skv, nkv, d, dtype=torch.float16, device="npu")
value = torch.randn(b, skv, nkv, d, dtype=torch.float16, device="npu")
topk_indices = torch.arange(16, dtype=torch.int32, device="npu").view(1, 1, 1, 16).repeat(b, sq, nkv, 1)
dy = torch.randn(b, sq, nq, d, dtype=torch.float16, device="npu")
attention_out = torch.randn_like(dy)
softmax_max = torch.zeros(b, sq, nq, dtype=torch.float32, device="npu")
softmax_sum = torch.ones(b, sq, nq, dtype=torch.float32, device="npu")

dq, dk, dv, dqr, dkr = cann_bench.sparse_flash_attention_grad_enhance(
    query,
    key,
    value,
    topk_indices,
    dy,
    attention_out,
    softmax_max,
    softmax_sum,
    actual_seq_qlen=[sq],
    actual_seq_kvlen=[skv],
    scale_value=d ** -0.5,
    sparse_block_size=1,
    layout="BSND",
    sparse_mode=3,
)
```
