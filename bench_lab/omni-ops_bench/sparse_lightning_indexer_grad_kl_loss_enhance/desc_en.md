# sparse_lightning_indexer_grad_kl_loss_enhance Operator API

## 1. Operator Overview

SparseLightningIndexerGradKLLossEnhance is the training reverse operator of LightningIndexerEnhance, integrating KL loss calculation. The operator uses the true attention distribution as the target distribution, and the importance score output by the indexer branch as the prediction distribution, to calculate KL loss and its gradient. `query_index`,`key_index`,`weights` gradients.

**Main Use Cases**:
- Train LightningIndexer to make the sparse index distribution approximate the attention distribution.
- Indexing distillation/calibration for long context sparse attention.
- Reverse fusion of KL loss based on top-k sparse indices.

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- The default layout is [layout description]. `layout="TND"`At the same time, [layout semantic] is retained. `BSND` When rope is not provided:
- Supports input of float16 / bfloat16
- Output `dquery_index`,`dkey_index`,`dweights` and `loss`

## 2. Operator Definition

### Formula

The importance score of the indexer branch is: `query` and `key` Calculation:

$$
p = Softmax(Mask(scale\_value \cdot QK^T))
$$

The prediction distribution is:

$$
I = ReLU(Q_{index}K_{index}^T) \times W
$$

The predicted distribution is:

$$
\hat{p} = Softmax(I)
$$

Fusion of KL loss:

$$
loss = \sum p \cdot (\log p - \log \hat{p})
$$

The actual sequence field restores query/key and the input of the indexer branch.

$$
dQ_{index},\quad dK_{index},\quad dW,\quad loss
$$

### Procedure

1. By `layout` Restore the query/key and indexer branch inputs for the actual sequence field.
2. Based on `topk_index` Select the key token to participate in the KL calculation; invalid indices will be ignored.
3. Using `query` / `key` Calculate the target attention distribution. `p`.
4. Using `query_index` / `key_index` / `weights` Calculate the indexer prediction distribution. `Softmax(I)`.
5. Calculate the KL loss for each query token and KV head, and accumulate it in reverse order. `dquery_index`,`dkey_index`,`dweights`.
6. When `sparse_mode=3` Apply a rightDownCausal mask to the target attention distribution.

## 3. API Specification

### Prototype

```python
cann_bench.sparse_lightning_indexer_grad_kl_loss_enhance(
    Tensor query,
    Tensor key,
    Tensor query_index,
    Tensor key_index,
    Tensor weights,
    Tensor topk_index,
    Tensor? softmax_max=None,
    Tensor? softmax_sum=None,
    Tensor? query_rope=None,
    Tensor? key_rope=None,
    float scale_value=1.0,
    str layout="TND",
    Tensor|list|None actual_seq_lengths_query=None,
    Tensor|list|None actual_seq_lengths_key=None,
    int sparse_mode=3,
    bool deterministic=True,
    int sparse_block_size=1,
) -> (Tensor dquery_index, Tensor dkey_index, Tensor dweights, Tensor loss)
```

### Input Parameters

| Parameter | Type | Required or default value | dtype | shape | Description |
|------|------|--------------|-------|-------|------|
| query | Tensor | Required | float16 / bfloat16 | `TND: [Tq,Nq,D]`;`BSND: [B,Sq,Nq,D]` | Query used to construct the target attention distribution. |
| key | Tensor | Required | float16 / bfloat16 | `TND: [Tkv,Nkv,D]`;`BSND: [B,Skv,Nkv,D]` | Key used to construct the target attention distribution. |
| query_index | Tensor | Required | float16 / bfloat16 | `TND: [Tq,Nqi,Di]`;`BSND: [B,Sq,Nqi,Di]` | Indexer branch Query representation. |
| key_index | Tensor | Required | float16 / bfloat16 | `TND: [Tkv,Nkv,Di]`;`BSND: [B,Skv,Nkv,Di]` | Indexer branch Key representation. |
| weights | Tensor | Required | float16 / bfloat16 | `[Tq,Nqi]` or `[B,Sq,Nqi]` | Indexer branch weights. |
| topk_index | Tensor | Required | int32 | `[Tq,Nkv,K]` or `[B,Sq,Nkv,K]` | Sparse key indices involved in the KL loss. |
| softmax_max | Tensor? | default `None` | float32 | Consistent with the forward direction statistical output | Forward softmax max retention field, not used in the standard Golden. |
| softmax_sum | Tensor? | default `None` | float32 | Consistent with the forward direction statistical output | Forward softmax sum retention field, not used in the standard Golden. |
| query_rope | Tensor? | default `None` | float16 / bfloat16 | Reserved | Query rope retention field, not used in the standard Golden. |
| key_rope | Tensor? | default `None` | float16 / bfloat16 | Reserved | Key rope retention field, not used in the standard Golden. |
| scale_value | float | default `1.0` | - | Scalar | Scaling factor for the target attention QK. |
| layout | str | default `TND` | - | - | Input layout, supported `TND` and `BSND` |
| actual_seq_lengths_query | Tensor/list? | default `None` | int32 / int64 | `[B]` | Actual length of the query; can be a prefix when using TND |
| actual_seq_lengths_key | Tensor/list? | default `None` | int32 / int64 | `[B]` | Actual length of the key; in TND, it can be a prefix. |
| sparse_mode | int | default `3` | - | Scalar | 0 refers to the case without a causal mask, while 3 refers to rightDownCausal. |
| deterministic | bool | default `True` | - | Scalar | Deterministic computation switch, standard Golden without branching processing. |
| sparse_block_size | int | default `1` | - | Scalar | Sparse block size |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| dquery_index | float16 / bfloat16 | Consistent with query_index. | `query_index` Gradient. |
| dkey_index | float16 / bfloat16 | Consistent with key_index. | `key_index` Gradient. |
| dweights | float16 / bfloat16 | Consistent with weights. | `weights` Gradient. |
| loss | float32 | `[1]` | Accumulate the KL loss. |

### Constraints

- `query` / `key` Used for the target attention distribution.`query_index` / `key_index` / `weights` Used for the indexer prediction branch.
- `topk_index` Valid indices must be within the actual length range of the key; invalid indices are negative.
- `Nq` and `Nkv` Group by GQA.`query_index` The head dimension must match. `weights` Consistent.
- `sparse_mode=3` Apply a rightDownCausal mask to the target distribution.
- `softmax_max`,`softmax_sum`,`query_rope`,`key_rope` Reserved field for the API, not used in the standard Golden.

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

The standard Golden reference implementation is located in the same directory. `golden.py` of `sparse_lightning_indexer_grad_kl_loss_enhance` The function uses Torch autograd to simulate the target attention distribution, indexer importance score, KL loss, and gradient output.

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

tq, tkv, nq, nkv, d, di, topk = 1024, 1024, 32, 1, 512, 128, 128
query = torch.randn(tq, nq, d, dtype=torch.bfloat16, device="npu")
key = torch.randn(tkv, nkv, d, dtype=torch.bfloat16, device="npu")
query_index = torch.randn(tq, nq, di, dtype=torch.bfloat16, device="npu")
key_index = torch.randn(tkv, nkv, di, dtype=torch.bfloat16, device="npu")
weights = torch.randn(tq, nq, dtype=torch.bfloat16, device="npu")
topk_index = torch.arange(topk, dtype=torch.int32, device="npu").view(1, 1, topk).repeat(tq, nkv, 1)

dqi, dki, dw, loss = cann_bench.sparse_lightning_indexer_grad_kl_loss_enhance(
    query,
    key,
    query_index,
    key_index,
    weights,
    topk_index,
    scale_value=d ** -0.5,
    layout="TND",
    actual_seq_lengths_query=[tq],
    actual_seq_lengths_key=[tkv],
    sparse_mode=3,
    deterministic=True,
)
```
