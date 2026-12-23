# flash_attention_score_grad_enhance Operator API

## 1. Operator Overview

FlashAttentionScoreGradEnhance is `FlashAttentionScoreEnhance` Inverse operator, based on forward input and upstream gradients `dy` As well as the forward softmax intermediate statistics, calculating the gradients of query, key, value, and optional rope branches.

**Main Use Cases**:
- The reverse FlashAttention in large language model training
- Gradient calculation for the nope/rope separation structure of MLA
- Using the forward method `softmax_max` / `softmax_sum` Efficient attention reverse for intermediate results

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- The default layout is [layout description]. `input_layout="TND"`At the same time, [layout semantic] is retained. `BSND` When rope is not provided:
- Supports input of float16 / bfloat16
- Output `dq`,`dk`,`dv`

## 2. Operator Definition

### Formula

Forward attention is:

$$
O = Softmax(Mask(scale \cdot QK^T + pse))V
$$

Reverse given upstream gradients `dy = dL/dO`, calculation:

$$
dQ = \frac{\partial L}{\partial Q},\quad dK = \frac{\partial L}{\partial K},\quad dV = \frac{\partial L}{\partial V}
$$

When rope is input, the actual inputs participating in QK are:

$$
Q'=[Q,Q_{rope}],\quad K'=[K,K_{rope}]
$$

The internal Golden will calculate the gradient of the rope branch, but the public API does not return this branch.

$$
dQ_{rope},\quad dK_{rope}
$$

### Procedure

1. By `input_layout` The actual sequence field is used to restore the valid sequence within the batch.
2. If [input condition] is provided: `query_rope` and `key_rope`After concatenation, it is used in the QK gradient calculation.
3. Reuses the same forward direction. `pse`,`atten_mask`,`sparse_mode`,`pre_tokens`,`next_tokens` Semantic reconstruction of attention score.
4. Based on `dy` Backpropagation of softmax attention yields `dq`,`dk`,`dv`.
5. If there is a rope input, the internal calculation will split the gradient along the concatenation dimension into `dq_rope` and `dk_rope`These two gradients are not returned in the public value.

## 3. API Specification

### Prototype

```python
cann_bench.flash_attention_score_grad_enhance(
    Tensor query,
    Tensor key,
    Tensor value,
    Tensor dy,
    int head_num,
    str input_layout="TND",
    Tensor? pse=None,
    Tensor? padding_mask=None,
    Tensor? atten_mask=None,
    Tensor? softmax_max=None,
    Tensor? softmax_sum=None,
    Tensor? softmax_in=None,
    Tensor? attention_in=None,
    Tensor? sink_tensor=None,
    Tensor? query_rope=None,
    Tensor? key_rope=None,
    float scale_value=1.0,
    float keep_prob=1.0,
    int pre_tokens=2147483647,
    int next_tokens=2147483647,
    int inner_precise=0,
    prefix=None,
    Tensor|list|None actual_seq_qlen=None,
    Tensor|list|None actual_seq_kvlen=None,
    int sparse_mode=0,
    int sink_num=0,
    int pse_type=1,
    str softmaxInLayout="",
    Tensor|list|None q_start_idx=None,
    Tensor|list|None kv_start_idx=None,
) -> (Tensor dq, Tensor dk, Tensor dv)
```

### Input Parameters

| Parameter | Type | Required or default value | dtype | shape | Description |
|------|------|--------------|-------|-------|------|
| query | Tensor | Required | float16 / bfloat16 | `TND: [Tq,N,D]`;`BSND: [B,Sq,N,D]` | Forward Query input |
| key | Tensor | Required | float16 / bfloat16 | `TND: [Tkv,Nkv,D]`;`BSND: [B,Skv,Nkv,D]` | Forward Key input |
| value | Tensor | Required | float16 / bfloat16 | `TND: [Tkv,Nkv,Dv]`;`BSND: [B,Skv,Nkv,Dv]` | Forward Value input |
| dy | Tensor | Required | float16 / bfloat16 | Compared with the forward direction `attention_out` The output dtype must be consistent with... | Upstream gradient |
| head_num | int | Required | - | Scalar | Number of query heads |
| input_layout | str | default `TND` | - | - | Input layout, supported `TND` and `BSND` |
| pse | Tensor? | default `None` | float16 / bfloat16 / float32 | Can be broadcast to `[B,N,Sq,Skv]` | Position bias used in the forward direction |
| padding_mask | Tensor? | default `None` | - | Reserved | API reserved fields |
| atten_mask | Tensor? | default `None` | bool / uint8 | Can be broadcast to `[B,N,Sq,Skv]` or `[Sq,Skv]` | Attention mask used in the forward direction |
| softmax_max | Tensor? | default `None` | float32 | Consistent with the forward direction statistical output | Forward direction `softmax_max` Intermediate result, standard Golden reconstructed according to equivalent forward logic |
| softmax_sum | Tensor? | default `None` | float32 | Consistent with the forward direction statistical output | Forward direction `softmax_sum` Intermediate result, standard Golden reconstructed according to equivalent forward logic |
| softmax_in | Tensor? | default `None` | - | Reserved | Reserved fields for softmax input |
| attention_in | Tensor? | default `None` | float16 / bfloat16 | Compared with the forward direction `attention_out` The output dtype must be consistent with... | Reserved fields for forward attention output |
| sink_tensor | Tensor? | default `None` | - | Reserved | Reserved fields related to sink, used in conjunction with `sink_num` Maintain API compatibility |
| query_rope | Tensor? | default `None` | float16 / bfloat16 | Consistent with the query prefix dimension | Forward query rope input |
| key_rope | Tensor? | default `None` | float16 / bfloat16 | Consistent with the key prefix dimension | Forward key rope input |
| scale_value | float | default `1.0` | - | Scalar | Scaling coefficient for QK in the forward direction |
| keep_prob | float | default `1.0` | - | Scalar | Reserved probability for forward dropout |
| pre_tokens | int | default `2147483647` | - | Scalar | Number of tokens visible on the left side of the forward sliding window |
| next_tokens | int | default `2147483647` | - | Scalar | Number of tokens visible on the right side of the forward sliding window |
| inner_precise | int | default `0` | - | Scalar | Internal accuracy control fields |
| prefix | Any? | default `None` | - | - | API reserved fields |
| actual_seq_qlen | Tensor/list? | default `None` | int32 / int64 | `[B]` | Actual length of query; can be interpreted by prefix and suffix for TND |
| actual_seq_kvlen | Tensor/list? | default `None` | int32 / int64 | `[B]` | Actual length of key/value; can be interpreted by prefix and suffix for TND |
| sparse_mode | int | default `0` | - | Scalar | Forward sparse/mask mode |
| sink_num | int | default `0` | - | Scalar | Number of sink tokens, maintaining the sink semantics |
| pse_type | int | default `1` | - | Scalar | pse type identifier |
| softmaxInLayout | str | default `""` | - | - | Intermediate input layout control field for softmax |
| q_start_idx | Tensor/list? | default `None` | int32 / int64 | - | Reserved field for query start index |
| kv_start_idx | Tensor/list? | default `None` | int32 / int64 | - | Reserved field for key/value start index |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| dq | float16 / bfloat16 | Consistent with query | Query gradient |
| dk | float16 / bfloat16 | Consistent with key | Key gradient |
| dv | float16 / bfloat16 | Consistent with value | Value gradient |

### Constraints

- `softmax_max` and `softmax_sum` Should come from the same instance `FlashAttentionScoreEnhance` Forward output
- `softmax_in` Parameters are reserved for the API, standard Golden does not depend on this input
- Used in reverse `pse`,`atten_mask`,`sparse_mode`,`pre_tokens`,`next_tokens` Should be consistent with the forward direction
- `query_rope` and `key_rope` Must be input in pairs; both are used in the internal Golden rope gradient calculation, while the public API still returns results `dq`,`dk`,`dv` Three gradients
- When the number of key/value heads is less than... `head_num` Then, repeat KV according to the semantics of GQA / MQA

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

The standard Golden reference implementation is located in the same directory. `golden.py` of `flash_attention_score_grad_enhance` Function, uses Torch autograd to reconstruct attention according to forward equivalence logic; internal `attention_grad` Will calculate Q/K/V and rope gradients, but the public wrapper only returns Q/K/V gradients

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

t, n, d, dr = 1024, 8, 128, 64
query = torch.randn(t, n, d, dtype=torch.bfloat16, device="npu")
key = torch.randn(t, n, d, dtype=torch.bfloat16, device="npu")
value = torch.randn(t, n, d, dtype=torch.bfloat16, device="npu")
dy = torch.randn(t, n, d, dtype=torch.bfloat16, device="npu")
query_rope = torch.randn(t, n, dr, dtype=torch.bfloat16, device="npu")
key_rope = torch.randn(t, n, dr, dtype=torch.bfloat16, device="npu")

dq, dk, dv = cann_bench.flash_attention_score_grad_enhance(
    query,
    key,
    value,
    dy,
    head_num=n,
    input_layout="TND",
    query_rope=query_rope,
    key_rope=key_rope,
    scale_value=(d + dr) ** -0.5,
    actual_seq_qlen=[t],
    actual_seq_kvlen=[t],
    sparse_mode=3,
)
```
