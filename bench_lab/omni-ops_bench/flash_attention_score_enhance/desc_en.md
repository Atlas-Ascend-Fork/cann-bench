# FlashAttentionScoreEnhance Operator API

## 1. Operator Overview

FlashAttentionScoreEnhance is an enhanced version of the FlashAttention forward operator for training scenarios. The operator supports TND layout, optional `pse`,`atten_mask`In large language model training, MLA performs forward operations.

**Main Use Cases**:
- FlashAttention forward in large language model training
- In the MLA structure, the attention calculation separates nope/rope inputs.
- It performs attention on long sequences with sparse mode and sink token semantics.

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- The default layout is [layout description]. `input_layout="TND"`At the same time, [layout semantic] is retained. `BSND` When rope is not provided:
- Supports input of float16 / bfloat16
- Output `attention_out`,`softmax_max`,`softmax_sum`

## 2. Operator Definition

### Formula

When rope is not provided:

$$
attention\_out = Dropout(Softmax(Mask(scale \cdot QK^T + pse)))V
$$

When rope is provided: `query_rope` and `key_rope` when:

$$
Q' = [Q, Q_{rope}],\quad K' = [K, K_{rope}]
$$

$$
attention\_out = Dropout(Softmax(Mask(scale \cdot Q'{K'}^T + pse)))V
$$

### Procedure

1. By `input_layout` and `actual_seq_qlen` / `actual_seq_kvlen` The valid sequences within the batch are parsed.
2. If [input condition] is provided: `query_rope` and `key_rope`Along the last dimension, it is concatenated with Q/K and participates in the QK matrix multiplication.
3. Calculation `QK^T * scale`Optional [layer description] is added. If an explicit mask is not provided, a causal/sliding window mask is generated according to [generation method]. `pse`.
4. Application `atten_mask`The score is processed with softmax, and dropout semantics are applied according to [processing method]. `sparse_mode` or `pre_tokens` / `next_tokens` The attention output is calculated, and [layer for returning output] is returned for use in the reverse process.
5. Perform softmax on the score, and handle dropout semantics accordingly. `keep_prob` Handle dropout semantics.
6. Calculate the attention output, and return it at the same time `softmax_max` and `softmax_sum` For reverse use.

## 3. API Specification

### Prototype

```python
cann_bench.flash_attention_score_enhance(
    Tensor query,
    Tensor key,
    Tensor value,
    int head_num,
    str input_layout="TND",
    Tensor? pse=None,
    Tensor? padding_mask=None,
    Tensor? atten_mask=None,
    Tensor? sink_tensor=None,
    Tensor? query_rope=None,
    Tensor? key_rope=None,
    float scale=1.0,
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
    str softmaxOutLayout="",
    Tensor|list|None q_start_idx=None,
    Tensor|list|None kv_start_idx=None,
) -> (Tensor attention_out, Tensor softmax_max, Tensor softmax_sum)
```

### Input Parameters

| Parameter | Type | Required or default value | dtype | shape | Description |
|------|------|--------------|-------|-------|------|
| query | Tensor | Required | float16 / bfloat16 | `TND: [Tq,N,D]`;`BSND: [B,Sq,N,D]` | Query input |
| key | Tensor | Required | float16 / bfloat16 | `TND: [Tkv,Nkv,D]`;`BSND: [B,Skv,Nkv,D]` | Key Input |
| value | Tensor | Required | float16 / bfloat16 | `TND: [Tkv,Nkv,Dv]`;`BSND: [B,Skv,Nkv,Dv]` | Value Input |
| head_num | int | Required | - | Scalar | Number of query heads |
| input_layout | str | default `TND` | - | - | Input layout, supported `TND` and `BSND` |
| pse | Tensor? | default `None` | float16 / bfloat16 / float32 | Can be broadcast to `[B,N,Sq,Skv]` | Position shift / bias |
| padding_mask | Tensor? | default `None` | - | Reserved | API reserved fields, not used by standard Golden |
| atten_mask | Tensor? | default `None` | bool / uint8 | Can be broadcast to `[B,N,Sq,Skv]` or `[Sq,Skv]` | Attention mask, True indicates masking |
| sink_tensor | Tensor? | default `None` | - | Reserved | Reserved fields related to sink, used in conjunction with `sink_num` Maintain API compatibility |
| query_rope | Tensor? | default `None` | float16 / bfloat16 | Consistent with the query prefix dimension | MLA query rope part |
| key_rope | Tensor? | default `None` | float16 / bfloat16 | Consistent with the key prefix dimension | MLA key rope part |
| scale | float | default `1.0` | - | Scalar | Scaling factor for QK, also recorded for some cases `scale_value` |
| keep_prob | float | default `1.0` | - | Scalar | Reserved probability for Dropout |
| pre_tokens | int | default `2147483647` | - | Scalar | Number of tokens visible on the left side of the sliding window |
| next_tokens | int | default `2147483647` | - | Scalar | Number of tokens visible on the right side of the sliding window |
| inner_precise | int | default `0` | - | Scalar | Internal accuracy control fields |
| prefix | Any? | default `None` | - | - | API reserved fields |
| actual_seq_qlen | Tensor/list? | default `None` | int32 / int64 | `[B]` | Actual length of query; can be interpreted by prefix and suffix for TND |
| actual_seq_kvlen | Tensor/list? | default `None` | int32 / int64 | `[B]` | Actual length of key/value; can be interpreted by prefix and suffix for TND |
| sparse_mode | int | default `0` | - | Scalar | 0 is ordinary attention; 2 / 3 / 4 are sparse or causal variants |
| sink_num | int | default `0` | - | Scalar | Number of sink tokens, maintaining the sink semantics |
| pse_type | int | default `1` | - | Scalar | PSE type identifier, not processed by standard Golden |
| softmaxOutLayout | str | default `""` | - | - | Control field for softmax intermediate output layout |
| q_start_idx | Tensor/list? | default `None` | int32 / int64 | - | Reserved field for query start index |
| kv_start_idx | Tensor/list? | default `None` | int32 / int64 | - | Reserved field for key/value start index |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| attention_out | float16 / bfloat16 | Consistent with the batch/seq/head dimensions of the query; the last dimension is... `Dv` | Attention output |
| softmax_max | float32 | `[Tq,N,8]` or `[B,Sq,N,8]` | The maximum value of the softmax score per row, for reverse use |
| softmax_sum | float32 | and `softmax_max` The output dtype must be consistent with... | Each line `exp(score-max)` Summation, for reverse use |

### Constraints

- `query_rope` and `key_rope` Must be passed in pairs, and the last dimension must be consistent
- When the number of key/value heads is less than... `head_num` Then, repeat KV according to the semantics of GQA / MQA
- `atten_mask=True` Indicates that this position does not participate in softmax
- `sparse_mode=3` Generate mask according to right-down causal semantics;`sparse_mode=2` Generate mask according to ordinary causal semantics.
- `pre_tokens` / `next_tokens` Only effective when not provided and `atten_mask` and when sparse causal branches are not used.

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

The standard Golden reference implementation is located in the same directory. `golden.py` of `flash_attention_score_enhance` Function, covering TND/BSND layout transformation, rope splicing, mask, softmax attention, and `softmax_max` / `softmax_sum` statistics.

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

t, n, d, dr = 1024, 8, 128, 64
query = torch.randn(t, n, d, dtype=torch.bfloat16, device="npu")
key = torch.randn(t, n, d, dtype=torch.bfloat16, device="npu")
value = torch.randn(t, n, d, dtype=torch.bfloat16, device="npu")
query_rope = torch.randn(t, n, dr, dtype=torch.bfloat16, device="npu")
key_rope = torch.randn(t, n, dr, dtype=torch.bfloat16, device="npu")

out, softmax_max, softmax_sum = cann_bench.flash_attention_score_enhance(
    query,
    key,
    value,
    head_num=n,
    input_layout="TND",
    query_rope=query_rope,
    key_rope=key_rope,
    scale=(d + dr) ** -0.5,
    keep_prob=1.0,
    actual_seq_qlen=[t],
    actual_seq_kvlen=[t],
    sparse_mode=3,
)
```
