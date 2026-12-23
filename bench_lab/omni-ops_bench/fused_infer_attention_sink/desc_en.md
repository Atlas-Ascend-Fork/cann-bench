# fused_infer_attention_sink Operator API

## 1. Operator Overview

fused_infer_attention_sink is a fused Infer Attention operator for incremental and full inference scenarios. The operator supports TND input, GQA, various mask/sparse modes, optional MLA rope, and a sink token before key/value

**Main Use Cases**:
- Fused attention in large language model inference
- Unified attention path for incremental and full inference
- Absorption mechanism for attention score with sink token
- GQA / MLA attention under TND layout

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Input layout is as follows: `input_layout="TND"`
- Supported `query_rope` / `key_rope`
- Supported `key_sink` / `value_sink` / `key_rope_sink`
- Optional return `softmax_lse`

## 2. Operator Definition

### Formula

$$
attention\_out = \text{softmax}(Q \cdot K^T \times softmax\_scale + mask) \cdot V
$$

When a sink token is provided:

$$
K' = [K_{sink}, K],\quad V' = [V_{sink}, V]
$$

And use it `K'`,`V'` Complete attention calculation

### Procedure

1. Read according to TND layout `query`,`key`,`value`.
2. If [input condition] is provided: `query_rope` and `key_rope`Concatenate the rope along the last dimension
3. If a sink token is provided, then `key_sink` / `value_sink` Concatenate it before the KV sequence
4. Based on `num_query_heads` and `num_key_value_heads` Execute GQA head replication
5. Calculation `QK^T * softmax_scale`Apply `atten_mask`.
6. Calculate softmax attention and return as needed. `softmax_lse`.

## 3. API Specification

### Prototype

```python
cann_bench.fused_infer_attention_sink(
    Tensor query,
    Tensor key,
    Tensor value,
    *,
    Tensor? query_rope=None,
    Tensor? key_rope=None,
    Tensor? pse_shift=None,
    Tensor? atten_mask=None,
    Tensor? actual_seq_qlen=None,
    Tensor? actual_seq_kvlen=None,
    Tensor? block_table=None,
    Tensor? dequant_scale_query=None,
    Tensor? dequant_scale_key=None,
    Tensor? dequant_offset_key=None,
    Tensor? dequant_scale_value=None,
    Tensor? dequant_offset_value=None,
    Tensor? dequant_scale_key_rope=None,
    Tensor? quant_scale_out=None,
    Tensor? quant_offset_out=None,
    Tensor? meta_data=None,
    int num_query_heads=1,
    int num_key_value_heads=0,
    float softmax_scale=1.0,
    int pre_tokens=2147483647,
    int next_tokens=2147483647,
    str input_layout="TND",
    int sparse_mode=0,
    int block_size=0,
    int query_quant_mode=0,
    int key_quant_mode=0,
    int value_quant_mode=0,
    int inner_precise=0,
    bool return_softmax_lse=False,
    int sink_number=0,
    Tensor? key_sink=None,
    Tensor? value_sink=None,
    Tensor? key_rope_sink=None,
) -> (Tensor attention_out, Tensor softmax_lse)
```

### Input Parameters

| Parameter | Type | Required or default value | dtype | shape | Description |
|------|------|--------------|-------|-------|------|
| query | Tensor | Required | float16 / bfloat16 / int8 | `[Tq,Nq,D]` | Query input |
| key | Tensor | Required | float16 / bfloat16 / int8 | `[Tkv,Nkv,D]` | Key Input |
| value | Tensor | Required | float16 / bfloat16 / int8 | `[Tkv,Nkv,Dv]` | Value Input |
| query_rope | Tensor? | default `None` | float16 / bfloat16 | `[Tq,Nq,Dr]` | MLA query rope |
| key_rope | Tensor? | default `None` | float16 / bfloat16 | `[Tkv,Nkv,Dr]` | MLA key rope |
| pse_shift | Tensor? | default `None` | float16 / bfloat16 / float32 | Can be broadcasted to the attention score. | Position shift / bias |
| atten_mask | Tensor? | default `None` | bool / uint8 | Can be broadcast to `[B,Nq,Sq,Skv]` | Attention mask, True indicates masking |
| actual_seq_qlen | Tensor? | default `None` | int32 / int64 | `[B]` | The actual length of query; in TND, it is a prefix sum. |
| actual_seq_kvlen | Tensor? | default `None` | int32 / int64 | `[B]` | The actual length of key/value; in TND, it is a prefix sum. |
| block_table | Tensor? | default `None` | int32 | Related implementations. | Fields to be retained in the mapping table of PageAttention block. |
| dequant_scale_query | Tensor? | default `None` | float32 / float16 / bfloat16 | Related implementations. | Inverse quantization scale for query. |
| dequant_scale_key | Tensor? | default `None` | float32 / float16 / bfloat16 | Related implementations. | Inverse quantization scale for key. |
| dequant_offset_key | Tensor? | default `None` | float32 / int32 | Related implementations. | Inverse quantization offset for key. |
| dequant_scale_value | Tensor? | default `None` | float32 / float16 / bfloat16 | Related implementations. | Inverse quantization scale for value. |
| dequant_offset_value | Tensor? | default `None` | float32 / int32 | Related implementations. | Inverse quantization offset for value. |
| dequant_scale_key_rope | Tensor? | default `None` | float32 / float16 / bfloat16 | Related implementations. | Inverse quantization scale for key rope. |
| quant_scale_out | Tensor? | default `None` | float32 / float16 / bfloat16 | Related implementations. | Output quantization scale. |
| quant_offset_out | Tensor? | default `None` | float32 / int32 | Related implementations. | Output quantization offset. |
| meta_data | Tensor? | default `None` | uint32 | Related implementations. | Tiling information generated by the metadata operator. |
| num_query_heads | int | default `1` | - | Scalar | Number of query heads |
| num_key_value_heads | int | default `0` | - | Scalar | Number of key/value heads; in 0, it is the same as query. |
| softmax_scale | float | default `1.0` | - | Scalar | Scaling factor for QK. |
| pre_tokens | int | default `2147483647` | - | Scalar | Number of tokens visible on the left side of the sliding window |
| next_tokens | int | default `2147483647` | - | Scalar | Number of tokens visible on the right side of the sliding window |
| input_layout | str | default `TND` | - | - | Input layout, only supported. `TND` |
| sparse_mode | int | default `0` | - | Scalar | Sparse/mask mode. |
| block_size | int | default `0` | - | Scalar | Field to be retained for block size. |
| query_quant_mode | int | default `0` | - | Scalar | Quantization mode for query. |
| key_quant_mode | int | default `0` | - | Scalar | Quantization mode for key. |
| value_quant_mode | int | default `0` | - | Scalar | Quantization mode for value. |
| inner_precise | int | default `0` | - | Scalar | Internal accuracy control fields |
| return_softmax_lse | bool | default `False` | - | Scalar | Whether to return softmax_lse. |
| sink_number | int | default `0` | - | Scalar | Number of sink tokens. |
| key_sink | Tensor? | default `None` | float16 / bfloat16 | `[sink_number,Nkv,D]` | sink key |
| value_sink | Tensor? | default `None` | float16 / bfloat16 | `[sink_number,Nkv,Dv]` | sink value |
| key_rope_sink | Tensor? | default `None` | float16 / bfloat16 | `[sink_number,Nkv,Dr]` | sink key rope |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| attention_out | float16 / bfloat16 / int8 | `[Tq,Nq,Dv]` | Attention output |
| softmax_lse | float32 | `[Tq,Nq,1]` Or placeholder tensor. | Optional softmax log-sum-exp output. |

### Constraints

- `input_layout` Supported `TND`.
- `num_query_heads` It must be divisible by `num_key_value_heads` Integer division, or `num_key_value_heads=0` Indicates that the two are equal.
- `query_rope` and `key_rope` Must be passed in pairs, and the last dimension must be consistent
- `key_sink` Consistent with the last dimension of the key involved in QK;`value_sink` Consistent with the last dimension of the value.
- `atten_mask=True` Indicates that this position does not participate in softmax
- Return `softmax_lse` When this is the case, its dtype is float32.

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

The standard Golden reference implementation is located in the same directory. `golden.py` of `fused_infer_attention_sink` Functions that cover the TND floating-point path, including rope concatenation, sink token, GQA head repetition, mask, and softmax_lse.

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

tq, tkv, nq, nkv, d = 1, 128, 8, 1, 128
query = torch.randn(tq, nq, d, dtype=torch.float16, device="npu")
key = torch.randn(tkv, nkv, d, dtype=torch.float16, device="npu")
value = torch.randn(tkv, nkv, d, dtype=torch.float16, device="npu")
mask = torch.zeros(tq, tkv, dtype=torch.bool, device="npu")

out, lse = cann_bench.fused_infer_attention_sink(
    query,
    key,
    value,
    atten_mask=mask,
    actual_seq_qlen=torch.tensor([tq], dtype=torch.int64, device="npu"),
    actual_seq_kvlen=torch.tensor([tkv], dtype=torch.int64, device="npu"),
    num_query_heads=nq,
    num_key_value_heads=nkv,
    softmax_scale=d ** -0.5,
    input_layout="TND",
    return_softmax_lse=True,
)
```
