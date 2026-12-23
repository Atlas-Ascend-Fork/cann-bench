# SparseFlashAttentionEnhance Operator API

## 1. Operator Overview

SparseFlashAttentionEnhance is a sparse FlashAttention operator designed for long sequence scenarios. The operator `sparse_indices` Only a portion of the KV blocks are selected to participate in the attention calculation, which can reduce the computational load of the complete Attention mechanism. This approach is also supported in MLA scenarios. `query_rope` / `key_rope` Splicing.

**Main Use Cases**:
- Full computation and
- KV cache sparse reading based on importance index
- In the MLA structure, the attention calculation separates nope/rope inputs.

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Supported `BSND` and `TND` query layout
- Supported `BSND`,`TND` and `PA_BSND` KV layout
- Supported `sparse_mode=0` Full computation `sparse_mode=3` rightDownCausal mask

## 2. Operator Definition

### Formula

$$
attention\_out = \text{softmax}(Q \cdot \tilde{K}^{T} \times scale\_value) \cdot \tilde{V}
$$

where `\tilde{K}` and `\tilde{V}` It is done according to `sparse_indices` Sparse sequences selected from Key/Value according to block.

### Procedure

1. **Layout Normalization**: Translate it into English. Just provide the translated text, no additional explanations needed. `BSND` / `TND` Convert the input into an internal layout processed per batch.
2. **PageAttention Mapping**: When `layout_kv="PA_BSND"` When, through `block_table` Restore the KV order for each batch.
3. **Rope Joining**: If provided `query_rope` and `key_rope`After being concatenated along the last dimension, it participates in the matrix multiplication with QK.
4. **Sparse Gathering**: For each query token, according to `sparse_indices` Select KV masks.
5. **mask**:`sparse_mode=3` Apply rightDownCausal masks at this time.
6. **Attention**: Execution `softmax(QK^T * scale_value) @ V`.

## 3. API Specification

### Prototype

```python
cann_bench.sparse_flash_attention_enhance(
    Tensor query,
    Tensor key,
    Tensor value,
    Tensor sparse_indices,
    float scale_value,
    *,
    Tensor? block_table=None,
    Tensor? actual_seq_lengths_query=None,
    Tensor? actual_seq_lengths_kv=None,
    Tensor? query_rope=None,
    Tensor? key_rope=None,
    int sparse_block_size=1,
    str layout_query="BSND",
    str layout_kv="BSND",
    int sparse_mode=3,
    int pre_tokens=9223372036854775807,
    int next_tokens=9223372036854775807,
    int attention_mode=0,
    bool return_softmax_lse=False,
) -> (Tensor attention_out, Tensor softmax_max, Tensor softmax_sum)
```

### Input Parameters

| Parameter | Type | Required or default value | dtype | shape | Description |
|------|------|--------------|-------|-------|------|
| query | Tensor | Required | float16 / bfloat16 | `BSND: [B,S1,N1,D]`;`TND: [T1,N1,D]` | Query input |
| key | Tensor | Required | float16 / bfloat16 | `BSND: [B,S2,N2,D]`;`TND: [T2,N2,D]`;`PA_BSND: [block_num,block_size,N2,D]` | Key Input |
| value | Tensor | Required | float16 / bfloat16 | Corresponds to key, with the last dimension being `Dv` | Value Input |
| sparse_indices | Tensor | Required | int32 | `[B,S1,N2,sparse_size]` or `[T1,N2,sparse_size]` | Sparse KV block indexing, invalid value is -1 |
| scale_value | float | Required | - | Scalar | Scaling factor after QK matrix multiplication |
| block_table | Tensor? | default `None` | int32 | `[B,max_block_num]` | PageAttention block mapping table |
| actual_seq_lengths_query | Tensor? | default `None` | int32 | `[B]` | The actual length of query; in TND, it is a prefix sum. |
| actual_seq_lengths_kv | Tensor? | default `None` | int32 | `[B]` | Actual length of key/value; required when TND / PA_BSND |
| query_rope | Tensor? | default `None` | float16 / bfloat16 | Consistent with the query prefix dimension | MLA query rope part |
| key_rope | Tensor? | default `None` | float16 / bfloat16 | Consistent with the key prefix dimension | MLA key rope part |
| sparse_block_size | int | default `1` | - | Scalar | Block size corresponding to the sparse index |
| layout_query | str | default `BSND` | - | - | Query layout, supported `BSND` or `TND` |
| layout_kv | str | default `BSND` | - | - | Key/value layout, supported `BSND`,`TND` or `PA_BSND` |
| sparse_mode | int | default `3` | - | Scalar | 0 indicates full computation, 3 indicates rightDownCausal |
| pre_tokens | int | default `9223372036854775807` | - | Scalar | Number of tokens visible on the left side of the sliding window |
| next_tokens | int | default `9223372036854775807` | - | Scalar | Number of tokens visible on the right side of the sliding window |
| attention_mode | int | default `0` | - | Scalar | Attention mode control field |
| return_softmax_lse | bool | default `False` | - | Scalar | Whether to return softmax statistics according to the API request |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| attention_out | float16 / bfloat16 | Consistent with the non-D dimension of query, D corresponds to value | Attention output |
| softmax_max | float32 | Optional statistical output | Softmax max output |
| softmax_sum | float32 | Optional statistical output | Softmax sum output |

### Constraints

- `num_query_heads` Must be divisible `num_key_value_heads`That is, GQA is grouped as an integer.
- `sparse_indices` Valid block IDs should be at the beginning of each line; invalid values should be filled with -1.
- `sparse_block_size` Typically, the value range is `[1,128]` and it is the power of 2.
- `layout_query="TND"` When,`actual_seq_lengths_query` Must be input according to the prefix and semantics.
- `layout_kv="TND"` or `layout_kv="PA_BSND"` When,`actual_seq_lengths_kv` Must be input.
- In the PageAttention scenario, a valid `block_table`.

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

The standard Golden reference implementation is located in the same directory. `golden.py` of `sparse_flash_attention_enhance` function must be provided. Use Torch/NumPy for layout transformation, sparse gather, rightDownCausal mask, and softmax attention calculation.

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

b, s1, s2, n1, n2, d = 1, 4, 128, 8, 1, 128
query = torch.randn(b, s1, n1, d, dtype=torch.float16, device="npu")
key = torch.randn(b, s2, n2, d, dtype=torch.float16, device="npu")
value = torch.randn(b, s2, n2, d, dtype=torch.float16, device="npu")
sparse_indices = torch.arange(s2, dtype=torch.int32, device="npu").view(1, 1, 1, s2).repeat(b, s1, n2, 1)
act_q = torch.tensor([s1], dtype=torch.int32, device="npu")
act_kv = torch.tensor([s2], dtype=torch.int32, device="npu")

out, softmax_max, softmax_sum = cann_bench.sparse_flash_attention_enhance(
    query,
    key,
    value,
    sparse_indices,
    scale_value=d ** -0.5,
    actual_seq_lengths_query=act_q,
    actual_seq_lengths_kv=act_kv,
    sparse_block_size=1,
    layout_query="BSND",
    layout_kv="BSND",
    sparse_mode=0,
)
```
