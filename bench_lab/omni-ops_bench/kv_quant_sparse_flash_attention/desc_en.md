# kv_quant_sparse_flash_attention Operator API

## 1. Operator Overview

kv_quant_sparse_flash_attention is an inference operator that supports KV per-tile quantization input based on Sparse FlashAttention. The operator parses int8 KV data, rope information, and dequantized scale from the combine format quantization Key, completing sparse attention calculations.

**Main Use Cases**:
- Quantized KV cache attention in long context inference
- Per-Token-Head-Tile 128 KV quantization scheme
- Combined inference path of PageAttention + Sparse Attention + MLA

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- The main quantization modes for key/value are `key_quant_mode=2`,`value_quant_mode=2`
- Supported `quant_scale_repo_mode=1` Store in combine format
- Supports optional sink token

## 2. Operator Definition

### Formula

$$
attention\_out =
\text{softmax}(Q \cdot \text{Dequant}(\tilde{K}^{INT8}, Scale_K)^T \times scale\_value)
\cdot \text{Dequant}(\tilde{V}^{INT8}, Scale_V)
$$

where `\tilde{K}` and `\tilde{V}` By `sparse_indices` Selected from the quantized KV cache.

### Procedure

1. from `query` Parses q_nope and q_rope.
2. From the combine format `key` Parses int8 key, key_rope, and dequantized scale.
3. Based on `tile_size` Repeats the dequantized scale and dequantizes the int8 key to a floating-point key.
4. By `block_table` and `actual_seq_lengths_kv` Parses PageAttention KV.
5. By `sparse_indices` Gathers sparse KV blocks.
6. Optional concatenation of sink token and execution of scaled softmax attention.

## 3. API Specification

### Prototype

```python
cann_bench.kv_quant_sparse_flash_attention(
    Tensor query,
    Tensor key,
    Tensor value,
    Tensor sparse_indices,
    float scale_value,
    int key_quant_mode=2,
    int value_quant_mode=2,
    *,
    Tensor? key_dequant_scale=None,
    Tensor? value_dequant_scale=None,
    Tensor? block_table=None,
    Tensor? actual_seq_lengths_query=None,
    Tensor? actual_seq_lengths_kv=None,
    Tensor? key_sink=None,
    Tensor? value_sink=None,
    int sparse_block_size=1,
    str layout_query="BSND",
    str layout_kv="BSND",
    int sparse_mode=3,
    int pre_tokens=9223372036854775807,
    int next_tokens=9223372036854775807,
    int attention_mode=0,
    int quant_scale_repo_mode=1,
    int tile_size=128,
    int rope_head_dim=64,
) -> Tensor attention_out
```

### Input Parameters

| Parameter | Type | Required or default value | dtype | shape | Description |
|------|------|--------------|-------|-------|------|
| query | Tensor | Required | float16 / bfloat16 | `[B,S1,N1,D]` or `[T1,N1,D]` | Query input, usually a concatenation of q_nope + q_rope |
| key | Tensor | Required | int8 | `[B,S2,N2,D]`,`[T2,N2,D]` or `[block_num,block_size,N2,D]` | Quantized Key in combine format |
| value | Tensor | Required | int8 | Corresponds to key, with the last dimension being `Dv` | Quantized Value |
| sparse_indices | Tensor | Required | int32 | `[B,S1,N2,sparse_size]` or `[T1,N2,sparse_size]` | Sparse KV block index |
| scale_value | float | Required | - | Scalar | Scaling factor for QK. |
| key_quant_mode | int | default `2` | - | Scalar | Key quantization mode, 2 represents per-tile |
| value_quant_mode | int | default `2` | - | Scalar | Value quantization mode, 2 represents per-tile |
| key_dequant_scale | Tensor? | default `None` | float32 / float16 / bfloat16 | Related implementations. | Key inverse quantization scale, can be parsed by key in combine mode |
| value_dequant_scale | Tensor? | default `None` | float32 / float16 / bfloat16 | Related implementations. | Value inverse quantization scale, can be parsed by value in combine mode |
| block_table | Tensor? | default `None` | int32 | `[B,max_block_num]` | PageAttention block mapping table |
| actual_seq_lengths_query | Tensor? | default `None` | int32 | `[B]` | The actual length of query; in TND, it is a prefix sum. |
| actual_seq_lengths_kv | Tensor? | default `None` | int32 | `[B]` | Actual length of key/value |
| key_sink | Tensor? | default `None` | float16 / bfloat16 | `[sink_num,N2,D]` | sink key |
| value_sink | Tensor? | default `None` | float16 / bfloat16 | `[sink_num,N2,Dv]` | sink value |
| sparse_block_size | int | default `1` | - | Scalar | Sparse block size |
| layout_query | str | default `BSND` | - | - | Query layout, supported `BSND` or `TND` |
| layout_kv | str | default `BSND` | - | - | Key/value layout, supported `BSND`,`TND` or `PA_BSND` |
| sparse_mode | int | default `3` | - | Scalar | 0 indicates full computation, 3 indicates rightDownCausal |
| pre_tokens | int | default `9223372036854775807` | - | Scalar | Number of tokens visible on the left side of the sliding window |
| next_tokens | int | default `9223372036854775807` | - | Scalar | Number of tokens visible on the right side of the sliding window |
| attention_mode | int | default `0` | - | Scalar | Attention mode control field |
| quant_scale_repo_mode | int | default `1` | - | Scalar | 1 indicates quantization scale combine storage |
| tile_size | int | default `128` | - | Scalar | Per-tile quantization tile size |
| rope_head_dim | int | default `64` | - | Scalar | Rope header dimension |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| attention_out | float16 / bfloat16 | Consistent with the non-D dimension of query, D corresponds to value | Attention output |

### Constraints

- `key_quant_mode` and `value_quant_mode` Supports 2, i.e., per-tile quantization
- `quant_scale_repo_mode` Supports 1, i.e., combine storage mode
- In combine key, keys nope, key rope, and float32 quantization scale are usually stored in D dimension order
- `tile_size` Default is 128, inverse quantization scale is repeated in the last dimension per tile
- PageAttention scenario requires input `block_table`.
- `layout_query="TND"` When,`actual_seq_lengths_query` Uses prefix and semantics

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

The standard Golden reference implementation is located in the same directory. `golden.py` of `kv_quant_sparse_flash_attention` Function, covers combine key parsing, per-tile quantization, and sparse attention calculation

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

b, s1, s2, n1, n2, d, dr = 1, 1, 256, 8, 1, 512, 64
query = torch.randn(b, s1, n1, d + dr, dtype=torch.bfloat16, device="npu")
block_size = 128
block_num = (s2 + block_size - 1) // block_size

# In actual use, key is in int8 combine format: key_nope + key_rope bytes + dequant_scale bytes
key = torch.randint(-128, 127, (block_num, block_size, n2, d + dr * 2 + 16), dtype=torch.int8, device="npu")
value = torch.randint(-128, 127, (block_num, block_size, n2, d), dtype=torch.int8, device="npu")
sparse_indices = torch.arange(block_num, dtype=torch.int32, device="npu").view(1, 1, 1, block_num)
block_table = torch.arange(block_num, dtype=torch.int32, device="npu").view(b, block_num)

out = cann_bench.kv_quant_sparse_flash_attention(
    query,
    key,
    value,
    sparse_indices,
    scale_value=d ** -0.5,
    key_quant_mode=2,
    value_quant_mode=2,
    block_table=block_table,
    actual_seq_lengths_query=torch.tensor([s1], dtype=torch.int32, device="npu"),
    actual_seq_lengths_kv=torch.tensor([s2], dtype=torch.int32, device="npu"),
    layout_query="BSND",
    layout_kv="PA_BSND",
    sparse_mode=0,
)
```
