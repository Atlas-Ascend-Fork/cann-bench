# esa_select_topk Operator API

## 1. Operator Overview

esa_select_topk is the index selection operator for ESA (Efficient Sparse Attention). It selects key blocks to participate in calculations for each query token before long-sequence attention. The operator divides the key sequence into Initial Tokens, Middle Tokens, and Local Tokens, and calculates correlations on the compressed key blocks, outputting the top-k block indices.

**Main Use Cases**:
- Selection of sparse key blocks in long context prefill/chunk prefill
- Fast top-k block retrieval from historical KV caches in decode scenarios
- Generation of sparse attention pre-index for ESA

**Operator Characteristics**:
- Difficulty level: L3 (SortSelect)
- Input layout is as follows: `input_layout="TND"`
- Supports input of float16 / bfloat16
- Fixed common block semantics:`blk_size=64`,`compress_blk_size=16`

## 2. Operator Definition

### Formula

Calculate correlation scores for each query token and KV head on the compressed key blocks:

$$
score(q, B_j) = \max_{k \in B_j} q \cdot k
$$

Output consists of Initial block, Local block, Middle top-k block, and a boundary supplementary position:

$$
selected = InitialBlocks \cup TopK(MiddleScores) \cup LocalBlocks \cup ExtraBlock
$$

The last dimension length of the output is:

$$
select\_count = init\_blk\_num + local\_blk\_num + topk + 1
$$

### Procedure

1. By `actual_seq_q_len_optional` Split the TND query into batches/chunks.
2. By `actual_seq_k_len_optional` Obtain the original key length of each batch.
3. By `actual_cmp_seq_k_len_optional` Obtain the compressed key length; if not provided, use the original key length. `compress_blk_size` Derivation.
4. Further aggregate the compressed keys into candidate blocks based on [number of compressed tokens]. `blk_size / compress_blk_size` Give priority to the Initial block, and apply causal constraints to future blocks.
5. Maintain the priority of the Initial block, and apply causal constraints to future blocks.
6. Perform top-k selection on the Middle block, concatenate the Initial, Local, and supplementary blocks, and output the int32 block index; fill in -1 for invalid positions.

## 3. API Specification

### Prototype

```python
cann_bench.esa_select_topk(
    Tensor query,
    Tensor key,
    int blk_size=64,
    int init_blk_num=2,
    int local_blk_num=4,
    int topk=4,
    str input_layout="TND",
    Tensor|list|None actual_seq_q_len_optional=None,
    Tensor|list|None actual_seq_k_len_optional=None,
    Tensor|list|None actual_cmp_seq_k_len_optional=None,
    int compress_blk_size=16,
) -> Tensor topk_indices
```

### Input Parameters

| Parameter | Type | Required or default value | dtype | shape | Description |
|------|------|--------------|-------|-------|------|
| query | Tensor | Required | float16 / bfloat16 | `[Tq,Nq,D]` | Query input, TND layout |
| key | Tensor | Required | float16 / bfloat16 | `[B,Scmp,Nkv,D]` | Number of compressed key tokens.`Scmp` Size of the original key block. |
| blk_size | int | default `64` | - | Scalar | Number of mandatory retained initial blocks. |
| init_blk_num | int | default `2` | - | Scalar | Number of mandatory retained local blocks. |
| local_blk_num | int | default `4` | - | Scalar | Number of top-k selections in the Middle block. |
| topk | int | default `4` | - | Scalar | Number of top-k items selected from the Middle block |
| input_layout | str | default `TND` | - | - | Original key sequence length or prefix. `TND` |
| actual_seq_q_len_optional | Tensor/list? | default `None` | int32 / int64 | `[B]` | Length of the query sequence or prefix sum of TND |
| actual_seq_k_len_optional | Tensor/list? | default `None` | int32 / int64 | `[B]` | Number of original tokens corresponding to each compressed key token. |
| actual_cmp_seq_k_len_optional | Tensor/list? | default `None` | int32 / int64 | `[B]` | Length of the compressed key, not an accumulation sum, usually approximately `ceil(key_len / compress_blk_size)` |
| compress_blk_size | int | default `16` | - | Scalar | Standard Golden only supports [integer multiples] of [value]. |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| topk_indices | int32 | `[Tq,Nkv,init_blk_num+local_blk_num+topk+1]` | Index of the candidate key block corresponding to each query token and KV head; -1 for invalid positions |

### Constraints

- Indicates the length of the compressed K, not the original token length, and is input based on the length of each batch, not the prefix. `input_layout="TND"`.
- `blk_size` Should be `compress_blk_size` multiples of the integer; for example, in the default configuration `64 / 16 = 4` one compressed token constitutes a ESA block.
- `actual_cmp_seq_k_len_optional` Refers to the compressed length of K, not the original token length, and is passed as the length of each batch, not as a prefix sum.
- In the decode scenario, the query length for each batch is typically 1; prefill/chunk prefill supports multiple query tokens within one chunk.
- When the key length is less than the block coverage required, the output will set future blocks to -1 according to a causal threshold.

## 4. Accuracy Requirements

This operator outputs discrete int32 indices. During verification, it is necessary to compare the output indices element by element to ensure consistency.

**Pass Criteria**:

| Output | Judgment method |
|------|----------|
| topk_indices | It should be element-wise consistent with the golden reference implementation. Invalid positions are allowed to be -1. |

## 5. Standard Golden Code

The standard Golden reference implementation is located in the same directory. `golden.py` of `esa_select_topk` The function uses Torch to simulate ESA for key block selection, causal constraints, and top-k index generation.

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

tq, b, scmp, nq, nkv, d = 1024, 1, 512, 32, 2, 128
query = torch.randn(tq, nq, d, dtype=torch.float16, device="npu")
key = torch.randn(b, scmp, nkv, d, dtype=torch.float16, device="npu")

indices = cann_bench.esa_select_topk(
    query,
    key,
    blk_size=64,
    init_blk_num=2,
    local_blk_num=4,
    topk=4,
    input_layout="TND",
    actual_seq_q_len_optional=[tq],
    actual_seq_k_len_optional=[8192],
    actual_cmp_seq_k_len_optional=[512],
    compress_blk_size=16,
)
```
