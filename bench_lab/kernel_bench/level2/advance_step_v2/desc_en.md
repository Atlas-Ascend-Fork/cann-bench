# AdvanceStepV2 Operator API

## 1. Operator Overview

vLLM is a high-performance LLM inference and service framework, focusing on optimizing the inference efficiency of large-scale language models. Its core features include PageAttention and efficient memory management. The main function of advance_step operators is to advance the inference steps, i.e., updating the model state in each generation step and generating new inputTokens, inputPositions, seqLens, and slotMapping, thereby improving the efficiency of vLLM inference.

**Main Use Cases**:
- Custom deep learning operators
- Model training and inference
- Computing acceleration for specific domains

**Operator Characteristics**:
- Difficulty level: L2 (IndexGather)
- 8 input, 4 in-place outputs, 3 attribute parameters
- Supports input in ND format
- In-place outputs:`input_tokens`,`input_positions`,`seq_lens`,`slot_mapping`

## 2. Operator Definition

### Formula

Let:
- `num_seqs = B`Number of sequences
- `spec_token` Number of columns: `S`Then, the number of tokens processed per request is:

$$
token\_each\_req = 1 + S
$$

**Step 1: Update input_positions**

$$
input\_positions \mathrel{+}= \text{repeat\_interleave}(accepted\_num, token\_each\_req) + 1
$$

**Step 2: Update seq_lens**

$$
seq\_lens = input\_positions + 1
$$

**Step 3: Extract the last valid token of each sequence from sampled_token_ids**

$$
index = \arg\min(\text{concat}(sampled\_token\_ids, -1_{(B,1)}), \text{dim}=1) - 1
$$

$$
last\_tokens = sampled\_token\_ids[arange(B), index]
$$

**Step 4: Update input_tokens**

- When `token_each_req == 1` when:

$$
input\_tokens[:B] = last\_tokens
$$

- When `token_each_req > 1` When, expand the view: `input_tokens` By `[B, token_each_req]` View expansion:

$$
input\_tokens\_2d[:B, 0] = last\_tokens
$$

$$
input\_tokens\_2d[:B, 1:] = spec\_token
$$

**Step 5: Calculate slot_mapping**

$$
req\_indices = \text{repeat\_interleave}(arange(B), token\_each\_req)
$$

$$
max\_num\_blocks\_per\_req = block\_tables.shape[1]
$$

$$
block\_tables\_indices = req\_indices \times max\_num\_blocks\_per\_req + \left\lfloor \frac{input\_positions}{block\_size} \right\rfloor
$$

$$
block\_numbers = block\_tables.flatten()[block\_tables\_indices]
$$

$$
block\_offset = input\_positions \bmod block\_size
$$

$$
slot\_mapping = block\_numbers \times block\_size + block\_offset
$$


## 3. API Specification

### Prototype

```python
cann_bench.advance_step_v2(Tensor input_tokens, Tensor sampled_token_ids, Tensor input_positions, Tensor seq_lens, Tensor slot_mapping, Tensor block_tables, Tensor spec_token, Tensor accepted_num, int64 num_seqs, int64 num_queries, int64 block_size) -> (Tensor input_tokens, Tensor input_positions, Tensor seq_lens, Tensor slot_mapping)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| input_tokens | Tensor | Required | Input tensor `input_tokens` |
| sampled_token_ids | Tensor | Required | Input tensor `sampled_token_ids` |
| input_positions | Tensor | Required | Input tensor `input_positions` |
| seq_lens | Tensor | Required | Input tensor `seq_lens` |
| slot_mapping | Tensor | Required | Input tensor `slot_mapping` |
| block_tables | Tensor | Required | Input tensor `block_tables` |
| spec_token | Tensor | Required | Input tensor `spec_token` |
| accepted_num | Tensor | Required | Input tensor `accepted_num` |
| num_seqs | int64 | Required | Attributes `num_seqs` |
| num_queries | int64 | Required | Attributes `num_queries` |
| block_size | int64 | Required | Attributes `block_size` |


### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| input_tokens | Same as the input `input_tokens` same | int64 | | input_tokens | Same as input |
| input_positions | Same as the input `input_positions` same | int64 | | input_positions | Same as input |
| seq_lens | Same as the input `seq_lens` same | int64 | | seq_lens | Same as input |
| slot_mapping | and input `slot_mapping` | int64 | Updated slot_mapping (in-place) |### Data types

| Input dtype | Output dtype |
|-----------|-----------|
| int64 | int64 |

### Constraints

- **inputTokens**(Input/Output, INT64, ND): The input/output in the formula, inputTokens.
- **sampledTokenIds**(Input, INT64, ND): The input in the formula, sampledTokenIds.
- **inputPositions**(Input/Output, INT64, ND): The input/output in the formula, inputPositions.
- **seqLens**(Input/Output, INT64, ND): The input/output in the formula, seqLens.
- **slotMapping**(Input/Output, INT64, ND): The input/output in the formula, slotMapping.
- **blockTables**(Input, INT, ND): The input in the formula, blockTables.
- **numSeqs**(INT): Records the number of sequences input, with the size matching the length of seqLens. The value must be a positive integer greater than 0. The value of numSeqs is greater than that of numQueries.
- **numQueries**(INT): Records the number of queries, with the size matching the length of the first dimension of sampledTokenIds. The value must be a positive integer greater than 0.
- **blockSize**(INT64): The size of each block. The value must be a positive integer greater than 0.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `ndim`(Number of input dimensions) | 1 ~ 2 | Cases: Actual measurement range |
| `dim_0`(Size of the 0 dimension) | 1 ~ 1136125 | Cases: Actual measurement range |
| `dim_1`(Size of the 1 dimension) | 1 ~ 10000 | Cases: Actual measurement range |
| `dtype` | int64 | Cases: Actual coverage |
| `num_seqs` | 1 ~ 9664 | Cases: Actual measurement range |
| `num_queries` | 1 ~ 9664 | Cases: Actual measurement range |
| `block_size` | 8 ~ 16 | Cases: Actual measurement range |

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
import torch

def advance_step_v2(num_seqs: int, num_queries: int, block_size: int,
                    input_tokens: torch.Tensor, sampled_token_ids: torch.Tensor,
                    input_positions: torch.Tensor, seq_lens: torch.Tensor,
                    slot_mapping: torch.Tensor, block_tables: torch.Tensor,
                    spec_token: torch.Tensor, accepted_num: torch.Tensor):
    token_each_reqs = 1 + len(spec_token[0])
    input_positions += torch.repeat_interleave(accepted_num, token_each_reqs) + 1
    seq_lens.copy_((input_positions + 1).to(seq_lens.dtype))
    index = torch.argmin(
        torch.cat([
            sampled_token_ids,
            torch.full((num_seqs, 1), -1, device=sampled_token_ids.device)
        ], dim=1),
        dim=1
    ) - 1
    last_tokens = sampled_token_ids[torch.arange(num_seqs), index]
    if token_each_reqs == 1:
        input_tokens[:num_seqs] = last_tokens.to(dtype=input_tokens.dtype)
    else:
        input_tokens_2d = input_tokens.view(-1, token_each_reqs)
        input_tokens_2d[:num_seqs, 0] = last_tokens
        input_tokens_2d[:num_seqs, 1:] = spec_token
    req_indices = torch.repeat_interleave(
        torch.arange(num_seqs),
        token_each_reqs,
        dim=0
    )
    max_num_blocks_per_req = block_tables.shape[1]
    block_tables_indices = (
        req_indices * max_num_blocks_per_req +
        input_positions // block_size
    )
    block_numbers = block_tables.flatten()[block_tables_indices]
    block_offset = input_positions % block_size
    slot_mapping.copy_(block_numbers * block_size + block_offset)
    return input_tokens, input_positions, seq_lens, slot_mapping
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

input_tokens = torch.randn(16956, dtype=torch.int64, device="npu")
sampled_token_ids = torch.randn(314, 54, dtype=torch.int64, device="npu")
input_positions = torch.randn(16956, dtype=torch.int64, device="npu")
seq_lens = torch.randn(16956, dtype=torch.int64, device="npu")
slot_mapping = torch.randn(16956, dtype=torch.int64, device="npu")
block_tables = torch.randn(314, 10000, dtype=torch.int64, device="npu")
spec_token = torch.randn(314, 53, dtype=torch.int64, device="npu")
accepted_num = torch.randn(314, dtype=torch.int64, device="npu")
(input_tokens, input_positions, seq_lens, slot_mapping) = cann_bench.advance_step_v2(input_tokens, sampled_token_ids, input_positions, seq_lens, slot_mapping, block_tables, spec_token, accepted_num, num_seqs=314, num_queries=314, block_size=8)
```
