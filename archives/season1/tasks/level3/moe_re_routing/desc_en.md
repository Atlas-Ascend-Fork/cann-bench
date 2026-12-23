# MoeReRouting Operator API

## 1. Operator Overview

In the MoE network, the AlltoAll operation is performed to retrieve the tokens to be calculated from other cards, and then the tokens are rearranged in the order of experts.

**Main Use Cases**:
- Data distribution of tokens to experts in the Mixture of Experts (MoE) model
- Distributed MoE training involves rerouting tokens across ranks
- Token rearrangement before the MoE feedforward network, ensuring that tokens processed by the same expert are arranged consecutively

**Operator Characteristics**:
- Difficulty level: L3 (LayoutTransform)
- Multi-input multi-output, rearranging input tokens based on the number of expert tokens for each rank
- Supports optional per_token_scales synchronization rearrangement.

## 2. Operator Definition

### Formula

Calculate the offset of the current token in the source position through double summation:

$$
\text{SrcOffset} = \sum_{i=0}^{\text{cur\_rank}} \left( \sum_{j=0}^{\text{cur\_expert}} \text{expert\_token\_num\_per\_rank}(i,j) \right)
$$

Calculate the offset of the current token in the target position through double summation:

$$
\text{DstOffset} = \sum_{j=0}^{\text{cur\_expert}} \left( \sum_{i=0}^{\text{cur\_rank}} \text{expert\_token\_num\_per\_rank}(i,j) \right)
$$

- **SrcOffset**: The offset of the token source that needs to be moved currently, based on the input `expert_token_num_per_rank` Perform calculations for the value
- **DstOffset**: The target offset of the token that needs to be moved currently
- **cur_rank**:`expert_token_num_per_rank` The vertical axis index, indicating the original position of this token in the card
- **cur_expert**:`expert_token_num_per_rank` The last axis index, indicating that this token is calculated by the card's expert cur_expert

### Processing flow

1. Based on `expert_token_num_per_rank` Calculate the source and destination positions of each token in the matrix.
2. Move the token from the source position to the destination position, achieving an expert-based arrangement.
3. If provided, perform the rearrangement synchronously. `per_token_scales`Output the rearranged tokens, scales, indices, and the number of tokens for each expert.
4. Output the rearranged token, scales, indices, and the number of tokens for each expert

## 3. API Specification

### Prototype

```python
cann_bench.moe_re_routing(
    Tensor tokens,
    Tensor expert_token_num_per_rank,
    Tensor? per_token_scales = None,
    int expert_token_num_type = 1,
    int idx_type = 0
) -> (Tensor permute_tokens, Tensor permute_per_token_scales, Tensor permute_token_idx, Tensor expert_token_num)
```

### Input Parameters

| Parameter | Type | Default | Description | Shape |
|------|------|--------|------|-------|
| tokens | Tensor | Required | Tokens that need to be rearranged. | (A, H) |
| expert_token_num_per_rank | Tensor | Required | The number of tokens processed by each expert on each card. The matrix element [i,j] represents the number of tokens processed by expert j on card i. | (N, E) |
| per_token_scales | Tensor | None | The scale corresponding to each token, which also needs to be rearranged. | (A) |
| expert_token_num_type | int | 1 | Output format of expert_token_num: 0 = cumsum, 1 = count. Currently, only 1 is supported. | - |
| idx_type | int | 0 | Index type of permute_token_idx output: 0 = gather index, 1 = scatter index. Currently, only 0 is supported. | - |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| permute_tokens | (A, H) | Same as tokens. | Rearranged tokens. |
| permute_per_token_scales | (A) | float32 | Rearranged per_token_scales (Invalid if input is not provided). |
| permute_token_idx | (A) | int32 | Index of each token in the original arrangement. |
| expert_token_num | (E) | Same as expert_token_num_per_rank | Number of tokens processed by each expert. |

### Data Types

| tokens dtype | expert_token_num_per_rank dtype | per_token_scales dtype |
|-------------|--------------------------------|----------------------|
| float16 | int32 / int64 | float32 |
| bfloat16 | int32 / int64 | float32 |
| int8 | int32 / int64 | float32 |

### Description of Shape variable:

- **A**: Number of tokens. The value requirement is Sum(expert_token_num_per_rank) = A.
- **H**: Token length (hidden_dim), the value must be between 0 and H, and less than 16384.
- **N**: Number of cards (rank), with no limit on the value.
- **E**: The number of experts on the card, with no limit on the value.

### Constraints

1. `tokens` has a shape of 2D (A, H)
2. `expert_token_num_per_rank` has a shape of 2D (N, E), and the elements must be greater than 0
3. The sum of all elements must equal A:`Sum(expert_token_num_per_rank) = A`
4. `expert_token_num_type` Currently, it only supports 1 (count mode)
5. `idx_type` Currently, it only supports 0 (gather index mode)
6. `per_token_scales` Optional parameter, and if present, the shape must be (A)

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `A`(Total number of tokens,`tokens` For the 0th dimension / `per_token_scales` Length) | 1 ~ 1048576 | must satisfy `Sum(expert_token_num_per_rank) = A`; cases.csv measured from 64 to 524288 |
| `H`(Token length,`tokens` For the 1 dimension. | 1 ~ 16383 | From § 3 constraint `0 < H < 16384`; cases.csv measured from 32 to 2048 |
| `N`(Number of ranks,`expert_token_num_per_rank` For the 0 dimension. | 1 ~ 128 | § 3 is marked as "value not limited" and is subject to the total amount constraint A; cases.csv has been measured, and 1 to 64 |
| `E`(Number of experts,`expert_token_num_per_rank` For the 1th dimension / `expert_token_num` Length) | 1 ~ 128 | § 3 is marked as "value not limited" and is subject to the total amount constraint A; cases.csv has been measured, and 1 to 64 |
| `tokens` dtype | float16 / bfloat16 / int8 | cases.csv measured to cover all three dtype |
| `expert_token_num_per_rank` dtype | int32 / int64 | cases.csv measured to cover two dtype; elements must be greater than 0 |
| `per_token_scales` dtype | float32 (or None) | cases.csv measured to cover both float32 and None |
| `expert_token_num_type` (attr) | {0, 1} | cases.csv measured to cover only 1; currently, the operator only supports 1 (count mode) |
| `idx_type` (attr) | {0, 1} | cases.csv measured to cover only 0; currently, the operator only supports 0 (gather index) |

Constraints:
- `tokens.shape == (A, H)`,`expert_token_num_per_rank.shape == (N, E)`, And `Sum(expert_token_num_per_rank) == A`(Double summation must strictly match the total number of tokens)
- `expert_token_num_per_rank` Elements must meet the following conditions: `> 0`(At least 1 tokens for each (rank, expert) combination), and the sum of all elements must exactly equal A; the element dtype must be int32 or int64.
- `per_token_scales` Optional; when provided, `shape == (A,)`the dtype must be float32.
- dtype consistency:`tokens.dtype == permute_tokens.dtype`,`expert_token_num_per_rank.dtype == expert_token_num.dtype`,`permute_token_idx.dtype == int32`,`permute_per_token_scales.dtype == float32`.
- Attribute restrictions: The current implementation only supports `expert_token_num_type == 1`(count mode) With `idx_type == 0`(gather index); other values are not enabled.
- Output index `permute_token_idx ∈ [0, A)`form a complete permutation (bijection) of length A.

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
import numpy as np

def moe_re_routing(
    tokens: torch.Tensor,
    expert_token_num_per_rank: torch.Tensor,
    per_token_scales: torch.Tensor = None,
    expert_token_num_type: int = 1,
    idx_type: int = 0
) -> tuple:
    """
    PyTorch golden reference implementation of MoeReRouting.

    In the MoE network, token is rearranged in the expert order

    Args:
        tokens: Tokens to be rearranged, shape (A, H)
        expert_token_num_per_rank: Number of tokens processed by each expert on each card, shape (N, E)
        per_token_scales: Scale corresponding to each token, shape (A), optional
        expert_token_num_type: Output mode for expert_token_num, 0 = cumsum, 1 = count. Currently only 1 is supported
        idx_type: Index type for outputting permute_token_idx, 0 = gather, 1 = scatter. Currently only 0 is supported

    Returns:
        (permute_tokens, permute_per_token_scales, permute_token_idx, expert_token_num)
    """
    # Obtain parameters
    N, E = expert_token_num_per_rank.shape
    A, H = tokens.shape

    # Ensure total sum matches
    total_tokens = expert_token_num_per_rank.sum().item()
    assert total_tokens == A, f"Sum of expert_token_num_per_rank ({total_tokens}) must equal A ({A})"

    # Build a mapping between src_offset and dst_offset
    # Calculate the source offset and target offset for each (rank, expert) position
    src_offsets = {}  # (rank, expert) -> src_offset
    dst_offsets = {}  # (rank, expert) -> dst_offset

    # Calculate SrcOffset: accumulate by rank and expert order
    src_acc = 0
    for i in range(N):  # cur_rank
        for j in range(E):  # cur_expert
            src_offsets[(i, j)] = src_acc
            src_acc += expert_token_num_per_rank[i, j].item()

    # Calculate DstOffset: accumulate by expert and rank order
    dst_acc = 0
    for j in range(E):  # cur_expert
        for i in range(N):  # cur_rank
            dst_offsets[(i, j)] = dst_acc
            dst_acc += expert_token_num_per_rank[i, j].item()

    # Build a rearrangement mapping: src_pos -> dst_pos
    src_to_dst = {}
    for i in range(N):
        for j in range(E):
            num_tokens = expert_token_num_per_rank[i, j].item()
            src_start = src_offsets[(i, j)]
            dst_start = dst_offsets[(i, j)]
            for k in range(num_tokens):
                src_to_dst[src_start + k] = dst_start + k

    # Build a reverse mapping for the gather index
    dst_to_src = {v: k for k, v in src_to_dst.items()}

    # Generate permute_token_idx (gather index)
    permute_token_idx = torch.zeros(A, dtype=torch.int32)
    for dst_pos in range(A):
        permute_token_idx[dst_pos] = dst_to_src[dst_pos]

    # Reorder tokens
    permute_tokens = tokens[permute_token_idx]

    # Reorder per_token_scales (if exists)
    if per_token_scales is not None:
        permute_per_token_scales = per_token_scales[permute_token_idx]
    else:
        permute_per_token_scales = torch.zeros(A, dtype=torch.float32)

    # Calculate expert_token_num (count mode)
    if expert_token_num_type == 1:
        expert_token_num = expert_token_num_per_rank.sum(dim=0)  # Total number of tokens for each expert
    else:
        # Cumsum mode (not supported yet)
        expert_token_num = torch.zeros(E, dtype=expert_token_num_per_rank.dtype)

    return permute_tokens, permute_per_token_scales, permute_token_idx, expert_token_num
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench
import math
import random

# Basic example
tokens_num = 16384
tokens_length = 7168
rank_num = 16
expert_num = 16

tokens = torch.randint(low=-10, high=20, size=(tokens_num, tokens_length), dtype=torch.int8)
expert_token_num_per_rank = torch.ones(rank_num, expert_num, dtype=torch.int32)

# Set the number of tokens at each position to ensure the total sum equals tokens_num
tokens_sum = 0
for i in range(rank_num):
    for j in range(expert_num):
        if i == rank_num - 1 and j == expert_num - 1:
            expert_token_num_per_rank[i][j] = tokens_num - tokens_sum
            break
        rand_num = 1
        expert_token_num_per_rank[i][j] = rand_num
        tokens_sum += rand_num

per_token_scales = torch.randn(tokens_num, dtype=torch.float32)

# Call the operator
permute_tokens, permute_per_token_scales, permute_token_idx, expert_token_num = cann_bench.moe_re_routing(
    tokens, expert_token_num_per_rank, per_token_scales=per_token_scales
)
```
