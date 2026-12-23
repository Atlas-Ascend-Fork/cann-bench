# MoeFinalizeRouting Operator API

## 1. Operator Overview

At the end of MoE computation, combine the output results of MoE and FFN (Feedforward Neural Network), supporting shared expert residual connections and expert-level biases.

**Main Use Cases**:
- Final aggregation of expert outputs in the Mixture of Experts (MoE) model
- Weighted fusion of multi-expert results in MoE Transformer layers
- Combination of expert outputs at the token level in sparse activation models

**Operator Characteristics**:
- Difficulty level: L3 (FusedComposite)
- Multi-input single-output, supports drop less and drop pad modes
- Supports shared expert residual connections (skip1 / skip2)
- Supports expert-level biases

## 2. Operator Definition

### Formula

$$
\text{expertid} = \text{expert\_for\_source\_row}[i,k]
$$

$$
\text{out}(i,j) = \text{skip1}_{i,j} + \text{skip2}_{i,j} + \sum_{k=0}^{K}(\text{scales}_{i,k} \times (\text{expanded\_permuted\_rows}_{\,\text{expanded\_src\_to\_dst\_row}_{i+k \times \text{num\_rows}}\,,\,j} + \text{bias}_{\text{expertid},j}))
$$

> Index description:`expanded_src_to_dst_row` Represents 1D tensors `(NUM_ROWS·K)`,
> `expanded_src_to_dst_row_{i+k·num_rows}` Considered as a scalar row index; the row index is combined with column indices to obtain values in 2D space
> This row index is used in 2D calculations `j` Initial output: `expanded_permuted_rows` to retrieve values.

### Processing flow

1. For each token i and each selected expert k:`out = skip1 + skip2`(If skip1 / skip2 exists)
2. For each token i and each selected expert k:
   - Based on `expanded_src_to_dst_row` Obtain the row index of the expert output
   - If the index is -1 (drop pad mode), the contribution at that position is 0
   - Otherwise, calculate `scales[i,k] * (expanded_permuted_rows[index] + bias[expert_id])`
3. Add the contributions of all experts to the output

### drop_pad_mode description

| drop_pad_mode | Pattern | expanded_src_to_dst_row arrangement | Index range |
|---------------|------|------------------------------|---------|
| 0 | drop less | Arrange by columns | [0, NUM_ROWS * K - 1] |
| 1 | drop pad | Arrange by columns | [-1, E * C - 1] |
| 2 | drop less | Arrange by rows | [0, NUM_ROWS * K - 1] |
| 3 | drop pad | Arrange by rows | [-1, E * C - 1] |

## 3. API Specification

### Prototype

```python
cann_bench.moe_finalize_routing(
    Tensor expanded_permuted_rows,
    Tensor expanded_src_to_dst_row,
    Tensor? skip1 = None,
    Tensor? skip2 = None,
    Tensor? bias = None,
    Tensor? scales = None,
    Tensor? expert_for_source_row = None,
    int drop_pad_mode = 0
) -> Tensor out
```

Based on the underlying structure `torch_npu.npu_moe_finalize_routing` In eager mode, distribute uniformly to CANN `aclnnMoeFinalizeRoutingV2` (IR: `MoeFinalizeRoutingV2`); msprof observed a unique kernel across all 20 cases in this benchmark `MoeFinalizeRoutingV2`. Note: In torchair graph mode, when `skip1/bias/scales/expert_for_source_row` not all are None and `drop_pad_mode==0` then V1 will be replaced with IR `MoeFinalizeRouting`; this benchmark does not use graph mode.

### Input Parameters

| Parameter | Type | Default | Description | Shape |
|------|------|--------|------|-------|
| expanded_permuted_rows | Tensor | Required | MoE FFN output, results processed by experts`drop_pad_mode=0/2` When it is 2D `(NUM_ROWS * K, H)`,`drop_pad_mode=1/3` When it is 3D `(E, C, H)` | See left |
| expanded_src_to_dst_row | Tensor | Required | Row index mapping, saves the index of each expert's processed result | (NUM_ROWS * K) |
| skip1 | Tensor | None | Shared expert 1, residual connection | (NUM_ROWS, H) |
| skip2 | Tensor | None | Shared expert 2, residual connection | (NUM_ROWS, H) |
| bias | Tensor | None | Expert bias | (E, H) |
| scales | Tensor | None | Routing weight, expert scaling factor | (NUM_ROWS, K) |
| expert_for_source_row | Tensor | None | Expert index, the number of experts processed per row | (NUM_ROWS, K) |
| drop_pad_mode | int | 0 | Pattern selection, value range [0, 3], supported by V2 kernels | - |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| out | (NUM_ROWS, H) | Same as expanded_permuted_rows | Combined output result of MoE and FFN |

### Data Types

| expanded_permuted_rows | skip1/skip2/bias/scales | expanded_src_to_dst_row | expert_for_source_row |
|------------------------|-------------------------|-------------------------|----------------------|
| float32 | float32 | int32 | int32 |
| float16 | float16 | int32 | int32 |
| bfloat16 | bfloat16 or float32 (mixed precision) | int32 | int32 |

### Constraints

1. `skip1` When it is None,`skip2` It must also be None
2. `scales` When it does not exist, K defaults to 1
3. `bias` When it exists,`expert_for_source_row` Both must exist simultaneously
4. `skip1`,`skip2` The dtype of must be the same as `expanded_permuted_rows` The output dtype must be consistent with...
5. `expanded_src_to_dst_row` The dtype should be int32
6. `expert_for_source_row` The dtype is int32, with a range of [0, E-1]
7. `drop_pad_mode` When taking 1 / 3 `expanded_permuted_rows` It must be 3D `(E, C, H)`, And `expanded_src_to_dst_row` The range of values is extended to `[-1, E*C-1]`(-1 indicates this position is discarded)

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `NUM_ROWS`(Number of tokens) | 1 ~ 524288 | cases.csv measured for 64 to 32768 |
| `K` (topk) | 1 ~ 32 | cases.csv is measured against 1 ~ 16.`scales is None` when `K=1` |
| `H` (hidden) | 1 ~ 8192 | cases.csv measured for 32 to 2048 |
| `E`(Number of experts) | 1 ~ 256 | cases.csv is measured against 8 ~ 64.`expert_for_source_row` The value must be ∈ [0, E-1] |
| `C`(Expert capacity, 3D mode) | 1 ~ 1024 | Used when drop_pad_mode = 1 / 3; cases.csv has been measured for 20 ~ 40 |
| `drop_pad_mode` | 0 ~ 3 | 0 / 2: drop_less; 1 / 3: drop_pad (Input is 3D, index includes -1); cases.csv has been measured to cover 0 / 1 / 2 / 3 |

Constraints:
- `expanded_permuted_rows` Shape and `drop_pad_mode` are linked:`drop_pad_mode ∈ {0, 2}` When it is 2D `(NUM_ROWS * K, H)`,`drop_pad_mode ∈ {1, 3}` When it is 3D `(E, C, H)`.
- `expanded_src_to_dst_row` Range of values:`drop_pad_mode ∈ {0, 2}` When ∈ [0, NUM_ROWS*K - 1];`drop_pad_mode ∈ {1, 3}` When ∈ [-1, E*C - 1] (-1 indicates this position is discarded).
- Optional tensor dependencies:`skip1 is None` when `skip2` It must also be `None`;`bias` When it exists `expert_for_source_row` Both must exist simultaneously.
- dtype consistency:`skip1`,`skip2`,`bias` The dtype of `expanded_permuted_rows` Consistency;`scales` Synchronize dtype under the main path, mixed precision path is allowed `bfloat16` + `float32` scales (see case 12);`expanded_src_to_dst_row` and `expert_for_source_row` All are int32.
- Shape relationship:`expanded_src_to_dst_row.shape == (NUM_ROWS * K,)`,`scales.shape == (NUM_ROWS, K)`,`expert_for_source_row.shape == (NUM_ROWS, K)`,`skip1.shape == skip2.shape == (NUM_ROWS, H)`,`bias.shape == (E, H)`, Output `out.shape == (NUM_ROWS, H)`.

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
from copy import deepcopy

def moe_finalize_routing(
    expanded_permuted_rows: torch.Tensor,
    expanded_src_to_dst_row: torch.Tensor,
    skip1: torch.Tensor = None,
    skip2: torch.Tensor = None,
    bias: torch.Tensor = None,
    scales: torch.Tensor = None,
    expert_for_source_row: torch.Tensor = None,
    drop_pad_mode: int = 0,
) -> torch.Tensor:
    """
    MoE Finalize Routing operator, Torch Golden reference implementation

    After MoE calculation, merge the output results of MoE and FFN

    Args:
        expanded_permuted_rows: Output of MoE and FFN, shape (NUM_ROWS * K, H) or (E, C, H)
        expanded_src_to_dst_row: Row index mapping, shape (NUM_ROWS * K)
        skip1: Shared expert 1, shape (NUM_ROWS, H)
        skip2: Shared expert 2, shape (NUM_ROWS, H)
        bias: Expert bias, shape (E, H)
        scales: Routing weights, shape (NUM_ROWS, K)
        expert_for_source_row: Expert indices, shape (NUM_ROWS, K)
        drop_pad_mode: Pattern selection, value range [0, 3]

    Returns:
        Output tensor, shape (NUM_ROWS, H)
    """
    # Determine K and num_rows
    NK = expanded_src_to_dst_row.shape[0]
    K = 1
    if scales is not None:
        K = scales.shape[1]
    num_rows = NK // K
    H = expanded_permuted_rows.shape[-1]

    # Reshape expanded_permuted_rows into 2D
    expanded_permuted_rows = expanded_permuted_rows.reshape(-1, H)

    # Initialize output: skip1 + skip2
    if (skip1 is not None) and (skip2 is not None):
        out = skip1.clone() + skip2
    elif (skip2 is not None) and (skip1 is None):
        out = skip2.clone()
    elif (skip2 is None) and (skip1 is not None):
        out = skip1.clone()
    else:
        out = torch.zeros(num_rows, H, dtype=expanded_permuted_rows.dtype, device=expanded_permuted_rows.device)

    # Core calculation loop
    for i in range(num_rows):
        for k in range(K):
            # Obtain index position based on drop_pad_mode
            if drop_pad_mode == 0 or drop_pad_mode == 1:
                # Arrange by columns
                index_pos = k * num_rows + i
            else:
                # Arrange by row (drop_pad_mode == 2 or 3)
                index_pos = i * K + k

            value = expanded_src_to_dst_row[index_pos].item()

            # Drop pad mode: If the index is -1, it indicates that the token is discarded, and the entire contribution at that position is 0 (including bias,
            # See above "Processing Flow" step 2). The discarded token does not go through the FFN of this expert, so the bias is not included.
            if value == -1:
                continue

            dst_row = expanded_permuted_rows[value, :]

            # Obtain scaling factor
            scale_val = 1.0
            if scales is not None:
                scale_val = scales[i, k]

            # Obtain expert ID and bias
            if bias is not None and expert_for_source_row is not None:
                expert_id = expert_for_source_row[i, k].item()
                out[i, :] += scale_val * (dst_row + bias[expert_id, :])
            else:
                out[i, :] += scale_val * dst_row

    return out
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# Example of drop less mode (drop_pad_mode = 0)
num_rows = 1024
topk = 8
hidden_dim = 512
expert_num = 16

expanded_permuted_rows = torch.randn(num_rows * topk, hidden_dim, dtype=torch.float16, device="npu")
skip1 = torch.randn(num_rows, hidden_dim, dtype=torch.float16, device="npu")
skip2 = torch.randn(num_rows, hidden_dim, dtype=torch.float16, device="npu")
bias = torch.randn(expert_num, hidden_dim, dtype=torch.float16, device="npu")
scales = torch.randn(num_rows, topk, dtype=torch.float16, device="npu")
expanded_src_to_dst_row = torch.randint(0, num_rows * topk, (num_rows * topk,), dtype=torch.int32, device="npu")
expert_for_source_row = torch.randint(0, expert_num, (num_rows, topk), dtype=torch.int32, device="npu")

out = cann_bench.moe_finalize_routing(
    expanded_permuted_rows,
    expanded_src_to_dst_row=expanded_src_to_dst_row,
    skip1=skip1, skip2=skip2,
    bias=bias, scales=scales,
    expert_for_source_row=expert_for_source_row,
    drop_pad_mode=0,
)

# Example of drop pad mode (drop_pad_mode = 1)
expert_capacity = 20
expanded_permuted_rows_3d = torch.randn(expert_num, expert_capacity, hidden_dim, dtype=torch.float16, device="npu")
expanded_src_to_dst_row_pad = torch.randint(-1, expert_num * expert_capacity - 1, (num_rows,), dtype=torch.int32, device="npu")

out = cann_bench.moe_finalize_routing(
    expanded_permuted_rows_3d,
    expanded_src_to_dst_row=expanded_src_to_dst_row_pad,
    skip1=skip1, skip2=skip2,
    bias=bias, scales=None,
    expert_for_source_row=expert_for_source_row,
    drop_pad_mode=1,
)
```
