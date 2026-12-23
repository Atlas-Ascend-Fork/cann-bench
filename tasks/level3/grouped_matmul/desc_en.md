# GroupedMatmul Operator API

## 1. Operator Overview

Group matrix multiplication operator. Activation `x` Along `M` axis merged into a single tensor `[M, K]`; Weight `weight` Stacked according to expert dimension `[E, K, N]`(Or) `[E, N, K]`); through `group_list`(cumsum semantics) The boundaries of each group of tokens on the `M` axis.

**Main Use Cases**:
- In the MoE (Mixture of Experts) model, the parallel matrix operations of multiple experts.
- Grouped linear transformations in multi-head attention
- Batch processing of matrix multiplications with the same K, N dimensions, and divided into multiple groups.

**Operator Characteristics**:
- Difficulty level: L3 (Contraction)
- Input / Output containers and `level4/grouped_matmul_swiglu_quant` Alignment:`x` Single tensor + `weight` Stacked + `group_list` Grouped
- All groups together `K` and `N` Consistent on the expert dimension, only `M` Each group can be different

## 2. Operator Definition

### Formula

$$
\begin{aligned}
&\text{For each expert } g \in [0, E),\ \text{use } group\_list\ (\text{cumsum}) \text{ to select the token rows } rows_g \text{ for that expert}: \\
&y[rows_g] = x[rows_g] \cdot weight[g] \ (+\ bias[g])
\end{aligned}
$$

where:
- `x` shape is `[M, K]`, all groups along `M` axis merging
- `weight` shape is `[E, K, N]` (`transpose_weight=false`)or `[E, N, K]` (`transpose_weight=true`)
- `bias` shape is `[E, N]`(Optional)
- `group_list` Length `E`, cumsum semantics, the last value equals `M`
- `y` shape is `[M, N]`

### group_list semantics

`group_list = [c_0, c_1, ..., c_{E-1}]`The first g+ 1 experts have accumulated receipts. `c_g` tokens. The row range for each group is `[c_{g-1}, c_g)`(Agreed) `c_{-1} = 0`). Allowed `c_g == c_{g-1}`indicates that the expert is an empty group (skips calculation).

## 3. API Specification

### Prototype

```python
cann_bench.grouped_matmul(
    Tensor x,
    Tensor weight,
    Tensor? bias,
    int[] group_list,
    int split_item = 0,
    bool transpose_weight = False,
) -> Tensor[] y
```

### Input Parameters

| Parameter | Type | Shape | Description |
|------|------|-------|------|
| x | Tensor | `[M, K]` | Activation matrix, along all groups `M` Merge |
| weight | Tensor | `[E, K, N]` or `[E, N, K]` | Expert weights, stacked by expert dimension |
| bias | Tensor? (Optional) | `[E, N]` | Bias |
| group_list | List[int] | Length `E` | Cumulative token count (cumsum), final value equals `M` |
| split_item | int | — | Output segmentation mode (see below) |
| transpose_weight | bool | — | Whether to transpose weights |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Tensor[] | Same as x | When split_item = 0 / 1, length E (for each group) `[m_i, N]`When split_item = 2 / 3, length 1`[M, N]`) |

### Data Types

| Input (x) dtype | Input (weight) dtype | Input (bias) dtype | Output (y) dtype |
|---------------|-------------------|-----------------|---------------|
| float16 | float16 | float16 | float16 |
| bfloat16 | bfloat16 | bfloat16 | bfloat16 |
| float32 | float32 | float32 | float32 |

### Value of split_item

| split_item | Output format | Description |
|------------|---------|------|
| 0 / 1 | `Tensor[]` Length E | By `group_list` Switch back to each group `y` Return a list of single elements `[m_i, N]`; Return length 0 for empty groups `[0, N]` Tensor |
| 2 / 3 | `Tensor[]` Length 1 | Return concatenated along axis M `[M, N]` Single-element list |

### Constraints

- **K-consistency**:`x.shape[1]` Must be equal to `weight` Middle K dimension`weight.shape[1]` or `weight.shape[2]`Determined by `transpose_weight` )
- **N Consistency**: All experts share the same `N`
- **group_list**: The length is equal to `E`, strictly non-decreasing, the last value is equal to `M`
- **Empty group**: Allowed `group_list[i] == group_list[i-1]`, corresponding to expert `i` Not involved in calculations
- **transpose_weight**:
  - False: Weight shape `[E, K, N]`, each piece `weight[g]` Directly involved in matmul
  - True: Weight shape `[E, N, K]`, each piece `weight[g]` Requires transposing the last two dimensions before participating in matmul
- **Dimension constraints**: The size of each dimension should be less than the maximum value of int32 after being aligned to the 32 byte boundary.
- Numerical paths are free: Any internal calculation paths and accuracy can be used (including HF32 and multi-stage splitting/compensation algorithms, etc.), as long as the output meets the "accuracy requirements" of this document; accuracy gate is the only criterion, not limited to the same calculation path as golden.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `E`(Expert / Number of groups) | 1 ~ 128 | cases.csv measured 1 ~ 8; equals `weight.shape[0]` and `group_list` Length |
| `M`(Total tokens / Number of rows) | 1 ~ 16384 | cases.csv measured 64 ~ 7001 (including non-2 odd powers of 1009 / 1023 / 1031 / 2047 / 7001); equals `group_list[-1]` |
| `K`(Dimension of contraction) | 1 ~ 8192 | cases.csv measured 32 ~ 1040 (including non-2 odd powers of 127 / 511, non-2 power 1023 / 1040) |
| `N`(Output dimension) | 1 ~ 8192 | cases.csv measured 32 ~ 2048 (including non-2 odd powers of 255 / 1023, non-2 power 1056) |
| `m_i`(Number of tokens per group) | 0 ~ `M` | cases.csv measured 0 ~ 1751; allowed `m_i = 0` Represents an empty group (case_7 contains idx= 2, 5 two empty groups) |
| `group_list` | Length `E`Monotonic and non-decreasing, final value = `M` | Cumsum semantics; adjacent equal values represent an empty group; element type int64 |
| `split_item` | {0, 1, 2, 3} | cases.csv was measured against 0 / 2 / 3; 0 / 1 → `Tensor[]` Length `E`, 2/3 → `Tensor[]` Length of 1 (`[M, N]`) |
| `transpose_weight` | {false, true} | cases.csv was measured to cover all cases; false → weight `[E, K, N]`, true → weight `[E, N, K]` Last two dimensions need to be transposed |
| `bias` | Optional (None or `[E, N]`) | cases.csv measured to cover both with bias / without bias; provide dtype consistent with x or fp32 |

Constraints:
- `x.shape[1] == K`, And `weight` Corresponding dimensions in the middle (`weight.shape[1]` If tw=false, otherwise `weight.shape[2]`) must equal `K`
- `weight.shape[0] == E`All experts share the same `N`
- `group_list[-1] == M`,`group_list[i] >= group_list[i-1]`
- The size of each dimension should be less than the maximum value of int32 after aligning to 32 bytes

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
from typing import List, Optional

"""
PyTorch golden reference implementation of GroupedMatmul.

Grouped matrix multiplication: concatenate x along the M axis and stack weights along the expert dimension.
Formula: For each expert g in [0, E), use the cumulative group_list to select its token rows rows_g:
        y[rows_g] = x[rows_g] @ weight[g] (+ bias[g])
"""


def grouped_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    group_list=None,
    split_item: int = 0,
    transpose_weight: bool = False,
) -> List[torch.Tensor]:
    M, K = x.shape
    E = weight.shape[0]
    if transpose_weight:
        N = weight.shape[1]
    else:
        N = weight.shape[2]

    if isinstance(group_list, torch.Tensor):
        ends = group_list.to(torch.int64).tolist()
    else:
        ends = list(group_list)
    starts = [0] + ends[:-1]

    y = torch.zeros((M, N), dtype=x.dtype, device=x.device)
    x_f = x.float()
    for g in range(E):
        s, e = starts[g], ends[g]
        if s == e:
            continue
        w_g = weight[g].float()
        if transpose_weight:
            mm = torch.matmul(x_f[s:e], w_g.transpose(-2, -1))
        else:
            mm = torch.matmul(x_f[s:e], w_g)
        if bias is not None:
            mm = mm + bias[g].float().unsqueeze(0)
        y[s:e] = mm.to(x.dtype)

    if split_item in (0, 1):
        return [y[starts[g]:ends[g]] for g in range(E)]
    return [y]
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

M, K, N, E = 128, 256, 512, 4

x = torch.randn(M, K, dtype=torch.float16, device="npu")
weight = torch.randn(E, K, N, dtype=torch.float16, device="npu")
bias = torch.randn(E, N, dtype=torch.float16, device="npu")
group_list = [32, 64, 96, 128]   # Cumsum semantics, last value = M

# split_item = 2: Output Tensor[] length 1, [M, N]
y_list = cann_bench.grouped_matmul(x, weight, bias, group_list, split_item=2, transpose_weight=False)
# y_list = [Tensor[128,512]]
y = y_list[0]  # Take a single tensor

# split_item = 0: Output Tensor[] length E
y_list = cann_bench.grouped_matmul(x, weight, bias, group_list, split_item=0, transpose_weight=False)
# y_list = [Tensor[32,512], Tensor[32,512], Tensor[32,512], Tensor[32,512]]

# transpose_weight = True: Weight shape [E, N, K], needs to be transposed before matmul
weight_t = torch.randn(E, N, K, dtype=torch.float16, device="npu")
y_list = cann_bench.grouped_matmul(x, weight_t, bias, group_list, split_item=2, transpose_weight=True)
```
