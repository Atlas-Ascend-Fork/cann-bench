# Unique Operator API

## 1. Operator Overview

Remove duplicate elements from tensors.

**Main Use Cases**:
- Data deduplication and counting the number of unique values
- Extract non-duplicate elements when constructing a vocabulary or label mapping
- Extract unique key values and inverse indices from sparse representation and index compression

**Operator Characteristics**:
- Difficulty level: L3 (SortSelect)
- Single input, return a single value tensor; when enabled `return_inverse` Return the inverse index, support ND format input

## 2. Operator Definition

### Formula

$$
y = \text{unique}(x, \text{False}), \qquad (y, inverse) = \text{unique}(x, \text{True})
$$

Deduplicate the input tensor x, returning a unique value tensor y. When return_inverse = True, also return the inverse index inverse, satisfying $x = y[inverse]$.

## 3. API Specification

### Prototype

```python
# return_inverse = False (default): Return a single Tensor
cann_bench.unique(x, return_inverse=False) -> y
# return_inverse = True: Return a tuple consisting of two Tensors
cann_bench.unique(x, return_inverse=True) -> (y, inverse)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensors, supporting ND format |
| return_inverse | bool | false | Whether to return the inverse index for reconstructing the original tensor |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Determined by the number of unique values | Same as input x | Output tensor, unique value |
| inverse | Same as input x | int64 | Inverse index, satisfying x = y[inverse] (return only when return_inverse = True) |

**Return behavior**:
- `return_inverse=True`: Return `(y, inverse)` Tuple
- `return_inverse=False`: Only return `y`(Single Tensor)

### Data Types

| Input dtype | Output dtype (y) | Output dtype (inverse) |
|-----------|---------------|---------------------|
| bfloat16 | bfloat16 | int64 |
| float16 | float16 | int64 |
| float32 | float32 | int64 |
| int8 | int8 | int64 |
| int32 | int32 | int64 |
| int64 | int64 | int64 |
| uint8 | uint8 | int64 |

### Constraints

- Input supports ND format tensors, which will be flattened into a single dimension before deduplication
- Output is a unique value tensor `y` Elements are arranged in ascending numerical order, and their length equals the number of non-repeating elements in the input
- When `return_inverse=False` When, only a single Tensor is returned `y`, no return `(y, None)`, there is no second output slot.
- Output `y` dtype is the same as the input `x` Same;`inverse` The dtype is fixed as int64
- Floating-point elements are deduplicated based on numerical equality:`+0.0` and `-0.0` Combined into a single unique value,`+inf` and `-inf` are two different unique values. For bit-level requirements of floating-point output, see section 4. The input for this task does not contain NaN.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `rank`(Number of input dimensions) | 1 ~ 8 | Flattened into a one-dimensional array before deduplication; cases.csv measured as 1 ~ 5 |
| `numel`(Total number of elements) | 1 ~ 2^30 | Measured values of cases.csv are ~917K ~ 256M. |
| `return_inverse` | {true, false} | cases.csv Bidirectional Coverage |

Constraints (§ 3 Rules and Structural Invariants, avoiding repetition with previous content):
- Shape relationship: Output `y` Always 1D (regardless of `x.rank`), length `len(y) <= numel(x)`;`return_inverse=True` when `inverse.shape == x.shape`Each input position corresponds to a unique value index.
- Reconstructed invariant:`return_inverse=True` Strictly exist at `x == y[inverse]`(Shape and element values are the same); flattened representation is `x.flatten() == y[inverse.flatten()]`.
- Index Domain:`inverse` Elements ∈ [0, len(y) - 1], each `[0, len(y))` contains at least one occurrence of ID (surjection).

## 4. Accuracy Requirements

Use**Bit-exact.**Verification of standards: For each output tensor, it is required that the output of NPU is consistent with the Golden reference output. **Element-wise bit-exact equality**.

### Judgment method

| Output | dtype | Judgment conditions |
|---|---|---|
| `y` (Integer) | int8 / int32 / int64 / uint8 | `torch.equal(actual, golden) == True`(Integer dtype has naturally unique byte lengths) |
| `y` (Floating point) | bfloat16 / float16 / float32 | `torch.equal(actual.view(int_dtype), golden.view(int_dtype)) == True`, where `int_dtype` corresponds to the floating point width (fp16 / bf16 → int16, fp32 → int32), with strict distinction between `±0.0`,`±inf` and NaN payload |
| `inverse` | int64 | `torch.equal(actual, golden) == True` |

Implementation mechanism:`proto.yaml` Set all dtype thresholds to `0`, triggering the `src/kernel_eval/utils/precision.py` bit-exact branch (Integer path) `torch.equal`Floating-point path `.view(int_dtype)` After `torch.equal`).

### Reasons for selection

- `y` All elements come directly from `x`(Without any arithmetic operations), bit-exact comparison has a well-defined definition;
- `inverse` As discrete integer indices, they are naturally suitable for bitwise comparison;
- The input space is discrete (the bit pattern of floating-point dtype is finite, while integer dtype is completely discrete), so there is no source of floating-point cumulative errors.

### Prerequisites for bit-exact

- **Shape consistency**: NPU and Golden must have the same length. `y`(That is, they should produce the same deduplication count for the same input); otherwise, the comparison will be directly deemed failed;
- **Sorting convention**: Both parties output in ascending numerical order. `y`; The implementation of NPU must follow `torch.unique` sorting semantics;
- **Special value handling**: Cases only cover ±inf (excluding NaN). ±inf are located at the beginning and end of the ascending order respectively. `y` in ascending order.

### Byte-level strictness

`torch.unique` Deduplication is performed based on numerical equality between IEEE and 754, but which sign is retained`+0.0` or `-0.0`is determined by the implementation.
This operator requires NPU and Golden to have the same sign selection—to prevent being missed by the "numerical equality" path due to differences in sign selection,
the bit-exact judgment passes `src/kernel_eval/utils/precision.py` Floating-point `threshold == 0` at the byte level
Branch implementation: Perform bitwise comparison on fp16 / bf16 / fp32 `out.view(int_dtype) == golden.view(int_dtype)`
(The harness has already handled dtype conversion in the round-trip from Golden fp64 to the target dtype).
Therefore, the following scenarios will all be explicitly failed:

- `+0.0` and `-0.0` Sign divergence of (`0x00000000` vs `0x80000000` etc.);
- `+inf` and `-inf` Sign divergence;
- Payload difference of NaN (although this benchmark does not introduce NaN, the path is still strictly byte-based).


## 5. Standard Golden Code

```python
import torch
from typing import Tuple, Union

"""
PyTorch golden reference implementation of Unique.

Removing duplicate elements from the tensor
Formula (return_inverse = True): y, inverse = unique (x, True)
"""
def unique(
    x: torch.Tensor,
    return_inverse: bool = False
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Removing duplicate elements from the tensor

    Formula (return_inverse = True): y, inverse = unique (x, True)

    Args:
        x: Input tensor
        return_inverse: Whether to return inverse indices for reconstructing the original tensor

    Returns:
        return_inverse = True: unique values for (y, inverse) + inverse indices
        return_inverse = False: y is only unique values
    """

    return torch.unique(x, return_inverse=return_inverse)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.tensor([1, 2, 3, 2, 1, 4, 3], dtype=torch.int32, device="npu")
y, inverse = cann_bench.unique(x, True)  # y=[1,2,3,4], inverse=[0,1,2,1,0,3,2]

x = torch.randn(1024, 1024, dtype=torch.float16, device="npu")
y = cann_bench.unique(x, False)  # Only returns a unique value
```
