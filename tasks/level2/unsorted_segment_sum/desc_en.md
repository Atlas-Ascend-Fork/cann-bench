# UnsortedSegmentSum Operator API

## 1. Operator Overview

Summation of data along the segment specified by segment_ids

**Main Use Cases**:
- Aggregation of node features in graph neural networks (summation by neighborhood segments)
- Voxel aggregation in point cloud processing
- Group summation and pooling of sparse features
- Accumulation of embedding table gradients according to ID

**Operator Characteristics**:
- Difficulty level: L2 (ScatterUpdate)
- Dual input, single output; grouping elements in data by segment according to segment_ids for summation

## 2. Operator Definition

### Formula

$$
y[i] = \sum_{j: \text{segment\_ids}[j] = i} \text{data}[j]
$$

For each segment $i \in [0, \text{num\_segments})$, equal to all segment_ids $i$ in the 0 dimension. If a segment has no corresponding elements, the output is zero.

## 3. API Specification

### Prototype

```python
cann_bench.unsorted_segment_sum(Tensor data, Tensor segment_ids, int num_segments) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| data | Tensor | Required | Input data tensor |
| segment_ids | Tensor | Required | Tensor of segment ID, values within [0, num_segments) |
| num_segments | int | Required | Number of segments |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | (num_segments, *data.shape[1:]) | Same as data | Output tensor, result of segment summation |

### Data Types

| data dtype | segment_ids dtype | Output dtype |
|-----------|------------------|-----------|
| float16 | int32 / int64 | float16 |
| bfloat16 | int32 / int64 | bfloat16 |
| float32 | int32 / int64 | float32 |
| int32 | int32 / int64 | int32 |
| int64 | int32 / int64 | int64 |

### Constraints

- segment_ids must be a 1D tensor, with length equal to the 0 dimension of data, that is `segment_ids.shape == (data.shape[0],)`
- The values in segment_ids must be within `[0, num_segments)` The output dtype must be consistent with...
- The dtype of segment_ids must be int32 or int64
- The size of the 0 dimension of the output is num_segments, and the remaining dimensions are consistent with the last dimension of data:`y.shape == (num_segments, *data.shape[1:])`
- Output dtype is consistent with data
- If a segment ID does not appear in segment_ids, the corresponding output segment is set to zero
- num_segments must be a positive integer.**The scoring case ensures that num_segments ≥ 2.**When num_segments = 1, segment_ids must be entirely 0; such degenerate forms do not count and can be statically skipped without reading IDs. This degenerate state does not enter scoring.
- Special value behavior (consistent with golden): NaN /±Inf participates in the inner segment's fp32 summation and is propagated according to IEEE (summation of +Inf and −Inf results in NaN); comparisons are made according to NaN == NaN, with Inf matching signs.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `data.rank` | 1 ~ 8 | cases.csv measured for 1 to 5 |
| `data.shape[0]`(Length of segment axis, N) | 1 ~ 4194304 | cases.csv measured against 2 to 2097152; constraints apply. `segment_ids.shape[0] == data.shape[0]` |
| `data.shape[1:]`(Each last dimension) | 1 ~ 16384 | cases.csv measured for 7 to 8193 |
| `segment_ids.rank` | 1 | Fixed as 1D, with length equal to `data.shape[0]` |
| `segment_ids.shape[0]` | 1 ~ 4194304 | cases.csv is measured against 2 to 2097152; it is equal to `data.shape[0]` equal |
| `num_segments` (attr) | 1 ~ 32768 | cases.csv measured against 1 to 16384; constraints apply. `segment_ids ∈ [0, num_segments)` |

Constraints:
- Shape relationship:`segment_ids.shape == (data.shape[0],)`(Must be 1D and have the same length as the 0th dimension of data);`y.shape == (num_segments, *data.shape[1:])`.
- dtype relationship:`y.dtype == data.dtype`(The output follows the data dtype);`segment_ids.dtype ∈ {int32, int64}`Decoupled from the data dtype.
- Value constraints:`segment_ids` Each element in `v` must satisfy `0 ≤ v < num_segments`The behavior of out-of-bounds elements is undefined.
- Sparse segments: Segments not appearing in `segment_ids` The segment ID in the middle corresponds to an output with all zeros.
- Attribute constraints:`num_segments` Must be a positive integer.
- Numerical precision: For floating-point dtype, fp32 is used internally to reduce cumulative errors (see § 5 golden code); NaN/Inf may propagate to the output NaN/Inf after summation.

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

"""
PyTorch golden reference implementation of UnsortedSegmentSum.

Summarize data along the segment specified by segment_ids
Formula: y[i] = sum(data[j]) where segment_ids[j] == i
"""
def unsorted_segment_sum(
    data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int
) -> torch.Tensor:
    """
    Summarize data along the segment specified by segment_ids

    Formula: y[i] = sum(data[j]) where segment_ids[j] == i

    For inputs of FP16 / BF16, use FP32 for internal accumulation to ensure accuracy,
    Other types remain unchanged

    Args:
        data: Input data tensor
        segment_ids: ID tensor for segments
        num_segments: Number of segments

    Returns:
        Output tensor, segment sum result
    """

    output_shape = (num_segments,) + data.shape[1:]

    # Inputs of FP16/BF16 are upscaled to FP32 for accumulation to ensure precision.
    if data.dtype in (torch.float16, torch.bfloat16):
        y_fp32 = torch.zeros(output_shape, dtype=torch.float32, device=data.device)
        data_fp32 = data.to(torch.float32)
        y_fp32.index_add_(0, segment_ids, data_fp32)
        y = y_fp32.to(data.dtype)
    else:
        y = torch.zeros(output_shape, dtype=data.dtype, device=data.device)
        y.index_add_(0, segment_ids, data)

    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

data = torch.randn(1048576, dtype=torch.float16, device="npu")
segment_ids = torch.randint(0, 1024, (1048576,), dtype=torch.int32, device="npu")
y = cann_bench.unsorted_segment_sum(data, segment_ids, num_segments=1024)

# 2D data is summed by segment.
data = torch.randn(1024, 1024, dtype=torch.float32, device="npu")
segment_ids = torch.randint(0, 256, (1024,), dtype=torch.int32, device="npu")
y = cann_bench.unsorted_segment_sum(data, segment_ids, num_segments=256)

# int32 data type
data = torch.randint(-1000, 1000, (2048, 512), dtype=torch.int32, device="npu")
segment_ids = torch.randint(0, 512, (2048,), dtype=torch.int32, device="npu")
y = cann_bench.unsorted_segment_sum(data, segment_ids, num_segments=512)
```
