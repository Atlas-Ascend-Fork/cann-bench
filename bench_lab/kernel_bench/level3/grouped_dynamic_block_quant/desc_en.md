# GroupedDynamicBlockQuant

## Operator Overview

`GroupedDynamicBlockQuant` Designed for large model weight/activation quantization scenarios**Grouped dynamic block quantization**Operator. It divides the data into several groups based on `group_list` On the input M-axis (the second-to-last dimension), divide the data into several groups. Within each group, further... `row_block_size × col_block_size` It is divided into several blocks. For each block, the maximum absolute value is calculated, and the scale is derived. Finally, the input is scaled to the range of FP8 / HiFP8 according to the scale, and then cast to the target low-bit type.

- Difficulty level: L3
- Category: Quantization
- Typical applications: FP8 W8A8/W8A16 quantization, KV Cache quantization
- Supported hardware: Ascend 950PR/950DT

## Operator Definition

Given input `x`The grouping is determined by: `group_list` Decision:

```text
*The range of the row for group i is: [group_list[i-1], group_list[i]), where group_list[-1] is defined as 0.*
```

For each block:

```text
input_max = max(|x[block_rows, block_cols]|)
scale = min(input_max / FP_MAX, 1 / min_scale)
y = cast(input / scale)
```

where `FP_MAX` Depends on `dst_type`:

- `dst_type = 35 (FLOAT8_E5M2)`: FP_MAX = (2 - 2^-2) * 2^15
- `dst_type = 36 (FLOAT8_E4M3FN)`: FP_MAX = (2 - 2^-2) * 2^8
- `dst_type = 34 (HIFLOAT8)`: FP_MAX = 2^15

`cast` This indicates quantizing the FP32 value to the target low-bit type, following IEEE-like rules and performing saturation processing.

## API Specification

### Function prototype

```python
grouped_dynamic_block_quant(
    x: torch.Tensor,
    group_list: torch.Tensor,
    min_scale: float = 0.0,
    round_mode: str = "rint",
    dst_type: int = 35,
    row_block_size: int = 1,
    col_block_size: int = 128,
    group_list_type: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]
```

### Input Parameters

| Parameter | Type | Description |
|--------|------|------|
| x | float16 / bfloat16 | Input to be quantized, shape is `[M, N]` or `[B, M, N]` |
| group_list | int32 | 1D non-decreasing array, with the last element equal to `x.shape[-2]` |
| min_scale | float | The minimum scale value, greater than or equal to 0; no upper limit clipping when 0 |
| round_mode | str | FP8 only supports `"rint"`HIFLOAT8 is supported. `"round"` / `"hybrid"` |
| dst_type | int | 34=HIFLOAT8, 35=FLOAT8_E5M2, 36=FLOAT8_E4M3FN |
| row_block_size | int | M-axis block size: 1/128/256/512 |
| col_block_size | int | N-axis block size: 64 / 128 / 192 / 256 |
| group_list_type | int | Currently, only 0 is supported (cumsum). |

### Output parameters

| Parameter | Type | Description |
|--------|------|------|
| y | See dst_type for details. | Quantized output, shape: `x` same |
| scale | float32 | Scale of each block, shape: `[M//row_block_size + groupNum, ceil(N/col_block_size)]`(2D) or `[B, M//row_block_size + groupNum, ceil(N/col_block_size)]` (3D) |

## Supported Scope

- Dimension: Only 2D and 3D inputs are supported.
- x data type: FLOAT16, BFLOAT16
- group_list data type: INT32
- y data type: HIFLOAT8, FLOAT8_E4M3FN, FLOAT8_E5M2
- Scale data type: FLOAT32
- Requirements for group_list: Non-decreasing, last element equal to M, all elements greater than or equal to 0
- row_block_size/col_block_size only support the enumerated values listed in the documentation.

## Golden implementation

`golden.py` Reference implementation for CPU:

1. Convert input to float32, replace inf/nan with 0 (in actual implementation, inf/nan are retained and restored after scale calculation).
2. By `group_list` Grouping, with each group aligned by zero padding. `row_block_size / col_block_size` Calculate for each block individually.
3. Derive the result. `max(abs(x))`Derivation: `scale = min(max / FP_MAX, 1 / min_scale)`.
4. Expand the scale back to the original x shape, calculate. `x / scale`.
5. Saturate the result to the maximum finite value of the target type, and return the float32 tensor (the framework will automatically truncate to the target type during accuracy comparison).

## Evaluation Instructions

- There are 20 cases in total, covering scenarios such as 2D/3D, alignment/non-alignment, single/group, different block sizes, and min_scale boundaries.
- The current baseline cases focus on: `FLOAT8_E5M2` and `FLOAT8_E4M3FN`;`HIFLOAT8` Support has been declared in proto.yaml, but due to the current cann-bench accuracy threshold/type comparison infrastructure, baseline cases are not covered.
- Performance baseline passed. `test_baseline_perf.py` Collected on NPU.
