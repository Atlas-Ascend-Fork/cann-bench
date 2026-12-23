# AscendAntiQuantV2

## 1. Operator Overview

AscendAntiQuantV2 is**Quantization**A type of operator, difficulty level **L2**.It depends on the input `scale` and optionally `offset` according to the input `x` It outputs a floating-point tensor. `y`Typical application scenarios include:

- Restore the weights or activation values of LLM from the low-bit quantization format (INT8, INT4, FP8, etc.) to FP16/BF16 for calculation;
- Undquantize and restore the quantized model during the inference deployment phase.

Operator Characteristics:

- Supported `x` For INT8, INT4 (packaged in INT32), HIFLOAT8, FLOAT8_E4M3, and FLOAT8_E5M2;
- `scale` and `offset` For floating-point tensors, support per-channel or per-tensor;
- Through `dst_type` Choose to output FLOAT16 or BFLOAT16;
- Through `sqrt_mode` Control whether the scale is squared, but currently `torch_npu.npu_anti_quant` The Python API does not expose this parameter, so it is only tested in the cann-bench case; `sqrt_mode=False`.
- Supported hardware: Ascend 950PR/950DT

## 2. Operator Definition

Set the input as `x`, scale is `s`, offset is `o`(can be empty), output as `y`,`dst_type` Specify the output floating-point type.

- `sqrt_mode=False` And `offset=None`:

  ```text
  y = cast_to_dst_type(x * s)
  ```

- `sqrt_mode=False` And `offset != None`:

  ```text
  y = cast_to_dst_type((x + o) * s)
  ```

- `sqrt_mode=True` And `offset=None`:

  ```text
  y = cast_to_dst_type(x * s * s)
  ```

- `sqrt_mode=True` And `offset != None`:

  ```text
  y = cast_to_dst_type((x + o) * s * s)
  ```

where `cast_to_dst_type(...)` Indicates by `dst_type` Truncated to FLOAT16`dst_type=1`) or BFLOAT16 (`dst_type=27`).

## 3. API Specification

### Prototype

```text
ascend_anti_quant_v2(Tensor x, Tensor scale, Tensor? offset=None, int dst_type=1, bool sqrt_mode=False) -> Tensor y
```

### Input Parameters

| Parameter | Input/Output/Attributes | Description | Data Types |
|--------|----------------|------|----------|
| x | Input | Input to be undquantized; does not support empty tensors; the last axis must be even when INT4 | INT4, INT8, HIFLOAT8, FLOAT8_E4M3, FLOAT8_E5M2 |
| scale | Input | Undquantized scale; the number of dimensions must be the same as x or the dimensions of 1; at most one non-1 dimension located on the -1/-2 axis | FLOAT32, BFLOAT16 |
| offset | Optional inputs | Undquantized offset; the data type and shape must be consistent with the scale | FLOAT32, BFLOAT16 |
| dst_type | Attributes | Output data type, 1 = FLOAT16, 27 = BFLOAT16 | INT64 |
| sqrt_mode | Attributes | Whether the scale is squared; the current torch_npu Python API does not expose this parameter | BOOL |
| y | Output | Undquantized result, shape consistent with x | FLOAT16, BFLOAT16 |

## 4. Supported Scope

- **Supported dimensions**:`x` Support dimensions from 1 to 8;`y` and `x` Same shape.
- **Scale/offset broadcasting**:
  - `scale` The number of dimensions is `x` the same, or it is a 1 dimension;
  - There is at most one non-1 dimension, and it must be located `x` of `-1` or `-2` on the axis;
  - `offset` The data type and shape must be consistent with `scale` Maintain consistency.
- **Packaging constraints for INT4**:
  - `x` When it is INT32, it is considered to be packaged as INT4. Every 8 or int4 values are packaged in one int32;
  - Conceptually, the last axis size of INT4 must be a multiple of 8. The corresponding last axis size for INT32 is the original last axis divided by 8;
  - One-dimensional `scale` The length must be `x` The size of the concept last axis is 8 times (that is, INT32 times the size of the last axis is 8 times).
- **Value of dst_type**: Only supported `1`(FLOAT16) and `27` (BFLOAT16).
- **Value of sqrt_mode**: Theoretically supported `true` / `false`, but currently `torch_npu.npu_anti_quant` this parameter is not exposed. All evaluation cases are constructed according to `false` Construction.
- **Actual cases cover**:
  - INT8 input: case 1 - 10, 15 - 20, covering 2D/3D/4D/5D, per-channel/per-tensor, with/without offset, FLOAT16/BFLOAT16 output;
  - INT4 packaged input: case 11 - 14, covering 2D/3D/4D, per-channel, with/without offset, FLOAT16/BFLOAT16 output;
  - Boundary cases: case 9/10/19 covers small batch/single element/pre-dimensional broadcasting, case 20 covers zero input.

## Implementation of 5.Gold

`golden.py` Middle `ascend_anti_quant_v2()` The reference logic for CPU is as follows:

1. If `x.dtype == torch.int32`, call `_unpack_int4()` Package INT32 and unpack it into INT8 (Each int32 contains 8 int4, parsed with the lowest nibble first).
2. Divide `x` and `scale` Upgrade to FP32 for calculation; if provided, `offset`First execute `x + offset`.
3. Calculation `res = x * scale`; If `sqrt_mode=True`Multiply it again `scale`.
4. By `dst_type` Convert the result to `torch.float16` or `torch.bfloat16` and return.

`get_input()` Yes `kernel_eval` The framework calls a preprocessing hook after generating the input, used for:

- Converting the conceptual INT4 input (generated as int32) through `_pack_int4()` Package into INT32 format as expected by NPU;
- Divide `scale` Take the absolute value and clamp it to the minimum `0.001`Ensure the numerical values are valid.
