# DynamicMxQuant Operator API

## 1. Operator Overview

Perform Microscaling (MX) dynamic quantization on the input tensor. On the given axis, group by block size, calculate the quantization scale mxscale for each group (E8M0), then divide each group of elements by mxscale and convert to the target low-precision type (FP4 / FP8). Output the quantization result y and the corresponding quantization scale.

**Main Use Cases**:
- LLM Weight/activation quantization compression during inference (FP4 / FP8 low-precision deployment)
- MX format quantization training (compatible with OCP Microscaling standard)
- Large model KV Cache compression storage
- Dynamic quantization preprocessing in mixed-precision inference

**Operator Characteristics**:
- Difficulty level: L4 (Quantization)
- 1 inputs, 2 outputs, 4 attribute parameters
- Supports ND format input, with dimensions ranging from 1 to 7
- Only standard OCP MX quantization algorithms are supported (shared_exp = floor(log2(amax)) - emax), 4 target quantization formats, and 3 rounding modes.
- Group quantization: Divide the specified axis into several blocks based on the block size, and calculate the scale for each block independently.
- Supported hardware: Ascend 950PR/950DT

## 2. Operator Definition

### Formula

Only standard OCP MX algorithms are supported. Group the input x along the axis dimension into k elements per group. $k = \text{blocksize}$ Based on the corresponding position... $\{V_i\}_{i=1}^{k}$ Dynamic quantization to $\{mxscale, \{P_i\}_{i=1}^{k}\}$, k = blocksize:

$$
shared\_exp = floor(log_2(max_i(|V_i|))) - emax \\
mxscale = 2^{shared\_exp}\\
P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space blocksize\\
$$

- Quantized $P_{i}$ According to the corresponding $V_{i}$ The position components form the output yOut, and the mxscale is grouped according to the corresponding axis dimension to form the output mxscaleOut.
- emax: The exponent bit of the maximum regular number for the corresponding data type.
- All-zero blocks $shared\_exp = -\infty$(mxscale encoded as 0x00); When shared_exp exceeds the range of E8M0: Set values greater than 127 to NaN, and truncate values less than -127 to -127.
- Only this standard algorithm is supported; other scale calculation methods are not provided.

emax comparison:

|   DataType    | emax |
| :-----------: | :--: |
|  FLOAT4_E2M1  |  2   |
|  FLOAT4_E1M2  |  0   |
| FLOAT8_E4M3FN |  8   |
|  FLOAT8_E5M2  |  15  |

### Explanation of the rounding mode.

- **rint**: Banker's rounding (tie to even), 0.5 takes even numbers
- **round**Standard rounding (tie away from zero)
- **floor**Round down to negative infinity

Note: When dstType is FP8 (35 / 36), only the "rint" mode is supported. When dstType is FP4 (40 / 41), all three modes: "rint", "floor", and "round" are supported.

## 3. API Specification

### Prototype

```python
cann_bench.dynamic_mx_quant(Tensor x, int axis=-1, str round_mode="rint", int dst_type=40, int blocksize=32) -> (Tensor y, Tensor mxscale)
```

### Input Parameters

| Parameter | Input/Output | Description | Usage Instructions | Data Types | Data format | Dimension (shape) | Discontinuous Tensor |
|--------|----------|------|---------|---------|---------|------------|-------------|
| x | Input | The input tensor to be quantized. | When the target type is FP4, the last dimension must be even. Empty tensors are not supported. | FLOAT16, BFLOAT16 | ND | 1-7 | Supported |
| axis | Input | The axis where quantization occurs | Value range of [-D, D-1], where D is the dimension of x | INT64 | - | - | - |
| round_mode | Input | Rounding mode | FP4 supports {"rint","floor","round"}; FP8 only supports {"rint"} | STRING | - | - | - |
| dst_type | Input | Target quantization data type | {35:FP8_E5M2, 36:FP8_E4M3FN, 40:FP4_E2M1, 41:FP4_E1M2} | INT64 | - | - | - |
| blocksize | Input | Number of elements per group of quantization | Multiples of 32, cannot be 0, and must not exceed 1024 | INT64 | - | - | - |

### Output

| Parameter | Input/Output | Description | Usage Instructions | Data Types | Data format | Dimension (shape) | Discontinuous Tensor |
|--------|----------|------|---------|---------|---------|------------|-------------|
| y (yOut) | Output | Quantization result | The shape is consistent with the input x (when FP4, the last dimension is halved, and two elements are packaged into one uint8) | FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2 | ND | 1-7 | Supported |
| mxscale (mxscaleOut) | Output | The quantization scale corresponding to each group | rank = rank(x), see shape rules for details | FLOAT8_E8M0 (uint8) | ND | 1-7 | Supported |

### mxscale output shape rules

- `rank(mxscaleOut) = rank(x)`
- `axis_norm = axis if axis >= 0 else axis + rank(x)`
- `mxscaleOut.shape[axis_norm] = ceil(x.shape[axis_norm] / blocksize)`
- Other dimensions consistent with input x
- The scale of the b-th block is directly stored in the subscript b of the quantization axis dimension; no even padding, no introduction of trailing dimensions 2, no interleaving processing

### Data Types

| x dtype | y dtype | mxscale dtype |
|---------|---------|---------------|
| float16 | FP4_E2M1 / FP4_E1M2 / FP8_E4M3FN / FP8_E5M2 | FP8_E8M0 (uint8) |
| bfloat16 | FP4_E2M1 / FP4_E1M2 / FP8_E4M3FN / FP8_E5M2 | FP8_E8M0 (uint8) |

### Constraints

- Only standard OCP and MX quantization algorithms are supported. Other scale calculation methods are not supported.
- `blocksize` Must be a multiple of 32, maximum 1024, cannot be 0
- When the axis dimension is not an integer multiple of the blocksize, the insufficient part at the end of the block is padded with 0 (if the axis dimension is insufficient, it is also padded with 0)
- FP8 target type only supports `round_mode="rint"`
- When outputting FP4, the last dimension must be even
- Deterministic computation: aclnnDynamicMxQuantV2 is implemented with deterministic default

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `rank(x)`(Number of input dimensions) | 1 ~ 7 | NPU and API are mandatory requirements; cases.yaml is measured in 2 to 5 dimensions. |
| Dimensions and their sizes `dim_i` | 1 ~ 65536 | The minimum and maximum 2 measured for cases.yaml are 16384. |
| Total number of elements in the tensor. | 1 ~ 2^30 | The maximum value measured for cases.yaml is approximately 16M (16 × 64 × 16384). |
| Size of the quantization axis dimension | 1 ~ 65536 | Insufficient blocks are padded with 0; cases.yaml measured for 64 ~ 16384 |
| blocksize | 32, 64, 128, 256, 512, 1024 | Multiple of 32, cannot be 0 |
| axis | [-rank, rank-1] | Negative values are automatically normalized; cases.yaml measured for -1, 0, 1, 2, 3 |
| dst_type | 35, 36, 40, 41 | 35=FP8_E5M2, 36=FP8_E4M3FN, 40=FP4_E2M1, 41=FP4_E1M2 |
| Input dtype | float16 / bfloat16 | NPU API does not support float32 |
| The last dimension of FP4. | Even | When dst_type = 40 / 41, the last dimension must be even. |

## 4. Accuracy Requirements

The output of this operator is in the form of uint8 bytes in a low-precision quantization format.**Exact byte-level matching is used.**for validation.

**Verification method.**:
- Both the golden and NPU outputs are converted to uint8 byte representation.
- y output: FP8 is directly viewed as uint8; FP4 is packaged into uint8 in pairs (low nibble + high nibble << 4)
- mxscale output: FP8_E8M0 is directly viewed as uint8
- Exact byte-by-byte comparison; if mismatch_count = 0, it is considered passed.

**Pass Criteria**:

| Metrics | Pass condition |
|------|---------|
| mismatch_count (y) | = 0 |
| mismatch_count (mxscale) | = 0 |
| max_abs_diff | = 0 |

## 5. Standard Golden code (condensed excerpt, full implementation available) `golden.py`)

```python
import torch

# dst_type (enumeration of int64) -> (torch dtype name, emax, exp_bits, mantissa_bits)
# emax: The exponential of the maximum regularization number for the target type; exp_bits / mantissa_bits is used for mantissa rounding simulation
# FP8 (35 / 36) has a native dtype of torch; FP4 (40 / 41) has no native dtype, encoded from _FP4_POS_TABLE
_DST_TYPE_INFO = {
    35: ("float8_e5m2", 15, 5, 2),
    36: ("float8_e4m3fn", 8, 4, 3),
    40: ("float4_e2m1", 2, 2, 1),
    41: ("float4_e1m2", 0, 1, 2),
}

# FP4 Positive Value Lookup Table: The table subscript is an unsigned code; negative code = positive value code + 8; +0.0 -> 0, -0.0 -> 8 (signbit distinguishes positive, negative, and zero)
_FP4_POS_TABLE = {
    "float4_e2m1": (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
    "float4_e1m2": (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75),
}


def _shared_exp_alg0(amax: torch.Tensor, ele_emax: int) -> torch.Tensor:
    """Standard OCP algorithm: shared_exp = floor(log2 (amax)) - emax; all zeros result in -inf.

    floor (log2 (amax)) direct extraction of fp32 index field for max, formal number and math floor (log2)
    Strictly consistent (float32 log2 The border below the binary will be rounded to integer k, which will make mxscale more large 2 Double.
    """
    abs_bits = amax.contiguous().view(torch.int32) & 0x7FFFFFFF
    exp = ((abs_bits >> 23) - 127).to(torch.float32) - ele_emax
    exp = torch.where(torch.isnan(amax), torch.full_like(exp, float("nan")), exp)
    exp = torch.where(torch.isinf(amax), torch.full_like(exp, float("inf")), exp)
    # All-zero blocks are -inf (mxscale encoded as 0x00)
    return torch.where(amax == 0, torch.full_like(exp, -float("inf")), exp)


def _encode_fp4(y: torch.Tensor, dtype_name: str) -> torch.Tensor:
    """float32 Quantified value - >FP4 packed uint8.

    Quantified tectonic assurance for each element of y can be accurately expressed in the target FP4 format, and directly check the table encoding:
    Unsigned code is |y| subscripted in the positive value table, negative value (including -0.0, signaturebit distinction) code+ 8;
    Two bags of the last two dimensions are byte = code[2i] | (code[2i+1] < 4)
    Output Shape= y.shape [:-1] + (y.shape [-1] // 2,)。
    """
    pos_vals = torch.tensor(_FP4_POS_TABLE[dtype_name], dtype=torch.float32)
    match = y.abs().unsqueeze(-1) == pos_vals
    codes = torch.argmax(match.to(torch.uint8), dim=-1).to(torch.uint8)
    codes = codes + torch.where(torch.signbit(y), 8, 0).to(torch.uint8)  # Negative code + 8
    codes = codes.reshape(y.shape[:-1] + (y.shape[-1] // 2, 2))
    return codes[..., 0] | (codes[..., 1] << 4)


def dynamic_mx_quant(
    x: torch.Tensor,
    axis: int = -1,
    round_mode: str = "rint",
    dst_type: int = 40,
    blocksize: int = 32,
):
    """MX dynamic quantification (FP8 / FP4 target type).

    Parameter Validation: axis range [-D, D-1]; multiple of blocksize for 32 and < = 1024 (float32)
    Enter only 32; round_mode in {rint, floor, round}; FP4 target type requirement x
    The last dimension is even.

    Core process:
    1. Harmonize to float32, and change the quantitative axis to the end, with less than 0 to complete ->[.., n_blocks, blocksize]
    2 Each piece of max-- _shared_exp_alg0 -> E8M0 [-127, 127] - "Cut--" mxscale_val = 2 ^ share_exp
    3. Quantification of the element level: Descale - > Private Index Interrupted to Minimum Regular Index (FP8: - (2 ^ (exp_bits - 1)) +2;
       FP4: -(2 ^(exp_bits - 1))+ exp_bits)-> Press after the end count has been calibrated round_mode Round - > Revert
    4. Target format codes: FP8 Use it. _to_fp8 Bit-coding As fp8 dtype； FP4 Use it. _encode_fp4
       Check the table code and pack two or two packs of uint8
    5. mxscale layout: scale_val = mxscale_val.squeeze (-1), movedim (-1, axis),
       _to_fp8 (scale_val, torch.float8_e8m0fnu); block-by-block Zoom Quantified Axis = n_blocks,
       The remaining dimension corresponds to x (uncompensated / pairing/weave)
    """
    ...  # Details of parameter verification, block division, quantization, and encoding can be found in golden.py

    # mxscale layout: Block-scale tensor, quantization axis dimension = n_blocks, other dimensions consistent with x (no complementary/paired/interlacing)
    scale_val = mxscale_val.squeeze(-1)
    if not tail_axis:
        scale_val = scale_val.movedim(-1, axis)
    mxscale = _to_fp8(scale_val, torch.float8_e8m0fnu)

    return y, mxscale
```

Complete implementation (including auxiliary functions and parameter verification) can be found in `_pow2` / `_to_fp8` / `_round_mantissa` All auxiliary functions and parameter verification can be found in `golden.py`.

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# last axis FP4_E2M1 quantization (y is packed into uint8 pairs)
x = torch.randn(128, 1024, dtype=torch.float16, device="npu")
y, mxscale = cann_bench.dynamic_mx_quant(x, axis=-1, round_mode="rint", dst_type=40, blocksize=32)
# y.shape = (128, 512), y.dtype = torch.uint8 (two elements packed into one uint8)
# mxscale.shape = (128, 32), mxscale.dtype = torch.float8_e8m0fnu

# last axis FP8_E4M3FN quantization
x = torch.randn(32, 4096, dtype=torch.float16, device="npu")
y, mxscale = cann_bench.dynamic_mx_quant(x, axis=-1, round_mode="rint", dst_type=36, blocksize=32)
# y.shape = (32, 4096), y.dtype = torch.float8_e4m3fn
# mxscale.shape = (32, 128), mxscale.dtype = torch.float8_e8m0fnu

# Non-last axis quantization (axis = 0)
x = torch.randn(64, 512, dtype=torch.float16, device="npu")
y, mxscale = cann_bench.dynamic_mx_quant(x, axis=0, round_mode="rint", dst_type=41, blocksize=32)
# y.shape = (64, 256), mxscale.shape = (2, 512)
```
