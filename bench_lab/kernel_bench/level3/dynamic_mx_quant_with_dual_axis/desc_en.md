# DynamicMxQuantWithDualAxis Operator API

## 1. Operator Overview

Apply to input tensors simultaneously **-1 axis**and **-2 axis**Execute Microscaling (MX) dynamic quantization. On two given axes, calculate a set of shared exponents (scale) every 32 units. Divide the elements within each group by the corresponding scale and convert to the target low-precision type (FP4 / FP8). Output two quantization results and their corresponding scales.

**Main Use Cases**:
- Weight/activation dual-axis quantization compression in LLM inference (FP4 / FP8 low-precision deployment)
- MX format quantization training (compatible with OCP Microscaling standard)
- Large model KV Cache compression storage
- Dynamic quantization preprocessing in mixed-precision inference

**Operator Characteristics**:
- Difficulty level: L3 (Quantization)
- 1 inputs, 4 outputs, 4 attribute parameters
- Supports ND format input, with dimensions ranging from 2 to 7
- Supports 3 types of scale calculation algorithms (scaleAlg = 0 / 1 / 2), 4 target quantization formats, and 3 rounding modes
- Dual-axis simultaneous quantization: -1 axis results are output as y1 / mxscale1, while -2 axis results are output as y2 / mxscale2
- Group quantization: Calculate scales independently for each axis with blocksize = 32
- Supported hardware: Ascend 950PR/950DT

## 2. Operator Definition

### Formula

Group the input x in **-1 axis**Group by the number of elements in 32, with one group having 32 elements. `\{V_i\}_{i=1}^{32}` Dynamic quantization to `\{mxscale1, \{P_i\}_{i=1}^{32}\}`:

- When scaleAlg is 0:

  $$
  shared\_exp1 = floor(log_2(max_i(|V_i|))) - emax
  $$

  $$
  mxscale1 = 2^{shared\_exp1}
  $$

  $$
  P_i = cast\_to\_dst\_type(V_i / mxscale1, round\_mode)
  $$

At the same time, process the input x in **-2 axis**Group by the number of elements in 32, with one group having 32 elements. `\{V_j\}_{j=1}^{32}` Dynamic quantization to `\{mxscale2, \{P_j\}_{j=1}^{32}\}`:

  $$
  shared\_exp2 = floor(log_2(max_j(|V_j|))) - emax
  $$

  $$
  mxscale2 = 2^{shared\_exp2}
  $$

  $$
  P_j = cast\_to\_dst\_type(V_j / mxscale2, round\_mode)
  $$

- When scaleAlg is 1, it only involves FP8 types. Use the CuBALS block scaling algorithm:
  - Scale the scaling factors for each group of computing blocks separately for the -1 axis and the -2 axis. `S_{fp32}^b = Amax(D_{fp32}^b) / Amax(DType)`
  - Convert the floating-point scaling factor into a value that can be represented by FP8. `S_{ue8m0}^b = 2^{E_{int}^b}`Where the exponent is rounded up as needed
  - The final output is the quantization result for the corresponding axis. `\left(S^b, [d^i]\right)` As the quantization result for the corresponding axis

- When scaleAlg is 2, it only involves the FP4_E2M1 type:
  - default `dst_type_max=0.0` This is equivalent to using the maximum representation value of FP4_E2M1, which is 6.0.
  - When sharing the exponent for each group of computations, it is determined based on whether the last digit has a carry. `ceil(log2(...))` or `floor(log2(...))`
  - The current torch_npu Python API does not expose this parameter. `dst_type_max` In evaluation cases, 0.0 is used uniformly.

**The value of emax.**:

|   DataType    | emax |
| :-----------: | :--: |
|  FLOAT4_E2M1  |  2   |
|  FLOAT4_E1M2  |  0   |
| FLOAT8_E4M3FN |  8   |
|  FLOAT8_E5M2  |  15  |

### Explanation of the combined axis.

When implementing the operator, **all axes preceding (but not including) axis -2**Perform shaft alignment processing. That is, for the input shape `(d_0, d_1, ..., d_{n-3}, d_{n-2}, d_{n-1})` The tensor of...`*Dimensions before -2 (d_0,..., d_ {n - 3})*` These will be combined into one dimension, equivalent to reshaping the input as follows: `(d_0 * ... * d_{n-3}, d_{n-2}, d_{n-1})` Then, quantization calculations can be performed.

### Explanation of the rounding mode.

- **rint**: Banker's rounding (tie to even), 0.5 takes even numbers
- **round**Standard rounding (tie away from zero)
- **floor**Round down to negative infinity

Note: When dstType is FP8 (35 / 36), only the "rint" mode is supported. When dstType is FP4 (40 / 41), all three modes: "rint", "floor", and "round" are supported.

## 3. API Specification

### Prototype

```python
cann_bench.dynamic_mx_quant_with_dual_axis(
    Tensor x,
    str round_mode="rint",
    int dst_type=40,
    int scale_alg=0,
    float dst_type_max=0.0,
) -> (Tensor y1, Tensor mxscale1, Tensor y2, Tensor mxscale2)
```

### Input Parameters

| Parameter | Input/Output | Description | Usage Instructions | Data Types | Data format | Dimension (shape) | Discontinuous Tensor |
|--------|----------|------|---------|---------|---------|------------|-------------|
| x | Input | The input tensor to be quantized. | When the target type is FP4, the last dimension must be even. Empty tensors are not supported. | FLOAT16, BFLOAT16 | ND | 2-7 | Supported |
| round_mode | Input | Mode of data conversion. | FP4 supports {"rint","floor","round"}; FP8 only supports {"rint"} | STRING | - | - | - |
| dst_type | Input | Target quantization data type | {35:FP8_E5M2, 36:FP8_E4M3FN, 40:FP4_E2M1, 41:FP4_E1M2} | INT64 | - | - | - |
| scale_alg | Input | mxscale calculation algorithm | 0 = OCP shared exponent, 1 = FP8 block scaling, 2 = FP4 custom max | INT64 | - | - | - |
| dst_type_max | Input | Custom quantization range upper limit | Supports 0.0 and 6.0 ~ 12.0, only valid when scaleAlg = 2; currently torch_npu API is not exposed, default is 0.0 | DOUBLE | - | - | - |

### Output

| Parameter | Input/Output | Description | Usage Instructions | Data Types | Data format | Dimension (shape) | Discontinuous Tensor |
|--------|----------|------|---------|---------|---------|------------|-------------|
| y1 (y1Out) | Output | -1 axis quantization result | Shape consistent with input x; the last dimension is packaged as uint8 in FP4 | FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2 | ND | 2-7 | Supported |
| mxscale1 (mxscale1Out) | Output | Scale corresponding to each group of -1 axes | rank = rank(x) for +1, see shape rules for details | FLOAT8_E8M0 (uint8) | ND | 3-8 | Supported |
| y2 (y2Out) | Output | -2 axis quantization result | Shape consistent with input x; the last dimension is packaged as uint8 in FP4 | FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2 | ND | 2-7 | Supported |
| mxscale2 (mxscale2Out) | Output | Scale corresponding to each group of -2 axes | rank = rank(x) for +1, see shape rules for details | FLOAT8_E8M0 (uint8) | ND | 3-8 | Supported |

### mxscale output shape rules

- `rank(mxscale1Out) = rank(mxscale2Out) = rank(x) + 1`
- `mxscale1Out.shape[-2] = (ceil(x.shape[-1] / 32) + 2 - 1) / 2`
- `mxscale2Out.shape[-3] = (ceil(x.shape[-2] / 32) + 2 - 1) / 2`
- `mxscale1Out.shape[-1] = mxscale2Out.shape[-1] = 2`(interleaved format)
- Other dimensions consistent with input x
- `mxscale2Out` Output requires interleaving of every two rows of data

Example: If the shape of input x is `[B, M, N]`and the target data type is FP8 type:
- `y1` and `y2` The shape is `[B, M, N]`
- `mxscale1` The shape be `[B, M, (ceil(N/32)+2-1)/2, 2]`
- `mxscale2` The shape be `[B, (ceil(M/32)+2-1)/2, N, 2]`

### Data Types

| x dtype | y1/y2 dtype | mxscale1/mxscale2 dtype |
|---------|-------------|--------------------------|
| float16 | FP4_E2M1 / FP4_E1M2 / FP8_E4M3FN / FP8_E5M2 | FP8_E8M0 (uint8) |
| bfloat16 | FP4_E2M1 / FP4_E1M2 / FP8_E4M3FN / FP8_E5M2 | FP8_E8M0 (uint8) |

### Constraints

- Input x dimensions must be 2 - 7 dimensions
- `scale_alg=1` Only supports FP8 target type (dst_type = 35 or 36)
- `scale_alg=2` Only supports FP4_E2M1 (dst_type = 40)
- FP4_E1M2 (dst_type = 41) only supports scale_alg = 0
- FP8 target type only supports `round_mode="rint"`
- When outputting FP4, the last dimension must be even
- `dst_type_max` Only effective when `scale_alg=2` This parameter is only valid at certain times; the current torch_npu Python API does not pass this parameter directly, so it is uniformly processed according to 0.0.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `rank(x)`(Number of input dimensions) | 2 ~ 7 | NPU and API are mandatory requirements; cases.yaml is measured in 2 to 5 dimensions. |
| Dimensions and their sizes `dim_i` | 1 ~ 65536 | The minimum and maximum 3 measured for cases.yaml are 16384. |
| Total number of elements in the tensor. | 1 ~ 2^30 | The maximum value measured for cases.yaml is approximately 16M (16 × 64 × 16384). |
| `*-1 axis*` Dimension size | >= 32 | mxscale1 is calculated for every group of 32. |
| `*-2 axis*` Dimension size | >= 32 | mxscale2 is calculated for every group of 32. |
| `dst_type` | 35, 36, 40, 41 | 35=FP8_E5M2, 36=FP8_E4M3FN, 40=FP4_E2M1, 41=FP4_E1M2 |
| `scale_alg` | 0, 1, 2 | 0 = OCP shared exponent, 1 = FP8 block scaling, 2 = FP4 custom max |
| `dst_type_max` | 0.0 | Since the current NPU Python API does not pass this parameter directly, cases.yaml is uniformly processed using 0.0. |
| Input dtype | float16 / bfloat16 | NPU API does not support float32 |
| The last dimension of FP4. | Even | When dst_type = 40 / 41, the last dimension must be even. |

## 4. Accuracy Requirements

The output of this operator is in the form of uint8 bytes in a low-precision quantization format.**Exact byte-level matching is used.**for validation.

**Verification method.**:
- Both the golden and NPU outputs are converted to uint8 byte representation.
- Output of y1 / y2: The direct view of FP8 is uint8; FP4 is packed in pairs as uint8 (low nibble + high nibble << 4).
- Output of mxscale1 / mxscale2: The direct view of FP8_E8M0 is uint8.
- Exact byte-by-byte comparison; if mismatch_count = 0, it is considered passed.

**Pass Criteria**:

| Metrics | Pass condition |
|------|---------|
| mismatch_count (y1) | = 0 |
| mismatch_count (mxscale1) | = 0 |
| mismatch_count (y2) | = 0 |
| mismatch_count (mxscale2) | = 0 |
| max_abs_diff | = 0 |

## 5. Standard Golden code (full implementation available here). `golden.py`)

```python
import torch
import numpy

DST_TYPE_MAP = {
    35: "float8_e5m2",
    36: "float8_e4m3fn",
    40: "float4_e2m1",
    41: "float4_e1m2",
}

def dynamic_mx_quant_with_dual_axis(
    x: torch.Tensor,
    round_mode: str = "rint",
    dst_type: int = 40,
    scale_alg: int = 0,
    dst_type_max: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantify the dynamic Microscaling (MX) of the input frame at the same time as the -1 axis and the -2 axis.

    Returns:
        (y1, mxscale1, y2, mxscale2): All represented in uint8 bytes.
    """
    # Each axis quantization logic is called separately, with blocksize fixed at 32.
    y1, mxscale1 = dynamic_mx_quant(
        x, axis=-1, round_mode=round_mode, dst_type=dst_type,
        blocksize=32, scale_alg=scale_alg, dst_type_max=dst_type_max,
    )
    y2, mxscale2 = dynamic_mx_quant(
        x, axis=-2, round_mode=round_mode, dst_type=dst_type,
        blocksize=32, scale_alg=scale_alg, dst_type_max=dst_type_max,
    )
    return y1, mxscale1, y2, mxscale2
```

Full implementation available here. `golden.py`.

## 6. Additional Information

### Examples

```python
import torch
import torch_npu
import cann_bench

# FP4_E2M1 dual-axis quantization (scale_alg = 0).
x = torch.randn(128, 1024, dtype=torch.float16, device="npu")
y1, mxscale1, y2, mxscale2 = cann_bench.dynamic_mx_quant_with_dual_axis(
    x, round_mode="rint", dst_type=40, scale_alg=0)

# FP8_E4M3FN dual-axis quantization (scale_alg = 1).
x = torch.randn(32, 4096, dtype=torch.float16, device="npu")
y1, mxscale1, y2, mxscale2 = cann_bench.dynamic_mx_quant_with_dual_axis(
    x, round_mode="rint", dst_type=36, scale_alg=1)

# FP4_E2M1 Custom max dual-axis quantization (scale_alg = 2, dst_type_max default 0.0)
x = torch.randn(64, 1024, dtype=torch.float16, device="npu")
y1, mxscale1, y2, mxscale2 = cann_bench.dynamic_mx_quant_with_dual_axis(
    x, round_mode="rint", dst_type=40, scale_alg=2)
```
