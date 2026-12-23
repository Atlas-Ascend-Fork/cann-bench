# AddRmsNormDynamicMxQuant

## Operator Overview

`AddRmsNormDynamicMxQuant` Designed for large model inference/training quantization scenarios**Fusion operator**Complete the following steps in order:

1. **Add**:`x = x1 + x2`
2. **RmsNorm**:`y = x * rsqrt(mean(x^2, axis=-1) + epsilon) * gamma + beta`
3. **Dynamic MX Quantization**: For `y` Group by each 32 element in the last dimension to calculate the shared scale, and then quantify it to the FP8 / FP4 target types.

- Difficulty level: L3
- Category: Normalization
- Typical applications: FP8 / FP4 quantization reasoning, KV cache quantization, MOE / Transformer activation quantization
- Supported hardware: Ascend 950PR/950DT

## Operator Definition

Given input `x1, x2, gamma, beta`:

```text
x = x1 + x2
rstd = rsqrt(mean(x^2, axis=-1, keepdim=True) + epsilon)
y = x * rstd * gamma + beta
y_quant, mxscale = dynamic_mx_quant(y, dst_type, block_size=32)
```

Core steps of Dynamic MX Quantization:

1. Divide `y` Group by the last dimension `block_size=32` Fill in the missing 32 values with 0 (or 2 ^ -127) if insufficient
2. Calculate the maximum absolute value for each block `abs_max`Share the exponent `share_exp = floor(log2(abs_max)) - ele_emax`, where `ele_emax` Determined by the maximum representable value of the target type
3. For the elements within the block, according to `quant = round(y / 2^share_exp)` Quantize to the target FP8 / FP4 types.
4. `share_exp` Store in FP8_E8M0 format as `mxscale`Since each byte can store 2 scales, the number of scales in the last dimension will be padded to an even number and arranged in an interleave pattern

Formula syntax (using floor/ceil functions):

```text
abs_max = max(|y[block]|)
share_exp = floor(log2(abs_max + FP32_MIN_NORMAL * (abs_max == 0))) - ele_emax
quant = clamp(round((y / 2^share_exp) / 2^private_exp) * 2^private_exp, -max_norm, max_norm)
```

## API Specification

### Function prototype

```python
add_rms_norm_dynamic_mx_quant(
    x1: torch.Tensor,
    x2: torch.Tensor,
    gamma: torch.Tensor,
    beta: Optional[torch.Tensor] = None,
    epsilon: float = 1e-6,
    scale_alg: int = 0,
    round_mode: str = "rint",
    dst_type: int = 40,
    x1_dtype: str = "float16",
    output_rstd: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
```

### Input Parameters

| Parameter | Type | Description |
|--------|------|------|
| x1 | float16 / bfloat16 | Main input, 2D `[M, N]` Or 3D `[B, M, N]` |
| x2 | float16 / bfloat16 | Input of the same shape as x1 |
| gamma | float16 / bfloat16 | shape is `[N]` |
| beta | float16 / bfloat16 / None | shape is `[N]`Optional |
| epsilon | float | RMS stabilization coefficient |
| scale_alg | int | 0 = OCP standard; 1 = cuBLAS (only valid for FP8, FP4 must follow OCP) |
| round_mode | str | rint / floor / round |
| dst_type | int | 35=FLOAT8_E5M2, 36=FLOAT8_E4M3FN, 40=FLOAT4_E2M1, 41=FLOAT4_E1M2 |
| x1_dtype | str | Used to restore the original dtype during golden calculation, consistent with cases.yaml dtype |
| output_rstd | bool | Whether the operator outputs rstd at the level; if true, the upper-level NPU PTA API will output rstd by setting x1 / x2's requires_grad to True; if false, no output |

### Output parameters

| Parameter | Type | Description |
|--------|------|------|
| y | float8_e4m3fn / float8_e5m2 / uint8 (FP4 bit-pattern) | Quantized output; FP8 is returned according to torch.float8, and the framework performs MERE / MARE comparisons; FP4 is returned according to the bit-pattern of uint8 (each byte stores a 4 -bit quantized value). |
| x | float16 / bfloat16 | Residual. `x1 + x2` |
| mxscale | uint8 | FP8_E8M0 bit-pattern, with shape as follows: `rank(x1)+1` |
| rstd | float32 | At the operator level, output_rstd is controlled; upper-level NPU and PTA APIs do not have output_rstd parameters, but correspond to requires_grad by inputting x1 / x2; when output_rstd = true, an effective rstd is returned; when false, an empty tensor is returned. |

## Supported Scope

- Dimensions: 2D, 3D (the last dimension is hidden_size).
- x1 / x2 /gamma/beta data types: FLOAT16, BFLOAT16.
- y target types: FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, FLOAT4_E1M2.
- mxscale data type: FP8_E8M0 (stored using uint8).
- FP4 requires the last dimension to be even.
- The cann-bench operator API is approved. `output_rstd` The attribute controls whether to output rstd; upper-level NPU and PTA APIs do not have this feature. `output_rstd` Parameters,`output_rstd=true` By setting the input `x1/x2` of `requires_grad` to `True` to correspond to the output rstd;`output_rstd=false` When not outputting

## Golden implementation

`golden.py` provides a reference implementation of CPU, divided into two stages:

1. `add_rms_norm`: Use PyTorch and float32 for calculation `x = x1 + x2`,`rstd`,`y = x * rstd * gamma + beta`.
2. `dynamic_mx_quant`: Use numpy + ml_dtypes / en_dtypes to simulate MX quantization. Calculate share_exp based on 32 blocks. Quantize to the target FP8 / FP4 type, and generate mxscale.

Since cann-bench defaults to increasing the precision of the golden input to FP64, the golden function operates through `x1_dtype` The parameter casts the intermediate result back to the original dtype before quantization, thereby aligning with the NPU's FP16 / BF16 calculation path, ensuring numerical consistency.

To adapt to the differences in packaging/unpacking of FP4, the implementation submitted for golden and NPU will incorporate FP4's `y` Return with uint8 bit-pattern (FP4 unpacked into 1 bytes per element).`mxscale` Also returned as uint8 bit-pattern. For FP8 `y` Then return according to torch.float8_e4m3fn / torch.float8_e5m2, and the framework will perform MERE / MARE comparison according to the floating-point precision standard.

## Evaluation Instructions

- There are a total of 20 cases, covering 2D/3D, FLOAT16/BFLOAT16, FP8/FP4, alignment/non-alignment hidden_size, presence/absence of beta, different scale_alg/round_mode.
- Performance baseline passed. `test_baseline_perf.py` Collect on NPU, and take the time of p50.
- When comparing the frame accuracy, FP8 `y` Compare MERE with MARE according to torch.float8; for FP4 `y` and `mxscale` Compare according to uint8 absolute difference ≤ 1;`x` According to the relative error standards of float16 / bfloat16;`rstd` Compared with the float32 accuracy standard`output_rstd=False` Return an empty tensor and skip the comparison.
