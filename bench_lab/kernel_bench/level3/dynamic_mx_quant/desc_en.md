# dynamic_mx_quant Operator API

## 1. Operator Overview

MX (microscaling) dynamic quantization: divides the input along the given axis by the blocksize, calculates the E8M0 shared scale mxscale for each block, and divides the elements within the block by mxscale before rounding to the target low-precision type.

**Main Use Cases**:
- Online quantization for low-precision calculations of FP8 / FP4 in large language model inference (preprocessing for MXFP8 GEMM)
- KV Cache / Block-level compression storage of activation values
- Implementation of OCP MX specifications (microscaling formats) in NPU

**Operator Characteristics**:
- Difficulty level: L3 (FusedComposite)
- Single input, dual output, fusion of in-block reduction (amax), shared exponential calculation, and per-element quantization
- The output y is FP8 (specified by dst_type), with mxscale always being E8M0

## 2. Operator Definition

### Formula

Standard OCP MX algorithm is used—grouping the input x along the axis dimension by k=blocksize, with k numbers in each group $\{V_i\}_{i=1}^{k}$ Dynamic quantization to $\{mxscale, \{P_i\}_{i=1}^{k}\}$:

$$
shared\_exp = \lfloor \log_2(\max_i(|V_i|)) \rfloor - emax \\
mxscale = 2^{shared\_exp} \\
P_i = cast\_to\_dst\_type(V_i / mxscale,\ round\_mode)
$$

- Quantized $P_i$ By $V_i$ The position of y constitutes the output, with mxscale being composed of the grouping along the axis dimension
- emax is the maximum regularization number of the target data type; all-zero blocks $shared\_exp = -\infty$(mxscale encoded as 0x00)
- When shared_exp exceeds the range of E8M0: if it is greater than 127, set it to NaN; if it is less than -127, truncate it to -127.
- Only this standard algorithm is supported; no other scale calculation methods are provided.

emax comparison:

| DataType | emax |
| :------: | :--: |
| FLOAT8_E4M3FN | 8 |
| FLOAT8_E5M2 | 15 |

## 3. API Specification

### Prototype

```python
cann_bench.dynamic_mx_quant(Tensor x, int axis, str round_mode, int dst_type, int blocksize) -> (Tensor y, Tensor mxscale)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Quantizable data, 1 - 7 dimension ND |
| axis | int | Required | Axis where quantization occurs, [-D, D-1], where D is the dimension of x |
| round_mode | str | "rint" | Rounding mode; the target type of FP8 only supports "rint" |
| dst_type | int | Required | Target type enumeration: 35 = float8_e5m2, 36 = float8_e4m3fn |
| blocksize | int | Required | Number of elements per block, a multiple of 32 and not exceeding 1024; when x is float32, it must be 32 |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as input x | Corresponding type of dst_type | Quantized tensor |
| mxscale | Rank is consistent with x; quantization axis dimension = ceil(x.shape [axis] /blocksize), other dimensions are consistent with x | float8_e8m0 | Quantization scale per block |

### Data Types

| Input x dtype | y dtype | mxscale dtype |
|-------------|---------|---------------|
| float16 | float8_e4m3fn / float8_e5m2 | float8_e8m0 |
| bfloat16 | float8_e4m3fn / float8_e5m2 | float8_e8m0 |
| float32 | float8_e4m3fn / float8_e5m2 | float8_e8m0 |

### Constraints

- mxscale shape constraints:`rank(mxscale) = rank(x)`;`axis_change = axis if axis >= 0 else axis + rank(x)`;`mxscale.shape[axis_change] = ceil(x.shape[axis] / blocksize)`Other dimensions must be consistent with x.
- mxscale is a block-by-block scale tensor, the scale of the b-th block is directly stored in the subscript b of the quantization axis dimension; no even padding, no trailing dimensions 2, no interleaving processing
- When the axis dimension is not an integer multiple of blocksize, the insufficient part at the end of the block is padded according to 0
- When x is float32, only blocksize = 32 is supported, and the dimension of the quantization axis cannot be less than 32
- Target types of FP4 (dst_type = 40 / 41) are not within the supported range of this task: torch CPU cannot represent packed FP4 (float4_e2m1fn_x2 is a two-element package and does not support cast), neither golden nor accuracy comparison can construct it; FP8 scenario is not affected
- Only standard OCP and MX quantization algorithms are supported. Other scale calculation methods are not supported.
- round_mode: The target type of FP8 only supports "rint" (round-to-nearest-even).
- Quantization certainty: The output of the same input is deterministic.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `rank(x)`(Number of input dimensions) | 1 ~ 7 | cases.csv has been tested on dimensions ranging from 2 to 5. |
| Dimensions and their sizes `dim_i` | 1 ~ 65536 | cases.csv measured for 2 to 16384 |
| Quantization axis dimension (blocking granularity). | 1 ~ 65536 (float32 must be ≥ 32). | Measured 64 ~ 16384 for cases.csv; if insufficient, supplement with 0. |
| `axis` | [-D, D-1] | Measured -1, 0, 1, 2, 3 (including non-last axis scenarios) for cases.csv. |
| `dst_type` | {35, 36} | 40/41 (FP4) is not supported; 40/41 in cases.csv are only used for perf baseline cases, and accuracy evaluation does not support them. |
| `blocksize` | {32, 64, ..., 1024} | Multiple of 32; float32 has fixed input for 32; measured 32/64 for cases.csv. |
| `round_mode` | {"rint"} | FP8 only supports rint; measured rint/floor/round (floor/round only for FP4 perf cases) for cases.csv. |
| Total number of elements in the tensor. | 1 ~ 2^30 | Measured maximum value of approximately 17M for cases.csv. |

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

**mxscale accuracy requirements for E8M0.**mxscale must be an integer power of 2. Any exponential deviation (≥ 1 exponents) with a relative error ≥ 0.5 will fail, as it exceeds the default relative error threshold. Only those with a relative error of 0 will pass. The output y is still determined according to the FP8 threshold.

## 5. Standard Golden Code

```python
import torch

"""
PyTorch golden reference implementation of DynamicMxQuant.

MX (microscaling) Dynamic Quantification: E8M0 shared scale at blockside by blockside on axis dimension
mxscale, the element in the block is then divided by mxscale, then press round_mode and rounded to dst_type (FP8).

Formula (standards) OCP MX Algorithm:
    shared_exp = floor(log2(max_i(|V_i|))) - emax
    mxscale    = 2^shared_exp
    P_i        = cast_to_dst_type(V_i / mxscale, round_mode)

mxscale is a block-by-block scale: rank corresponds to x, quantifying axial dimensions = ceil () x.shape [axis] /blocksize)，
The measure of block b is directly stored in the Quantified Axis Subscript b; it is not even supplemented and woven.

Reference ops-nn Quant/ dynamic_mx_quant /tests/assets/ golden.py It's... scale_alg = 0 Path,
By using a pure torch API, the numerical semantics are aligned by branch.
"""

# dst_type (enumeration of int64) -> (torch dtype name, emax, exp_bits, mantissa_bits)
# emax: The exponential of the maximum regularization number for the target type; exp_bits / mantissa_bits is used for mantissa rounding simulation
_DST_TYPE_INFO = {
    35: ("float8_e5m2", 15, 5, 2),
    36: ("float8_e4m3fn", 8, 4, 3),
}

# Output format of FP8 / E8M0: dtype -> (bias exponent, mantissa bit width mant_bits)
_FP8_FORMATS = {
    torch.float8_e4m3fn: (7, 3),
    torch.float8_e5m2: (15, 2),
    torch.float8_e8m0fnu: (127, 0),
}

_ROUND_MODES = ("rint", "floor", "round")

_E8M0_MAX_BIASED_EXP = 127  # Range of bias exponent for E8M0 [-127, 127]


def _pow2(exp: torch.Tensor) -> torch.Tensor:
    """Precise bit-level construction of 2 ^exp: exp is an integer within [-127, 127] or ±inf/ NaN (guaranteed by the caller).

    There is a 1 ulp deviation and a subnormal number for integer exponents in torch.pow / torch.exp2 of NPU.
    Flush-to-zero (e.g., 2 ^ -126 results in 0 on NPU), with golden as the reference for CPU.
    The NPU candidature is subject to the same order of place, so it is constructed directly in the IEEE - 754-bit mode.
    """
    e = exp.nan_to_num(nan=0.0, posinf=127.0, neginf=-127.0).to(torch.int32)
    bits = (e + 127).clamp(1, 254) << 23  # e ∈ [-126, 127]: Regular digit pattern
    bits = torch.where(e == -127, torch.full_like(bits, 0x00400000), bits)  # 2 ^ -127: Subregular
    val = bits.contiguous().view(torch.float32)
    val = torch.where(exp == -float("inf"), torch.zeros_like(val), val)  # 2^-inf = 0
    val = torch.where(exp == float("inf"), torch.full_like(val, float("inf")), val)  # 2^inf = inf
    return torch.where(torch.isnan(exp), torch.full_like(val, float("nan")), val)


def _to_fp8(t: torch.Tensor, dtype) -> torch.Tensor:
    """float32 -> FP8 / E8M0: Bit-level encoding + view, avoiding d2d fp8 casts not supported by NPU.

    For NPU, when using ``.to(float8_ *), the copy path is aclnnInplaceCopy: E8M0 is not supported across all platforms.
    On E4M3 / E5M2, 561103 is reported on some platforms (such as 910B). Changing to integer-bit encoding results in `view`.
    CPU / NPU values are consistent. The input values are required to be formatted in target format.
    0 / sub-regular/ NaN (Quantitative tectonic assurance of this algorithm Y/mxscale satisfied).
    """
    bias, mant_bits = _FP8_FORMATS[dtype]
    bits = t.contiguous().view(torch.int32)
    abs_bits = bits & 0x7FFFFFFF
    if mant_bits == 0:
        # No mantissa for E8M0: Byte = fp32 bias exponent (2 ^e -> e+ 127, 0 -> 0x00, NaN -> 0xFF)
        return (abs_bits >> 23).to(torch.uint8).view(dtype)
    sign = (bits >> 31) & 1
    mant = abs_bits & 0x7FFFFF
    e = (abs_bits >> 23) - 127
    min_exp = 1 - bias
    # Regular numbers: Mantissa segment e+bias, mantissa segment taken as the higher bit of fp32 (assured precision that the lower bits are 0)
    normal = ((e.clamp_min(min_exp) + bias) << mant_bits) | (mant >> (23 - mant_bits))
    # Subregular numbers: m = value / 2 ^(min_exp - mant_bits) = (2 ^ 23 + mant) >> shift
    sub_shift = (23 - e + min_exp - mant_bits).clamp_min(0)
    subnormal = ((1 << 23) + mant) >> sub_shift
    byte = torch.where(e >= min_exp, normal, subnormal)
    return ((sign << 7) | byte).to(torch.uint8).view(dtype)


def _round_mantissa(t: torch.Tensor, round_mode: str) -> torch.Tensor:
    """Press round_mode to round the end number after the pointing"""
    if round_mode in ("rint", "even"):
        return torch.round(t)  # round-to-nearest-even
    if round_mode in ("round", "nearest"):
        return torch.sign(t) * torch.floor(torch.abs(t) + 0.5)
    if round_mode == "floor":
        return torch.floor(t)
    if round_mode == "ceil":
        return torch.ceil(t)
    if round_mode == "trunc":
        return torch.trunc(t)
    raise RuntimeError(f"Unrecognized round mode: {round_mode}")


def _shared_exp_alg0(amax: torch.Tensor, ele_emax: int) -> torch.Tensor:
    """Standard OCP algorithm: shared_exp = floor(log2 (amax)) - emax; all zeros result in -inf.

    floor(log2 (amax)) directly extracts the fp32 exponent domain of amax: consistent with the mathematical floor(log2) for rational numbers.
    Strictly consistent. float32 log2 cannot be used for calculations—they have boundaries in powers of two (e.g., nextafter(2 ^k, 0)).
    Rounding will shift the floor by one place, increasing mxscale by a factor of 2. For non-rational amax,
    shared_exp will inevitably be lower than -127, with E8M0 providing a safety net (resulting in the same outcome as floating-point log2 paths).
    """
    abs_bits = amax.contiguous().view(torch.int32) & 0x7FFFFFFF
    exp = ((abs_bits >> 23) - 127).to(torch.float32) - ele_emax
    # Logarithm of NaN /Inf is undefined: Maintain the semantics of NaN /Inf (if > 127, set NaN, encode 0xFF)
    exp = torch.where(torch.isnan(amax), torch.full_like(exp, float("nan")), exp)
    exp = torch.where(torch.isinf(amax), torch.full_like(exp, float("inf")), exp)
    # All-zero blocks are -inf (mxscale encoded as 0x00)
    return torch.where(amax == 0, torch.full_like(exp, -float("inf")), exp)


def dynamic_mx_quant(
    x: torch.Tensor,
    axis: int = -1,
    round_mode: str = "rint",
    dst_type: int = 36,
    blocksize: int = 32,
):
    """MX is dynamically quantized (target type: FP8).

    Args:
        x: Input tensor (float16 / bfloat16 / float32; the evaluation framework will receive inputs in float64, and the same is accepted).
        axis: Axis where quantization occurs, [-D, D-1].
        round_mode: Rounding mode, FP8 target type only supports "rint".
        dst_type: Target type enumeration, 35 = float8_e5m2, 36 = float8_e4m3fn.
        blocksize: The number of elements per block is a multiple of 32 and does not exceed 1024.

    Returns:
        y: The quantized tensor (corresponding to dtype dst_type, shape consistent with x).
        mxscale: The quantization scale for each block (torch.float8_e8m0fnu, rank consistent with x).
            The quantization axis dimension is ceil(x.shape [axis] /blocksize); the remaining dimensions are consistent with x).
    """
    if not x.is_floating_point():
        raise RuntimeError(f"Unsupported input dtype: {x.dtype}")
    if dst_type not in _DST_TYPE_INFO:
        raise RuntimeError(
            f"Unsupported dst_type: {dst_type} (supported: 35=float8_e5m2, 36=float8_e4m3fn)"
        )
    dtype_name, ele_emax, exp_bits, mant_bits = _DST_TYPE_INFO[dst_type]
    out_dtype = getattr(torch, dtype_name)

    dim = x.dim()
    if axis < 0:
        axis += dim
    if not 0 <= axis < dim:
        raise RuntimeError(f"axis {axis} out of range for rank {dim}")
    if blocksize <= 0 or blocksize % 32 != 0 or blocksize > 1024:
        raise RuntimeError(f"blocksize must be a multiple of 32 and <= 1024, got {blocksize}")
    if x.dtype == torch.float32 and blocksize != 32:
        raise RuntimeError("float32 input only supports blocksize=32")
    if round_mode not in _ROUND_MODES:
        raise RuntimeError(f"round_mode must be one of {_ROUND_MODES}, got {round_mode}")

    # Calculate accuracy based on float32, and shift the quantization axis to the end for block-based processing
    xf = x.to(torch.float32)
    tail_axis = axis == dim - 1
    xt = xf.movedim(axis, -1) if not tail_axis else xf

    n = xt.shape[-1]
    n_blocks = (n + blocksize - 1) // blocksize
    pad_len = n_blocks * blocksize - n
    if pad_len > 0:
        xt = torch.nn.functional.pad(xt, (0, pad_len))  # Missing blocks are filled with 0
    blocks = xt.unflatten(-1, (n_blocks, blocksize))

    # Maximum absolute value of each block -> Shared exponent -> E8M0 range clipping
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    share_exp = _shared_exp_alg0(amax, ele_emax)
    share_exp = torch.where(
        share_exp > _E8M0_MAX_BIASED_EXP,
        torch.full_like(share_exp, float("nan")),
        share_exp,
    )
    share_exp = torch.where(share_exp < -_E8M0_MAX_BIASED_EXP, torch.full_like(share_exp, -float(_E8M0_MAX_BIASED_EXP)), share_exp)
    mxscale_val = _pow2(share_exp)  # [..., n_blocks, 1]

    # Element-level quantization: Descaling -> Private exponent (truncated to the smallest regularization exponent, simulation subnormal) -> Fixed-point rounding -> Restoration
    ret = blocks / mxscale_val
    private_exp = torch.floor(torch.log2(torch.abs(ret) + (ret == 0).to(torch.float32)))
    min_exp = -(2 ** (exp_bits - 1)) + 2
    private_exp = private_exp.clamp_min(min_exp)
    ret = ret / _pow2(private_exp) * (2**mant_bits)
    ret = _round_mantissa(ret, round_mode)
    ret = ret / (2**mant_bits) * _pow2(private_exp)
    max_norm = float(torch.finfo(out_dtype).max)
    ret = ret.clamp(-max_norm, max_norm)
    ret = torch.nan_to_num(ret, nan=0.0)  # NaN -> 0

    # Remove padding within the block and return the axis to its original position
    y = ret.flatten(-2)[..., :n]
    if not tail_axis:
        y = y.movedim(-1, axis)
    y = _to_fp8(y, out_dtype)

    # mxscale layout: Block-scale tensor, quantization axis dimension = n_blocks, other dimensions consistent with x (no complementary/paired/interlacing)
    scale_val = mxscale_val.squeeze(-1)
    if not tail_axis:
        scale_val = scale_val.movedim(-1, axis)
    mxscale = _to_fp8(scale_val, torch.float8_e8m0fnu)

    return y, mxscale
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# Quantization of the mantissa axis MXFP8 (typical scenario for LLM inference)
x = torch.randn(1024, 4096, dtype=torch.bfloat16, device="npu")
y, mxscale = cann_bench.dynamic_mx_quant(
    x, axis=-1, round_mode="rint", dst_type=36, blocksize=32
)
# y.shape = (1024, 4096),         y.dtype = torch.float8_e4m3fn
# mxscale.shape = (1024, 128),    mxscale.dtype = torch.float8_e8m0fnu

# Non-last axis quantization
x = torch.randn(64, 8192, dtype=torch.float16, device="npu")
y, mxscale = cann_bench.dynamic_mx_quant(
    x, axis=0, round_mode="rint", dst_type=36, blocksize=32
)
# y.shape = (64, 8192); mxscale.shape = (2, 8192)

# Downstream inverse quantization (typical usage): Multiply back within the block to mxscale
scale = mxscale.to(torch.float32).repeat_interleave(32, dim=-1)
dequant_x = y.to(torch.float32) * scale
```
