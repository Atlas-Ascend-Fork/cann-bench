# DequantSwigluQuant Operator API

## 1. Operator Overview

For the input tensor x**Dequantization → SwiGLU activation → Per-token Quantization**
Three-step fusion, output the quantized result y and per-token scale**Simplified version**Only the commonly used for production inference is retained
5 parameters,**Only dynamic quantization**; does not expose group_index (MoE group routing), swiglu_mode variants,
bias, quant_offset, quant_mode (fixed as dynamic per-token), etc.

**Main Use Cases**
- Large language model inference FFN layer W8A8 quantization acceleration (int32 + per-token dequant + SwiGLU + requantization)
- Integrated acceleration from BF16 to INT8 (eliminating intermediate dequant/quant memory overhead)

**Operator Characteristics**
- Difficulty level: L3 (FusedComposite)
- Main input `x`, optionally 3 tensors`weight_scale`, `activation_scale`, `quant_scale`)
- Dual output `(y, scale)`: Quantization result + per-token scale
- Only supports dynamic quantization (per-token max → scale)
- Last dimension of input must be even `2H` Must be even

## 2. Operator Definition

### Formula

Let x ∈ ℝ^[TokensNum, 2H], divide it into two halves along the last dimension:

$$
A = x[\,..., : H],\qquad B = x[\,..., H:\,]
$$

**Step 1 — inverse quantization**:

$$
\text{dequantOut} = \begin{cases}
\bigl(x \cdot \text{weight\_scale}\bigr) \cdot \text{activation\_scale.unsqueeze(-1)} & x \in \text{int32} \\
x.\text{float}() & x \in \text{bfloat16} \cup \text{float16}
\end{cases}
$$

**Step 2 — SwiGLU activation**(Consistent with official API):

| `activate_left` | Formula |
|:--:|---|
| `False`(Default) | `swiglu_out = SiLU(B) * A` |
| `True` | `swiglu_out = SiLU(A) * B` |

**Step 3 — smooth quant coefficient (optional)**:

$$
\text{swiglu\_out} = \text{swiglu\_out} \cdot \text{quant\_scale}
$$

`quant_scale` Shape `[1, H]`, broadcast to `[TokensNum, H]`When it is None, skip it.

**Step 4 — dynamic quantization (per-token)**:

$$
s_i = \max_j |\text{swiglu\_out}_{i,j}|\, /\, 127,\qquad
y_{i,j} = \text{clamp}\bigl(\,\text{round}(\text{swiglu\_out}_{i,j} / s_i),\ -128,\ 127\,\bigr) \in \text{int8}
$$

`scale` Output the Shape variable of each token $s_i$ (float32).

## 3. API Specification

### Prototype

```python
cann_bench.dequant_swiglu_quant(
    Tensor x,
    Tensor? weight_scale=None,
    Tensor? activation_scale=None,
    Tensor? quant_scale=None,
    bool   activate_left=False,
) -> (Tensor y, Tensor scale)
```

### Shape variables

| Variable | Meaning |
|---|---|
| `TokensNum` | Number of tokens (≥0)|
| `H` | Size of the last dimension output (`x` Half of the last dimension, >0)|

### Input Parameters

| Parameter | Type | shape | dtype | Required | Description |
|---|---|---|---|:--:|---|
| `x` | Tensor | `[TokensNum, 2H]` | int32 / bfloat16 / float16 | ✓ | Main input; the last axis must be even |
| `weight_scale` | Tensor | `[1, 2H]` | float32 | Required when x = int32 | Inverse quantization coefficient for weighted quantization |
| `activation_scale` | Tensor | `[TokensNum]` | float32 | Required when x = int32 | Inverse quantization coefficient per token |
| `quant_scale` | Tensor | `[1, H]` | float32 | Optional | Smooth quantization coefficient (only for float32)|
| `activate_left` | bool | — | — | Optional (default is False) | False = `SiLU(B)*A`; True = `SiLU(A)*B` |

### Output

| Parameter | shape | dtype | Description |
|---|---|---|---|
| `y` | `[TokensNum, H]` | int8 | Output after quantization |
| `scale` | `[TokensNum]` | float32 | Quantization scale per token (max abs / 127) |

### Supported data types

| `x` Input dtype | `weight_scale` / `activation_scale` | `quant_scale` | `y` | `scale` |
|---|---|---|---|---|
| int32 | **Must be provided** (float32 / float32) | Optional: float32 | int8 | float32 |
| bfloat16 | **Must be None** | Optional: float32 | int8 | float32 |
| float16 | **Must be None** | Optional: float32 | int8 | float32 |

### Constraints

- `x.shape[-1]` Must be**Even**;`x` Must be 2D
- `x` When it is int32,`weight_scale` and `activation_scale` Must not be None
- `x` When it is bfloat16 / float16,`weight_scale` and `activation_scale` Must be None
- `quant_scale` Only float32 dtype is supported; fp16 / bf16 will cause runtime errors when called on CANN 850
- Output `y` Only int8`scale` Only float32
- This API only supports**Inference scenarios**And**Graph-based modes**Calls
- Supported chips: Atlas A2 / Atlas 800I A2 / A200I A2 / Atlas A3 series.

### Parameters not supported (relative to the official API)

The following parameters `tasks` Simplified version**Not exposed**The default values are taken when calling the underlying operator:

| Parameter | Default | Purpose / Reason for Non-Disclosure |
|---|---|---|
| `quant_mode` | 1 (pinned dynamic)| In the CANN and 850 tests, the static mode exhibits an identity scale, and the scale returns uninitialized memory, making it not suitable for production use. |
| `bias` | None | Bias for x; can be performed outside the operator. |
| `quant_offset` | None | Quantization offset; in production deployments, it is almost always 0. |
| `group_index` | None | MoE group routing. |
| `swiglu_mode` | 0 | 0 = traditional SwiGLU; 1 = variant (with clamp + alpha + bias).|
| `clamp_limit` | 7.0 | Only the variant SwiGLU takes effect. |
| `glu_alpha` | 1.702 | Only the variant SwiGLU takes effect. |
| `glu_bias` | 1.0 | Only the variant SwiGLU takes effect. |

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `TokensNum` (`x` For the 0 dimension. | 1 ~ 65536 | cases.csv is measured against 127 ~ 32768.`activation_scale` The length must be equal to TokensNum. |
| `2H` (`x` Last dimension. | 2 ~ 16384 | cases.csv is measured against 64 ~ 8194.**Must be even**;`weight_scale` The shape must be… `[1, 2H]` |
| `H`(Output the last dimension). | 1 ~ 8192 | Derived from… `2H/2` ;`quant_scale` The shape must be… `[1, H]` |
| `activate_left` | {false, true} | Two values tested for cases.csv; false=.`SiLU(B)*A`, true=`SiLU(A)*B` |

Constraints:`x` Must be a 2D tensor.`x.dtype=int32` when `weight_scale` and `activation_scale` Must not be None at the same time; otherwise, both must be None.`quant_scale` Only float32 is supported.

## 4. Accuracy Requirements

Since the output `y` is int8 (there is a tendency for ±1 rounding errors), the classic quantization operator method is used for determination:

| Output | Verification method. | By threshold. |
|---|---|---|
| `y` (int8) | Compare with the golden value element by element, allowing… `\|diff\| ≤ 1` Elements with a proportion < 1e-3. | — |
| `scale` (float32) | Relative floating-point error. | rtol = 1e-3, atol = 1e-5 |

Reference.[Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md).

## 5. Standard Golden Code

See the same directory for details. `golden.py`Core logic:

```python
def dequant_swiglu_quant(x, weight_scale=None, activation_scale=None,
                        quant_scale=None, activate_left=False):
    # Step 1: dequant
    if x.dtype == torch.int32:
        d = x.float() * weight_scale.float()
        d = d * activation_scale.float().unsqueeze(-1)
    else:  # bfloat16
        d = x.float()
    # Step 2: swiglu
    A, B = d[..., :d.shape[-1]//2], d[..., d.shape[-1]//2:]
    silu = torch.nn.functional.silu
    out = silu(A)*B if activate_left else silu(B)*A
    # Step 3: smooth quant
    if quant_scale is not None:
        out = out * quant_scale.float()
    # Step 4: dynamic per-token int8 quantize
    s = (out.abs().amax(-1) / 127.0).clamp_min(1e-12)         # [TokensNum]
    y = torch.clamp((out / s.unsqueeze(-1)).round(), -128, 127).to(torch.int8)
    return y, s.to(torch.float32)
```

## 6. Additional Information

### Examples

```python
import torch, torch_npu

# Path A: x = bfloat16, no weight_scale, pure SwiGLU + dynamic quantization
x = torch.randn(2048, 4096, dtype=torch.bfloat16, device="npu")
y, scale = torch_npu.npu_dequant_swiglu_quant(x, quant_mode=1)
# y: [2048, 2048] int8, scale: [2048] float32

# Path B: x = int32 (W8A8 inverse quantization path) + smooth quantization
x  = torch.randint(-128, 127, (1024, 4096), dtype=torch.int32, device="npu")
ws = torch.randn(1, 4096, dtype=torch.float32, device="npu")     # weight_scale
as_ = torch.randn(1024,    dtype=torch.float32, device="npu")    # activation_scale
qs = torch.randn(1, 2048, dtype=torch.float32, device="npu")     # quant_scale
y, scale = torch_npu.npu_dequant_swiglu_quant(
    x, weight_scale=ws, activation_scale=as_, quant_scale=qs, quant_mode=1)
```

> Note:`tasks` Exposed APIs are not accepted. `quant_mode` Parameters; when calling the underlying torch_npu
> Fixed to be passed by the reference function `quant_mode=1`.

### References

- Official CANN operator documentation: [aclnnDequantSwigluQuant](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/API/aolapi/context/ops-nn/aclnnDequantSwigluQuant.md)
- torch_npu binding:`python -c "import torch_npu; print(torch_npu.npu_dequant_swiglu_quant.__doc__)"`

### Related operators

- `torch_npu.npu_swiglu_quant` —— SwiGLU without inverse quantization + quantization
- `torch_npu.npu_grouped_matmul_swiglu_quant_v2` —— Higher-level fusion operators including GEMM
