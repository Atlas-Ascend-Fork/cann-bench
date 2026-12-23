# FusedQuantMatMul A8W8 per-token/per-channel GELU_ERF BF16 operator description

## 1. Operator Overview

FusedQuantMatMul integrates matrix multiplication, inverse quantization, floating-point bias, and GELU into one operator. This benchmark selects the A8W8 path commonly used in large language models and Transformer linear layers:`x1` and `x2` As INT8, matrix multiplication uses INT32 to accumulate semantics, followed by per-token `x1Scale` and per-channel `x2Scale` to restore the floating-point result, adding BF16 bias, and executing `gelu_erf` Output BF16.

**Main Use Cases**:

- The quantization linear layer in the Transformer feedforward network is integrated with GELU.
- Decoding, batch decoding, and prefilling of large language model and encoder models.
- A8W8 inference requires the simultaneous use of per-token scale activation and per-channel scale weights.

**Operator Characteristics**:

- Difficulty level: L3 (Quantized MatMul + Dequantization + Bias + Nonlinear Activation)
- Input matrix: INT8 `x1[M,K]` Compared to INT8 `x2[K,N]`
- Dequantization: FP32 `x1Scale[M]` Compared to BF16 `x2Scale[N]`
- Post-integration processing: BF16 floating-point bias and `gelu_erf`
- Output: BF16 `out[M,N]`
- Implementation form: The same set of public APIs and general Kernel processing `M/K/N`differs. Host Tiling generates splitting parameters adaptively based on runtime shape and hardware resources.

This benchmark fixes 2D ND, non-transpose, A8W8, x1 per-token, x2 per-channel, BF16 floating-point bias,`gelu_erf` and BF16 output. Other data types, quantization modes, or integration operations are not covered.

## 2. Operator Definition

### Formula

The input matrix of INT8 is multiplied using INT32 for semantic accumulation:

$$
acc = \operatorname{MatMul}_{INT32}(x1, x2)
$$

`x2Scale` Along N dimensions,`x1Scale` Along M dimensions, then added along the floating-point bias path:

$$
qbmmout
=
\operatorname{FP32}(acc)
\odot x2Scale[None,:]
\odot x1Scale[:,None]
+ bias[None,:]
$$

This benchmark fixedly uses GELU based on an error function:

$$
gelu\_erf(z)
=
\frac{z}{2}
\left(
1+\operatorname{erf}\left(\frac{z}{\sqrt{2}}\right)
\right)
$$

The final output is:

$$
out = \operatorname{BF16}\left(gelu\_erf(qbmmout)\right)
$$

### Procedure

1. **Quantized matrix multiplication**: Convert INT8 `x1` and `x2` according to the semantic accumulation of INT32 as `[M,N]`.
2. **per-channel dequantization**: Translate it into English. Just provide the translated text, no additional explanations needed. `[N]` of BF16 `x2Scale` Broadcast to N dimensions.
3. **Per-token dequantization**: Translate it into English. Just provide the translated text, no additional explanations needed. `[M]` of FP32 `x1Scale` Reshape to `[M,1]` and broadcast to M dimensions.
4. **Floating-point bias**: Translate it into English. Just provide the translated text, no additional explanations needed. `[N]` of BF16 `bias` Addition after broadcasting along the M-dimensional axis. This sequence belongs to the officially defined floating-point bias path, not the INT32 bias path. `(matmul + bias) * scale` path.
5. **GELU and output conversion**: According to `gelu_erf` Calculate the activation value and convert it to BF16 `out`.

## 3. API Specification

### Prototype

```python
cann_bench.fused_quant_mat_mul(
    Tensor x1,
    Tensor x2,
    Tensor x1Scale,
    Tensor x2Scale,
    Tensor bias,
) -> Tensor out
```

In the official aclnn API `fusedOpType` Fixed by the adaptation layer to `"gelu_erf"`This benchmark also fixes the non-transpose and BF16 outputs, so these fixed choices are not exposed as variable attributes.

### Input Parameters

| Parameter | Type | Shape | dtype | Description |
|---|---|---|---|---|
| `x1` | Tensor (required) | `[M,K]` | INT8 | Quantized activation matrix |
| `x2` | Tensor (required) | `[K,N]` | INT8 | Quantized weight matrix |
| `x1Scale` | Tensor (required) | `[M]` | FLOAT32 | Per-token scale of x1, one scaling factor per M row |
| `x2Scale` | Tensor (required) | `[N]` | BFLOAT16 | Per-channel scale of x2, one scaling factor per N columns |
| `bias` | Tensor (required) | `[N]` | BFLOAT16 | Floating-point bias after inverse quantization |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `out` | `[M,N]` | BFLOAT16 | Inverse quantization, bias, and `gelu_erf` Result after fusion |

### Data type combination

| `x1` | `x2` | `x1Scale` | `x2Scale` | `bias` | `out` |
|---|---|---|---|---|---|
| INT8 | INT8 | FLOAT32 | BFLOAT16 | BFLOAT16 | BFLOAT16 |

### Constraints

- `x1` and `x2` Must be a non-empty two-dimensional ND Tensor, and this benchmark fixes it as a continuous, non-transposed input.
- `x1.shape == [M,K]`,`x2.shape == [K,N]`All three logical dimensions must be greater than 0.
- `x1Scale` Must be one-dimensional `[M]`This benchmark does not cover paths that lack the x1 per-token scale.
- `x2Scale` Must be one-dimensional `[N]`This benchmark does not cover `[1]` per-tensor scale.
- `bias` Must be one-dimensional `[N]`This benchmark does not cover cases with no bias, INT32 bias, or three-dimensional batch bias.
- `x1` and `x2` The K-dimensional dimension must be equal.
- In the current non-transposed ND path,`x1` The last dimension K and `x2` The last dimension N must not exceed 65535.
- This benchmark fixes `gelu_erf` The output with BF16, does not cover `gelu_tanh`FP16 output, INT4, batch, transpose, offset, or grouped quantization paths.

### Supported Scope

| Dimension / Parameter | Cases coverage | Remarks |
|---|---:|---|
| `M` | 1~2048 | Single token, batch-decode, prefill, and M-end block |
| `K` | 64~8192 | Common hidden dimensions and `K=65/769` Unaligned end blocks |
| `N` | 33~28672 | Common FFN widths and `N=33/3073` Unaligned end blocks |
| Input dtype | INT8 / INT8 / FP32 / BF16 / BF16 | All cases use the same API combination |
| Output dtype | BFLOAT16 | All cases are fixed |
| `x1` Test value range | `[-1,1]` | Signed small integers, covering negative numbers, zero, and positive numbers |
| `x2` Test value range | `[-5,5]` | Signed small integers, values on the weight expansion side are covered |
| `x1Scale` Test value range | `[0,1]` | Non-negative per-token scale |
| `x2Scale` Test value range | `[0,1]` | Non-negative per-channel scale |
| `bias` Test value range | `[-5,5]` | Covers positive and negative biases |

The above value range is the test data generation strategy for the benchmark, referring to the ranges set for different inputs in existing operator libraries. It is used to cover signed values, zero values, and non-negative scales, while controlling the numerical scale of large K matrix multiplications. These are not the input value range constraints specified in the aclnn API document.

### Adaptive Tiling requirements

The above API and calculation template are shared for all cases. The generated AscendC operator must be based on the runtime environment. `M/K/N` The adaptive planning matrix for target hardware resources includes basic blocks, inter-core tasks, UB / L1 / L2, and last axis processing. These are consumed by the same general Kernel for corresponding tiling data. The implementation can adopt a partitioning strategy different from that of the operator library. There is no requirement to replicate its internal tiling parameters, but it is not allowed to replace the general tiling by enumerating benchmark case shapes and hard-coding corresponding configurations.

## 4. Accuracy Requirements

Use [CANN Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md).

For BF16 `out` Statistical average relative error for MERE and maximum relative error for MARE:

$$
\operatorname{MERE}
=
\operatorname{avg}
\left(
\frac{|actual-golden|}{|golden|+10^{-7}}
\right)
$$

$$
\operatorname{MARE}
=
\max
\left(
\frac{|actual-golden|}{|golden|+10^{-7}}
\right)
$$

`out` It is the ordinary BF16 floating-point output, using `output_dtype` Rules:

| Output | dtype | Threshold | Pass condition |
|---|---|---:|---|
| `out` | BFLOAT16 | `2^-7` | `MERE < 2^-7` And `MARE < 10 * 2^-7` |

## 5. Standard Golden Code

```python
import torch
from torch.nn.functional import gelu as torch_gelu


def fused_quant_mat_mul(
    x1: torch.Tensor,
    x2: torch.Tensor,
    x1Scale: torch.Tensor,
    x2Scale: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """The INT8, per-channel, and gelu_erf paths for FusedQuantMatMul are Golden.

    Args:
        x1: A Tensor with a shape of [M, K] and a dtype of torch.int8.
        x2: A Tensor with a shape of [K, N] and a dtype of torch.int8.
        x1Scale: A per-token scale with a shape of [M] and a dtype of torch.float32.
        x2Scale: A Tensor with a shape of [N] and a dtype of torch.bfloat16.
            per-channel scale。
        bias: A Tensor with a shape of [N] and a dtype of torch.bfloat16.

    Returns:
        A Tensor with a shape of [M, N] and a dtype of torch.bfloat16.

    Calculation formula:
        qbmmout = (x1 @ x2) * x2Scale * x1Scale + bias
        out = gelu_erf(qbmmout)
    """
    # The INT8 matrix multiplication of PyTorch will return INT8, which cannot express the quantization matrix multiplication
    # The INT32 accumulation semantics, therefore, both inputs are converted to INT32 here.
    qbmmout = torch.matmul(x1.to(torch.int32), x2.to(torch.int32))

    # The accumulated result is converted to FP32, and FP32 is used for subsequent scaling, bias addition, and
    # gelu_erf. If we directly calculate INT32 * BF16, PyTorch will result in BF16.
    # The intermediate results are rounded prematurely.
    qbmmout = qbmmout.to(torch.float32) * x2Scale

    # x1Scale is already FP32; x2Scale and bias, although they are BF16, are different from FP32.
    # During the intermediate result calculations, the PyTorch type promotion rules are applied to FP32 calculations.
    qbmmout = qbmmout * x1Scale.unsqueeze(-1)
    qbmmout = qbmmout + bias

    out = torch_gelu(qbmmout, approximate="none")

    # The API output dtype is BF16.
    return out.to(torch.bfloat16)
```

The above code represents the current benchmark's computational semantics and output contract:

- Convert the INT8 input to INT32 to express the INT32 accumulation semantics of the INT8 matrix multiplication in PyTorch;
- The matrix multiplication result is converted to FP32, making BF16 `x2Scale` and `bias` No premature rounding of BF16 occurs during the post-processing stage.
- `x1Scale.unsqueeze(-1)` It is only responsible for converting `[M]` to `[M,1]` to complete the broadcasting.
- `torch_gelu(..., approximate="none")` Corresponding to `gelu_erf`;
- The final conversion of BF16 is part of the public output contract.

Golden is used to define observable mathematical semantics; it does not require the operator to replicate the intermediate calculations and splitting methods of the operator library per instruction.

## 6. Additional Information

### Golden call example

```python
import torch

from golden import fused_quant_mat_mul

M, K, N = 8, 4096, 11008
x1 = torch.randint(-1, 2, (M, K), dtype=torch.int8)
x2 = torch.randint(-5, 6, (K, N), dtype=torch.int8)
x1_scale = torch.rand((M,), dtype=torch.float32)
x2_scale = torch.rand((N,), dtype=torch.float32).to(torch.bfloat16)
bias = (torch.rand((N,), dtype=torch.float32) * 10 - 5).to(torch.bfloat16)

out = fused_quant_mat_mul(x1, x2, x1_scale, x2_scale, bias)

assert out.shape == (M, N)
assert out.dtype == torch.bfloat16
```

### Case Design

`cases.yaml` and `cases.csv` There is a one-to-one correspondence, with a total of 20 positive cases using the same combination of APIs and data types:

- 3 basic or misaligned tail blocks cases;
- 9 LLM decode or batch-decode cases;
- 8 LLM prefill, prefill tail, or long sequence cases;
- It covers M/K/N alignment and misalignment scenarios, including `M=7,K=65,N=33`,`M=17,K=769,N=3073` and `M=257`;
- Covering workloads from single tokens to `M=2048`From the workload of `K=64` to `K=8192`From the workload of `N=33` to `N=28672` The workload;
- `value_range` Declared separately by input name:`x1=[-1,1]`,`x2=[-5,5]`,`x1Scale/x2Scale=[0,1]`,`bias=[-5,5]`The matrix input range will not be incorrectly applied to scale and bias;
- All cases use the same computing template API to verify the runtime adaptive tiling, correctness of tail blocks, and performance across different scales for the generated operators.

Case files do not carry or constrain the tiling choices within the operator library. The generated implementations can design their own adaptive splitting methods, and acceptance is based on API, computational semantics, output accuracy, and performance.

### Implementation of alignment basis

- `docs/aclnnFusedQuantMatmul.md`: Floating-point bias, double scale and `gelu_erf` API formulas and dtype/shape constraints
- `op_kernel/fused_quant_mat_mul.cpp`: FusedQuantMatMul Kernel Entrance
- `quant_batch_matmul_v3_pertoken_basic.h`: INT8 Matrix multiplication and per-token post-processing path
- `quant_batch_matmul_v3_basic_epilogue.h`: FP32 scale, floating-point bias, GELU_ERF and BF16 write-back paths
- `tests/st/aclnnFusedQuantMatmul/executor_aclnnFusedQuantMatmul.py`: PyTorch Precision Comparison Reference

### References

- [CANN 9.0 aclnnFusedQuantMatmul documentation](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/aolapi/context/ops-nn/aclnnFusedQuantMatmul.md)
