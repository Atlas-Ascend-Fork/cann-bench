# SwiGlu Operator API

## 1. Operator Overview

Standard SwiGLU activation function (Shazeer 2020 "GLU Variants Improve Transformer"). Input is split into x0/x1 on the specified dimension, and x0 is activated by SiLU (`Swish_1(x) = x · sigmoid(x)`) before gating multiplication with x1.

**Main Use Cases**:
- SwiGLU gating in LLM and FFN (Llama/PaLM/Gemma, etc.)
- Replaces traditional GLU and ReLU FFN, providing smoother gradients and stronger expressive power

**Operator Characteristics**:
- Difficulty level: L1 (Elementwise)
- P2 op: No equivalent API in torch; reference implementation is taken from `torch_npu.npu_swiglu` / ACLNN `aclnnSwiGlu`Both fix the Swish β = 1 (i.e., SiLU)
- Single input, single output, split along the specified dimension + element-level operation

## 2. Operator Definition

### Formula

$$
\text{output} = \text{SiLU}(x_0) \odot x_1 = \left( x_0 \cdot \sigma(x_0) \right) \odot x_1
\quad \text{where} \quad (x_0, x_1) = \text{chunk}(input, 2, \text{dim})
$$

`σ(·)` Sigmoid;`⊙` Element-wise multiplication

> **Note**Historically, Swish has an adjustable parameter β(`Swish_β(x) = x · sigmoid(β·x)`However, SwiGLU is consistent with the mainstream implementations (Llama / PaLM / torch_npu / aclnnSwiGlu).**The fixed value of β is 1.**(Equivalent to SiLU). This specification does not reveal the value of β, which is strictly aligned with the reference implementation.

## 3. API Specification

### Prototype

```python
cann_bench.swi_glu(Tensor input, int dim=-1) -> Tensor output
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| input | Tensor | Required | The input tensor must have an even dimension in dim and size. |
| dim | int64 | -1 | Split the dimensions. |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| output | Have the same rank as the input, with size halved in dim. | The same as the input. | SwiGLU generates an activation output. |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16  | float16  |
| float32  | float32  |
| bfloat16 | bfloat16 |

### Constraints

- The size of the input in dim must be even (otherwise, x0 / x1 cannot be evenly divided).
- `dim` Support for negative indices (e.g., -1 represents the last dimension).
- The output dtype must be the same as the input.
- When processing inputs of FP16 / BF16, the precision is increased to FP32, and then cast back to the original dtype (consistent with ACLNN).
- Special value behavior (scoring follows the golden reference implementation of torch, which calculates step by step): NaN is propagated according to IEEE, and all outputs that depend on this element are NaN; ±Inf is treated as IEEE in arithmetic operations. Note that combinations like 0 ×Inf, Inf−Inf result in NaN (for example, when x=−Inf, the SiLU branch is −Inf × 0 = NaN); comparisons are based on NaN == NaN, with Inf matching signs.

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `rank(input)` | 2 ~ 8 | cases.csv has been tested on dimensions ranging from 2 to 5. |
| The size of each dimension. `dim_i` | ≥ 2 (dimensions must be even for splitting). | cases.csv has been tested on dimensions of up to 1, 000, and 003. |
| Total number of elements in the tensor. | 1 ~ 2^30 | cases.csv has been tested on dimensions of up to approximately 134M (8192 × 16384). |
| `dim` | -rank(input) ~ rank(input)-1 | cases.csv has been tested on dimensions of dim= -1 / 0 / 1 / 2. |

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**:

1. Average relative error (MERE): average of relative errors among samples.
2. Maximum relative error (MARE): maximum value of relative errors among samples.

**Pass Criteria**:

| Data Types | FLOAT16 | BFLOAT16 | FLOAT32 |
|----------|---------|----------|---------|
| **Pass Threshold** | 2^-10 | 2^-7 | 2^-13 |

If MERE < Threshold, and MARE < 10 × Threshold, then it is considered passed.


## 5. Standard Golden Code

```python
import torch
import torch.nn.functional as F


def swi_glu(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Standard Torch Golden reference implementation with SwiGLU activation (P2 op).

    Formula: output = silu(x0) * x1 = (x0 * sigmoid(x0)) * x1
    Where x0, x1 = input.chunk (2, dim=dim).
    """
    out_dtype = input.dtype
    x = input.to(torch.float)
    x0, x1 = x.chunk(2, dim=dim)
    output = F.silu(x0) * x1
    return output.to(out_dtype)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1024, 2048, dtype=torch.float32, device="npu")
y = cann_bench.swi_glu(x, dim=-1)         # Output shape: [1024, 1024]

x = torch.randn(8192, 16384, dtype=torch.float16, device="npu")
y = cann_bench.swi_glu(x, dim=0)          # Output shape: [4096, 16384]
```
