# GroupedMatmulSwigluQuant Operator API

## 1. Operator Overview

Group matrix multiplication (GroupedMatmul / GMM), dequantization, SwiGLU activation and requantization fusion operator, combining four steps into one Kernel call to reduce intermediate data transfer. Semantic alignment `torch_npu.npu_grouped_matmul_swiglu_quant_v2` Default configuration.

**Main Use Cases**:
- In large language models, the first half of the FFN layer (Gate+Up projection + SwiGLU + quantization) follows the MoE structure (Mixture of Experts).
- Overall fusion of GMM → activation → requantization in the quantization inference pipeline.
- After token grouping and routing, each group of tokens uses high-performance inference with independent expert weights.

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Multi-input, dual-output; involves GMM, per-token / per-channel dequantization, SwiGLU, requantization
- Activation and weights are both int8 (x has completed per-token quantization), output is int8 + float32 scale

## 2. Operator Definition

### Formula

$$
\begin{aligned}
&\text{For each expert } g \in [0, E),\ \text{use } group\_list\ (\text{cumsum}) \text{ to select the token rows } rows_g \text{ for that expert}: \\
&mm_g = x[rows_g] \cdot weight[g] \\
&deq_g = mm_g \odot x\_scale[rows_g] \odot weight\_scale[g] \\
&\text{Combine all groups to obtain } deq \in \mathbb{R}^{M \times N} \\
&left, right = \text{split}(deq,\ \text{last\_dim}/2) \\
&act = \text{SiLU}(left) \odot right \\
&y,\ y\_scale = \text{PerTokenQuant}(act)
\end{aligned}
$$

### Step breakdown

1. **Group matrix multiplication (GMM)**:`group_list` Using cumsum semantics, dividing `x` of `M` rows into `E` experts; the `g` group of tokens and `weight[g]` perform matrix multiplication.
2. **Dequantization (Dequant)**: Left per-token + Right per-channel`deq[i, j] = mm[i, j] * x_scale[i] * weight_scale[g(i), j]`.
3. **SwiGLU**: Split in half along the last dimension, `left, right`: Calculate, `SiLU(left) * right`: Output width is halved to `N/2`.
4. **Quantization (Quant)**: per-token,`y_scale[i] = max_j|act[i, j]| / 127`,`y[i, j] = clamp(round(act[i, j] / y_scale[i]), -128, 127)`.

## 3. API Specification

### Prototype

```python
cann_bench.grouped_matmul_swiglu_quant(
    Tensor x,
    Tensor weight,
    Tensor weight_scale,
    Tensor x_scale,
    int[] group_list,
) -> (Tensor y, Tensor y_scale)
```

### Input Parameters

| Parameter | Type | Shape | Description |
|------|------|-------|------|
| x | Tensor (int8) | `[M, K]` | Activation matrix (left matrix of GMM, per-token quantization completed), allows discontinuous |
| weight | Tensor (int8) | `[E, K, N]` | expert weights (right matrix of GMM)|
| weight_scale | Tensor (float32) | `[E, N]` | Weight per-channel dequantization factor |
| x_scale | Tensor (float32) | `[M]` | Activation per-token dequantization factor |
| group_list | List[int] | Length `E` | Cumulative sum of tokens for each expert (cumsum); attribute parameters, passed as a Python integer list (not a Tensor, does not occupy device memory) |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[M, N/2]` | int8 | Per-token int8 quantization result after SwiGLU |
| y_scale | `[M]` | float32 | Output per-token dequantization factor |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| x: int8; weight: int8; *_scale: float32; group_list: List[int] (attributes, not a Tensor) | y: int8; y_scale: float32 |

### Constraints

- `x` of `K` Dimension must match `weight` of `K` Dimension consistency.
- `weight` The last dimension of. `N` Must be even, so that SwiGLU can be split in half.
- `group_list` A cumsum sequence, with a length of. `E`The final cumulative value must not exceed. `M`.
- Output `y` Will be truncated to. `[-128, 127]`.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `M`(TokensNum, total number of tokens) | 1 ~ 8192 | cases.csv measured for 32 to 4096 |
| `E`(Number of experts) | 1 ~ 64 | cases.csv measured against 1 / 2 / 4 / 8 / 16;`group_list` The length is equal to. `E` |
| `K`(Input hidden dimension) | 64 ~ 8192 | cases.csv measured against 256 ~ 7168; it is recommended that 16 be aligned (it is also possible that 1040 = 16 × 65) |
| `N`(Output width of GMM, before splitting of SwiGLU) | 64 ~ 16384 | cases.csv measured value of 512 to 10240; must meet the requirements `N % 2 == 0`After splitting, the output width of SwiGLU is `N/2` |
| `N/2`(Output width of SwiGLU) | 32 ~ 8192 | Derived from… `N` Derived, cases.csv measured against 256 ~ 5120 (e.g., if N = 1056, then N / 2 = 528) |
| `group_list[i]` | 0 ~ `M` | A monotonic non-decreasing sequence of cumsum;`group_list[-1] == M`It is allowed for certain groups to be empty (when adjacent values are equal, see case 7). |
| `x` value_range (int8) | [-128, 127] | cases.csv measured against the main set [-128, 127]; case 20 is narrowed down to [-32, 32] (to prevent K = 4096 from overflowing) |
| `weight` value_range (int8) | [-128, 127] | cases.csv measured against a fixed [-128, 127] |
| `weight_scale` / `x_scale` value_range (float32) | (0, 1] | cases.csv measured against [1e-4, 1e-3] / [1e-3, 1e-2] / [1e-2, 1e-1]; the requirement is that it is strictly positive |

Constraints:

- `weight.shape[1] == x.shape[1] == K`,`weight.shape[0] == weight_scale.shape[0] == len(group_list) == E`.
- `N % 2 == 0`(SwiGLU split in half along the last dimension)
- `group_list` Strictly meets `0 ≤ group_list[0] ≤ group_list[1] ≤ ... ≤ group_list[E-1] == M`.
- `x_scale.numel() == M`, and length matching with `x` The token dimension is strictly aligned.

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
from typing import Tuple


def grouped_matmul_swiglu_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list,  # List[int] (attribute parameters, cumsum semantics)
) -> Tuple[torch.Tensor, torch.Tensor]:
    M, K = x.shape
    E, _, N = weight.shape
    N_out = N // 2
    ends = list(group_list)
    starts = [0] + ends[:-1]

    dequant = torch.empty((M, N), dtype=torch.float32, device=x.device)
    x_scale_f = x_scale.float()
    for g in range(E):
        s, e = starts[g], ends[g]
        if s == e:
            continue
        mm = torch.matmul(x[s:e].float(), weight[g].float())
        xs = x_scale_f[s:e].unsqueeze(1)
        ws = weight_scale[g].float().unsqueeze(0)
        dequant[s:e] = mm * xs * ws

    left, right = dequant[..., :N_out], dequant[..., N_out:]
    act = torch.nn.functional.silu(left) * right

    eps = torch.finfo(torch.float32).tiny
    y_scale = act.abs().amax(dim=-1).clamp_min(eps) / 127.0
    y = torch.clamp(torch.round(act / y_scale.unsqueeze(1)), -128, 127).to(torch.int8)
    return y, y_scale.to(torch.float32)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

M, K, N, E = 64, 256, 512, 4

x = torch.randint(-128, 127, (M, K), dtype=torch.int8, device="npu")
weight = torch.randint(-128, 127, (E, K, N), dtype=torch.int8, device="npu")
weight_scale = torch.rand(E, N, dtype=torch.float32, device="npu") * 0.01
x_scale = torch.rand(M, dtype=torch.float32, device="npu") * 0.01
# Cumsum semantics: four groups of cumulative 16 / 32 / 48 / 64 (attribute parameters, Python integer list)
group_list = [16, 32, 48, 64]

y, y_scale = cann_bench.grouped_matmul_swiglu_quant(
    x, weight, weight_scale, x_scale, group_list,
)
```

### References

- `torch_npu.npu_grouped_matmul_swiglu_quant_v2`: <https://www.hiascend.com/document/detail/zh/Pytorch/730/apiref/torchnpuCustomsapi/docs/context/torch_npu-npu_grouped_matmul_swiglu_quant_v2.md>
