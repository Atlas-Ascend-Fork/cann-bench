# SelectiveScan Operator API

## 1. Operator Overview

The core operator of the Mamba architecture (S6, Selective State Space Model). The state space model performs sequence mixing with linear time complexity, serving as an efficient alternative to the attention mechanism in long-sequence scenarios. S6 introduces a "selective" mechanism on top of the classic SSM—discretizing step sizes delta, input projection B, and output projection C are all tensors dependent on inputs, allowing the model to selectively remember or forget information based on content. SelectiveScan integrates discretization, temporal dimension recursive scanning, output projection, skip connection, and SiLU gating into a single operator.

**Main Use Cases**:
- Core calculations of state space language models like Mamba-130M/1.4B/2.8B (once per layer)
- Linear complexity sequence mixing that replaces attention in long-sequence modeling (genomics, audio, time series)
- SSM branch in hybrid architectures like Mamba/Transformer (e.g., Jamba)

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Seven inputs, single output, integrating element-by-element discretization (exp), first-order linear recursion in time dimension, state dimension reduction, and SiLU gating
- In the time dimension L, there are real data dependencies (h_t depends on h_ {t-1}), requiring kernel-side chunk-wise scanning or parallel prefix scanning to break the serial bottleneck—this is the main challenge of this operator
- The state dimension N is very small (typical 16), resulting in low computational intensity per step. Recursive scheduling and memory organization are key to optimization
- delta is strictly positive, A is strictly negative (guaranteed by value_range), ensuring dA = exp(delta·A) ∈ (0, 1). This ensures recursive contraction and numerical stability

## 2. Operator Definition

### Formula

**Discretization**(Simplified form of ZOH, element-by-element):

$$
\overline{A}[b,l,d,n] = \exp(\Delta[b,l,d] \cdot A[d,n]) \qquad
\overline{B}u[b,l,d,n] = \Delta[b,l,d] \cdot B[b,l,n] \cdot u[b,l,d]
$$

**Temporal dimension recursive scanning** ($h_0 = 0$, along with $l = 1 \dots L$):

$$
h_l = \overline{A}_l \odot h_{l-1} + \overline{B}u_l
$$

**Output projection + skip connection**(State dimension N reduction):

$$
y[b,l,d] = \sum_{n=1}^{N} C[b,l,n] \cdot h[b,l,d,n] + D_{skip}[d] \cdot u[b,l,d]
$$

**SiLU gating**:

$$
y = y \odot \text{SiLU}(z), \qquad \text{SiLU}(z) = z \cdot \sigma(z)
$$

### Substeps of calculation

1. **Discrete dA**:`dA = exp(einsum('bld,dn->bldn', delta, A))`, discretizing the continuous state transition matrix A according to input dependency step size delta
2. **Discrete dBu**:`dBu[b,l,d,n] = delta[b,l,d] * B_mat[b,l,n] * u[b,l,d]`Input injection items
3. **Recursive scanning**Along the time dimension `h_t = dA_t ⊙ h_{t-1} + dBu_t`The hidden state shape is [B, D, N]
4. **Output projection**:`y_t = einsum('bdn,bn->bd', h_t, C_t)`Reducing the state dimension back to the feature space
5. **Jump connection and gating**:`y = (y + D_skip * u) * SiLU(z)`

### Characteristics of parallelization

- Recursion becomes**First-order linear recursion**:$h_l = a_l h_{l-1} + b_l$ Satisfies associative law ($(a_1,b_1)\circ(a_2,b_2)=(a_1 a_2,\ a_2 b_1 + b_2)$), which can be implemented using parallel prefix scanning or blockwise serialization + state transfer between blocks
- dA / dBu are four-dimensional intermediate quantities for [B, L, D, N]. The integrated implementation should be generated block by block to avoid falling into the disk
- delta > 0 and A < 0 ensure that dA ∈ (0, 1). The values are stable in any scanning order (serial / block-based / tree-like)

## 3. API Specification

### Prototype

```python
selective_scan(Tensor u, Tensor delta, Tensor A, Tensor B_mat, Tensor C_mat, Tensor D_skip, Tensor z) -> Tensor y
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| u | Tensor | Yes | bfloat16/float16/float32 | [B, L, D] | Input sequence features |
| delta | Tensor | Yes | Consistent with u | [B, L, D] | Discrete step size Δ for input dependencies,**Strictly positive**(Evaluation of value_range and [0.001, 0.1]) |
| A | Tensor | Yes | Consistent with u | [D, N] | Continuous domain state transition matrix,**Strictly negative**(Evaluation of value_range and [-1, -0.01]) |
| B_mat | Tensor | Yes | Consistent with u | [B, L, N] | Input dependency input projection matrix B |
| C_mat | Tensor | Yes | Consistent with u | [B, L, N] | Input dependency output projection matrix C |
| D_skip | Tensor | Yes | Consistent with u | [D] | Jump connection scaling factor |
| z | Tensor | Yes | Consistent with u | [B, L, D] | SiLU gating branch input |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| y | Consistent with u | [B, L, D] | Selective scanning of output sequences |

### Data Types

| u/delta/A/B_mat/C_mat/D_skip/z dtype | Output dtype | Internal calculations. |
|--------------------------------------|-----------|---------|
| bfloat16 | bfloat16 | fp32 |
| float16 | float16 | fp32 |
| float32 | float32 | fp32 |

### Constraints

- The dtype of the seven inputs must be consistent. The output dtype must be consistent with the inputs
- delta must be strictly positive, and A must be strictly negative. Together, they ensure that dA = exp(delta·A) ∈ (0, 1). The values are stable in recursive contraction and any scanning order (the evaluation framework randomly generates inputs independently according to value_range, and the above symbol constraints are ensured by value_range)
- The shapes of u, delta, and z must be exactly the same ([B, L, D]); the shapes of B_mat and C_mat must also be exactly the same ([B, L, N]).
- The first dimension of A, the length of D_skip, must equal D; the second dimension of A is the state dimension N.
- The initial value of the hidden state in h_0 = 0, which is not used as input.
- Recursion is performed sequentially along the time dimension L. The output of y[:, l] depends only on inputs where l' ≤ l (causal relationship).
- Internal calculations (exp, recursive accumulation, reduction, gating) are all performed in fp32. Low-precision inputs are converted to high-precision calculations before being output back to the original data type.

### Supported Scope

| Dimension / Parameter | Supported values: | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 32 | Hot spot range: 1 ~ 8 |
| `L`(Sequence length) | 1 ~ 8192 | Hot spot enumeration: 512/1024/2048/4096; includes non-aligned values |
| `D`(Feature dimension, model d_inner) | 1 ~ 8192 (including non-aligned/quantitative values) | Hot spot enumeration {768, 2048, 5120}: Mamba-130M/Mamba-1.4B/Mamba-2.8B |
| `N`(State dimension d_state) | 1 ~ 256 | Hot spot value 16 (default for Mamba series); the kernel should not hardcode N=16 |
| `delta` Value range. | [0.001, 0.1] | Must be strictly positive |
| `A` Value range. | [-1, -0.01] | Must be strictly negative |
| Other input values | Typical [-1, 1] | u/B_mat/C_mat/D_skip/z; robust cases use limited variants (ranging from ±1e-4 to ±1e4) |
| dtype | bfloat16 / float16 / float32 | Covers all three types of cases.csv |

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


def _selective_scan_core(u, delta, A, B_mat, C_mat, D_skip, z, compute_dtype):
    """Core computation: Execute discretization + recursive scanning + gating with compute_dtype accuracy."""
    u_f = u.to(compute_dtype)
    delta_f = delta.to(compute_dtype)
    A_f = A.to(compute_dtype)
    B_f = B_mat.to(compute_dtype)
    C_f = C_mat.to(compute_dtype)
    D_f = D_skip.to(compute_dtype)
    z_f = z.to(compute_dtype)

    Bsz, L, D = u_f.shape
    N = A_f.shape[1]

    # Recursive scanning in the time dimension: Step-by-step calculation to avoid materializing large tensors like [B, L, D, N] into dA / dBu
    h = torch.zeros(Bsz, D, N, dtype=compute_dtype, device=u.device)
    ys = []
    for t in range(L):
        # Discretization: dA_t = exp(delta_t ⊗ A), dBu_t = delta_t ⊗ B_t ⊗ u_t
        dA_t = torch.exp(delta_f[:, t].unsqueeze(-1) * A_f)                          # [B, D, N]
        dBu_t = (delta_f[:, t] * u_f[:, t]).unsqueeze(-1) * B_f[:, t].unsqueeze(1)   # [B, D, N]
        # Recursion: h_t = dA_t ⊙ h_ {t- 1 } + dBu_t
        h = dA_t * h + dBu_t
        # Output projection: y_t = C_t · h_t (state dimension N reduction)
        ys.append(torch.einsum('bdn,bn->bd', h, C_f[:, t]))                          # [B, D]
    y = torch.stack(ys, dim=1)                                                       # [B, L, D]

    # Jump connection + SiLU gating
    y = y + D_f * u_f
    y = y * (z_f * torch.sigmoid(z_f))
    return y


def selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B_mat: torch.Tensor,
    C_mat: torch.Tensor,
    D_skip: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """
    Mamba S6 selective state space scanning (plain golden = bench: internally calculated with fp32)

    Args:
        u: Input sequence features of [B, L, D]
        delta: Discretization step Δ of [B, L, D] (strictly positive)
        A: State transition matrix of continuous domain of [D, N] (strictly negative)
        B_mat: Input projection matrix of [B, L, N] (input-dependent)
        C_mat: [B, L, N] Output projection matrix (input-dependent)
        D_skip: [D] Jump connection scaling factor
        z: [B, L, D] SiLU Gating branch input

    Returns:
        y: [B, L, D] Selective scanning output, dtype consistent with input
    """
    y = _selective_scan_core(u, delta, A, B_mat, C_mat, D_skip, z, torch.float32)
    return y.to(u.dtype)


def selective_scan_oracle(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B_mat: torch.Tensor,
    C_mat: torch.Tensor,
    D_skip: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _selective_scan_core(u, delta, A, B_mat, C_mat, D_skip, z, u.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

B, L, D, N = 4, 1024, 768, 16  # Mamba-130M configuration

u = torch.randn(B, L, D, dtype=torch.bfloat16, device="npu")
delta = torch.empty(B, L, D, dtype=torch.bfloat16, device="npu").uniform_(0.001, 0.1)
A = torch.empty(D, N, dtype=torch.bfloat16, device="npu").uniform_(-1.0, -0.01)
B_mat = torch.randn(B, L, N, dtype=torch.bfloat16, device="npu")
C_mat = torch.randn(B, L, N, dtype=torch.bfloat16, device="npu")
D_skip = torch.randn(D, dtype=torch.bfloat16, device="npu")
z = torch.randn(B, L, D, dtype=torch.bfloat16, device="npu")

y = selective_scan(u, delta, A, B_mat, C_mat, D_skip, z)
# y.shape: [B, L, D]
```
