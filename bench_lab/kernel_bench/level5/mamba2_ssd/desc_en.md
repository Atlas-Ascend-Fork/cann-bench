# Mamba2Ssd Operator API

## 1. Operator Overview

Mamba2 blockwise State Space Duality (SSD) is the forward computation of a core layer of the Mamba2 architecture. Discretize the continuous state space equations with a per-token time step dt, apply selective state space recurrence, then add group-shared B/C projections (analogous to K/Q in attention, shared within each of the G KV groups) and the per-head residual connection D.

Mathematically, this operator is equivalent to a "linear attention" with exponential decay masks (the name SSD derived from this duality): the correct result can be obtained directly by token-by-token naive recursion, but the calculation is completely serial; efficient implementation requires the use of SSD chunkwise algorithm—breaking the sequence into blocks of chunk_size size, using segsum to attenuate masks within the blocks to convert matmul calculations (using CUBE), and only recursively passing [H, P, N] states between blocks (serial length reduced from L to L/chunk_size).

**Main Use Cases**:
- Mamba2 / Training and prefill inference for hybrid architectures (Jamba, Zamba, Nemotron-H, etc.) LLM
- Long sequence modeling (linear complexity O(L), compared to attention's O(L²))
- State space backbone networks for long sequences such as speech and genomics

**Operator Characteristics**:
- Difficulty level: L5 (FusedComposite)
- Six inputs (x, dt, A, B_mat, C_mat, D_skip) and one output (y)
- Fusion of discretization (exp(dt·A)), external state accumulation, group broadcasting, state reading, and residual jumps
- dt is always positive ([0.001, 0.1]), A is always negative ([-8, -0.5]), ensuring the attenuation coefficient a_t = exp(dt·A) ∈ (0, 1), with stable recursive values under any random input

**Why L5**(About 2 times more difficult than L4/FusedComposite):
- **Reconstructing the chunked algorithm**L4 recursive operators (LSTM / GRU) can be interpreted directly in terms of time steps. This naive recursive algorithm is completely serial and cannot fully utilize CUBE. To achieve high efficiency, it must be rewritten in the SSD block-based form—within each block, construct a segsum lower triangular decay mask L_mat = exp(segsum(dt·A)), and then perform the matmul chain calculation with (C B^T ⊙ L_mat) X. Between blocks, use h_next = decay·h + aggregation of block-state for recursive propagation. This is an algorithm-level reconstruction that is "mathematically equivalent but has a completely different computational structure," and it supersedes SelectiveScan (L4) by including shared B/C groups, outer product states [P, N], and block-dual structures.
- **Residence of massive state tensors**Recursive state h ∈ [B, H, P, N] (P= 64, N= 128 with 8K elements per head in fp32), the retention of UB under inter-block serial dependencies is much more difficult than the [B, hidden] vector state in LSTM.
- **CUBE / VEC deep interlacing**: The matmul operation of three blocks (CB ^T, masked weighting, state reading) and the exp/segsum/broadcast interleaving of VEC. The state must be accumulated to fp32, and the input and output are bf16. Precision and layout transformation are carried out throughout the process.
- **Numerical details**: The segsum function should be calculated in differential form to avoid overflow/underflow. The decay span is large (dt·A ∈ [-0.8, -5e-4]). The multiplication of decays at block boundaries can easily introduce errors.

## 2. Operator Definition

### Formula

Token-by-token recursion ($h_0 = 0$, status $h \in \mathbb{R}^{B \times H \times P \times N}$):

$$
a_t = \exp(dt_t \cdot A), \quad
h_t = a_t \cdot h_{t-1} + dt_t \cdot (B_t \otimes x_t), \quad
y_t = h_t \cdot C_t + D_{skip} \odot x_t
$$

Element-by-element expansion ($b$ is for batch processing,$h$ As the head$g = \lfloor h / (H/G) \rfloor$ For the KV group to which this header belongs):

$$
h_t[b, h, p, n] = e^{dt_t[b,h] \cdot A[h]} \cdot h_{t-1}[b, h, p, n] + dt_t[b,h] \cdot B_t[b, g, n] \cdot x_t[b, h, p]
$$

$$
y_t[b, h, p] = \sum_{n=0}^{N-1} h_t[b, h, p, n] \cdot C_t[b, g, n] + D_{skip}[h] \cdot x_t[b, h, p]
$$

### Substeps of calculation

1. **Discretization**:$a_t = \exp(dt_t \cdot A)$The scalar decay coefficient is applied per header.$A < 0$,$dt > 0$ Ensure $a_t \in (0, 1)$
2. **Group broadcasting**: B_mat / C_mat are composed of `[B, L, G, N]` (shared by H/G headers within the group) `[B, L, H, N]`(Within the group, H/G individuals share resources)
3. **State recursion**:$h_t = a_t \cdot h_{t-1} + dt_t \cdot (B_t \otimes x_t)$, where $B_t \otimes x_t$ For outer product `[P] × [N] → [P, N]`
4. **State Reading**:$y_t = h_t \cdot C_t$(Along the N-dimensional inner product)
5. **Residual skip connection**:$y_t \mathrel{+}= D_{skip} \odot x_t$

### SSD Block dual form (kernel expected implementation, mathematical equivalence)

Divide the sequence into blocks of length Q = chunk_size, denote the logarithmic decay prefix sum within the blocks $\text{cs}_t = \sum_{r \le t} dt_r A$:

- **Within the blocks (diagonal blocks, matmulized)**:$Y^{diag} = \left[ (C X^T)^{(\text{within block})} \odot L \right]$ Transformation, where $L_{ts} = \exp(\text{cs}_t - \text{cs}_s) \cdot \mathbb{1}[t \ge s]$ is the lower triangular decay mask for segsum
- **Aggregation of block tail states**:$h^{blk} = \sum_{s \in \text{block}} \exp(\text{cs}_{end} - \text{cs}_s) \cdot dt_s (B_s \otimes x_s)$
- **Recursion between blocks**:$h_{c} = \exp(\text{cs}^{(c)}_{end}) \cdot h_{c-1} + h^{blk}_c$Serial length L/Q
- **Readout across blocks**:$Y^{cross}_t = \exp(\text{cs}_t) \cdot (h_{c-1} \cdot C_t)$,$y = Y^{diag} + Y^{cross} + D_{skip} \odot x$

`chunk_size` Only constraints the block granularity of the kernel, does not affect the mathematical results; Golden uses naive recursion.

## 3. API Specification

### Prototype

```python
mamba2_ssd(Tensor x, Tensor dt, Tensor A, Tensor B_mat, Tensor C_mat, Tensor D_skip, int chunk_size=256) -> Tensor y
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| x | Tensor | Yes | float32/bfloat16 | [B, L, H, P] | Input sequence, H heads, each head has headdim P |
| dt | Tensor | Yes | float32/bfloat16 | [B, L, H] | Token-by-token, head-by-head time step Δt, always positive (evaluation range [0.001, 0.1]) |
| A | Tensor | Yes | float32/bfloat16 | [H] | Head-by-head state transition scalar (logarithmic decay rate), always negative (evaluation range [-8, -0.5]) |
| B_mat | Tensor | Yes | float32/bfloat16 | [B, L, G, N] | Input projection coefficients (SSM's B), G groups of KV, H/G heads within each group share them |
| C_mat | Tensor | Yes | float32/bfloat16 | [B, L, G, N] | State readout coefficients (SSM's C), G groups of KV, H/G heads within each group share them |
| D_skip | Tensor | Yes | float32/bfloat16 | [H] | Head-by-head residual skip connection coefficient D |
| chunk_size | int | No | - | Scalar | Block size of SSD, default is 256; only constraints the kernel block implementation, does not affect the mathematical results |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| y | Consistent with x | [B, L, H, P] | Output sequence |

### Data Types

| x/dt/A/B_mat/C_mat/D_skip dtype | Output dtype | Internal calculations. |
|--------------------------------|-----------|----------|
| bfloat16 | bfloat16 | fp32 (state h must be saved/accumulated in fp32) |
| float32 | float32 | fp32 |

### Constraints

- The dtype of the six Tensor inputs must be consistent
- `H % G == 0`(Group sharing constraint),`G == H` Eventually reduces to independent B/C for each head,`G == 1` All heads share them
- dt is always positive, A is always negative (guaranteed by the value_range of cases), making $a_t = \exp(dt \cdot A) \in (0, 1)$Recursion without risk of divergence; the operator is not responsible for inputs that violate this agreement
- Recursion state h is saved and accumulated with fp32 accuracy (this is a necessary condition for meeting accuracy standards in bf16 input scenarios)
- `chunk_size` Positive integers, no need for integer division by L (the last block is processed according to its actual length)
- Dimension consistency:`x.shape[0:2] == dt.shape[0:2] == B_mat.shape[0:2] == C_mat.shape[0:2]`,`x.shape[2] == dt.shape[2] == A.shape[0] == D_skip.shape[0] == H`,`B_mat.shape == C_mat.shape`

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 32 | cases.csv measured for 1 to 8 |
| `L`(Sequence length) | 128 ~ 16384 | cases.csv measured for 1024 to 8192 |
| `H`(Header) | 8 ~ 128 | cases.csv measured as 24 (Mamba2 -130M)/64 (1.3B)/80 (2.7B) |
| `P` (headdim) | {32, 64, 128} | cases.csv is measured to be fixed at 64 (Mamba2 is default for the entire suite) |
| `N`(State dimension d_state) | {64, 128} | Measured values of cases.csv are 64 / 128 |
| `G`(Number of groups for KV) | 1 ~ H, H % G == 0 | cases.csv is measured to be 1 / 8 (grouped by GVA) |
| `chunk_size` | {64, 128, 256} | cases.csv is measured to cover all three scenarios, with default being 256 |
| dtype | bfloat16 / float32 | cases.csv measured to cover both cases |
| `x` / `B_mat` / `C_mat` / `D_skip` Value range. | [-1, 1] | Regular random range |
| `dt` Value range. | [0.001, 0.1] | Positive constant, corresponding to the typical range after applying softplus to the real model for dt_bias |
| `A` Value range. | [-8, -0.5] | Negative constant, corresponding to the typical range after applying -exp(A_log) to the real model |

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

**Pass Criteria**(This operator relaxes the threshold):

Long-term recursive chains (L is the maximum value for 8192) result in cumulative errors over time. The block-based implementation of SSD differs from the summation order of the Golden naive recursion, so the standard is moderately relaxed compared to the ecosystem standard:

| Data Types | FLOAT32 | BFLOAT16 |
|----------|---------|----------|
| **Pass Threshold** | 0.001 | 0.02 |

When the average relative error for MERE is less than Threshold, and the maximum relative error for MARE is less than 10 * Threshold, it is considered passed. The output y is the inner product of N terms (with cancellations). The handling of small values and cancellation scenarios is done by the evaluation framework's default standards. The prerequisite for compliance is that the recursive state h of the kernel is saved and accumulated using fp32.

## 5. Standard Golden Code

```python
import torch


def _mamba2_ssd_core(x, dt, A, B_mat, C_mat, D_skip, compute_dtype):
    """Core Calculation: Plain Recursive with Accuracy of compute_dtype"""
    Bsz, L, H, P = x.shape
    G = B_mat.shape[2]
    N = B_mat.shape[3]
    rep = H // G  # Sharing within groups: Each group is broadcasted to H/G heads

    x_f = x.to(compute_dtype)
    dt_f = dt.to(compute_dtype)
    A_f = A.to(compute_dtype)
    D_f = D_skip.to(compute_dtype)
    # B/C is broadcasted to H heads: [B, L, G, N] -> [B, L, H, N]
    B_h = B_mat.to(compute_dtype).repeat_interleave(rep, dim=2)
    C_h = C_mat.to(compute_dtype).repeat_interleave(rep, dim=2)

    # Precompute the coefficients step by step outside the loop
    a = torch.exp(dt_f * A_f.view(1, 1, H))            # Decay coefficient for [B, L, H]
    dtx = dt_f.unsqueeze(-1) * x_f                     # [B, L, H, P] dt_t ⊙ x_t

    h = torch.zeros(Bsz, H, P, N, dtype=compute_dtype, device=x.device)
    y = torch.empty(Bsz, L, H, P, dtype=compute_dtype, device=x.device)
    for t in range(L):
        # h_t = a_t · h_ {t - 1} + dt_t · (B_t ⊗ x_t), outer product [B,H,P,1] × [B,H,1,N]
        h = a[:, t].unsqueeze(-1).unsqueeze(-1) * h \
            + dtx[:, t].unsqueeze(-1) * B_h[:, t].unsqueeze(2)
        # y_t = h_t · C_t (along the N-dimensional inner product) + D_skip ⊙ x_t
        y[:, t] = (h * C_h[:, t].unsqueeze(2)).sum(dim=-1) \
            + D_f.view(1, H, 1) * x_f[:, t]
    return y


def mamba2_ssd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_mat: torch.Tensor,
    C_mat: torch.Tensor,
    D_skip: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """
    Mamba2 SSD Golden Reference (Plain Recursive; Plain Golden = Bench: State of fp32)

    Args:
        x: [B, L, H, P] Input Sequence
        dt: [B, L, H] Token-by-Token, Head-by-Head Time Step Δt (Constant Positive)
        A: [H] Head-by-Head State Transition Scalar (Constant Negative)
        B_mat: [B, L, G, N] Input Projection Coefficients, Shared Within Group
        C_mat: [B, L, G, N] State Reading Coefficients, Shared Within Group
        D_skip: [H] Head-by-Head Residual Jumping Coefficient
        chunk_size: SSD Block Size, Only Constrained for Kernel Block Implementation, Not Used in Plain Recursive of Golden

    Returns:
        y: [B, L, H, P] Output Sequence, dtype Consistent with x
    """
    y = _mamba2_ssd_core(x, dt, A, B_mat, C_mat, D_skip, torch.float32)
    return y.to(x.dtype)


def mamba2_ssd_oracle(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_mat: torch.Tensor,
    C_mat: torch.Tensor,
    D_skip: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _mamba2_ssd_core(x, dt, A, B_mat, C_mat, D_skip, x.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

B, L, H, P, N, G = 4, 2048, 24, 64, 128, 1

x = torch.randn(B, L, H, P, dtype=torch.bfloat16, device="npu")
dt = torch.empty(B, L, H, dtype=torch.bfloat16, device="npu").uniform_(0.001, 0.1)
A = torch.empty(H, dtype=torch.bfloat16, device="npu").uniform_(-8.0, -0.5)
B_mat = torch.randn(B, L, G, N, dtype=torch.bfloat16, device="npu")
C_mat = torch.randn(B, L, G, N, dtype=torch.bfloat16, device="npu")
D_skip = torch.randn(H, dtype=torch.bfloat16, device="npu")

y = mamba2_ssd(x, dt, A, B_mat, C_mat, D_skip, chunk_size=256)
# y.shape: [B, L, H, P]
```

### References

- Dao, T. & Gu, A. (2024). "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality". ICML 2024 (Mamba2/SSD algorithm source)
- Gu, A. & Dao, T. (2023). "Mamba: Linear-Time Sequence Modeling with Selective State Spaces". arXiv:2312.00752
