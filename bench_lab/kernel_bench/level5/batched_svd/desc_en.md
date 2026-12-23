# BatchedSvd Operator API

## 1. Operator Overview

Batch economy singular value decomposition (economy SVD) operator: computes simultaneously for a batch of M × N (M ≥ N) matrices $A = U \,\text{diag}(S)\, V^T$Outputs orthogonal left singular vectors U, descending order of non-negative singular values S, and right singular vector V. Singular vectors in SVD have non-uniqueness in sign, but this operator defines certainty**Sign normalization convention**(See section 2), to enable element-by-element comparison of outputs from different implementations (LAPACK divide-and-conquer / unilateral Jacobi)

**Main Use Cases**:
- Pre-coding of batch channel matrices in large-scale MIMO communication / Beamforming (small matrix for each subcarrier)
- Array signal processing (MUSIC/ESPRIT subspace decomposition, radar fast-shot covariance analysis)
- Data whitening (ZCA/PCA whitening) and batch least squares
- Low-rank decomposition and rank truncation of LoRA weight increment ΔW

**Operator Characteristics**:
- Difficulty level: L5 (NumericalStable)
- Single input (a) Three outputs (u, s, v)
- Iterative numerical algorithms: Expected to be used for the kernel under test**Unilateral Jacobi rotation**Iteration until convergence (convergence criterion: off-diagonal norm / inter-column inner product below threshold), number of iterations depends on data
- Output is normalized by symbols, results are deterministic and comparable under any continuous random input of [-1, 1]

**Why L5**(About 2 times more difficult than L4/FusedComposite):
- **Number of iterations that depends on data**: The Jacobi scan converges until convergence. The number of sweeps depends on the spectral distribution of the input matrix. The kernel must implement a dynamic control flow of "iteration - convergence check - early exit". The computational cost of the L1 ~ L4 operators is completely determined during compilation.
- **Hardware for convergence control flow**The convergence criterion requires global reduction (off-diagonal norm) followed by broadcast decision-making. On multi-core AI Cores, this implies inter-core synchronization or scalar loop control. It is one of the most challenging structures to map to CUBE/VEC parallel processing architectures.
- **Rotation for pairing scheduling**: For each sweep of the unilateral Jacobi method, N(N - 1)/2 pairs of columns need to be traversed; parallel implementation requires round-robin pairing scheduling (each round, N/2 non-intersecting pairs of columns are rotated in parallel). The pairing table itself represents a permutation network design problem.
- **Dense numerical details**: Calculation of rotation angle (τ = (β - α)/2 γ's stable formula), early skipping of extremely small off-diagonal elements, post-processing of singular value sorting and sign normalization. Throughout the process, fp32 ensures that orthogonality does not degenerate.
- In contrast, the L4 fusion operator is simply a "sequence of deterministic sub-steps". The difficulty of this operator lies in the algorithm structure itself.

## 2. Operator Definition

### Formula

$$
A = U \cdot \text{diag}(S) \cdot V^T, \quad
U^T U = I_N, \quad V^T V = I_N, \quad
S_1 \ge S_2 \ge \cdots \ge S_N \ge 0
$$

- U ∈ [B, M, N]: Left singular vector (column-orthogonal).
- S ∈ [B, N]: Singular value, descending order, non-negative.
- V ∈ [B, N, N]: Right singular vector,**In column vector form.**(i.e., the last dimension size of $A v_j = s_j u_j$Note the difference from the LAPACK return behavior. $V^T$ Different conventions for symbols normalization (must be strictly followed).

### Symbol normalization convention (must be strictly followed).

Within SVD $(u_j, v_j) \to (-u_j, -v_j)$ Do not change. $A$Direct output will not allow for element-by-element comparison. This operator convention:

1. For each column, $u_j$(The j-th column of U, length M), take $|u_j|$ **The maximum component**Location $i^* = \arg\max_i |u_j[i]|$;
2. If $u_j[i^*] < 0$, then $u_j$ And corresponding $v_j$(The j-th column of V)**Both components are taken as negative.**;$u_j[i^*] \ge 0$ Then it remains unchanged.

Select $|u_j|$ The maximum component (not the fixed first component) to determine the sign, avoiding flipping near zero values, ensuring consistent results after normalization across different implementations. Golden uses `argmax + gather` Positioning (calculated by fp32).

### Sub-step calculation (taking a single-sided Jacobi as an example)

1. **Initialization**:$W \leftarrow A$(Working matrix [B, M, N]),$V \leftarrow I_N$
2. **Jacobi sweep**: Traverse all column pairs $(p, q)$: Calculate, $\alpha = \|w_p\|^2$,$\beta = \|w_q\|^2$,$\gamma = w_p^T w_q$; If $|\gamma| > \varepsilon \sqrt{\alpha \beta}$Find the Givens rotation angle and simultaneously apply it to the right side of W and V, so that the two columns become orthogonal.
3. **Convergence judgment**: Stop when the normalized inner product (off-diagonal norm) of all column pairs is below the threshold; otherwise, return to step 2 (the number of iterations depends on the data; typically, 5 to 10 sweeps are required).
4. **Extract results**:$s_j = \|w_j\|$,$u_j = w_j / s_j$;Press $s$ Descending synchronous rearrangement $u_j$ / $v_j$
5. **Symbol normalization**: Flip according to the above agreement $(u_j, v_j)$ Symbols

## 3. API Specification

### Prototype

```python
batched_svd(Tensor a) -> (Tensor u, Tensor s, Tensor v)
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| a | Tensor | Yes | float32 | [B, M, N] | Batch matrix to be decomposed, M ≥ N (guaranteed by cases) |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| u | float32 | [B, M, N] | Left singular vector (columnally orthogonal, normalized by symbols) |
| s | float32 | [B, N] | Singular values, descending order and non-negative |
| v | float32 | [B, N, N] | Right singular vector (column vector form, A = U diag(S) V^T, normalized by symbols) |

### Data Types

| a dtype | Output dtype | Internal calculations. |
|---------|-----------|----------|
| float32 | float32 | fp32 (orthogonality maintenance required throughout fp32 and above) |

### Constraints

- M ≥ N (thin SVD convention, guaranteed by cases; when M = N, it degenerates to a square matrix SVD)
- Singular values must be arranged in descending order, the order of u/v columns must strictly correspond to s
- Output must have been normalized according to the 2 convention; otherwise, it cannot pass element-by-element comparison
- When the input is a continuous random matrix of [-1, 1], the singular values are almost always well-separated (demonstrable probability is zero for test sets), and the singular vector is unique (up to symbols); the operator is not responsible for the order of u/v columns or column mixing in artificially constructed exact degeneracy spectra (such as duplicate singular values)
- Reconstructed residual $\|U \,\text{diag}(S)\, V^T - A\|_F / \|A\|_F$ Should reach the conventional level of fp32 (~ 1e-6)

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 256 | cases.csv measured for 4 to 128 |
| `M`(Number of rows) | 16 ~ 512 | cases.csv measured for 32 to 512 |
| `N`(Number of columns) | 8 ~ 128 | Measured cases.csv 16 ~ 128; always M ≥ N, mainly M ≥ 2N, with a small number of square matrices M = N |
| dtype | float32 | Unique support |
| Input value range | [-1, 1] | Continuous random matrix, guaranteed good separation of singular values |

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

**Pass Criteria**(This operator compares structured verification quantities, threshold tightened to 5e-4, with explanations):

| Data Types | FLOAT32 |
|----------|---------|
| **Pass Threshold** | 0.0005 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

**Description of comparison objects**(Of golden.py) `get_input` / `get_output` Hooks, framework has the same effect on golden and candidates):

- **Input conditioning `get_input`**: Random tensor `a` Reconstructed as well-condition matrices $A = Q_u \,\text{diag}(\sigma)\, Q_v^T$, where $Q_u$,$Q_v$ Retrieved from `a` The QR orthogonal factor.$\sigma_j = c_b \cdot (1 - 0.9\,j/(N-1))$(Linear 1.0 → 0.1,$c_b = \max|a_b|$ maintaining the magnitude of value_range)$\text{cond}(A)=10$The interval between adjacent singular values is constant, eliminating degeneracy or numerical instability of U and V caused by close approximation to 0.
- **Structured verification quantities `get_output`**: The accuracy comparison does not directly affect the bare form `u`/`v`but transforms the three-way output into
  1. $U\,\text{diag}(S)\,V^T$(Shape [B, M, N]) — equivalent to verifying the reconstructed residual. $\|A - U\,\text{diag}(S)\,V^T\|$;
  2. $S$([B, N]) — golden descending order, non-negative, element-wise comparison to verify sorting and non-negativity.
  3. $\text{cat}(U^T(U \odot \text{sgn}),\, V^T V) + 1$([B, 2N, N]) — verification. $U^T U \approx I$,$V^T V \approx I$;$\text{sgn}$ for each column $|u_j|$ The sign of the largest component, columns not normalized cause diagonal elements to become $-1$ and be rejected; overall translation of +1 makes elements that do not closely approach 0 golden, and absolute deviations from orthogonality are included in relative errors.

  This set of verification quantities is insensitive to the freedom of valid SVD, but sensitive to structural errors. Example: Candidate $U_{bad} = 1.04\,U$(Correct S, V) → Reconstruction $\approx 1.04A$, Gram diagonal $\approx 2.0816$ vs $2$ → Error in 4% ≫ threshold, rejected; non-orthogonal perturbations of 1% / 0.3%, incorrect U-V columns, unsorted S, unnormalized signs are all rejected (see `tests/ut/test_batched_svd_structural_check.py`).
- **Threshold basis:**fp32 reference implementation (LAPACK) for the above verification quantities, measured MERE ≈ 1e-6, MARE ≤ 1e-3 (elements near the small value range in reconstruction); 5e-4 (MARE threshold 5e-3) leaves about 4 more room than the default 2 ^ -13 to accommodate iterative fp32 kernels (Jacobi convergence path differs from LAPACK), while ensuring all structural errors are rejected.

## 5. Standard Golden Code

```python
import torch
from typing import Tuple


def _batched_svd_core(a, compute_dtype):
    """Core computation: Execute thin SVD + signed normalization with compute_dtype accuracy."""
    a_f = a.to(compute_dtype)
    # torch.linalg.svd returns (U, S, Vh), Vh = V^T; S has been sorted in descending order
    u, s, vh = torch.linalg.svd(a_f, full_matrices=False)   # [B,M,N], [B,N], [B,N,N]
    v = vh.transpose(-2, -1)                                # [B, N, N], in column vector form

    # === Symbol normalization (gather positioning) ===
    # For each column u_j, find the position of the |u_j| with the largest magnitude: idx [B, N]
    idx = u.abs().argmax(dim=-2)                            # Find the argmax along dimension M
    # Gather the signed value of that component: pivot [B, N]
    pivot = u.gather(-2, idx.unsqueeze(-2)).squeeze(-2)
    # If the component is negative, then both the column u_j and the corresponding v_j are negated (not flipped when pivot == 0)
    sign = torch.where(pivot < 0,
                       torch.tensor(-1.0, dtype=compute_dtype, device=a.device),
                       torch.tensor(1.0, dtype=compute_dtype, device=a.device))  # [B, N]
    u = u * sign.unsqueeze(-2)                              # Flip the columns
    v = v * sign.unsqueeze(-2)
    return u, s, v


def batched_svd(a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Batch thin SVD golden reference (including signed normalization; plain golden = bench: fp32 computation)

    Args:
        a: [B, M, N] Batch matrix to be decomposed, M ≥ N (guaranteed by cases), float32

    Returns:
        u: [B, M, N] Left singular vector (columnally orthogonal, signed normalized)
        s: [B, N] Singular value, descending order, non-negative
        v: [B, N, N] Right singular vector (column vector form, A = U diag(S) V^T, signed normalized)
    """
    original_dtype = a.dtype
    u, s, v = _batched_svd_core(a, torch.float32)
    return u.to(original_dtype), s.to(original_dtype), v.to(original_dtype)


def batched_svd_oracle(a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _batched_svd_core(a, a.dtype)


def _pivot_sign(u: torch.Tensor) -> torch.Tensor:
    """Sign of the maximum component of each column | u_j |, [B, N] (signed normalized to +1; magnitude ≥ 1 /sqrt(M), not 0)"""
    idx = u.abs().argmax(dim=-2)                                     # [B, N]
    pivot = u.gather(-2, idx.unsqueeze(-2)).squeeze(-2)              # [B, N]
    return torch.where(pivot < 0, -torch.ones_like(pivot), torch.ones_like(pivot))


def get_input(a: torch.Tensor, **kwargs) -> list:
    """Reconstructing the random input into a good condition matrix: A = Q_u · diag(σ) · Q_v ^T (simultaneously replacing the golden and candidate inputs).

    The continuous random matrix provided by the general generator approaches 0 as M≈N, and the adjacent singular values may be almost degenerate.
    The corresponding column values of U/V are ill-defined, making element-by-element comparison meaningless. Here, the QR orthogonal factor of a is used as Q_u, [B,M,N],
    Q_v, [B,N,N], and a preset separation spectrum σ_j = c_b · (1 − 0.9 ·j/(N−1)) is applied (linear 1.0 → 0.1,
    c_b = max|a_b| retains the magnitude semantics of value_range), making cond(A) = 10, with a constant interval between adjacent spectra.

    Returns:
        [a_conditioned], with dtype/shape consistent with a.
    """
    Bsz, M, N = a.shape
    a64 = a.to(torch.float64)
    q_u, _ = torch.linalg.qr(a64)                                        # The [B, M, N] columns are orthogonal
    q_v, _ = torch.linalg.qr(a64[:, :N, :].transpose(-2, -1))            # The [B, N, N] columns are orthogonal
    if N > 1:
        sigma = 1.0 - 0.9 * torch.arange(N, dtype=torch.float64, device=a.device) / (N - 1)
    else:
        sigma = torch.ones(1, dtype=torch.float64, device=a.device)
    scale = a64.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-3)   # [B, 1, 1]
    a_cond = (q_u * sigma.view(1, 1, N)) @ q_v.transpose(-2, -1) * scale # [B, M, N]
    return [a_cond.to(a.dtype)]


def get_output(u: torch.Tensor, s: torch.Tensor, v: torch.Tensor, **kwargs) -> list:
    """Transform (u, s, v) into a verification quantity that is insensitive to the degrees of freedom of the legal SVD, but sensitive to structural errors.

    Return three tensors (for golden/candidate/reference with the same transformation, element-by-element comparison is performed):
      1. recon = U · diag(S) · V^T [B, M, N] —— Restored residual ||A − U diag(S) V^T||
      2. s [B, N] —— Singular values (golden values are sorted in descending order and non-negative; element-by-element comparison is equivalent to verification of sorting/nonnegativity)
      3. gram = cat(U^T (U ⊙ sgn), V^T V) + 1 [B, 2N, N] —— Orthogonality U^T U ≈ I, V^T V ≈ I,
         Where sgn = the sign of the maximum component of each column of u_j: If the candidate is not normalized as per convention, the corresponding diagonal element would be −1 → mismatch;
         The overall +1 shift makes the golden version not close to 0. The orthogonality deviation is accounted for as a relative error based on the absolute value.
    Example: Candidate U_bad = 1.04 ·U (S, V correct) → recon ≈ 1.04 ·A, gram diagonal ≈ 2.0816 vs 2 → rejected.
    """
    recon = (u * s.unsqueeze(-2)) @ v.transpose(-2, -1)                  # [B, M, N]
    u_signed = u * _pivot_sign(u).unsqueeze(-2)                          # Unnormalized columns → negated
    gram_u = u.transpose(-2, -1) @ u_signed                              # [B, N, N]
    gram_v = v.transpose(-2, -1) @ v                                     # [B, N, N]
    gram = torch.cat([gram_u, gram_v], dim=-2) + 1.0                     # [B, 2N, N]
    return [recon, s, gram]
```

## 6. Additional Information

### Examples

```python
import torch

B, M, N = 16, 256, 64

a = torch.empty(B, M, N, dtype=torch.float32, device="npu").uniform_(-1.0, 1.0)

u, s, v = batched_svd(a)
# u.shape: [B, M, N], s.shape: [B, N], v.shape: [B, N, N]

# Rebuild the verification
recon = u @ torch.diag_embed(s) @ v.transpose(-2, -1)
assert torch.allclose(recon, a, atol=1e-4)
```

### References

- Demmel, J. & Veselić, K. (1992). "Jacobi's Method is More Accurate than QR". SIAM J. Matrix Anal. Appl. 13 (4) (The accuracy advantage of unilateral Jacobi)
- Golub, G. & Van Loan, C. "Matrix Computations" (4th ed.), § 8.6 Jacobi Methods (Rotation effects on scheduling and convergence)
