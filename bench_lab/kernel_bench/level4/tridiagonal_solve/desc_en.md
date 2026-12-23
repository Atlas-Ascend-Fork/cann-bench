# TridiagonalSolve Operator API

## 1. Operator Overview

Operator for solving batch tridiagonal linear equations. Triangular systems $T x = b$ It is one of the most frequently encountered structured linear systems in scientific computing: In CFD, ADI (alternate direction implicit) format generates a tridiagonal system for each direction and each grid line; solving coefficients for cubic spline interpolation, implicit time advancement of heat conduction/diffusion equations (Crank-Nicolson), and implicit vertical mixing in marine and atmospheric models all involve large-scale, medium-sized tridiagonal systems.

This operator performs batch solving for B independent tridiagonal matrices (each defined by three diagonals dl/d/du) and their respective K right-hand terms. The input is strictly diagonally dominant (for d in value_range [4, 6], dl/du in value_range [-1, 1], i.e., |d| ≥ 4 > |dl| + |du| ≤ 2), ensuring numerical stability without the need to select a pivot during the elimination process—this also guarantees the uniqueness of solutions and algorithm stability under any random input.

**Main Use Cases**:
- CFD: ADI / Implicit sweeping of approximate factorization format (large B, medium N)
- Coefficient system for cubic spline interpolation / curve fitting (medium-small N, large batch size)
- Implicit time advancement of parabolic PDE (Crank-Nicolson, heat conduction)
- Implicit solving of vertical columns in meteorological / ocean models (number of columns determines batch size)

**Operator Characteristics**:
- Difficulty level: L4 (NumericalStable)
- Four inputs, single output; Golden uses Thomas algorithm (forward elimination + backsubstitution), complexity O(B·N·K)
- Elimination has real data dependencies in N directions (c'_i depends on c'_{i- 1}), and kernel side expects to use **PCR (Parallel Cyclic Reduction)/ CR (Cyclic Reduction)** Parallel elimination, or "blocked Thomas + interface reduction system" two-stage solution, breaking the serial bottleneck—this is the main difficulty of this operator
- Batch dimension B and right-hand term dimension K are naturally parallel; parallel within a single system must rely on PCR / CR
- Strictly diagonally dominant ensures that Thomas and PCR / CR do not require pivot selection, with bounded errors; all internal calculations are performed in fp32

## 2. Operator Definition

### Formula

The tridiagonal matrix of the b-th system $T_b \in \mathbb{R}^{N \times N}$ Defined by three diagonals:

$$
T_b = \begin{pmatrix}
d_{b,0} & du_{b,0} & & & \\
dl_{b,1} & d_{b,1} & du_{b,1} & & \\
 & dl_{b,2} & d_{b,2} & \ddots & \\
 & & \ddots & \ddots & du_{b,N-2} \\
 & & & dl_{b,N-1} & d_{b,N-1}
\end{pmatrix}
$$

Solving $T_b \, x_b = b_{rhs,b}$(For all $b \in [0, B)$, the right-hand term $k \in [0, K)$), that is, satisfying each line as follows:

$$
dl[b,i] \cdot x[b,i-1,k] + d[b,i] \cdot x[b,i,k] + du[b,i] \cdot x[b,i+1,k] = b_{rhs}[b,i,k]
$$

According to the convention, dl[:, 0] and du[:, N-1] (elements outside the matrix) are ignored and not included in the calculation.

### Thomas algorithm (Golden reference)

**Forward elimination** ($i = 1 \dots N-1$In B and K-dimensional vectorization):

$$
c'_0 = \frac{du_0}{d_0}, \quad d'_0 = \frac{b_0}{d_0}; \qquad
c'_i = \frac{du_i}{d_i - dl_i \, c'_{i-1}}, \quad
d'_i = \frac{b_i - dl_i \, d'_{i-1}}{d_i - dl_i \, c'_{i-1}}
$$

**Backsubstitution** ($i = N-2 \dots 0$):

$$
x_{N-1} = d'_{N-1}, \qquad x_i = d'_i - c'_i \, x_{i+1}
$$

### Numerical stability analysis

- When strictly diagonally dominant ($|d_i| \ge 4 > |dl_i| + |du_i| \le 2$Can be proven by induction when applicable $|c'_i| < 1$Elimination of denominators $|d_i - dl_i c'_{i-1}| \ge |d_i| - |dl_i| > 3$ Always far away from 0, Thomas algorithm does not require selecting principal elements, forward error is bounded
- Under the same conditions, after each elimination step, CR / PCR still maintains diagonal dominance, parallel elimination is also stable
- The magnitude of the solution is bounded:$\|x\|_\infty \le \|b\|_\infty / (|d| - |dl| - |du|)_{\min}$No risk of overflow under random inputs

### Characteristics of parallelization (expected on the kernel side)

- **CR (Cyclic Reduction)**: In each iteration, eliminate rows using adjacent odd and even numbers to halve the system size. After log2 (N) iterations, the back substitution is expanded. The total workload is O(N), but each iteration involves synchronization.
- **PCR (Parallel Cyclic Reduction)**: In each iteration, all rows are eliminated simultaneously. After log2 (N) iterations, each row can be solved independently. The computational complexity is O(N log N), with no backtracking and full parallelism.
- Practical solutions often involve two-level mixing: single-core internal blocking of Thomas, a reduced tridiagonal system composed of block interfaces solved using PCR
- B×K independent "right-hand term columns" are the outermost parallel dimensions; elimination coefficients (only dependent on dl/d/du) can be reused among the K right-hand terms

## 3. API Specification

### Prototype

```python
tridiagonal_solve(Tensor dl, Tensor d, Tensor du, Tensor b_rhs) -> Tensor x
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| dl | Tensor | Yes | float32/float16 | [B, N] | Lower diagonal, the first element dl[:, 0] is ignored according to the convention |
| d | Tensor | Yes | Consistent with dl | [B, N] | Main diagonal,**Strictly diagonally dominant**(Evaluation of value_range and [4, 6]) |
| du | Tensor | Yes | Consistent with dl | [B, N] | Upper diagonal, the last element du[:, N-1] is ignored according to the convention |
| b_rhs | Tensor | Yes | Consistent with dl | [B, N, K] | Right-hand terms, K right-hand vectors share the same coefficient matrix |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| x | Consistent with input | [B, N, K] | Solution vector, satisfies T @ x = b_rhs |

### Data Types

| dl/d/du/b_rhs dtype | Output dtype | Internal calculations. |
|---------------------|-----------|---------|
| float32 | float32 | fp32 |
| float16 | float16 | fp32 |

### Constraints

- The dtype of the four inputs must be consistent; the shape of dl, d, and du must be exactly the same ([B, N]), with the first two dimensions of b_rhs being the same
- The coefficients must be strictly diagonally dominant: | d[b,i] | > | dl[b,i] | + | du[b,i] | (The evaluation framework generates inputs independently according to value_range, with d ∈ [4, 6] and dl/du ∈ [-1, 1] ensuring this condition holds for any random input.)
- dl[:, 0] and du[:, N-1] are elements outside the matrix, which are ignored as per convention; in the evaluation data, they are still randomly filled in with value_range, and their values cannot be read for calculation purposes.
- The elimination and backsubstitution process is entirely performed using fp32; low-precision inputs are converted to high-precision before being output back to their original data type.
- The order of elimination in kernel implementations (Thomas / CR / PCR / block mixing) is not limited, but the result must be consistent with Golden's Thomas algorithm within the accuracy threshold.

### Supported Scope

| Dimension / Parameter | Supported values: | Remarks |
|---|---|---|
| `B`(Batch, number of independent systems) | 1 ~ 64 | cases.csv has been tested against 1 / 2 / 4 / 8 / 16 / 32 / 64. |
| `N`(System scale) | 128 ~ 8192 | cases.csv has been tested against 128 / 256 / 512 / 1024 / 2048 / 4096 / 8192. |
| `K`(Number of right-hand terms) | 1 ~ 32 | cases.csv measured against 1 / 4 / 8 / 16 / 32 |
| `d` Value range. | [4, 6] | Strictly diagonally dominant: main diagonal |
| `dl` / `du` Value range. | [-1, 1] | Subdiagonal |
| `b_rhs` Value range. | [-1, 1] | |
| dtype | float32 / float16 | Both cases.csv types are covered. |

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


def _tridiagonal_solve_core(dl, d, du, b_rhs, compute_dtype):
    """Core computation: Execute Thomas forward elimination + backsubstitution with compute_dtype accuracy."""
    dl_f = dl.to(compute_dtype)
    d_f = d.to(compute_dtype)
    du_f = du.to(compute_dtype)
    b_f = b_rhs.to(compute_dtype)
    Bsz, N, K = b_f.shape

    # Forward elimination: c_prime [B, N], d_prime [B, N, K]
    c_prime = torch.zeros(Bsz, N, dtype=compute_dtype, device=b_rhs.device)
    d_prime = torch.zeros(Bsz, N, K, dtype=compute_dtype, device=b_rhs.device)
    c_prime[:, 0] = du_f[:, 0] / d_f[:, 0]
    d_prime[:, 0] = b_f[:, 0] / d_f[:, 0].unsqueeze(-1)
    for i in range(1, N):
        denom = d_f[:, i] - dl_f[:, i] * c_prime[:, i - 1]                     # [B]
        c_prime[:, i] = du_f[:, i] / denom                                     # The last row's c' does not participate in backsubstitution.
        d_prime[:, i] = (b_f[:, i] - dl_f[:, i].unsqueeze(-1) * d_prime[:, i - 1]) / denom.unsqueeze(-1)

    # Backsubstitution
    x = torch.zeros_like(d_prime)
    x[:, N - 1] = d_prime[:, N - 1]
    for i in range(N - 2, -1, -1):
        x[:, i] = d_prime[:, i] - c_prime[:, i].unsqueeze(-1) * x[:, i + 1]
    return x


def tridiagonal_solve(
    dl: torch.Tensor,
    d: torch.Tensor,
    du: torch.Tensor,
    b_rhs: torch.Tensor,
) -> torch.Tensor:
    """
    Solving batch tridiagonal linear equations (Thomas algorithm; plain golden = bench: fp32 computation)

    Args:
        dl: [B, N] Lower diagonal, first element ignored by dl[:, 0], float32 / float16
        d: [B, N] Main diagonal (strictly diagonal dominant), dtype consistent with dl
        du: [B, N] Upper diagonal, last element ignored by du[:, N-1], dtype consistent with dl
        b_rhs: [B, N, K] Right-hand term (K right-hand vectors share the same coefficient matrix), dtype consistent with dl

    Returns:
        x: [B, N, K] Solve vector to satisfy T @ x = b_rhs, dtype consistent with input
    """
    x = _tridiagonal_solve_core(dl, d, du, b_rhs, torch.float32)
    return x.to(b_rhs.dtype)


def tridiagonal_solve_oracle(
    dl: torch.Tensor,
    d: torch.Tensor,
    du: torch.Tensor,
    b_rhs: torch.Tensor,
) -> torch.Tensor:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _tridiagonal_solve_core(dl, d, du, b_rhs, b_rhs.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

B, N, K = 8, 1024, 8  # ADI sweep scenario

dl = torch.empty(B, N, dtype=torch.float32, device="npu").uniform_(-1.0, 1.0)
d = torch.empty(B, N, dtype=torch.float32, device="npu").uniform_(4.0, 6.0)
du = torch.empty(B, N, dtype=torch.float32, device="npu").uniform_(-1.0, 1.0)
b_rhs = torch.randn(B, N, K, dtype=torch.float32, device="npu")

x = tridiagonal_solve(dl, d, du, b_rhs)
# x.shape: [B, N, K]; Verification: T @ x ≈ b_rhs
```
