# MultigridVcycle Operator API

## 1. Operator Overview

3D Poisson equation $-\Delta u = f$(Zero Dirichlet boundary)**One-dimensional geometric multi-grid V-cycle**Geometric multigrid is the asymptotically optimal method for elliptic equations.$O(N_{\text{total grid points}})$The solver for this problem: the smooth error components are eliminated using the red-black Gauss–Seidel method on fine grids. The low-frequency error components are restricted to be solved recursively on coarse grids before being extended back for correction. During one V-cycle, the residual is compressed by a fixed multiple (the textbook value < 0.3, see § 6 empirical table). After several outer iterations, the solution converges to a discrete form.

Poisson solvers are now used in almost all incompressible fluid simulations (pressure projection steps, solved once per time step), electrostatic fields of plasma/semiconductor devices, self-gravity celestial body simulations, and diffusion-type implicit time stepping; V-cycle is the core kernel for these tasks, and its throughput directly determines the rate of time steps in the entire simulation. This operator defines a single fusion kernel for a complete V-cycle (including all levels and inter-level transfers).

**Main Use Cases**:
- Pressure Poisson projection steps for incompressible Navier–Stokes solvers (CFD, graphics fluid)
- Electrostatic Poisson fields in plasma PIC/semiconductor device simulations
- Gravitational potential solution for self-gravity N-body/fluid astrophysics simulations
- Linear solution for each step in diffusion/heat conduction implicit formats

**Operator Characteristics**:
- Difficulty level: L5 (NumericalStable). Mechanism axis = multi-resolution recursion**Red-black order refers to the specifications**
- Dual input (u0, f) + four attributes (num_levels, pre_smooth, post_smooth, h), single output
- Combines red-black Gauss–Seidel smoothing, residuals, full-weighting constraints, trilinear approximation, and cross-layer recursion
- The parallel semantics of smoothing are precisely defined by the chessboard two-coloration (same as the chessboard precedent of ising_gibbs_philox): non-adjacent points of the same color ⇒ parallel order within the same color is irrelevant**The two-pass scanning with red first and black later is the specification itself**There is no ambiguity about "serial GS and parallel implementations yielding different results"

**Why L5**(About 2 times more difficult than L4/NumericalStable):
- **Correctness ≠ speed**According to the § 2 formula, by translating it layer by layer (reading/writing the entire field for each smooth sweep, reading/writing the entire field during each layer transfer), the correct results can be obtained through all precision test cases. However, the performance can only be comparable to the naive baseline (expected score ~ 0.5 level). The performance bottleneck lies in the multi-resolution structure itself: the volume difference between adjacent layer grids is 8 times larger. Fine layers (on the order of 129³) involve bandwidth-limited stencil scanning, while coarse layers (from 5³ to 17³) can be resident on the entire chip without any latency constraints. The naive implementation requires each layer and each sweep to make independent trips to HBM—the trips of fine layers are amplified by (pre+post) sweeps and residuals/transfers, while coarse layers are dominated by startup overhead. The bottleneck arises from the interleaving and integration of memory accesses between red and black sweeps (interleaved update layout for red/black halves), the simultaneous integration of smoothing, residuals, and constraints, and the permanent residency of coarse layers on the entire chip (here, only the concept of the domain algorithm is mentioned; the implementation scheme is not limited).
- **Implement specifications rather than overly visible tests**: Hide the specification dimensions that are not covered by the evaluation set, such as all valid combinations of levels and N, asymmetric pre/post, h extreme values, full 0/u0 for 0, double zero fixed points, large values, prime number batches, etc. Each convention defined at each point (global index parity for red and black, verification of restrictions to even indices, the next smoothing for the thickest layer 20, num_levels = number of smoothing iterations, timing of boundary setting 0) will be individually verified.
- **The recursive structure is irregular**: The size of each layer of the grid $(N-1)/2^\ell + 1$ Reducing by half at each level and doubling at each level. Any error in the alignment/weight/order of any layer in the combination of 5 levels and 4 types of grid operations will lead to extended contamination and be captured by hidden cases.
- **Numerical semantics are strict.**Red-black order involves two dependent scans (black points are read from the updated red points). In practice, reversing the order of red and black points results in MERE = 3.8. For Jacobi, it becomes MERE = 15 (threshold 0.002, with discrimination at a magnitude difference of 3). The precise semantics of the smoother cannot be compromised by tolerance towards thresholds.

## 2. Operator Definition

Grid:$[B, N, N, N]$,$N = 2^k + 1$(Including the semantics of inner points with boundary points).$u$ The outermost layer remains 0 after all operations. Setting to zero is part of the operator's semantics: Before entering the V-cycle, the outermost layer of u0 is set to 0 (any random input is valid).$f$ The boundary values do not participate in the calculation. Each batch is independent.

### Discrete operators

$$
(A u)[i,j,k] = \frac{6\,u[i,j,k] - \sum_{\text{six neighbors}} u}{h^2} \qquad \text{(interior points only: } 1 \le i,j,k \le N-2\text{)}
$$

### Smoothing: Red-black Gauss–Seidel (the red-black order is the specification).

Red point = Global 0-based index $(i+j+k)$ is**Even**Inner point, black point = Odd. One sweep:

1. First update**All red points**:$u[i,j,k] \leftarrow \big( h^2 f[i,j,k] + \sum_{\text{six neighbors}} u \big) / 6$
2. Then update**All black points**(The red neighbor read is the value updated after the 1 step)

The six neighbors are of different colors from the central point, so the updates of all points within the same color do not depend on each other—**The parallel order within the same color does not matter. The two-pass scanning with red before black is the precise specification of this operator.**(The parallel order is the specification, referring to the chessboard precedent of ising_gibbs_philox).

### Residual.

$$
r = f - A u \quad \text{(interior points)}, \qquad r[\text{boundary}] = 0
$$

### Restrictions (fine → coarse, full-weighting 27 point kernel)

Coarse grid $N_c = (N-1)/2 + 1$, coarse points $(I,J,K)$ Corresponding to fine points $(2I, 2J, 2K)$(Even index alignment), coarse layer spacing $h_c = 2h$:

$$
r_c[I,J,K] = \frac{1}{64} \sum_{a,b,c \in \{-1,0,1\}} w_a w_b w_c\; r[2I\!+\!a,\, 2J\!+\!b,\, 2K\!+\!c],
\qquad (w_{-1}, w_0, w_{+1}) = (1, 2, 1)
$$

That is $\frac{1}{64}[1,2,1] \otimes [1,2,1] \otimes [1,2,1]$(Weight sum is 1): Center $8/64$, face neighbors $4/64$, Edge neighbors $2/64$, Corner neighbors $1/64$. Only for coarse interior points calculation, with the coarse boundary being 0.

### Extending (coarse → fine, trilinear interpolation)

Fine points are classified into 8 cases based on the parity of the three indices ($I = \lfloor i/2 \rfloor$ etc.):

| Fine point parity (i,j,k) | Interpolation |
|---|---|
| (Even, even, even) | $e_c[I,J,K]$(Direct injection) |
| (Odd, even, even) | $\tfrac{1}{2}(e_c[I,J,K] + e_c[I\!+\!1,J,K])$ |
| (Even, odd, even) | $\tfrac{1}{2}(e_c[I,J,K] + e_c[I,J\!+\!1,K])$ |
| (Even, even, odd) | $\tfrac{1}{2}(e_c[I,J,K] + e_c[I,J,K\!+\!1])$ |
| (Odd, odd, even) | $\tfrac{1}{4}\big(e_c[I,J,K] + e_c[I,J\!+\!1,K] + e_c[I\!+\!1,J,K] + e_c[I\!+\!1,J\!+\!1,K]\big)$ |
| (Odd, even, odd) | $\tfrac{1}{4}\big(e_c[I,J,K] + e_c[I,J,K\!+\!1] + e_c[I\!+\!1,J,K] + e_c[I\!+\!1,J,K\!+\!1]\big)$ |
| (Even, odd, odd) | $\tfrac{1}{4}\big(e_c[I,J,K] + e_c[I,J,K\!+\!1] + e_c[I,J\!+\!1,K] + e_c[I,J\!+\!1,K\!+\!1]\big)$ |
| (Odd, odd, odd) | $\tfrac{1}{8}\big($ Sum of 8 coarse corner points $\big)$ |

If the coarse boundary is 0, then the fine boundary automatically remains 0.**Associated relationships (numerically verified)**:$\langle R\,r,\, e \rangle = \tfrac{1}{8}\langle r,\, P\,e \rangle$(ℓ 2 inner product, fp64 measured relative deviation 2.4e-15); weighted inner product with grid matching $\langle x, y\rangle_h = h^3 \sum x y$ ($h_c^3 = 8 h^3$) then $R$ and $P$ Strictly associated with each other—this is a prerequisite for the Galerkin property of multigrid convergence theory.

### V-cycle recursion

```text
vcycle(u, f, h, levels_left):
    if levels_left == 0:                          # Coarsest layer
        Apply 20 red-black smoothing steps to (u, f, h) and return u      # Replace direct solution with 20 iterations of smoothing
    *u ← Red-black smoothing for pre_smooth iterations*
    r ← f − A u
    r_c ← R(r)                                    # Limited to coarse grid
    e_c ← vcycle(0, r_c, 2h, levels_left − 1)     # Error equation, initial value 0
    u ← u + P(e_c)                                # Extension correction
    *u ← Red-black smoothing for post_smooth iterations*
    *Return u*
```

Top-level call `vcycle(u0, f, h, num_levels)`.**num_levels = number of smoothing (limiting) iterations**The number of grid layers = num_levels + 1; ensure that the thickest layer is ≥ 5³$(N-1)/2^{\text{num\_levels}} \ge 4$Therefore, valid combinations are N = 33 → levels ≤ 3, N = 65 → levels ≤ 4, N = 129 → levels ≤ 5.

**Formula verification results**(All determined before this document is written, fp64):
- Independent point-wise scalar implementation (9³, 1 for smoothing 1 + 1, 17³, 2 for smoothing 2 + 2) versus vectorized golden **Bit-by-bit consistency**
- V-cycle fixed point == dense direct solution (N= 17, for random f, maximum deviation after 30 iterations = 1.7e-18)
- Analysis verification:$u^\* = \sin(\pi x)\sin(\pi y)\sin(\pi z)$,$f = 3\pi^2 u^\*$,$h = 1/(N-1)$After iteration convergence $\max|u - u^\*| = 8.0\text{e-}4 = O(h^2)$ Discretization error (N = 33), residual reduced to 3e-11
- R/P adjoint relationship up to rounding (see above)
- Measured convergence rate see § 6: Deep-level configuration < 0.3 (textbook value, Briggs et al. 2000), residual decreases monotonically for all configurations

## 3. API Specification

### Prototype

```python
multigrid_vcycle(Tensor u0, Tensor f, int num_levels, int pre_smooth, int post_smooth, float h) -> Tensor u_out
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| u0 | Tensor | Yes | float32 | [B, N, N, N] | Initial guess, outermost layer set by operator to 0 (N = 2 ^k + 1) |
| f | Tensor | Yes | float32 | [B, N, N, N] | Right-hand term, boundary values not included in calculations (evaluation range [-1, 1]) |
| num_levels | int | Yes | - | Scalar | Number of smoothing iterations (evaluation values 2 ~ 5; ensure that the coarsest layer ≥ 5³) |
| pre_smooth | int | Yes | - | Scalar | Number of red-black sweeps before each layer extension (evaluation values 1 ~ 4) |
| post_smooth | int | Yes | - | Scalar | The number of red-black sweeps after each layer's extension correction (evaluation values range from 1 to 4) |
| h | float | Yes | - | Scalar | The spacing between the finest layer grids (evaluation range: [0.01, 1.0]) |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| u_out | float32 | [B, N, N, N] | The solution after one V-cycle (the outermost layer is 0) |

### Data Types

| u0/f dtype | Output dtype | Internal calculations. |
|---|---|---|
| float32 | float32 | fp32 |

### Constraints

- The dtype of two Tensor inputs must be the same (float32), and their shapes must be completely consistent
- $N = 2^k + 1$(Internal point semantics, including boundary points; guaranteed by cases)
- num_levels is satisfied $(N-1)/2^{\text{num\_levels}} \ge 4$(The thickest layer ≥ 5³, guaranteed by cases)
- The outermost layer of u0 contains 0 as operator semantics (first step); the outermost output is 0
- The red-black order is as follows: Red = global 0-based index $(i+j+k)$ Even numbers, red first then black; the thickest layer is fixed at 20 for red-black smoothing
- When h is very small, the intermediate value of the residual increases $1/h^2$(When h = 0.01, it ranges from ~1e4 times), safe within the range of fp32 (tested)
- Output must be contiguous tensors

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 8 | cases.csv measured for 1 to 8 |
| `N`(Number of grid points per dimension) | 33 / 65 / 129 | $2^k+1$, cases.csv is tested and covers all three levels |
| `num_levels` | 2 ~ 5 | Legal combinations with N can be found in § 2 |
| `pre_smooth` / `post_smooth` | 1 ~ 4 | Includes asymmetric combinations |
| `h` | [0.01, 1.0] | attr |
| `u0` / `f` Value range. | [-1, 1] | Regular random range; hidden cases include all 0, [-100, 100], etc. |
| dtype | float32 | All cases |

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

V-cycle chain = $(pre+post) \times (\text{num\_levels}+1)$ Sub-red-black smoothing + the thickest layer 20 sub-smoothing + inter-layer transfer, fp32 error scanning along the red-black lines and recursive accumulation; the solution has relative error spikes near the zero point (handled by the evaluation framework's small value range/compensation bottom-line standard, native reference = plain golden). The threshold is determined through actual testing by the evaluation framework checker: independent fp32 implementation (with different summation order) vs fp64 oracle in 12 group configuration (N/levels/smooth/h/value range coverage) × 3 ~ 6 drawing calibration, checker fully passes all cases, actual testing shows MERE ≤ 5.7e-6, MARE spikes ≤ 1.8e-2:

| Data Types | FLOAT32 |
|----------|---------|
| **Pass Threshold** | 0.002 |

When the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed. MERE margin ≥ 350x; actual discrimination test: red-black writing reversed (black first, then red) MERE = 3.8, Jacobi smoothing MERE = 15, injection limitation MERE = 83, with a difference of more than 3 from the threshold—relaxing the threshold does not reduce discrimination ability.

## 5. Standard Golden Code

```python
import torch

# 27 point full-weighting weights ([1,2,1] tensor product / 64), indexed by offset (a,b,c) ∈ {-1, 0, 1}³
_FW_W1 = (1.0, 2.0, 1.0)


def _redblack_masks(n, device):
    """Inner point red/black mask (red = global 0-based index i+j+k even); shape [n-2, n-2, n-2]"""
    idx = torch.arange(1, n - 1, device=device)
    par = (idx.view(-1, 1, 1) + idx.view(1, -1, 1) + idx.view(1, 1, -1)) % 2
    red = par == 0
    return red, ~red


def _smooth_redblack(u, f, h2, sweeps, masks):
    """Red-black Gauss–Seidel: All red points first, then all black points in each sweep (inner point u updated in place)"""
    red, black = masks
    for _ in range(sweeps):
        for mask in (red, black):
            nb = (u[:, :-2, 1:-1, 1:-1] + u[:, 2:, 1:-1, 1:-1]
                  + u[:, 1:-1, :-2, 1:-1] + u[:, 1:-1, 2:, 1:-1]
                  + u[:, 1:-1, 1:-1, :-2] + u[:, 1:-1, 1:-1, 2:])
            upd = (h2 * f[:, 1:-1, 1:-1, 1:-1] + nb) / 6.0
            inner = u[:, 1:-1, 1:-1, 1:-1]
            u[:, 1:-1, 1:-1, 1:-1] = torch.where(mask, upd, inner)
    return u


def _residual(u, f, h2):
    """r = f − A u (inner point); boundary set to 0"""
    r = torch.zeros_like(u)
    nb = (u[:, :-2, 1:-1, 1:-1] + u[:, 2:, 1:-1, 1:-1]
          + u[:, 1:-1, :-2, 1:-1] + u[:, 1:-1, 2:, 1:-1]
          + u[:, 1:-1, 1:-1, :-2] + u[:, 1:-1, 1:-1, 2:])
    au = (6.0 * u[:, 1:-1, 1:-1, 1:-1] - nb) / h2
    r[:, 1:-1, 1:-1, 1:-1] = f[:, 1:-1, 1:-1, 1:-1] - au
    return r


def _restrict_fw(r):
    """Full-weighting constraint: Coarse inner point (I,J,K) ← (1 / 64) Σ w_a w_b w_c * r[2I+a, 2J+b, 2K+c]"""
    n = r.shape[-1]
    nc = (n - 1) // 2 + 1
    rc = torch.zeros(r.shape[0], nc, nc, nc, dtype=r.dtype, device=r.device)
    acc = torch.zeros(r.shape[0], nc - 2, nc - 2, nc - 2, dtype=r.dtype, device=r.device)
    # Coarse inner point I = 1..nc - 2 corresponds to fine point 2I = 2..n - 3; offset window slicing [2+a: n-3+a+1: 2]
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                w = _FW_W1[a + 1] * _FW_W1[b + 1] * _FW_W1[c + 1]
                acc = acc + w * r[:, 2 + a: n - 2 + a: 2,
                                  2 + b: n - 2 + b: 2,
                                  2 + c: n - 2 + c: 2]
    rc[:, 1:-1, 1:-1, 1:-1] = acc / 64.0
    return rc


def _prolong_trilinear(ec, n):
    """Trilinear extension: Coarse [B,nc,nc,nc] → Fine [B,n,n,n] (coarse boundary is 0 ⇒ fine boundary is 0)"""
    ef = torch.zeros(ec.shape[0], n, n, n, dtype=ec.dtype, device=ec.device)
    # Three even: direct injection
    ef[:, ::2, ::2, ::2] = ec
    # Single odd (3 types): average of two points along the odd direction
    ef[:, 1::2, ::2, ::2] = 0.5 * (ec[:, :-1, :, :] + ec[:, 1:, :, :])
    ef[:, ::2, 1::2, ::2] = 0.5 * (ec[:, :, :-1, :] + ec[:, :, 1:, :])
    ef[:, ::2, ::2, 1::2] = 0.5 * (ec[:, :, :, :-1] + ec[:, :, :, 1:])
    # Two odd (3 types): average of four points on the surface
    ef[:, 1::2, 1::2, ::2] = 0.25 * (ec[:, :-1, :-1, :] + ec[:, :-1, 1:, :]
                                     + ec[:, 1:, :-1, :] + ec[:, 1:, 1:, :])
    ef[:, 1::2, ::2, 1::2] = 0.25 * (ec[:, :-1, :, :-1] + ec[:, :-1, :, 1:]
                                     + ec[:, 1:, :, :-1] + ec[:, 1:, :, 1:])
    ef[:, ::2, 1::2, 1::2] = 0.25 * (ec[:, :, :-1, :-1] + ec[:, :, :-1, 1:]
                                     + ec[:, :, 1:, :-1] + ec[:, :, 1:, 1:])
    # Three odd: average of eight points on the body
    ef[:, 1::2, 1::2, 1::2] = 0.125 * (
        ec[:, :-1, :-1, :-1] + ec[:, :-1, :-1, 1:] + ec[:, :-1, 1:, :-1] + ec[:, :-1, 1:, 1:]
        + ec[:, 1:, :-1, :-1] + ec[:, 1:, :-1, 1:] + ec[:, 1:, 1:, :-1] + ec[:, 1:, 1:, 1:])
    return ef


_COARSEST_SWEEPS = 20


def _vcycle(u, f, h, coarsenings_left, pre, post, mask_cache):
    """Recursive V-cycle (u updated in place and returned). coarsenings_left = 0 indicates it has been processed at the coarsest level"""
    n = u.shape[-1]
    h2 = h * h
    if n not in mask_cache:
        mask_cache[n] = _redblack_masks(n, u.device)
    masks = mask_cache[n]

    if coarsenings_left == 0:
        return _smooth_redblack(u, f, h2, _COARSEST_SWEEPS, masks)

    u = _smooth_redblack(u, f, h2, pre, masks)
    r = _residual(u, f, h2)
    rc = _restrict_fw(r)
    ec = torch.zeros_like(rc)
    ec = _vcycle(ec, rc, 2.0 * h, coarsenings_left - 1, pre, post, mask_cache)
    u = u + _prolong_trilinear(ec, n)
    u = _smooth_redblack(u, f, h2, post, masks)
    return u


def _multigrid_vcycle_core(u0, f, num_levels, pre_smooth, post_smooth, h, compute_dtype):
    """Core computation: Execute one V-cycle with compute_dtype precision, return u_out"""
    u = u0.to(compute_dtype).clone()
    # Setting the boundary to 0 is part of the operator semantics (any random u0 input is valid)
    u[:, 0, :, :] = 0
    u[:, -1, :, :] = 0
    u[:, :, 0, :] = 0
    u[:, :, -1, :] = 0
    u[:, :, :, 0] = 0
    u[:, :, :, -1] = 0
    f_c = f.to(compute_dtype)
    u = _vcycle(u, f_c, float(h), int(num_levels),
                int(pre_smooth), int(post_smooth), {})
    return u.contiguous()


def multigrid_vcycle(
    u0: torch.Tensor,
    f: torch.Tensor,
    num_levels: int,
    pre_smooth: int,
    post_smooth: int,
    h: float,
) -> torch.Tensor:
    """
    3D Poisson geometry multi-grid V-cycle golden reference (plain golden = bench: fp32 computation)

    Args:
        u0: [B, N, N, N] Initial guess (N = 2 ^k + 1; algorithms first place 0)
        f: [B, N, N, N] right end item -Δu = f (f boundary value does not participate in the calculation)
        num_levels: Number of smoothing iterations (evaluation values 2 ~ 5; ensure that the coarsest layer ≥ 5³)
        pre_smooth: Former smooth red and black sweep numbers (assessment value 1 ~ 4)
        post_smooth: Post smooth red and black sweep numbers (appraisal 1 ~ 4)
        h: Threshold grid spacing (scale of assessment value [0.01, 1.0]; thick layer h double)

    Returns:
        u_out: [B, N, N, N] once decomposition after V-cycle dtype corresponds to u0 with the outermost layer of 0
    """
    u_out = _multigrid_vcycle_core(
        u0, f, num_levels, pre_smooth, post_smooth, h, torch.float32)
    return u_out.to(u0.dtype)


def multigrid_vcycle_oracle(
    u0: torch.Tensor,
    f: torch.Tensor,
    num_levels: int,
    pre_smooth: int,
    post_smooth: int,
    h: float,
) -> torch.Tensor:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _multigrid_vcycle_core(
        u0, f, num_levels, pre_smooth, post_smooth, h, u0.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

B, N = 2, 65

u0 = torch.rand(B, N, N, N, dtype=torch.float32, device="npu") * 2 - 1
f = torch.rand(B, N, N, N, dtype=torch.float32, device="npu") * 2 - 1

u_out = multigrid_vcycle(u0, f, num_levels=4, pre_smooth=2, post_smooth=2, h=1.0 / 64)
# u_out.shape: [B, N, N, N], the outermost layer is 0; the hierarchy goes from 65³ → 33³ → 17³ → 9³ → 5³
```

### Measured convergence rate (fp64, for random f, zero initial value, asymptotic residual compression rate after 8 iterations)

A single V-cycle is a single-step kernel, and the convergence rate does not affect the correctness of the single output; the table below is for implementation self-checking (for random f iterations of this operator, the residual 2 - norm should monotonically decrease according to the table's ratio)

| N | Levels (the coarsest layer) | pre+post | Measured contraction rate/cycle | Description |
|---|---|---|---|---|
| 33 | 3 (5³) | 2+2 | 0.098 | Textbook value < 0.3 (Briggs et al. 2000) |
| 65 | 4 (5³) | 2+2 | 0.101 | Same as above |
| 129 | 5 (5³) | 2+2 | 0.101 | Same as above |
| 33 | 3 (5³) | 1+1 | 0.203 | Same as above |
| 33 | 3 (5³) | 4+4 | 0.056 | The more smoothing, the faster the contraction |
| 65 | 2 (17³) | 2+2 | 0.450 | Shallow layers: The coarsest layer 20 times of smoothing result in an approximate solution, with contraction degradation |
| 129 | 2 (33³) | 2+2 | 0.799 | Same as above (still monotonically decreasing) |

Deep layers (coarsest layer ≤ 9³) all have a contraction rate < 0.3; the degradation of the contraction rate in shallow layers is a result of using 20 times of smoothing instead of the direct solution, all residual values decrease monotonically (numerically verified)

### Properties that can be used for self-checking (all numerically verified)

- **Fixed point**When u0 = 0 and f = 0, the output is always 0; for random f, after iterating to the fixed point, the result is consistent with the dense direct solution (N= 17, measured deviation 1.7e-18)
- **Analytical convergence**:$f = 3\pi^2 \sin(\pi x)\sin(\pi y)\sin(\pi z)$,$h = 1/(N-1)$ Iteration converges to $u^\*$The error is $O(h^2)$ Discretized error
- **Associated relationship**:$\langle R r, e \rangle = \tfrac{1}{8}\langle r, P e \rangle$ To rounding
- **f = 0 decays**: The iterative solution norm under any u0 decays to 0 according to the shrinkage rate.
- **Boundary is always 0**: The outermost output is exactly 0 (not an approximate 0).
- **Linearity**Output the joint linear operation of (u0, f) (which can be checked using the superposition principle).

### References

- Brandt, A. (1977). "Multi-level adaptive solutions to boundary-value problems". Mathematics of Computation 31 (138) (Geometric Multigrid Source)
- Briggs, W. L., Henson, V. E., McCormick, S. F. (2000). "A Multigrid Tutorial, 2nd ed." SIAM (V-cycle, full-weighting/trilinear transfer pair, convergence rate textbook values)
- Trottenberg, U., Oosterlee, C. W., Schüller, A. (2001). "Multigrid". Academic Press (Red-Hot Gauss–Seidel smoothing analysis)
- Adams, M., Brezina, M., Hu, J., Tuminaro, R. (2003). "Parallel multigrid smoothing: polynomial versus Gauss–Seidel". J. Comput. Phys. 188 (Red-Hot sequential parallel smoothing semantics)
