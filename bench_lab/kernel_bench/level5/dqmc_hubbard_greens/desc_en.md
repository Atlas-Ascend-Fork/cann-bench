# DqmcHubbardGreens Operator API

## 1. Operator Overview

Determinant Quantum Monte Carlo (DQMC, also known as BSS algorithm) core kernel for single-step measurement: a auxiliary field configuration obtained by transforming the Hubbard model using Hubbard-Stratonovich transformation. $\{s_{l,i}\}$ Compared with the kinetic matrix. $K$, calculate this configuration**Determinant symbol.** $G = A^{-1}$,**Determinant symbol** $\mathrm{sgn}(\det A)$ and**Log determinant.** $\log|\det A|$, where $A = I + B_{L_\tau} B_{L_\tau-1} \cdots B_1$,$B_l = \mathrm{diag}(e^{\lambda s_l})\, e^{-\Delta\tau K}$The Green function drives all physical observables and local update acceptance rates;$\log|\det|$ The symbol drives the configuration weights. These three quantities are calculated in each Monte Carlo scan. $O(N \cdot L_\tau)$ This is the absolute performance bottleneck of DQMC simulations (numerical studies of correlated electron systems, cold atomic lattices, quantum critical phenomena).

**Background of the symbol problem.**(Why the sign has zero tolerance output): Configuration weights of DQMC. $w = \det A_\uparrow \det A_\downarrow$ Under general filling/interaction conditions.**Not positive.**Physical quantities are arranged in $\langle O \rangle = \langle O\,\mathrm{sgn}\rangle_{|w|} / \langle \mathrm{sgn}\rangle_{|w|}$ the reweighting process, while the average symbol changes with the inversion temperature and volume**exponential decay**:$\langle\mathrm{sgn}\rangle \sim e^{-\beta N \Delta f}$(Loh et al., 1990; Troyer & Wiese, 2005 prove that the general solution is determined by a NP-hard problem). When $\langle\mathrm{sgn}\rangle$ the magnitude becomes $10^{-3}$ so small, any computational error in a single-form symbol will directly destroy the reweighting statistics—**the sign of a single form must be calculated precisely one by one**This is where the symbol problem manifests itself at the kernel level. This operator defines the sign as a int32 zero-tolerance output: if the sign is lost in one step, the output becomes incorrect.

**Main Use Cases**:
- The Hubbard model and its variants, with finite temperature simulations in DQMC (ALF, QUEST, SmoQyDQMC, etc.), have kernels
- Numerical comparisons with cold atom optical lattice quantum simulations
- Stable calculation of Green functions and weights using auxiliary field quantum Monte Carlo (AFQMC)

**Operator Characteristics**:
- Difficulty level: L5 (NumericalStable);**Recommended rating: L6**(See below)
- Two inputs (aux_field, kinetic) + three attributes (lam, dtau, stab_interval), three outputs (greens, sign, logdet)
- The dynamic range of singular values in naive multiplication $\sim e^{\pm L_\tau(\Delta\tau\,\lVert K\rVert + \lambda)}$Upper limit of fp32 $e^{88.7}$Upper limit of fp64 $e^{709.8}$Under long chains**A naive implementation that is even incorrect for fp64 and causes overflow for fp32 directly.**(§ 2 provides an estimate of the magnitude), a QR-UDT stabilization chain must be implemented
- Zero-tolerance for sign (int32), floating-point thresholds for greens/logdet (§ 4)

**Recommended rating: L6**(The current highest difficulty level in the repository is L5. This task is included at L5 level. If the complexity exceeds L5—meaning there are at least four L5 levels of complexity intertwined within one operator, and there are errors that propagate globally and cannot be verified in segments—it is recommended to add a L6 level in the repository before upgrading the difficulty level):

| # | Difficulty Levels | Corresponding L5 precedents | Forms within this operator |
|---|--------|--------------|----------------|
| 1 | Iterative orthogonalization chain | batched_svd (Unilateral Jacobi iterative orthogonalization) | $L_\tau/\text{stab}$ Sub-levels $N \times N$ QR reorthogonalizes into a chain, with each QR iteration $Q$ Column direction,$R$ Diagonal symbols, triangular factors all passed to subsequent calculations |
| 2 | Sequence product of exponential dynamic range | No precedents with the same level of L5 (Numerical boundaries exceed all precedents of L5) | Singular values span up to $e^{\pm 370}$: Any that $D$ stores values in fp32 using a linear scale will inevitably cause overflow/underflow. A logarithmic domain must be used to carry the scale + separate size scales (Loh-Gubernatis hierarchy) |
| 3 | Strict serialization between blocks + matmul within blocks | gated_deltanet2_chunkwise (Serialization of block-state transfer, matmul within blocks) | $L_\tau$ Strict serialization of each time slice (each slice depends on the previous one) $U/\log d/T$Within a group, there is a matmul-rich segment ($B_l$ Multiplication,$Q$ Update, triangular inversion), and in terms of scheduling, it's a "serial chain × matrix kernel" flow problem |
| 4 | Discrete global precise outputs stacked with floating-point long chains | ntt_prime_field / ising_gibbs_philox (Precedents with zero tolerance, but their operations are integer/bit precise) | Sign is the zero-tolerance output of int32, but it must be**from floating-point** QR chain collects symbols step by step ($R$ Diagonal symbols × $\det U$ × $\det M_{\text{inner}}$ Symbols), any error in symbol convention will cause the output to flip numbers—errors do not decay or average, they propagate globally |
| 5 (Enhanced) | Matrix exponent | No precedent for L5 | $e^{-\Delta\tau K}$ Must be implemented according to the symmetric eigenvalue decomposition semantics of § 2 |

**Why it cannot be decomposed after combination**: All three outputs are located at the end of the chain, with no observable intermediate quantities on the chain. The QR chain involves the simultaneous application of "orthogonal basis transmission (axis 1) × scale separation (axis 2) × serial dependency (axis 3) × symbolic accounting (axis 4)". A difference between one loop does not result in locally visible errors; instead, it leads to the end... $G$Both sign, logdet are incorrect at the same time. Especially for sign, which has a binary output. If it is incorrect, it is a 100% error. It cannot be tolerated by thresholds, nor can it be verified in segments (in the middle). $U D T$ The decomposition is not unique. The intermediate values of different implementations are inherently different. Only the last three quantities serve as well-defined comparison objects.

**Performance barrier.**: Stabilization is mathematically necessary; the distinction between the naive and intended solutions is how the chain is organized. Reorthogonalizing every slice (group size 1) is correct, but QR takes too much time and leaves the matmul units largely idle. The intended approach is to `stab_interval` one $B_l$ The operation is merged into the matmul section within the group (for high computational strength and parallelization), and only one QR re-orthogonal and triangular factor update is performed between groups. $E = e^{-\Delta\tau K}$ Eigen decomposition can be performed once and reused throughout the entire chain. The group size is constrained by numerical values—multiplication within the group does not result in non-orthogonal logarithms with a dynamic range. $\text{group}\cdot(\Delta\tau\,\lambda_{\max}(K)+\lambda)$ It must remain within the effective bits of working accuracy (fp32 is $\ln(1/\varepsilon) \approx 16$Take a margin $\lesssim 10$Otherwise, the small-scale information within the group will be drowned out by the large-scale rounding noise before orthogonalization, making it unrecoverable.`stab_interval` is the upper limit of the re-orthogonalization rhythm**upper limit**(The kernel can be re-orthogonalized more frequently.)**does not change the mathematical result**(Under fp64, the output deviation of group size 1 / 4 / 8 < 3e-12, verified numerically).

## 2. Operator Definition

### Input decoding and symmetry (operator semantics)

$$
s_{l} = 2 \cdot \text{aux\_field}[l] - 1 \in \{-1, +1\}^N, \qquad
K \leftarrow \tfrac{1}{2}(K + K^{\mathsf T})
$$

Symmetry is the first step of the operator (any random kinetic input is valid).

### Matrix exponent and propagator

$$
E = \exp(-\Delta\tau K) = \sum_{k=0}^{\infty} \frac{(-\Delta\tau K)^k}{k!}
$$

$K$ Symmetry ⇒ Equivalent to eigenvalue decomposition form $E = V\,\mathrm{diag}(e^{-\Delta\tau \lambda_i})\,V^{\mathsf T}$ ($K = V \Lambda V^{\mathsf T}$),$E$ Symmetric positive definite. Golden usage `torch.matrix_exp`The two paths are mathematically equivalent, and either implementation is acceptable.

$$
B_l = \mathrm{diag}(e^{\lambda s_l})\, E, \qquad
A = I + B_{L_\tau} B_{L_\tau - 1} \cdots B_1
$$

**Output**:$\text{greens} = A^{-1}$,$\text{sign} = \mathrm{sgn}(\det A) \in \{-1, +1\}$,$\text{logdet} = \log|\det A|$. ($\det B_l = e^{\lambda \sum_i s_{l,i}} e^{-\Delta\tau\,\mathrm{tr}K} > 0$, but $\det A$ can be negative—this is precisely the symbolic issue.)

### Why does naive multiplication necessarily fail (order of magnitude estimation)

$B$ The growth rate of singular values in the chain is determined by $K$ the spectral radius and $\lambda$ It is decided: multiply to full extent. $L_\tau$ The span of singular values after each slice is approximately $e^{\pm L_\tau (\Delta\tau\, \lambda_{\max}(K) + \lambda)}$. Random symmetry $K \in [-1,1]^{N\times N}$ of $\lambda_{\max} \approx 2\sqrt{N/3}$(Semi-circle law):

| Scale | Logarithmic growth per slice $\Delta\tau\lambda_{\max}+\lambda$ | $L_\tau$ Total span of slices | Consequences |
|------|------|------|------|
| $N=256$, $\Delta\tau=0.0625$, $\lambda=0.3$ | $\approx 1.46$ | $L_\tau = 64$: $e^{\pm 93}$ | **fp32 naive multiplication overflows**(Upper limit $e^{88.7}$); Measured $L_\tau=192$ Chain fp32 direct multiplication produces inf/nan |
| $N=100$, $\Delta\tau=0.125$, $\lambda=0.5$ | $\approx 1.94$ | $L_\tau = 192$: $e^{\pm 372}$ | fp64 direct multiplication does not overflow (upper limit $e^{709.8}$However, the small scale has long been submerged in the large-scale rounding noise: measured results $\log\vert\det\vert$ Bias $O(10^4)$, sign random number |
| $N=24$, $\Delta\tau=0.125$, $\lambda=0.4$ | $\approx 1.0$ | $L_\tau = 96$: $e^{\pm 92}$ | Confirmed with high-precision reference from mpmath: fp64 naive greens bias $O(1)$, logdet deviation $O(10^2)$,**Sign output error**, while the stabilization chain deviation is less than 1.2e-13 |

### QR - UDT stabilization (specific form verified by this operator)

Maintaining the decomposition of partial products $B_l \cdots B_1 = U\,\mathrm{diag}(e^{\log d})\,T$:$U$ Orthogonal,$\log d \in \mathbb{R}^N$(Log-domain scale),$T$ Unit upper triangular matrix.

**Key identity (QR has equal variability for column scaling)**: Let $M$ Be full rank,$D$ Positive diagonal, then $M\,\mathrm{diag}(D)$ and $M$ The (Householder/Gram-Schmidt) QR decomposition has the same $Q$(At most difference in column signs), and $R_{MD} = R_M\,\mathrm{diag}(D)$——because orthogonalization depends only on the direction and order of each column, column scaling does not change the direction. Thus**The scaling factor $D$ Never needs to enter any matrix in a linear scale**: QR always applies to $O(1)$ The working matrix of the norm, the dynamic range exists only in vectors $\log d$ and $T$ within the updated ratio factors.

**Chain update**(Group size $g$ = Implement a self-selected re-orthogonal interval, must satisfy § 1's working accuracy feasibility constraints and $g \le$ `stab_interval`;the golden reference implementation is taken $g = \min(8,\, \lfloor 10/(\Delta\tau\lambda_{\max}+\lambda) \rfloor)$The mathematical result is independent of the group size):

1. Intra-group multiplication:$M = B_{l+g-1} \cdots B_l\, U$(Each step $M \leftarrow \mathrm{diag}(e^{\lambda s})\,(E\,M)$, row scaling + matmul).
2. QR:$Q, \tilde R = \mathrm{QR}(M)$;$\sigma_j = \mathrm{sgn}(\tilde R_{jj})$(0 takes +1).
3. Update:

$$
U' = Q\,\mathrm{diag}(\sigma), \qquad
\log d'_j = \log d_j + \log|\tilde R_{jj}|, \qquad
T' = F\,T, \quad
F_{jk} = \frac{\sigma_j \tilde R_{jk}}{|\tilde R_{jj}|}\, e^{\log d_k - \log d_j} \ (j \le k)
$$

$F$ Unit upper triangular matrix$F_{jj} = 1$), therefore $T$ Throughout the text, the units are in upper triangular form.$\det T = 1$. ($e^{\log d_k - \log d_j}$ In $j < k$ At certain times $\log d$ The values decrease naturally along the chain in descending order. $\le O(1)$; measured in the entire case space $\max|T| < 10^3$,$\mathrm{cond}(T) < 10^9$.)

**The final solution is stable (Loh-Gubernatis scale separation, no overflow throughout the process)**:

$$
D_b^{-1} = e^{-\max(\log d,\, 0)} \le 1, \qquad D_s = e^{\min(\log d,\, 0)} \le 1
$$

Utilization $U U^{\mathsf T} = I$:

$$
A = I + U D T = U\, D_b \underbrace{\left( D_b^{-1} U^{\mathsf T} T^{-1} + D_s \right)}_{M_{\text{inner}}\text{ (all entries are } O(1)\text{)}}\, T
$$

$$
\boxed{\;\text{greens} = T^{-1}\, M_{\text{inner}}^{-1}\, D_b^{-1} U^{\mathsf T}\;}
\qquad
\boxed{\;\text{logdet} = \sum_j \max(\log d_j, 0) + \log|\det M_{\text{inner}}|\;}
$$

$$
\boxed{\;\text{sign} = \mathrm{sgn}(\det U) \cdot \mathrm{sgn}(\det M_{\text{inner}})\;}
$$

**Symbol notation (the origin of each symbol)**: (i) each time QR $R$ Diagonal symbols $\sigma$ Incorporated $U$(Maintained) $\log d$ The recorded values are positive scales); (ii) $T$ The row normalization factor is $|\tilde R_{jj}|$, its symbol has been removed by (i),$T$ Upper triangular form ⇒ $\det T = 1$, does not contribute to the symbol; (iii) $\det D_b > 0$; (iv) the remaining two symbol sources are orthogonal matrices $U$ ($\det = \pm 1$, condition number 1, can be safely calculated) and $O(1)$ Good state small matrices $M_{\text{inner}}$ (slogdet).$T^{-1}$ Substituted with upper triangular form, no division principal element problem.

**Formula verification results**(All completed before writing this document):
- Small dynamic range ($N \le 36$, $L_\tau \le 16$): Compared with the naive fp64, the greens deviation < 1.8e-15, logdet < 7.2e-15, signs are all consistent,$G \cdot A - I$ Residual < 1.3e-14
- Medium dynamic range: Logdet is consistent with `*torch.linalg.slogdet (I + direct multiplication chain)*` to < 1.5e-14 (relatively)
- Large dynamic range ($N=24$, $L_\tau=96$, span $e^{\pm 92}$): Compared with mpmath (130 decimal base), stable greens deviation 1.2e-13, logdet 1.1e-13, sign consistency; same as plain fp64 greens deviation 0.84, logdet deviation 274, sign error
- Extreme scale ($N=100$, $L_\tau=192$, $\lambda=0.5$, $\Delta\tau=0.125$): No overflow consistency identity $G A = G + T^{-1} M_{\text{inner}}^{-1} D_s\, T = I$ Residual 1.7e-12; group size 1 / 4 / 8 output difference < 3.3e-12
- fp32 stable implementation (select group according to above feasibility rules): All calibration cases have sign consistency with fp64 (including $\sigma_{\min}(M_{\text{inner}}) > 10^{-5}$ residual assertion), greens/logdet error see § 4

## 3. API Specification

### Prototype

```python
dqmc_hubbard_greens(Tensor aux_field, Tensor kinetic, float lam, float dtau, int stab_interval=8) -> (Tensor greens, Tensor sign, Tensor logdet)
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| aux_field | Tensor | Yes | int8 | [Ltau, N] | Auxiliary field configuration, 0 → s=− 1, 1 → s= +1 |
| kinetic | Tensor | Yes | float32 | [N, N] | Energy matrix, operator internal symmetry (evaluation range [-1, 1]) |
| lam | float | Yes | - | Scalar | Hubbard-Stratonovich coupling λ (evaluation range [0.1, 0.5]) |
| dtau | float | Yes | - | Scalar | Virtual time step Δτ (evaluation range [0.05, 0.125]) |
| stab_interval | int | No | - | Scalar | Upper limit of reorthogonal interval, default 8; kernel can be reorthogonal more frequently (must meet § 1 /§ 2 feasibility constraints), does not affect mathematical results |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| greens | float32 | [N, N] | Determinant symbol. $A^{-1}$ |
| sign | int32 | [1] | $\mathrm{sgn}(\det A) \in \{-1, +1\}$(zero tolerance) |
| logdet | float32 | [1] | $\log\vert\det A\vert$ |

### Data Types

| aux_field | kinetic | greens/logdet | sign | Internal calculations. |
|-----------|---------|---------------|------|----------|
| int8 | float32 | float32 | int32 | Stabilization chain (scale must be carried in log domain; intermediate quantities in linear domain must remain within work precision representable range, see § 2) |

### Constraints

- $K$ Symmetry is part of operator semantics: Asymmetry input is processed first $(K+K^{\mathsf T})/2$
- `stab_interval` As a positive integer, it is the upper limit of reorthogonal rhythm; mathematical values of three outputs under any rhythm are consistent (golden reference implementation adaptive group selection according to § 2 feasibility rules, does not use this attribute)
- Sign can only take $\pm 1$ ($A$ Full rank is guaranteed by case generation, int32 precise comparison
- Scale vectors are prohibited from being stored in working accuracy in linear scale (upper limit of fp32) $e^{88.7}$Within the case space $\log d$ Span can reach $e^{\pm 370}$)
- Output must be contiguous tensors

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `N`(Number of grid points) | 36 ~ 400 | cases.csv measured value, 36 ~ 256 (16 × 16 grid = 256); hidden cases to 400 (20 × 20 grid) |
| `Ltau`(Virtual time slice count) | 16 ~ 192 | cases.csv measured for 16 to 192 |
| `lam` | 0.1 ~ 0.5 | attr |
| `dtau` | 0.05 ~ 0.125 | attr |
| `stab_interval` | 1 ~ 32 | attr, default 8 |
| `aux_field` Value range. | [0, 1] | int8 |
| `kinetic` Value range. | [-1, 1] | Internal symmetry |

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

**Pass Criteria**(Floating-point output relaxation threshold + Integer output zero tolerance):

| Output | Data Types | Threshold |
|------|----------|------|
| greens / logdet | FLOAT32 | 0.02 |
| sign | INT32 | **0 (Zero tolerance, exactly equal to each element)** |

Floating-point output: MERE < 0.05 and MARE < 0.5 pass. Greens is the matrix inverse: fp32 implements absolute error distribution along the entire matrix $|G|$ The elements randomly cross zero, and the sharp peaks in relative error near zero-crossing points are handled by the evaluation framework's small-value/compensatory criteria (native reference = plain golden, which refers to the fp32 stabilization chain itself; when the native and the tested paths are both fp32, the compensation comparison is fair). The threshold is determined through actual measurements by the evaluation framework's checker: plain (fp32 stabilization chain, feasibility rule grouping) vs. fp64 oracle, with double-run calibration on all 100 cases × 6 draws. The checker determines all cases to be passed, with actual greens within the normal range of MERE ≤ 2.6e-3, max|ΔG| ≤ 2.1e-3, logdet MERE ≤ 4.3e-4; 0.05 reserves a margin of ≥19x for MERE, consistent with the precedent of batched_svd, which also belongs to the "error matrix evenly distributed" category (float32, 0.05). Corner points where all four upper bounds are simultaneously met (N≥ 100 and Ltau≥ 128, and λ= 0.5 with Δτ= 0.125, with actual fp32 error entering the percentile) do not exist within the case space.

**Sign zero-tolerance feasibility margin**: When generating cases, assert for each case (6 draw): (i) plain (fp32), implementation of independent path fp32$E$ (i) Consistent with the sign of fp64 through symmetric eigenvalue decomposition; (ii) $\sigma_{\min}(M_{\text{inner}}) > 10^{-5}$(Actual measurements show that all values are ≥ 5.1e-4, with the perturbation magnitude ranging from fp32 to 1e-6. There is a margin of ≥500x left from the singular point.) The kernel of the stabilization chain implemented correctly will not reverse signs due to floating-point jitter; however, losing any sign recording (§ 2) will inevitably lead to a reversal of the number.

## 5. Standard Golden Code

```python
from typing import Tuple

import torch


def _dqmc_udt_chain(aux_field, kinetic, lam, dtau, compute_dtype, group):
    """UDT chain: Return (U, logd, T), such that B_Ltau... B_1 = U @ diag(exp(logd)) @ T."""
    n = kinetic.shape[0]
    ltau = aux_field.shape[0]
    dev = kinetic.device

    k_sym = kinetic.to(compute_dtype)
    k_sym = 0.5 * (k_sym + k_sym.transpose(0, 1))            # Symmetry (operator semantics)
    e_mat = torch.matrix_exp(-dtau * k_sym)                  # Symmetrically positive definite
    s = aux_field.to(compute_dtype) * 2.0 - 1.0              # {0,1} -> {-1,+1}
    v_diag = torch.exp(lam * s)                              # [Ltau, N] as a diagonal factor per slice

    one = torch.tensor(1.0, dtype=compute_dtype, device=dev)
    u = torch.eye(n, dtype=compute_dtype, device=dev)
    logd = torch.zeros(n, dtype=compute_dtype, device=dev)
    t = torch.eye(n, dtype=compute_dtype, device=dev)

    steps = 0
    for l in range(ltau):
        u = v_diag[l].unsqueeze(1) * (e_mat @ u)             # B_l @ (U working matrix)
        steps += 1
        if steps == group or l == ltau - 1:
            q, r = torch.linalg.qr(u)
            diag = r.diagonal()
            sigma = torch.where(diag < 0, -one, one)
            absd = diag.abs()
            u = q * sigma.unsqueeze(0)                       # Column sign correction => diag(R') > 0
            rn = (sigma.unsqueeze(1) * r) / absd.unsqueeze(1)
            w = torch.exp(logd.unsqueeze(0) - logd.unsqueeze(1))   # w[j,k]=exp(logd_k-logd_j)
            factor = torch.triu(rn * w)
            factor.diagonal().fill_(1.0)                     # Upper triangular matrix
            t = factor @ t
            logd = logd + torch.log(absd)
            steps = 0
    return u, logd, t


def _dqmc_stable_outputs(u, logd, t):
    """Stable computation by decomposing UDT (greens, sign, logdet), no large number overflow throughout."""
    n = u.shape[0]
    eye = torch.eye(n, dtype=u.dtype, device=u.device)
    t_inv = torch.linalg.solve_triangular(t, eye, upper=True, unitriangular=True)
    db_inv = torch.exp(-torch.clamp(logd, min=0.0))          # ≤ 1
    ds = torch.exp(torch.clamp(logd, max=0.0))               # ≤ 1
    m_inner = db_inv.unsqueeze(1) * (u.transpose(0, 1) @ t_inv) + torch.diag(ds)

    sgn_inner, logabs_inner = torch.linalg.slogdet(m_inner)
    sgn_u, _ = torch.linalg.slogdet(u)                       # Orthogonal matrix, det = ±1
    logdet = torch.clamp(logd, min=0.0).sum() + logabs_inner
    sign = sgn_u * sgn_inner
    greens = t_inv @ torch.linalg.solve(m_inner, db_inv.unsqueeze(1) * u.transpose(0, 1))
    return greens, sign, logdet


def _dqmc_hubbard_greens_core(aux_field, kinetic, lam, dtau, compute_dtype, group=1):
    """Core computation: QR - UDT stabilization chain + stable output. Group is the size of the orthogonal group."""
    u, logd, t = _dqmc_udt_chain(aux_field, kinetic, lam, dtau, compute_dtype, group)
    return _dqmc_stable_outputs(u, logd, t)


def _stable_group_size(kinetic, lam, dtau, cap=8, budget=10.0):
    """Select the size of the orthogonal group according to working accuracy feasibility rules (desc § 2):
    The group-based logarithmic dynamic range is group * (dtau*max|λ(K_sym)| + |lam|) ≤ budget (≈ ln(1 / eps_fp32) with a margin),
    And capped at cap. The golden reference implementation has a fixed cap of 8."""
    k_sym = 0.5 * (kinetic + kinetic.transpose(0, 1))
    lam_max = float(torch.linalg.eigvalsh(k_sym.float()).abs().max())
    per_slice = abs(dtau) * lam_max + abs(lam)
    return max(1, min(cap, int(budget / max(per_slice, 1e-6))))


def dqmc_hubbard_greens(
    aux_field: torch.Tensor,
    kinetic: torch.Tensor,
    lam: float,
    dtau: float,
    stab_interval: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """plain golden = bench： fp32 Stable chain (re-integrated group fixed) 8 That's right. fp32 Qatar's data access,
    Greens/logdet outputs fp32, sign int32.

    stab_interval is the upper limit of the measured kernel re-pacing, which does not affect math.
    results (mathematical values = true values of fp64, see oracle); the golden reference implementation follows the working accuracy feasibility rules of § 2.
    Adaptive selection of groups (upper limit 8), this attribute is not used.
    """
    group = _stable_group_size(kinetic, float(lam), float(dtau))
    greens, sign, logdet = _dqmc_hubbard_greens_core(
        aux_field, kinetic, float(lam), float(dtau), torch.float32, group=group)
    return (greens.to(torch.float32),
            sign.to(torch.int32).reshape(1),
            logdet.to(torch.float32).reshape(1))


def dqmc_hubbard_greens_oracle(
    aux_field: torch.Tensor,
    kinetic: torch.Tensor,
    lam: float,
    dtau: float,
    stab_interval: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle (g): dtype-agnostic, floating-point calculation accuracy follows kinetic (under golden_precision = fp64_cpu, it is
    fp64 True value; fp64 The lower positive contour size does not affect the results. 1 / 4 / 8 Offset < 3.3e-12 ）；
    The sign is always int32 (category quantity). Under fp32 input, it is consistent with plain golden bit by bit."""
    group = _stable_group_size(kinetic, float(lam), float(dtau))
    greens, sign, logdet = _dqmc_hubbard_greens_core(
        aux_field, kinetic, float(lam), float(dtau), kinetic.dtype, group=group)
    return (greens.to(kinetic.dtype),
            sign.to(torch.int32).reshape(1),
            logdet.to(kinetic.dtype).reshape(1))
```

## 6. Additional Information

### Examples

```python
import torch

N, Ltau = 144, 96          # 12x12 matrix, beta = Ltau * dtau = 9.6

aux_field = torch.randint(0, 2, (Ltau, N), dtype=torch.int8, device="npu")
kinetic = torch.rand(N, N, dtype=torch.float32, device="npu") * 2 - 1

greens, sign, logdet = dqmc_hubbard_greens(aux_field, kinetic,
                                           lam=0.4, dtau=0.1, stab_interval=8)
# greens.shape: [N, N]，sign.shape: [1]（±1），logdet.shape: [1]
```

### Properties that can be used for self-checking (all numerically verified)

- **Consistency**:$G \cdot A = I$(Used in form without overflow under large dynamic range) $G A = G + T^{-1} M_{\text{inner}}^{-1} D_s T$ Verification
- **Decoding symmetry**: Auxiliary, fully 0 equipped $\lambda$ Matched with fully 1 $-\lambda$ Bit-by-bit results are consistent
- **Invariance of stab**: The size of the reorthogonal group (1 / 4 / 8 /...) does not affect the output.
- **Comparison with medium dynamic range**: logdet and `*torch.linalg.slogdet (I + direct multiplication chain)*` The output dtype must be consistent with...
- **Determinant identity**:$\text{logdet} = \sum_j \max(\log d_j, 0) + \log|\det M_{\text{inner}}|$ Consistent with direct slogdet within the representable range

### References

- Blankenbecler, R., Scalapino, D. J., Sugar, R. L. (1981). "Monte Carlo calculations of coupled boson-fermion systems". Phys. Rev. D 24, 2278 (BSS algorithm)
- Loh, E. Y., Gubernatis, J. E. et al. (1990). "Sign problem in the numerical simulation of many-electron systems". Phys. Rev. B 41, 9301 (symbolic problem + stabilization of scale separation)
- Troyer, M., Wiese, U.-J. (2005). "Computational complexity and fundamental limitations to fermionic quantum Monte Carlo simulations". Phys. Rev. Lett. 94, 170201 (symbolic problem NP-hard)
- Assaad, F. F., Evertz, H. G. (2008). "World-line and Determinantal Quantum Monte Carlo Methods". Lecture Notes in Physics 739 (UDT/QR standard formulation for stabilization chains)
- Bai, Z., Chen, C., Scalettar, R., Yamazaki, I. (2009). "Numerical methods for quantum Monte Carlo simulations of the Hubbard model" (stabilization of linear algebra analysis)
