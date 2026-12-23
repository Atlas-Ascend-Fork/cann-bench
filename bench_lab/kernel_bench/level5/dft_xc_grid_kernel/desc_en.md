# DftXcGridKernel Operator API

## 1. Operator Overview

DFT (Density Functional Theory) numerical integration kernel: Grid point density evaluation → PBE swap-related functional evaluation at each point → XC energy and $V_{xc}$ Matrix assembly. This is used in quantum chemistry software such as Gaussian / PySCF / GPU4PySCF. `numint` Module hotspots – SCF requires evaluating electron densities at tens of thousands of integration points for each iteration step. $\rho$ Along with their gradients, evaluating swap-related functionals at each point (approximately 20 times involving power/ln/exp/div type of transcendental functions), and then converting the functional derivatives back into the basis function matrix. The computing power requirements for these three stages are distinctly different: density evaluation and $V_{xc}$ assembly are $[G, N_b] \times [N_b, N_b]$ Level GEMM: Functional evaluation is a pure element-by-element hyperfunction chain, with data dependencies between the three stages.

This operator adopts the PBE functional (the factual standard of the GGA family) without spin polarization (closed-shell). The semantic specifications are fully self-sufficient: all formulas and constants are provided in § 2.$v_\rho / v_\sigma$ It defines the precise partial derivatives of the functional, along with two strong contracts that can be verified case by case.$V_{xc}$ Symmetry and variational consistency $\partial E_{xc}/\partial \texttt{dm}_{\mu\nu} = V_{xc,\mu\nu}$).

**Main Use Cases**:
- KS - DFT SCF Iterative XC energy and potential matrix construction (Gaussian/ PySCF / GPU4PySCF numint hotspots)
- Within a single operator, there is a data dependency load that combines "superfunction point-by-point chains + GEMM assembly" (this is the first operator in this task suite to use this mechanism; it corresponds to colocated_prefill_decode's dual load sharing mechanism, but the mechanism is different—the load mixing here is a series within the same data stream, not the combination of two independent loads).
- Optimization for block processing and intermediate quantity retention under large grid point batch sizes

**Operator Characteristics**:
- Difficulty level: L5 (FusedComposite)
- Four inputs and two outputs (scalar energy + symmetric matrix), no attribute parameters
- Numerical protection ($\rho/\sigma$ Lower limit and $t^2$ Upper limit) are part of the specifications; any random input is valid
- $v_\rho$,$v_\sigma$ For functional pairs $\rho$,$\sigma$ of**Precise partial derivatives**(golden is implemented using torch.autograd; the implementation can be done using analytical expressions, automatic differentiation, or any equivalent method)
- **Energy accuracy contract anchored to chemical accuracy**: Scale the case space to the actual molecule $|E_{xc}|$ Magnitude, threshold ensures that the absolute error of energy per case ≤ 1 kcal/mol (see § 4);$V_{xc}$ Output is often normalized by constant translation (see § 2, step 6)

**Why L5**(About 2 times more difficult than L4/FusedComposite):
- **Correctness ≠ speed**According to § 2, by translating step by step (density GEMM → point-wise functional → assembly GEMM, with full-field tensors traveling back and forth at each stage), the correct results can be obtained through all-precision tests. However, the performance can only be anchored at the naive baseline level (expected score ~ 0.5 level). To approach the hardware lower bound, it is necessary to divide the process into blocks. The sequence of "density evaluation → functional chain → assembly" is arranged as a block-based workflow: the functional chain represents the pure VEC throughput, while density/assembly corresponds to CUBE and GEMM. These two types of units naturally complement each other, and the block-based workflow allows for overlapping of their functions.$v_\rho/v_\sigma$ The evaluation method (analytic expansion vs numerical methods) and the residency and reuse of intermediate quantities ($\rho, \nabla\rho, \sigma, v_\rho, v_\sigma$ total $O(G)$ level 6 streams) are also areas of design space.**The choice of mixed loading scheduling and derivative evaluation schemes is the subject of evaluation.**Accuracy constraints
- **Irregular precise terms**: There are PBE/PW92 functional chains, and 12 specification constants, with two levels of nested transcendental functions.$\ln$ containing $A(ε_c(\rho))$ feedback) and three places of numerical protection. Each constant, each protection location,$t^2$ and $s^2$ two definitions of approximate gradients that are easily confused will be tested separately with hidden cases (attached with standard $r_s$ point literature values, see § 2)
- **Contract verifiable**: Variational consistency $\partial E_{xc}/\partial \texttt{dm} = V_{xc}$ Locking the energy path and potential matrix path as a coherent whole (fp64 central difference verification up to 3.7e-11),$v_\rho/v_\sigma$ any approximation error, any missing items in the assembly formula (such as missing factors 2, missing symmetric terms) will break the contract
- **Implement specifications rather than overly visible tests**: Hide the specification dimensions that cover public use cases outside of the evaluation set (dm: full 0 / constant rank 1 / ± 10 with large value range, ao_grad, full 0, LDA degeneration, prime numbers G, non-aligned Nb, G≈Nb and G≫Nb, active protection area in extreme value range, etc.)

## 2. Operator Definition

Unit system: Hartree atomic units.$G$ = number of lattice points,$N_b$ = number of basis functions;$\mu,\nu \in [0,N_b)$,$g \in [0,G)$.

### First step: Density matrix symmetry + lattice point density evaluation

$$
D = \tfrac{1}{2}\big(\texttt{dm} + \texttt{dm}^{\mathsf T}\big) \quad \text{(idempotent projection; the physical density matrix is a fixed point)}
$$

$$
\rho_g = \sum_{\mu\nu} \varphi_{g\mu} D_{\mu\nu} \varphi_{g\nu}, \qquad
(\nabla\rho)^{x}_g = 2\sum_{\mu\nu} (\partial_x\varphi)_{g\mu} D_{\mu\nu} \varphi_{g\nu} \ \ (x=1,2,3), \qquad
\sigma_g = |\nabla\rho_g|^2
$$

where $\varphi = \texttt{ao\_values}$,$\partial\varphi = \texttt{ao\_grad}$. Please note that $\nabla\rho$ factor 2 comes from $D$ symmetry ($\nabla(\varphi D \varphi) = 2\,\partial\varphi\, D\, \varphi$); Symmetry cannot be omitted, otherwise $\nabla\rho$ for asymmetric random `dm` is incorrect.

### Second step: Numerical protection (a part of the specification, ensuring that any random input is valid)

$$
\rho \leftarrow \max(\rho,\ 10^{-8}), \qquad
\sigma \leftarrow \max(\sigma,\ 10^{-20}), \qquad
t^2 \leftarrow \min(t^2,\ 10^{8})
$$

All three protections are within the "differentiable semantics":$v_\rho/v_\sigma$ is the precise partial derivative of the function after protection, and the partial derivative at the truncation point is 0. Value basis:
- $\rho$ Lower Limit $10^{-8}$: Ensure the fp32 path $s^2 = \sigma/(4c\rho^{8/3})$ The backward propagation of a type of division operator (square of the denominator) $\ge 6.9\times10^{-41}$) and $A^2t^4$ ($\le 2.8\times10^{35}$) does not cause overflow/underflow - the lower limit is taken as $10^{-10}$ The square of the denominator at this time $\sim10^{-49}$ Underflow in fp32 results in 0,$v_\rho$ Causes inf (random low-density input can be reproduced in experiments)
- $t^2$ Basis for the upper limit:$H$ At a large $t$ Limit, precisely saturated at $-\varepsilon_c$(Relative deviation at the truncation point $\le 1/(A\,t^2) \le 10^{-5}$, actual measurement of 1.0e-14)

### Third step: Exchange of PBE

$$
e_x^{\text{unif}}(\rho) = -\tfrac{3}{4}\left(\tfrac{3}{\pi}\right)^{1/3} \rho^{4/3}, \qquad
s^2 = \frac{\sigma}{4\,(3\pi^2)^{2/3}\, \rho^{8/3}}
$$

$$
F_x = 1 + \kappa - \frac{\kappa}{1 + \mu s^2/\kappa}, \qquad
\kappa = 0.804, \quad \mu = 0.2195149727645171
$$

$$
e_{x} = e_x^{\text{unif}} \cdot F_x \quad \text{(exchange energy density per unit volume, including the factor } \rho^{4/3}\text{)}
$$

### Fourth step: Uniform electron gas association of PW92 + Gradient correction of PBE

PW92 (without spin polarization,$\zeta = 0$):

$$
r_s = \left(\frac{3}{4\pi\rho}\right)^{1/3}, \qquad
\varepsilon_c^{\text{unif}}(r_s) = -2A(1+\alpha_1 r_s)\,
\ln\!\left[1 + \frac{1}{2A(\beta_1 r_s^{1/2} + \beta_2 r_s + \beta_3 r_s^{3/2} + \beta_4 r_s^2)}\right]
$$

$$
A = 0.0310907,\ \ \alpha_1 = 0.21370,\ \ \beta_1 = 7.5957,\ \ \beta_2 = 3.5876,\ \ \beta_3 = 1.6382,\ \ \beta_4 = 0.49294
$$

Standard $r_s$ Numerical anchor of points (the exact value of this formula under fp64, can be used for self-checking, Hartree):

| $r_s$ | 0.5 | 1.0 | 2.0 | 5.0 |
|---|---|---|---|---|
| $\varepsilon_c^{\text{unif}}$ | −0.0766187 | −0.0597737 | −0.0447595 | −0.0282162 |

Gradient correction of PBE (without spin polarization $\phi = 1$):

$$
t^2 = \frac{\sigma}{4\,k_s^2\, \rho^2}, \qquad
k_s = \sqrt{\frac{4 k_F}{\pi}}, \qquad
k_F = (3\pi^2\rho)^{1/3}
\qquad\Big(\text{that is, } t^2 = \frac{\pi\,\sigma}{16\,(3\pi^2\rho)^{1/3}\rho^2}\Big)
$$

$$
A_H = \frac{\beta/\gamma}{\exp(-\varepsilon_c^{\text{unif}}/\gamma) - 1}, \qquad
H = \gamma \ln\!\left[1 + \frac{\beta}{\gamma} t^2 \frac{1 + A_H t^2}{1 + A_H t^2 + A_H^2 t^4}\right]
$$

$$
\gamma = \frac{1-\ln 2}{\pi^2}, \qquad \beta = 0.06672455060314922
$$

$$
e_{c} = \rho\,(\varepsilon_c^{\text{unif}} + H) \quad \text{(correlation energy density per unit volume, including the factor } \rho\text{)}
$$

**Caution for confusion**:$s^2$(For exchange, denominator $\rho^{8/3}$) and $t^2$(For association, denominator $(3\pi^2\rho)^{1/3}\rho^2 = k_F\rho^2$) are two different reduced gradients, not to be mixed together.

### Fifth step: Energy and $V_{xc}$ Assembly

$$
\texttt{exc\_energy} = \sum_g w_g\, \big(e_{x,g} + e_{c,g}\big) \quad \in \mathbb{R}^{1}
$$

Dimension explanation:$e_x$ Already included $\rho^{4/3}$,$e_c$ Already included $\rho$, and when adding**No longer**Multiply $\rho$.

$$
v_{\rho,g} = \frac{\partial e_{xc}}{\partial \rho}\Big|_g, \qquad
v_{\sigma,g} = \frac{\partial e_{xc}}{\partial \sigma}\Big|_g
\quad \text{(exact partial derivatives of the safeguarded functional } e_{xc} = e_x + e_c\text{)}
$$

Use torch.autograd for golden $\rho/\sigma$ Derive precise derivatives from leaf tensors; the implementation can use analytical expressions, automatic differentiation, or any mathematical equivalent methods. The analytical anchor for the LDA part:$\partial e_x^{\text{unif}}/\partial\rho = -(3/\pi)^{1/3}\rho^{1/3}$.

$$
V_{xc,\mu\nu} = \sum_g w_g \Big[ v_{\rho,g}\, \varphi_{g\mu}\varphi_{g\nu}
+ 2 v_{\sigma,g} \big( (\nabla\rho_g \!\cdot\! (\nabla\varphi)_{g\mu})\, \varphi_{g\nu}
+ \varphi_{g\mu}\, (\nabla\rho_g \!\cdot\! (\nabla\varphi)_{g\nu}) \big) \Big]
$$

### Sixth step: Output normalization (part of the evaluation criteria)

$$
\texttt{vxc\_shifted} = V_{xc} + C, \qquad C = 10.0
$$

Physical $V_{xc}$ Elements are densely distributed on both sides of zero (non-diagonal elements around 0), and the relative error criterion is meaningless in the vicinity of zero. Similar to the sign normalization of batched_svd, this operator inserts a constant into the output semantics: after translation, non-diagonal elements cluster near $+C$ while diagonal elements (after case space scaling) $\approx C-5$are far from zero, and the comparison becomes $|err|/(|V_{xc}+C|) \approx |err|/C$ absolute error criteria, with energy thresholds able to be tightened to chemical precision (§ 4).$C=10.0$ Take the physical $V_{xc}$ element magnitude (diagonal elements after scaling) $\sim -5$and non-diagonal elements $\sim \pm 0.3$) as the upper limit, without suppressing the discrimination ability. The user uses $\texttt{vxc\_shifted} - C$ to restore the physical $V_{xc}$; The absolute precision lower limit of the restored value is achieved by translation $C\cdot\varepsilon_{fp32} \approx 1.2\times10^{-6}$ Ha, far lower than chemical significance.

**Contract**(holds for any random input in mathematics, hidden cases are tested case by case):
- Symmetry:$\texttt{vxc\_shifted} = \texttt{vxc\_shifted}^{\mathsf T}$(Verification from fp64 to 2.5e-15 relative deviation)
- Variational consistency:$\partial\, \texttt{exc\_energy} / \partial\, \texttt{dm}_{\mu\nu} = \texttt{vxc\_shifted}_{\mu\nu} - C$(Elementwise derivative of the original asymmetry `dm` Element-wise derivative; fp64 central difference verification up to 3.7e-11) - overall consistency constraints of the energy path and potential matrix path
- Degradation relationship:`ao_grad`=0 $\Rightarrow$ $F_x = 1$,$H = 0$Degrades to LSDA (LDA exchange + PW92);`dm`=0 $\Rightarrow$ $\rho$ The entire system operates at the protective lower limit.$\texttt{exc}$ finite and $\texttt{vxc\_shifted} \equiv C$(Precise);`dm` As a constant matrix $\Rightarrow$ Rank 1 density

## 3. API Specification

### Prototype

```python
dft_xc_grid_kernel(Tensor ao_values, Tensor ao_grad, Tensor dm, Tensor grid_weights) -> (Tensor exc_energy, Tensor vxc_shifted)
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| ao_values | Tensor | Yes | float32 | [G, Nb] | Values of basis functions at grid points φ_gμ |
| ao_grad | Tensor | Yes | float32 | [3, G, Nb] | Three components of basis function gradient |
| dm | Tensor | Yes | float32 | [Nb, Nb] | Density matrix, first symmetrized D=(dm+dmᵀ)/ 2; evaluation range scaled case by case \|Exc\| As a true molecular weight level |
| grid_weights | Tensor | Yes | float32 | [G] | Integral weight, always positive; evaluation value [1e-6, min(1e-2, 16/G)] (Σw ~ physical constant) |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| exc_energy | float32 | [1] | Energy of XC Σ w· e_xc (Hartree; chemical contract sub-kcal/mol, see § 4) |
| vxc_shifted | float32 | [Nb, Nb] | Potential matrix XC after translation V_xc + 10.0 (symmetric; ∂ exc_energy /∂dm = vxc_shifted − 10.0) |

### Data Types

| Input dtype | Output dtype | Internal calculations. |
|-----------|-----------|----------|
| float32 | float32 | fp32 (Evaluation of function chain points; low-density branches recommended to use log1p / expm1 type high-precision primitives, see § 4) |

### Constraints

- The dtype of the four Tensor inputs must be consistent (float32)
- Dimension consistency: ao_values, [G,Nb], and ao_grad, [3,G,Nb] share the G and Nb elements; dm is the square matrix of [Nb,Nb]; grid_weights is the [G].
- Numerical protection (ρ lower limit 1e-8, σ lower limit 1e-20, t² upper limit 1e8) and output translation +10.0 are part of the semantics and must be implemented; protection is within the differentiable semantics (truncated point derivative is 0)
- The positivity of grid_weights is guaranteed by the cases of value_range; ao/dm can be any random value (for protection purposes).
- Memory constraints: The total input+output space for cases must be ≤ 2 + GB according to fp64.
- Both outputs must be contiguous tensors

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `G`(Number of grid points) | 500 ~ 65536 | cases.csv was measured against 500 ~ 65536, with the main version being 2000 ~ 50000 |
| `Nb`(Number of basis functions) | 8 ~ 256 | cases.csv measured for 8 to 256 |
| dtype | float32 | Single dtype |
| `ao_values` Value range. | [-2, 2] | In conventional evaluation, [-1, 1] is used. |
| `ao_grad` Value range. | [-10, 10] | For regular evaluation, [-1, 1] is used; all 0 cases are considered as LDA degraded examples |
| `dm` Value range. | [-1e4, 1e4] | Regular evaluation scales case by case (\|Exc\| Target min(0.32 ·Nb, 30) Ha); ±10 / ±1e4 are for value robustness examples |
| `grid_weights` Value range. | [1e-6, 1e-2] | Always positive; the upper bound for regular evaluation is min(1e-2, 16/G) |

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

**Pass Criteria**(This operator uses a chemical accuracy anchor threshold):

| Data Types | FLOAT32 |
|----------|---------|
| **Pass Threshold** | 3e-5 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

**Chemical accuracy contract.**(Threshold basis):

1 kcal/mol = 1.5936e-3 Ha. Case-specific `dm`/`grid_weights` Value scales case by case to real molecular weight levels:$|E_{xc}|$ Target $\min(0.32 N_b, 30)$ Ha (Compared to the real system: H₂O/ def2 - SVP $\approx -9.2$ Ha, benzene/ def2 - SVP $\approx -37$ Ha), measured non-robust versions $|E_{xc}| \in [2.7, 52]$ Ha (Including fluctuations between draws). Relative threshold 3e-5 provides an upper bound on absolute energy errors case by case:

| Version | Typical \|Exc\| (Ha) | 3e-5 × \|Exc\| (kcal/mol) |
|---|---|---|
| Small molecules (H₂O/ NH 3/ CH 4 versions, Nb ≤ 48) | 3 ~ 15 | 0.06 ~ 0.28 |
| Medium systems (ethanol/ glycine/ benzene versions, Nb 72 ~ 119) | 20 ~ 36 | 0.38 ~ 0.68 |
| Large base sets/ large systems (Nb 128 ~ 256) | 25 ~ 52 | 0.47 ~ 0.98 |

That is, the energy error contract for all molecular version cases **sub-kcal/mol**(Maximum 0.98 kcal/mol). Measured relative energy error of the reference implementation (fp32 data path) $\le 1.4\times10^{-7}$Conversion $\le 0.004$ kcal/mol, with a margin of more than 200x above the contractual upper bound. The value ranges of the robust profiles (dm full 0 / constants/± 10 /± 1e4, weight constants, ao_grad full 0 /± 10, etc.) do not represent molecular systems and are not within the kcal anchor range; they are covered by the same relative criteria (scale-independent). $|E_{xc}|$ Threshold feasibility and

**Threshold feasibility and $V_{xc}$ processing**: Physics $V_{xc}$ Element over-zero density, directly using relative criteria in the 3e-5 profile will inevitably lead to false negatives—output normalization is required. $V_{xc}+10$(§ 2, sixth step) Convert the element-by-element criteria to an absolute error criterion. Implement using an independent fp32 (pow uses exp/log,$\ln(1+x)$/$\exp(x)-1$ uses naive methods, reverse reduction order, partial derivatives built on alternative graphs) vs fp64 oracle, tested through the evaluation framework checker: all 23 case configurations passed; plain golden achieved success for all 100 cases × 2 ~ 8 seeds, failed for worst 0 cases; worst MERE = 3.6e-7 (margin of 83x), worst MARE = 3.6e-5 (MARE criterion, 3e-4, margin 8.4x).**Numerical recommendations**low-density branch $\ln(1+1/\text{den})$ and $\exp(-\varepsilon_c/\gamma)-1$ Use log1p / expm1 type high-precision primitives for evaluation (golden implementation). Discriminative power (measured, 3e-5): missing dm symmetry,$\nabla\rho$ missing factor 2, missing $H$ corrections, incorrect use of PW92 constants,$e_c$ multiple multiplications, $\rho$missing output translation,$t^2$ misuse $s^2$ Rejected in both scaling and value range profiles;$V_{xc}$ The gradient term leakage factor of 2 is below the threshold in the scaling range (2.2e-5), but is explicitly rejected by the value range (dm±10 cases) with MERE = 9.2e-5, MARE = 1.8e-3. This requires all cases to be tested, with the discrimination power borne by the case space.

## 5. Standard Golden Code

```python
import math
from typing import Tuple

import torch



# === PBE Exchange Constant ===
_PBE_KAPPA = 0.804
_PBE_MU = 0.2195149727645171

# === PBE Associated Constant ===
_PBE_BETA = 0.06672455060314922
_PBE_GAMMA = (1.0 - math.log(2.0)) / (math.pi ** 2)

# === PW92 Spin-Polarization ε_c(r_s) Constant ===
_PW92_A = 0.0310907
_PW92_ALPHA1 = 0.21370
_PW92_BETA1 = 7.5957
_PW92_BETA2 = 3.5876
_PW92_BETA3 = 1.6382
_PW92_BETA4 = 0.49294

# === Lower/Upper Value Protection Limits (Part of Specification) ===
_RHO_FLOOR = 1e-8
_SIGMA_FLOOR = 1e-20
_T2_CEIL = 1e8

# === Output Normalization Constant (Part of Specification, See desc § 2) ===
# vxc_shifted = vxc + _VXC_SHIFT; The user subtracts this constant to restore the physical V_xc
_VXC_SHIFT = 10.0


def _xc_energy_density(rho_raw, sigma_raw):
    """Point-by-point XC energy density e_xc (ρ, σ) [G] (including numerical protection, differentiable, dtype follows input)."""
    rho = torch.clamp(rho_raw, min=_RHO_FLOOR)
    sigma = torch.clamp(sigma_raw, min=_SIGMA_FLOOR)

    # --- PBE Exchange ---
    # e_x^unif = −(3/4)(3/π)^{1/3} ρ^{4/3}
    ex_unif = -0.75 * (3.0 / math.pi) ** (1.0 / 3.0) * torch.pow(rho, 4.0 / 3.0)
    # s² = σ / (4 (3π²)^{2/3} ρ^{8/3})
    s2 = sigma / (4.0 * (3.0 * math.pi ** 2) ** (2.0 / 3.0) * torch.pow(rho, 8.0 / 3.0))
    # F_x = 1 + κ − κ/(1 + μ s²/κ)
    fx = 1.0 + _PBE_KAPPA - _PBE_KAPPA / (1.0 + _PBE_MU * s2 / _PBE_KAPPA)
    ex_density = ex_unif * fx

    # --- PW92 Uniform Electron Gas Associated ε_c^unif(r_s) ---
    # r_s = (3/(4πρ))^{1/3}
    rs = torch.pow(3.0 / (4.0 * math.pi) / rho, 1.0 / 3.0)
    rs_sqrt = torch.sqrt(rs)
    den = 2.0 * _PW92_A * (_PW92_BETA1 * rs_sqrt + _PW92_BETA2 * rs
                           + _PW92_BETA3 * rs * rs_sqrt + _PW92_BETA4 * rs * rs)
    eps_c = -2.0 * _PW92_A * (1.0 + _PW92_ALPHA1 * rs) * torch.log1p(1.0 / den)

    # --- PBE Gradient Correction H(ρ, σ, ε_c) ---
    # t² = σ / (4 × k_s × ρ²), k_s = √(4 × k_F /π), k_F = (3 × π²ρ)^{1 / 3} (No spin polarization φ= 1)
    kf = torch.pow(3.0 * math.pi ** 2 * rho, 1.0 / 3.0)
    t2 = sigma * math.pi / (16.0 * kf * rho * rho)
    t2 = torch.clamp(t2, max=_T2_CEIL)
    # A = (β/γ) / [exp(−ε_c/γ) − 1]
    a_h = (_PBE_BETA / _PBE_GAMMA) / torch.expm1(-eps_c / _PBE_GAMMA)
    at2 = a_h * t2
    # H = γ ln[1 + (β/γ) t² (1 + A t²)/(1 + A t² + A² t⁴)]
    h = _PBE_GAMMA * torch.log1p(
        (_PBE_BETA / _PBE_GAMMA) * t2 * (1.0 + at2) / (1.0 + at2 + at2 * at2))
    ec_density = rho * (eps_c + h)

    return ex_density + ec_density


def _dft_xc_grid_kernel_core(ao_values, ao_grad, dm, grid_weights, compute_dtype):
    """Core computation: Execute with compute_dtype accuracy, return (exc_energy [1], vxc_matrix [Nb, Nb])."""
    phi = ao_values.to(compute_dtype)
    dphi = ao_grad.to(compute_dtype)
    d = dm.to(compute_dtype)
    w = grid_weights.to(compute_dtype)

    # === 1. Density Matrix Symmetrization Projection (Idempotent) + Lattice Density/Gradient ===
    d = (d + d.transpose(0, 1)) / 2
    phid = phi @ d                                             # [G, Nb] = (φ D)
    rho = (phi * phid).sum(dim=-1)                             # [G]
    grad_rho = 2.0 * (dphi * phid.unsqueeze(0)).sum(dim=-1)    # [3, G]
    sigma = (grad_rho * grad_rho).sum(dim=0)                   # [G]

    # === 2 / 3. Point-by-Point Functional Evaluation + Precise Partial Derivatives v_ ρ = ∂e/∂ρ, v_ σ = ∂e/∂σ (autograd) ===
    rho_leaf = rho.detach().requires_grad_(True)
    sigma_leaf = sigma.detach().requires_grad_(True)
    e_xc = _xc_energy_density(rho_leaf, sigma_leaf)            # [G]
    vrho, vsigma = torch.autograd.grad(e_xc.sum(), (rho_leaf, sigma_leaf))

    # === 4. Energy Integration ===
    exc_energy = (w * e_xc.detach()).sum().reshape(1)          # [1]

    # === 5. V_xc Matrix Assembly (GEMM) ===
    wvr = w * vrho                                             # [G]
    wvs = w * vsigma                                           # [G]
    m = (grad_rho.unsqueeze(-1) * dphi).sum(dim=0)             # [G, Nb] = ∇ρ·∇φ
    vxc = phi.transpose(0, 1) @ (wvr.unsqueeze(-1) * phi)
    vxc = vxc + 2.0 * (m.transpose(0, 1) @ (wvs.unsqueeze(-1) * phi)
                       + phi.transpose(0, 1) @ (wvs.unsqueeze(-1) * m))

    # === 6. Output normalization: constant translation (evaluation specification, see desc § 2) ===
    vxc_shifted = vxc + _VXC_SHIFT
    return exc_energy.contiguous(), vxc_shifted.contiguous()


def dft_xc_grid_kernel(
    ao_values: torch.Tensor,
    ao_grad: torch.Tensor,
    dm: torch.Tensor,
    grid_weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    DFT XC numerical integration golden reference (plain golden = bench: fp32 data path).

    Args:
        ao_values: [G, Nb] basis function values φ_gμ at grid points.
        ao_grad: [3, G, Nb] basis function gradient three components (∂φ/∂x, ∂φ/∂y, ∂φ/∂z).
        dm: [Nb, Nb] density matrix, operator symmetry first D = (dm + dmᵀ)/2.
        grid_weights: [G] integration weights (positive, evaluation range [1e-6, 1e-2]).

    Returns:
        exc_energy: [1] XC energy Σ_g w_g e_xc, g, dtype consistent with ao_values.
        vxc_shifted: [Nb, Nb] after translation, XC potential matrix V_xc + 10.0 (symmetric;
                     ∂exc_energy/∂dm_ μν = vxc_shifted_ μν − 10.0), dtype consistent with ao_values.
    """
    exc_energy, vxc_shifted = _dft_xc_grid_kernel_core(
        ao_values, ao_grad, dm, grid_weights, torch.float32)
    return exc_energy.to(ao_values.dtype), vxc_shifted.to(ao_values.dtype)


def dft_xc_grid_kernel_oracle(
    ao_values: torch.Tensor,
    ao_grad: torch.Tensor,
    dm: torch.Tensor,
    grid_weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _dft_xc_grid_kernel_core(
        ao_values, ao_grad, dm, grid_weights, ao_values.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

G, Nb = 24000, 114   # Benzene / def2 - SVP range

ao_values = torch.empty(G, Nb, dtype=torch.float32, device="npu").uniform_(-1, 1)
ao_grad = torch.empty(3, G, Nb, dtype=torch.float32, device="npu").uniform_(-1, 1)
dm = torch.empty(Nb, Nb, dtype=torch.float32, device="npu").uniform_(-0.03, 0.03)
grid_weights = torch.empty(G, dtype=torch.float32, device="npu").uniform_(1e-6, 6.7e-4)

exc_energy, vxc_shifted = dft_xc_grid_kernel(ao_values, ao_grad, dm, grid_weights)
# exc_energy.shape: [1]；vxc_shifted.shape: [Nb, Nb]，vxc_shifted == vxc_shifted.T
vxc_physical = vxc_shifted - 10.0   # Restore physical V_xc
```

### Real molecular weight comparison (cases.csv annotation specification)

| System / basis set: | Nb | Typical lattice G |
|---|---|---|
| H₂O / def2-SVP | 24 | ~34000 |
| H₂O / def2-TZVP | 43 | ~34000 |
| Ethanol / def2 - SVP | 72 | ~46000 |
| Glycine / def2 - SVP | 95 | ~50000 |
| Benzene / def2 - SVP | 114 | ~ 50000 (actual ~130k, evaluation excerpt) |
| Benzene / def2 - TZVP | 222 | ~50000 |
| Naphthalene / def2 - SVP | 180 | ~50000 |

### Formula verification (executed before golden delivery).

- Uniform electron gas limit (ao_grad = 0): exc and $V_{xc}$ Compared with independent handwritten LDA -x + PW92 (analysis $v_\rho$Compared with the full pipeline, the relative deviation is ≤ 2.1e-15.
- PW92 $\varepsilon_c$ In $r_s$ = 0.5 / 1 / 2 / 5 compared with independent scalar implementation ≤ 6.1e-16 (anchor values in § 2 table)
- autograd $v_\rho$ Compared with LDA analytical formula $-(3/\pi)^{1/3}\rho^{1/3}$ Comparison ≤ 6.6e-16
- Independent point-by-point scalar implementation (G= 5, Nb= 3, pure Python float): energy 1.1e-16, assembly (translation domain) bit-by-bit, FD partial derivative 4.4e-08
- $\texttt{vxc\_shifted}$ Symmetry ≤ 2.5e-15; variational consistency $\partial E/\partial \texttt{dm}$ Central difference ≤ 3.7e-11 (including protected area active general random inputs)
- $t^2$ Truncated point $H$ Saturated with $-\varepsilon_c$, deviation 1.0e-14; the fp32 reverse safety of ρ lower limit 1e-8 has been verified in the 16 low-density case (inf was measured in 1e-10)

### References

- Perdew, J. P., Burke, K., Ernzerhof, M. (1996). "Generalized Gradient Approximation Made Simple". Phys. Rev. Lett. 77, 3865 (PBE functional and standard definitions). $t$,$A$,$H$ (Standard definition of)
- Perdew, J. P., Wang, Y. (1992). "Accurate and simple analytic representation of the electron-gas correlation energy". Phys. Rev. B 45, 13244 (PW92 constant table)
- Sun, Q. et al. (2020). "Recent developments in the PySCF program package". J. Chem. Phys. 153, 024109 (numint lattice integration pipeline, source of load for this operator).
