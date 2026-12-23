# CcsdDoublesContraction Operator API

## 1. Operator Overview

The coupling cluster CCSD / CCD is the main reduction term of the T2 residual during iteration. The coupling cluster theory is the "gold standard" method in quantum chemistry, with the main computational entity being the double excitation amplitude for each iteration $t_2$ High-dimensional dense reduction with double electron integral tensors: particle-particle ladder terms ($O(o^2v^4)$) and ring terms ($O(o^3v^3)$), plus single-particle Fock terms ($O(o^2v^3) + O(o^3v^2)$). This operator is derived from the symmetricized form of the orbital wave function (a representative subset of the CCD residual)$o$ For the number of occupied orbitals,$v$ For the number of virtual orbitals, in actual calculations $v \gg o$, the ladder terms' $v^4$ integral tensors are the main terms in both memory and computational resources.

This consolidation mode is the core workload of quantum chemical software packages such as NWChem, GAMESS, and MPQC on supercomputers (workloads that have been shortlisted multiple times and won the Gordon Bell Award): single-step iteration pairs. $v=128$ The file already contains $10^{11}$ level of floating-point operations, and the 8 expansion/consolidation items each require different tensor layouts. These are classic targets for the dense tensor consolidation engine (TCE) optimization.

**Main Use Cases**:
- Coupled clusters (CCD/CCSD/CCSD (T)) residual construction for energy iteration (quantum chemistry ab initio)
- Load testing of dense tensor consolidation engines (TCE type) and multiple shared layout planning
- Matmul mapping for high-dimensional tensor consolidation (the first operator in this task suite that uses "layout walls" as the mechanism axis)

**Operator Characteristics**:
- Difficulty level: L5 (FusedComposite)
- Five inputs, one output, no attribute parameters; all inputs are first projected into symmetric classes (idempotent), and any random input is valid
- 1 ladder expansions + 4 ring expansions + 4 Fock expansions, totaling 9 consolidation items, with consolidation axes not coplanar
- Outputs satisfy antisymmetry contracts $r_2[i,j,a,b] = -r_2[j,i,a,b] = -r_2[i,j,b,a]$(Mathematical validity holds for any input under projection semantics, can be verified case by case)
- fp32 accuracy contract is anchored by chemical accuracy:$r_2$ Relative error ≤ 5e-4, with sensitivity propagation of associated energy to sub-kcal/mol (see § 4)

**Why L5**(About 2 times more difficult than L4/FusedComposite):
- **Correctness ≠ speed**: By translating 9 Einsums item by item according to § 2, a completely correct result can be obtained. This is confirmed through all precision test cases. However, for each item, the consolidation layout is selected independently—this is a naive implementation for sharing. $A$ and re-order/transpose four integral tensors item by item,$o^2v^2$ intermediate tensors are exchanged with HBM item by item, with performance only able to match the naive baseline (expected score ~ 0.5 level). To approach the hardware lower bound, 9 items must be mapped to a shared resident layout-based matmul cluster: ladder is $[o^2, v^2] \times [v^2, v^2]$ large matrix multiplication$v=128$ When integrating tensors of the same magnitude as 1 and GB, the operator comparison is higher; pure matrix multiplication is saturated in computing power testing. In 4, the ring terms share the same rearrangement under the layout. Projections, P operator expansions, and Fock terms can be integrated into the main merging stage. $[(i,a),(k,c)] \times [(k,c),(j,b)]$ The same rearrangement is shared under the layout; the expansion of the projection, P operator, and Fock terms can be integrated into the main condensation writing stage.**The symmetry contract can be judged. Projection semantics ensures that the dual symmetry of the output holds true for any random input. Any error in projection/symbol/subscript during implementation will break this contract and be captured by hidden cases.**Accuracy constraints
- **Implement specifications rather than overly visible tests**Notation$o=1$,$o=v$,$o>v$= Number of spin orbits occupied, $o/v$Degenerate branches with single-sided domains and zeroed inputs, etc. Every aspect of projection is specified (which two pairs of subscripts, divided by 4 or 2), and the symbol and subscript mapping of the P operator is individually verified
- **represents occupied orbits,**represents virtual orbits.
- **First step: Symmetric projection (a part of the specifications)**:$v^4$ The five inputs are first projected into their physical symmetric classes. All projections are $v^2 = 16384$The accumulation of the phase cancellation error in fp32 is amplified; intermediate precision needs to be managed for low-precision inputs (bf16 / fp16) (see § 4)

## 2. Operator Definition

### Operators (for physically symmetric inputs, it is an identity transformation), ensuring that any random input is valid:

$o$ Physical background: Anti-symmetry of double-electron integrals$v$ and double excitation amplitudes naturally satisfy these symmetries. Projection maps "any random input" back into the physical subspace. $i,j,k \in [0,o)$ To occupy the orbit,$a,b,c,d \in [0,v)$ Definition of permutation operators:

### The same as before.

The five inputs are first projected into their physical symmetric classes. All projections are**idempotent**Operators (for physically symmetric inputs, it is an identity transformation), ensuring that any random input is valid:

$$
A[i,j,a,b] = \tfrac{1}{4}\big(t_2[i,j,a,b] - t_2[j,i,a,b] - t_2[i,j,b,a] + t_2[j,i,b,a]\big)
$$

$$
W[a,b,c,d] = \tfrac{1}{4}\big(V[a,b,c,d] - V[b,a,c,d] - V[a,b,d,c] + V[b,a,d,c]\big),
\quad V = \texttt{eri\_vvvv}
$$

$$
X[i,a,j,b] = \tfrac{1}{2}\big(\texttt{eri\_ovov}[i,a,j,b] + \texttt{eri\_ovov}[j,b,i,a]\big)
$$

$$
F_v = \tfrac{1}{2}\big(\texttt{fock\_vv} + \texttt{fock\_vv}^{\mathsf T}\big), \qquad
F_o = \tfrac{1}{2}\big(\texttt{fock\_oo} + \texttt{fock\_oo}^{\mathsf T}\big)
$$

Physical background: Anti-symmetry double-electron integration $\langle ab\Vert cd\rangle$ The double excitation amplitude naturally satisfies these symmetries; projection maps "any random input" back into the physical subspace.

### Step 2: Condensation (Four terms, P operator fully expanded, totaling 9 condensation terms)

Definition of permutation operators:$P(ij)\,f(i,j) = f(i,j) - f(j,i)$,$P(ab)$ Same as before.

$$
r_2[i,j,a,b] = \underbrace{\sum_{cd} W[a,b,c,d]\, A[i,j,c,d]}_{\text{ladder, } O(o^2v^4)}
+ P(ij)P(ab) \underbrace{\sum_{kc} X[k,c,j,b]\, A[i,k,a,c]}_{\text{ring, } O(o^3v^3)}
+ P(ab) \underbrace{\sum_{c} F_v[b,c]\, A[i,j,a,c]}_{\text{particle Fock, } O(o^2v^3)}
- P(ij) \underbrace{\sum_{k} F_o[j,k]\, A[i,k,a,b]}_{\text{hole Fock, } O(o^3v^2)}
$$

9 condensation terms after P operator expansion (einsum notation, output subscripts are all) $[i,j,a,b]$):

| # | Item | einsum |
|---|----|--------|
| 1 | ladder | $+\sum_{cd} W[a,b,c,d]\,A[i,j,c,d]$ |
| 2 | Ring direct item | $+\sum_{kc} X[k,c,j,b]\,A[i,k,a,c]$ |
| 3 | ring $i \leftrightarrow j$ | $-\sum_{kc} X[k,c,i,b]\,A[j,k,a,c]$ |
| 4 | ring $a \leftrightarrow b$ | $-\sum_{kc} X[k,c,j,a]\,A[i,k,b,c]$ |
| 5 | Ring double exchange | $+\sum_{kc} X[k,c,i,a]\,A[j,k,b,c]$ |
| 6 | Particle Fock direct item | $+\sum_{c} F_v[b,c]\,A[i,j,a,c]$ |
| 7 | Particle Fock $a \leftrightarrow b$ | $-\sum_{c} F_v[a,c]\,A[i,j,b,c]$ |
| 8 | Hole Fock direct item | $-\sum_{k} F_o[j,k]\,A[i,k,a,b]$ |
| 9 | Hole Fock $i \leftrightarrow j$ | $+\sum_{k} F_o[i,k]\,A[j,k,a,b]$ |

**Exact convention for this operator**:
- Projection is part of the specification: Implementation must project all five inputs first (for random inputs, missing any projection will result in completely incorrect results; for physical inputs, projection is an identity transformation, which does not change the semantics)
- Symmetric contract: Under projection semantics $r_2[i,j,a,b] = -r_2[j,i,a,b] = -r_2[i,j,b,a]$ Yes**Any random input**Mathematically valid (verified numerically under fp64) $4.3\times10^{-16}$ Relative deviation, thereby $i=j$ or $a=b$ At $r_2$ Exactly 0
- Degenerate relationship (anchor points for hidden cases):$o=1 \Rightarrow r_2 \equiv 0$ ($A$ Projection is zero); constant input $\Rightarrow r_2 \equiv 0$;`eri_vvvv`=`eri_ovov`=0 $\Rightarrow$ Pure Fock terms;`fock_vv`=`fock_oo`=0 $\Rightarrow$ Pure double electron terms;`t2`=0 $\Rightarrow r_2 \equiv 0$

### Complexity and memory access characteristics (where performance barriers lie, mechanism description)

9 items shared $A$ With four integral tensors, but the axes are not coplanar: ladder reduction $(c,d)$ Yes $(i,j)$/$(a,b)$ Blocking; all 4 ring terms are reduced $(k,c)$ But the output subscript mappings are different$X$ The 3/4 subscripts are connected to the output $j/b$,$i/b$,$j/a$,$i/a$); Fock terms are reduced along a single axis. A naive implementation would arrange each term independently and write it out $o^2v^2$ Intermediate tensors; efficient implementation requires selecting a residency layout for shared tensors, allowing multiple terms to reuse the same rearrangement, and integrating projection/P expansion/addition into the main reduction—this is the "layout barrier" of this operator, and it is also the first task in the task suite that uses high-dimensional dense tensor reduction layout as the mechanism axis

## 3. API Specification

### Prototype

```python
ccsd_doubles_contraction(Tensor t2, Tensor eri_vvvv, Tensor eri_ovov, Tensor fock_vv, Tensor fock_oo) -> Tensor r2
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| t2 | Tensor | Yes | float32/float16/bfloat16 | [o, o, v, v] | Double excitation amplitude, first perform (ij)/(ab) symmetric projection |
| eri_vvvv | Tensor | Yes | float32/float16/bfloat16 | [v, v, v, v] | Virtual-virtual double electron integral ⟨ab‖cd⟩, first perform the antisymmetric projection of (ab)/(cd) |
| eri_ovov | Tensor | Yes | float32/float16/bfloat16 | [o, v, o, v] | Occupying-virtual double electron integral, first perform the symmetric projection of (ia)↔(jb) |
| fock_vv | Tensor | Yes | float32/float16/bfloat16 | [v, v] | Virtual-virtual Fock block, first symmetrize (F+Fᵀ)/2 |
| fock_oo | Tensor | Yes | float32/float16/bfloat16 | [o, o] | Occupying-occupying Fock block, first symmetrize (F+Fᵀ)/2 |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| r2 | Consistent with t2. | [o, o, v, v] | T2 residual principal contraction term, satisfies dual antisymmetry contract |

### Data Types

| Input dtype | Output dtype | Internal calculations. |
|-----------|-----------|----------|
| float32 | float32 | fp32 |
| float16 | float16 | fp32 (projection and contraction accumulation with fp32) |
| bfloat16 | bfloat16 | fp32 |

### Constraints

- The dtype of five Tensor inputs must be consistent
- Dimension consistency: t2 has shape [o,o,v,v]; eri_vvvv is [v,v,v,v]; eri_ovov is [o,v,o,v]; fock_vv is [v,v]; fock_oo is [o,o]; o and v are inferred from t2
- Projection and 9 contraction accumulation should be performed with fp32 (or higher); this is a necessary condition for achieving accuracy in low-precision input scenarios
- Memory constraints: The case space ensures that the total input and output values, calculated according to fp64, do not exceed 2.5, GB (fp64 is the oracle upper limit; the main item is v⁴ of eri_vvvv. When v = 128, the values are fp32, 1, GB, fp64, 2, GB).
- Output must be contiguous tensors

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `o`(Number of occupied orbitals) | 1 ~ 32 | cases.csv measured 1 ~ 32; when o=1, output is always 0 |
| `v`(Number of virtual orbitals) | 16 ~ 128 | cases.csv measured 16 ~ 128, when v=128, eri_vvvv is at the level of GB |
| dtype | float32 / float16 / bfloat16 | cases.csv measures coverage of all three types |
| `t2` Value range. | [-1, 1] | Case-by-case scaling ensures that the std of r2 elements is approximately equal to 0.3 (physical amplitude magnitude ± 0.02 ~ ± 0.2). |
| `eri_vvvv` / `eri_ovov` Value range. | [-1e3, 1e3] | In conventional evaluation, [-1, 1] is used (t2 range trap cases are scaled according to r2 std). |
| `fock_vv` / `fock_oo` Value range. | [-20, 20] | In conventional evaluation, [-2, 2] is used. |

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

**Pass Criteria**(fp32 is anchored by chemical accuracy):

| Data Types | FLOAT32 | FLOAT16 | BFLOAT16 |
|----------|---------|---------|----------|
| **Pass Threshold** | 5e-4 | 0.005 | 0.02 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

**Chemical accuracy contract.**(Threshold basis for fp32):

$r_2$ It is the residual tensor, not the energy. Chemical caliber is translated through sensitivity propagation. Associated energy.

$$
E_{\text{corr}} = \tfrac{1}{4}\sum_{ijab} \langle ij\Vert ab\rangle\, t_2[i,j,a,b]
$$

CC converges to the fixed point of. $r_2 = 0$ Relative error.$r_2$ Propagated through the fixed point equation to converge amplitude, and then to a relative error of the same magnitude: $\delta$ Propagated through fixed-point equations to converge amplitude, and then $E_{\text{corr}}$ Relative errors of the same order:$|\Delta E| \approx \delta \cdot |E_{\text{corr}}|$.cc- A typical small molecule in the cc- pVDZ range $|E_{\text{corr}}| \sim 0.2 - 2$ Ha (1 kcal/mol = 1.5936e-3 Ha), sub-kcal/mol requirements $\delta \le 8\times10^{-4}$.Take $\delta = 5\times10^{-4}$:$|\Delta E| \le 5\times10^{-4} \times 2\ \text{Ha} = 0.63$ Threshold feasibility: **sub-kcal associated energy**Required residual accuracy. Refer to the implementation (fp32 data path) and measure MERE $\le 1.1\times10^{-6}$, with a margin of 450x.

**Threshold feasibility**: The value domain of cases' t2 (or the ERI where the trap ontology is located) is scaled case by case, so that $r_2$ element std $\approx 0.3$(Physical residual magnitude, consistent with the real trend of t2 amplitude decreasing with the increase of the base group). This scaling incorporates the antisymmetric structure zeros (at$i=j$ / $a=b$ golden accuracy of 0) and the error tails of fp32 in the zero-phase cancellation zone into the MARE criterion.$10\times$ Threshold = 5e-3) Safety zone: tighter threshold ranges (1e-4 ~ 4e-4) There are Poisson misdetections with annihilation ratio measured using 16 -seed (shared summation order with fp64 oracle, related to annihilation element anomalies, resulting in lower reference counts for the same accuracy in default judgments), 5e-4 + standardized 16 -seed fully configured and stable. bf16 / fp16 are variants of low-precision data pathways, no chemical accuracy guaranteed, following previous precedent thresholds.**Requirements for compliance:**Projections and consolidations are accumulated and saved in fp32. Discrimination ability (measured, 5e-4): errors such as missed projections, improper projection normalization, missing items in P expansion, symbol errors, etc., resulting in MERE errors. These errors are located at a distance of 3 or more from the threshold in 1.3 to 7.9.

## 5. Standard Golden Code

```python
import torch


def _ccsd_doubles_contraction_core(t2, eri_vvvv, eri_ovov, fock_vv, fock_oo, compute_dtype):
    """Core calculation: Projection + 9 terms are condensed, executed with compute_dtype accuracy, returning r2 and [o, o, v, v]."""
    a = t2.to(compute_dtype)
    w = eri_vvvv.to(compute_dtype)
    x = eri_ovov.to(compute_dtype)
    fv = fock_vv.to(compute_dtype)
    fo = fock_oo.to(compute_dtype)

    # === First step: Symmetric projection (idempotency) ===
    a = (a - a.permute(1, 0, 2, 3) - a.permute(0, 1, 3, 2) + a.permute(1, 0, 3, 2)) / 4
    w = (w - w.permute(1, 0, 2, 3) - w.permute(0, 1, 3, 2) + w.permute(1, 0, 3, 2)) / 4
    x = (x + x.permute(2, 3, 0, 1)) / 2
    fv = (fv + fv.transpose(0, 1)) / 2
    fo = (fo + fo.transpose(0, 1)) / 2

    # === ladder: Σ_{cd} W[a,b,c,d] A[i,j,c,d] ===
    r2 = torch.einsum('abcd,ijcd->ijab', w, a)

    # === ring: P(ij)P(ab) Σ_{kc} X[k,c,j,b] A[i,k,a,c] ===
    # T[i,j,a,b] = Σ_{kc} X[k,c,j,b] A[i,k,a,c]；
    # Other 3 items are the output subscript rearrangement of T (consistent with independent einsum operations).
    #   −T[j,i,a,b] = −Σ X[k,c,i,b] A[j,k,a,c]
    #   −T[i,j,b,a] = −Σ X[k,c,j,a] A[i,k,b,c]
    #   +T[j,i,b,a] = +Σ X[k,c,i,a] A[j,k,b,c]
    ring = torch.einsum('kcjb,ikac->ijab', x, a)
    r2 = r2 + ring - ring.permute(1, 0, 2, 3) - ring.permute(0, 1, 3, 2) + ring.permute(1, 0, 3, 2)

    # === Particle Fock: P(ab) Σ_c Fv[b,c] A[i,j,a,c] ===
    pf = torch.einsum('bc,ijac->ijab', fv, a)
    r2 = r2 + pf - pf.permute(0, 1, 3, 2)

    # === Hole Fock: −P(ij) Σ_k Fo[j,k] A[i,k,a,b] ===
    hf = torch.einsum('jk,ikab->ijab', fo, a)
    r2 = r2 - hf + hf.permute(1, 0, 2, 3)

    return r2.contiguous()


def ccsd_doubles_contraction(
    t2: torch.Tensor,
    eri_vvvv: torch.Tensor,
    eri_ovov: torch.Tensor,
    fock_vv: torch.Tensor,
    fock_oo: torch.Tensor,
) -> torch.Tensor:
    """
    CCSD and T2 residual main condensation, golden reference (plain golden = bench: fp32 data path)

    Args:
        t2: [o, o, v, v] double excitation amplitude, operator first performs antisymmetric projection A
        eri_vvvv: [v, v, v, v] virtual-virtual double electron integration ⟨ab||cd⟩, operator first performs antisymmetric projection W
        eri_ovov: [o, v, o, v] occupied-virtual double electron integration, operator first performs (ia)↔(jb) symmetry projection X
        fock_vv: [v, v] virtual-virtual Fock block, operator first symmetrizies Fv = (F+Fᵀ)/2
        fock_oo: [o, o] occupied-occupied Fock block, operator first symmetrizies Fo = (F+Fᵀ)/2

    Returns:
        r2: [o, o, v, v] and T2 residual main condensation terms, dtype consistent with t2;
            Satisfies r2[i,j,a,b] = −r2[j,i,a,b] = −r2[i,j,b,a]
    """
    r2 = _ccsd_doubles_contraction_core(
        t2, eri_vvvv, eri_ovov, fock_vv, fock_oo, torch.float32)
    return r2.to(t2.dtype)


def ccsd_doubles_contraction_oracle(
    t2: torch.Tensor,
    eri_vvvv: torch.Tensor,
    eri_ovov: torch.Tensor,
    fock_vv: torch.Tensor,
    fock_oo: torch.Tensor,
) -> torch.Tensor:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _ccsd_doubles_contraction_core(
        t2, eri_vvvv, eri_ovov, fock_vv, fock_oo, t2.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

o, v = 16, 76   # (H2O) 4 / cc-pVDZ: Freezing core level.

t2 = torch.empty(o, o, v, v, dtype=torch.float32, device="npu").uniform_(-0.05, 0.05)
eri_vvvv = torch.empty(v, v, v, v, dtype=torch.float32, device="npu").uniform_(-1, 1)
eri_ovov = torch.empty(o, v, o, v, dtype=torch.float32, device="npu").uniform_(-1, 1)
fock_vv = torch.empty(v, v, dtype=torch.float32, device="npu").uniform_(-2, 2)
fock_oo = torch.empty(o, o, dtype=torch.float32, device="npu").uniform_(-2, 2)

r2 = ccsd_doubles_contraction(t2, eri_vvvv, eri_ovov, fock_vv, fock_oo)
# r2.shape: [o, o, v, v]；r2[i,j,a,b] == -r2[j,i,a,b] == -r2[i,j,b,a]
```

### Real molecular weight comparison (cases.csv annotation, spatial orbital counting).

| System / basis set: | o | v |
|---|---|---|
| (H₂O)₂ / cc-pVDZ: Freezing core. | 8 | 38 |
| (H₂O)₃ / cc-pVDZ: Freezing core. | 12 | 57 |
| (H₂O)₄ / cc-pVDZ: Freezing core. | 16 | 76 |
| Benzene / cc-pVDZ: Full electron. | 21 | 93 |
| Benzene / cc-pVDZ: Freezing core. | 15 | 93 |
| (H₂O)₂ / cc-pVTZ: Freezing core variant. | 8 | 106~128 |

### Formula verification (executed before golden delivery).

- Comparison with the implementation using a separate five-way loop scalar (pure Python float accumulation, o= 3 /v= 4 versus o= 4 /v= 6) with fp64: Maximum relative deviation 5.9e-16
- Verification of antisymmetric contract in 5 with random shapes: maximum relative deviation 4.3e-16
- All degenerate anchor points are satisfied bit by bit (o= 1 / constant input / t2 = 0 → exact 0; eri= 0 and fock= 0 branches are independently implemented using einsum)
- Projections are idempotent: relative deviation between oracle(P(x)) and oracle(x) 2.8e-16

### References

- Bartlett, R. J., Musiał, M. (2007). "Coupled-cluster theory in quantum chemistry". Rev. Mod. Phys. 79, 291 (CCD/CCSD: lineage and notation of residual equations)
- Shavitt, I., Bartlett, R. J. (2009). "Many-Body Methods in Chemistry and Physics: MBPT and Coupled-Cluster Theory". Cambridge University Press (spin-orbitalsymmetric forms, P permutation operator conventions)
- Hirata, S. (2003). "Tensor Contraction Engine". J. Phys. Chem. A 107, 9887 (layout/common subform optimization for high-dimensional dense tensor contraction, classical treatment of this operator's performance wall)
