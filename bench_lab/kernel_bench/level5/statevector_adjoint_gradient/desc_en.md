# StatevectorAdjointGradient Operator API

## 1. Operator Overview

Quantum state vector circuit simulation + adjoint differentiation. The operator takes in a complex state vector of qubits (real/imaginary parts stored separately), a sequence of quantum gates encoded as integers (programming as data), a vector of rotation gate parameters, and a Pauli tensor product observable; it outputs the expected value of the observable and its gradient with respect to all parameters. The gradient is calculated using the adjoint method: after the forward pass, $n$ The complex state vector of a qubit (real/imaginary parts stored separately), a sequence of quantum gates encoded as integers (programming as data), a vector of rotation gate parameters, and a Pauli tensor product observable; the expected value of the output observable $\langle\psi_G|O|\psi_G\rangle$ And the gradients with respect to all parameters. The gradients are calculated using the adjoint method: after the forward pass is completed.**followed by a reverse pass,**and a pass through each gate individually, $U_g^\dagger$ returning the backward state vector while maintaining the second state vector, $|\phi\rangle$with each gate contributing one entry. $2\,\mathrm{Re}\langle\phi|\partial U_g|\psi\rangle$This is the core kernel for gradient calculation in PennyLane-lightning and cuQuantum for variational quantum algorithms (VQE/QAOA/quantum machine learning): compared to parameter-shift (two full circuit simulations per parameter), the adjoint method only requires one forward pass and one reverse playback ($O(T \cdot G \cdot 2^n)$), the adjoint method needs only one forward pass and one reverse replay ($O(G \cdot 2^n)$It is the standard algorithm for the classical analog-side training variational circuit.

**Main Use Cases**:
- The classical simulation training loop for variational quantum algorithms (VQE, QAOA, quantum kernel method)
- The backend operator of the quantum circuit differentiable programming framework (PennyLane-lightning, cuQuantum, ExpectationCalculation/adjoint)
- Large-scale state vector simulation in quantum architecture research (n = 20 ~ 40 is the main field of single-machine state vector simulation)

**Operator Characteristics**:
- Difficulty level: L5 (FusedComposite);**Recommended rating: L6**(See below)
- Four-input (state, circuit, thetas, pauli_obs) two-output (expval, grads)
- Complex numbers are represented in the real/imaginary parts of [..., 2], with pure real arithmetic
- Circuits are decoded using integer modulo (any random int32 input is valid program); two-bit gates where qa == qb define identity gates, any random circuit is valid
- Input states are normalized by the operator ($\psi \leftarrow \psi/(\lVert\psi\rVert+10^{-12})$), any random state is valid

**Recommended rating: L6**(The current highest difficulty level in the repository is L5. This task is included at L5 level. If the complexity exceeds L5—meaning there are at least four L5 levels of complexity intertwined within one operator, and there are errors that propagate globally and cannot be verified in segments—it is recommended to add a L6 level in the repository before upgrading the difficulty level):

| # | Difficulty Levels | Corresponding L5 precedents | Forms within this operator |
|---|--------|--------------|----------------|
| 1 | Complex arithmetic requires manual separation of real and imaginary parts | fft_conv (complex butterfly operation) | NPU does not have a plural form; all gates are 2 × 2 / controlled by complex matrices, with each pairing update being a manual complex multiplication of 4 real numbers. The sign convention for the real/fraction parts is incorrect if one is wrong. |
| 2 | Butterfly step memory access | fft_conv (bit-reverse/butterfly data flow) | For qubits $q$ Action = with steps $2^q$ Pairing entire state vectors: lower qubits pair with adjacent elements (vector-friendly), higher qubits pair with elements half a state vector apart (crossing any on-chip buffer), two extremes alternate within the same circuit |
| 3 | The program is data | tensor_program_vm (kernel is interpreter) | Gate sequences are runtime inputs, and kernels must be decoded and dispatched; memory access patterns, computational strength, and whether data can be fused all depend on this, and cannot be specialized at compile time |
| 4 | Inversion of long chains (companion playback) | There is no precedent for L5; this operator is unique | Reverse chain requires each $U_g^\dagger$ Compared to forward $U_g$ **Exact inverse**: The implementation deviation of a gate is not a local error, but rather it contaminates all subsequent gates starting from that gate. $2 \times (G-g)$ Sub-state vector transformation and all gradient components; intermediate states cannot be stored (saved) $G$ Part $2^n$ State vectors require $G\times$ Visible memory, which is physically impossible), can only be reconstructed through inverse operations |

**Why it cannot be decomposed after combination**: Outputs only two quantities at the end (expval scalar and grads vector), the entire forward process $G$ Gate → Pauli action → reverse order $G$ Gate dual state vector playback of $3G$ There are no observable intermediate results on the entire state vector chain; the four axes are not four independent stages, but four coupled attributes of the same inner loop—each pairing update is simultaneously (complex multiplication × some step × some decoding instruction × some forward or reverse loop). Any error will propagate globally to both outputs, and cannot be localized using segmented unit testing.

**Performance barrier.**: The naive implementation scans all states of the vector door by door according to the definition. In total $3G$ Global read/write (forward $G$ + reverse $\psi$,$\phi$ Each $G$), memory access is completely restricted (each iteration requires ~ 10 FLOP per element). Requirements for approaching the hardware lower bound: (1) **Gate Fusion**—— Adjacent qubits/adjacent gates are multiplied in a register/on-chip buffer and then act once (core optimization of cuQuantum). This reduces the global iteration count from $3G$ to $3G/\text{fusion factor}$; (2) **Localized computation within blocks based on qubit locality**—— Pairing of lower-order qubits is done within blocks, while pairing of higher-order qubits is handled through inter-block communication/secondary partitioning; (3) Inverse playback and inner product reduction overlap in processing. All these optimizations rely on runtime decoding results; static scheduling is not involved.

## 2. Operator Definition

### Data Representation

Complex state vectors $\psi \in \mathbb{C}^{2^n}$ Stored as `state [2^n, 2]` (`[..., 0]` Real part,`[..., 1]` Imaginary part). Convention for ground state numbering:$|b_{n-1} \cdots b_1 b_0\rangle$ The subscript of $i = \sum_q b_q 2^q$, that is **qubit $q$ is the step size of $2^q$**.$n$ Derived from… `state.shape[0] = 2^n` Derivation,`pauli_obs.shape[0]` Must be equal to $n$(Guaranteed by cases).

Apply a $q$ matrix to the $2\times2$ qubit $M$Equivalently, view the state vector as $(2^{n-q-1}, 2, 2^q)$ and then perform a transformation on the intermediate dimension: Let $a = V[:, 0], b = V[:, 1]$(each $[2^{n-q-1}, 2^q]$ complex number), then

$$
\begin{pmatrix} a' \\ b' \end{pmatrix} = \begin{pmatrix} m_{00} & m_{01} \\ m_{10} & m_{11} \end{pmatrix} \begin{pmatrix} a \\ b \end{pmatrix}
$$

Complex multiplication is expanded by separating real and imaginary parts (4 real multiplication + 2 real addition):$(x_r + i x_i)(w_r + i w_i) = (x_r w_r - x_i w_i) + i(x_r w_i + x_i w_r)$.

### Normalization (first step, operator semantics)

$$
\psi_0 = \frac{\text{state}}{\lVert \text{state} \rVert_2 + 10^{-12}}, \qquad \lVert \text{state} \rVert_2 = \sqrt{\textstyle\sum_i (\text{re}_i^2 + \text{im}_i^2)}
$$

eps is added to the norm. Normalization ensures that any random input state is valid, and under all I observables, expval = 1 (self-checking property).

### Circuit Decoding (programming as data)

`circuit [G, 4] int32` Each line $[c_0, c_1, c_2, c_3]$ Decodes (any non-negative integer is valid):

$$
\text{gate} = c_0 \bmod 5, \quad qa = c_1 \bmod n, \quad qb = c_2 \bmod n, \quad tid = c_3 \bmod T
$$

Multiple instructions can share the same $tid$(The gradient of this parameter follows the chain rule)**Accumulation**).

### Gate set (The matrix is provided in full)$h = \theta/2$)

| gate | Gate | qubit | Real/imaginary separation form |
|------|----|------|--------------|
| 0 | $H(qa)$ | $\frac{1}{\sqrt{2}}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$ | $a' = (a+b)/\sqrt2$,$b' = (a-b)/\sqrt2$(Real/imaginary parts are each as follows) |
| 1 | $RZ(\theta)(qa)$ | $\begin{pmatrix} e^{-ih} & 0 \\ 0 & e^{ih} \end{pmatrix}$ | $a' = (\cos h - i\sin h)\,a$,$b' = (\cos h + i\sin h)\,b$ |
| 2 | $RX(\theta)(qa)$ | $\begin{pmatrix} \cos h & -i\sin h \\ -i\sin h & \cos h \end{pmatrix}$ | $a' = \cos h\, a - i \sin h\, b$,$b' = -i\sin h\, a + \cos h\, b$ |
| 3 | $\mathrm{CNOT}(qa \to qb)$ | Control bits $qa$ For 1, at that time $qb$ Function $X$ | Control bits = The amplitude of 1 in the half-space, the target bits 0/1 swap the amplitudes (real/imaginary overall swap) |
| 4 | $\mathrm{CZ}(qa, qb)$ | $\mathrm{diag}(1,1,1,-1)$ | Both bits are multiplied by the amplitude of 1 $-1$ ($qa/qb$ Symmetric |

**Convention**: Gates 3 / 4 are available $qa = qb$ Identity gate**Identity gate**(Does not function), ensures that any random circuit is valid.$\theta$ Always taken as $\theta_{tid}$.

The subscript semantics of the two-bit gate: denoted as $hi = \max(qa,qb), lo = \min(qa,qb)$,view becomes $(2^{n-1-hi},\, 2,\, 2^{hi-1-lo},\, 2,\, 2^{lo})$ After that, the 2 dimension is a qubit $hi$ The bit of the 4 dimension is a qubit $lo$ The bit, transformed within the corresponding half-space according to the above table.

### Pauli tensor product observable

$O = \bigotimes_{q} P_q$ ($P_q$ By `pauli_obs[q] mod 4` Taken as $I/X/Y/Z$Operate independently for each qubit (mutually compatible):

| Encoding | $P$ | Function (step) $2^q$ Pairing $(a, b)$) |
|------|-----|------|
| 0 | $I$ | Invariance |
| 1 | $X$ | $(a, b) \to (b, a)$ |
| 2 | $Y = \begin{pmatrix} 0 & -i \\ i & 0 \end{pmatrix}$ | $(a, b) \to (-i b,\; i a)$Separation of real and imaginary parts:$a' = (b_{im},\, -b_{re})$,$b' = (-a_{im},\, a_{re})$ |
| 3 | $Z$ | $(a, b) \to (a, -b)$ |

### The complete process of the adjoint method

1. **Forward**:$|\psi\rangle = U_{G-1} \cdots U_1 U_0 |\psi_0\rangle$(According to $g = 0, \dots, G-1$ Sequential operation).
2. $|\phi\rangle = O|\psi\rangle$;$\text{expval} = \mathrm{Re}\langle\phi|\psi\rangle = \sum_i (\phi_{re,i}\psi_{re,i} + \phi_{im,i}\psi_{im,i})$ ($O$ Hermitian, with real results).
3. **Reverse playback** $g = G-1, \dots, 0$:
   - $|\psi\rangle \leftarrow U_g^\dagger |\psi\rangle$(After which $|\psi\rangle$ is the gate $g$ **before**state);
   - If $U_g$ Parameter-containing (RZ / RX):$\text{grads}[tid_g] \mathrel{+}= 2\,\mathrm{Re}\langle\phi|\,\partial U_g/\partial\theta\,|\psi\rangle$;
   - $|\phi\rangle \leftarrow U_g^\dagger |\phi\rangle$.

where $U^\dagger$: H/ CNOT / CZ self-adjoint$U^\dagger = U$);$RZ(\theta)^\dagger = RZ(-\theta)$,$RX(\theta)^\dagger = RX(-\theta)$. Derivative matrix$h = \theta/2$):

$$
\frac{\partial RZ}{\partial \theta} = \frac{1}{2}\begin{pmatrix} -\sin h - i\cos h & 0 \\ 0 & -\sin h + i\cos h \end{pmatrix}, \qquad
\frac{\partial RX}{\partial \theta} = \frac{1}{2}\begin{pmatrix} -\sin h & -i\cos h \\ -i\cos h & -\sin h \end{pmatrix}
$$

All formulas have been numerically verified: Deviation of expval/grads compared to independent dense matrix implementation (complex128 directly constructed $2^n \times 2^n$ gate matrix,$n \le 8$) is < 1e-15; Absolute deviation of grads and central difference numerical gradient (fp64, eps= 1e-5) for all parameters < 1e-9; Relative deviation of non-trivial components < 3e-10; Properties $H^2 = I$,$\mathrm{CNOT}^2 = I$RZ-only circuits have a full Z observable gradient of 0; additivity of shared tid gradients holds bit by bit.

## 3. API Specification

### Prototype

```python
statevector_adjoint_gradient(Tensor state, Tensor circuit, Tensor thetas, Tensor pauli_obs) -> (Tensor expval, Tensor grads)
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| state | Tensor | Yes | float32 | [2^n, 2] | Input state (separated real/imaginary parts), operator internal normalization; number of rows must be a power of 2 |
| circuit | Tensor | Yes | int32 | [G, 4] | Circuit instructions, decoded line by line, any non-negative integer is valid (evaluation range [0, 1073741823]) |
| thetas | Tensor | Yes | float32 | [T] | Rotating gate parameters (evaluation range [-3.14159, 3.14159]), can be shared by multiple instructions |
| pauli_obs | Tensor | Yes | int32 | [n] | Observable encoding per qubit 0 I/1 X/2 Y/3 Z (evaluation range [0, 3]), length = n |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| expval | float32 | [1] | Expected value $\langle\psi_G\vert O\vert\psi_G\rangle$ |
| grads | float32 | [T] | $\partial\,\text{expval}/\partial\,\theta_t$The component with no parameter contribution is 0 |

### Data Types

| state/thetas dtype | Output dtype | Internal calculations. |
|--------------------|-----------|----------|
| float32 | float32 | fp32 (only supports combination, see § 4) |

### Constraints

- `state.shape[0]` Must be a power of 2$n = \log_2(\text{state.shape}[0])$;`pauli_obs.shape[0] == n`(Guaranteed by cases)
- Decoding and modulo operation ensure that any non-negative input for int32 is valid: Out-of-bounds qubit/tid do not exist.
- $qa = qb$ The CNOT / CZ are identity gates (including all scenarios). $c_1 \bmod n = c_2 \bmod n$ Grads have never been referenced by any parameterized gates.
- Never referenced by any parameterized gates in grads $tid$ The component is 0; circuit grads containing only H/ CNOT / CZ always result in a full 0.
- Intermediate state accuracy: State vectors and gradient accumulations are always fp32; state vectors cannot be saved using fp16 / bf16 (see § 4).
- Output must be contiguous tensors

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `n`(Number of qubits) | 8 ~ 22 | cases.csv measures 10 ~ 20 (state maximum 8 MB); hidden cases extend to 22. |
| `G`(Number of gates) | 1 ~ 256 | cases.csv measured for 1 to 256 |
| `T`(Number of parameters) | 1 ~ 64 | cases.csv measured for 1 to 64 |
| `state` Value range. | [-1, 1] | Internal normalization of operators |
| `circuit` Value range. | [0, 1073741823] | Mod decoding allows constructing specific gate types for narrow value ranges |
| `thetas` Value range. | [-3.14159, 3.14159] | One cycle |
| `pauli_obs` Value range. | [0, 3] | Full I / Full Z are special cases |
| dtype | float32 (state/thetas)+ int32 (circuit/pauli_obs) | Unique combinations |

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

| Data Types | FLOAT32 |
|----------|---------|
| **Pass Threshold** | 0.0001 |

The case passes if the mean relative error MERE < Threshold and maximum relative error MARE < 10 * Threshold. The evaluation checker establishes the thresholds empirically: plain (fp32) and the fp64 oracle are both run on all 100 cases, including the largest n=22 / G=256 / T=64, the deep parameter chain G=256 with all RZ / RX, one parameter shared by all gates with T=1, and all trap cases. The checker passes all cases, with measured MERE ≤ 1.26e-5 and MARE ≤ 3.94e-4. 0.0001 leaves at least 7x (MERE) / at least 2.5x (MARE criterion 1e-3) headroom for reasonable differences in independent fp32 implementations, including reduction order and gate fusion reordering. The fallback evaluation criteria handle small values and cancellation spikes; the native reference and plain golden use the same fp32 path for a fair comparison.

**Why only support fp32?**:$G$ The error of the unitary transformation chain is calculated according to $O(\sqrt{G}\,\varepsilon)$ Accumulate and play back in reverse order again (equivalent) $3G$ Chain); fp16 / bf16 $\varepsilon$(~ 5e-4/4e-3) will cause the error of the final state vector and gradient to reach a percentage level, and the gradient signs are unreliable. The lowest accuracy practice for complex number simulation (cuQuantum, lightning) is fp32 (both state vector and accumulation are fp32). The evaluation does not provide fp16/bf16 cases.

## 5. Standard Golden Code

```python
import math
from typing import Tuple

import torch


def _apply_1q(psi, n, q, m):
    """Apply a 2x2 compound matrix m (python complex array ((m00, m01, m10, m11)).

    psi: [2 ^, 2] (last dimension = solid/fiction), return new size.
    View (2 ^ (n-q-1), 2, 2 ^, 2): dim1 is a bit of qubit q (step 2 q).
    """
    v = psi.reshape(1 << (n - 1 - q), 2, 1 << q, 2)
    a_re, a_im = v[:, 0, :, 0], v[:, 0, :, 1]
    b_re, b_im = v[:, 1, :, 0], v[:, 1, :, 1]
    (m00, m01), (m10, m11) = m
    out = torch.empty_like(v)
    out[:, 0, :, 0] = m00.real * a_re - m00.imag * a_im + m01.real * b_re - m01.imag * b_im
    out[:, 0, :, 1] = m00.real * a_im + m00.imag * a_re + m01.real * b_im + m01.imag * b_re
    out[:, 1, :, 0] = m10.real * a_re - m10.imag * a_im + m11.real * b_re - m11.imag * b_im
    out[:, 1, :, 1] = m10.real * a_im + m10.imag * a_re + m11.real * b_im + m11.imag * b_re
    return out.reshape(psi.shape)


def _apply_cnot(psi, n, qa, qb):
    """CNOT:qa for control, qb for target (qa! = qb guaranteed by the caller)."""
    hi, lo = max(qa, qb), min(qa, qb)
    v = psi.reshape(1 << (n - 1 - hi), 2, 1 << (hi - 1 - lo), 2, 1 << lo, 2).clone()
    if qa == hi:                              # The control bit is in dim1, the target bit is in dim3
        tmp = v[:, 1, :, 0].clone()
        v[:, 1, :, 0] = v[:, 1, :, 1]
        v[:, 1, :, 1] = tmp
    else:                                     # The control bit is in dim3, the target bit is in dim1
        tmp = v[:, 0, :, 1].clone()
        v[:, 0, :, 1] = v[:, 1, :, 1]
        v[:, 1, :, 1] = tmp
    return v.reshape(psi.shape)


def _apply_cz(psi, n, qa, qb):
    """CZ: The amplitude of 1 is multiplied by -1 (qa! = qb guaranteed by the caller, qa/qb symmetry)."""
    hi, lo = max(qa, qb), min(qa, qb)
    v = psi.reshape(1 << (n - 1 - hi), 2, 1 << (hi - 1 - lo), 2, 1 << lo, 2).clone()
    v[:, 1, :, 1] = -v[:, 1, :, 1]
    return v.reshape(psi.shape)


_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_H_MAT = ((complex(_INV_SQRT2, 0.0), complex(_INV_SQRT2, 0.0)),
          (complex(_INV_SQRT2, 0.0), complex(-_INV_SQRT2, 0.0)))


def _rz_mat(theta):
    h = 0.5 * theta
    return ((complex(math.cos(h), -math.sin(h)), complex(0.0, 0.0)),
            (complex(0.0, 0.0), complex(math.cos(h), math.sin(h))))


def _rx_mat(theta):
    h = 0.5 * theta
    return ((complex(math.cos(h), 0.0), complex(0.0, -math.sin(h))),
            (complex(0.0, -math.sin(h)), complex(math.cos(h), 0.0)))


def _drz_mat(theta):
    """dRZ/dtheta = (-i/2) diag(e^{-i theta/2}, -e^{i theta/2})。"""
    h = 0.5 * theta
    return ((complex(-0.5 * math.sin(h), -0.5 * math.cos(h)), complex(0.0, 0.0)),
            (complex(0.0, 0.0), complex(-0.5 * math.sin(h), 0.5 * math.cos(h))))


def _drx_mat(theta):
    """dRX/dtheta = 0.5 * [[-sin(h), -i cos(h)], [-i cos(h), -sin(h)]]，h = theta/2。"""
    h = 0.5 * theta
    return ((complex(-0.5 * math.sin(h), 0.0), complex(0.0, -0.5 * math.cos(h))),
            (complex(0.0, -0.5 * math.cos(h)), complex(-0.5 * math.sin(h), 0.0)))


def _apply_gate(psi, n, gate, qa, qb, theta):
    """The translation results apply a door; the two-bit door = qb is a constant door."""
    if gate == 0:
        return _apply_1q(psi, n, qa, _H_MAT)
    if gate == 1:
        return _apply_1q(psi, n, qa, _rz_mat(theta))
    if gate == 2:
        return _apply_1q(psi, n, qa, _rx_mat(theta))
    if qa == qb:
        return psi
    if gate == 3:
        return _apply_cnot(psi, n, qa, qb)
    return _apply_cz(psi, n, qa, qb)


def _apply_gate_dagger(psi, n, gate, qa, qb, theta):
    """U^dagger: H/ CNOT/ CZ Self-Associated, RZ/ RX Take -theta."""
    if gate in (1, 2):
        return _apply_gate(psi, n, gate, qa, qb, -theta)
    return _apply_gate(psi, n, gate, qa, qb, theta)


def _apply_pauli(psi, n, pauli):
    """Application of the size of the grid to detectable amount O = ⊗q P_q （ 0 I、 1 X、 2 Y、 3 Z) returns the new size."""
    phi = psi
    for q in range(n):
        p = pauli[q]
        if p == 0:
            continue
        v = phi.reshape(1 << (n - 1 - q), 2, 1 << q, 2)
        out = torch.empty_like(v)
        if p == 1:                            # X: (a, b) -> (b, a)
            out[:, 0] = v[:, 1]
            out[:, 1] = v[:, 0]
        elif p == 2:                          # Y: (a, b) -> (-i*b, i*a)
            out[:, 0, :, 0] = v[:, 1, :, 1]
            out[:, 0, :, 1] = -v[:, 1, :, 0]
            out[:, 1, :, 0] = -v[:, 0, :, 1]
            out[:, 1, :, 1] = v[:, 0, :, 0]
        else:                                 # Z: (a, b) -> (a, -b)
            out[:, 0] = v[:, 0]
            out[:, 1] = -v[:, 1]
        phi = out.reshape(phi.shape)
    return phi


def _re_inner(x, y):
    """Re<x|y> = sum(x_re*y_re + x_im*y_im)。"""
    return (x[:, 0] * y[:, 0] + x[:, 1] * y[:, 1]).sum()


def _statevector_adjoint_gradient_core(state, circuit, thetas, pauli_obs, compute_dtype):
    """Core calculation: Normalization - > Forward Circuit - > Expectation - > with Reverse Gradient.

    returns (expval [1], grads [T]) with precision of compute_dtype.
    """
    dim = state.shape[0]
    n = dim.bit_length() - 1                  # dim = 2^n
    num_theta = thetas.shape[0]
    num_gates = circuit.shape[0]

    c = circuit.to(torch.int64)
    gate_v = (c[:, 0] % 5).tolist()
    qa_v = (c[:, 1] % n).tolist()
    qb_v = (c[:, 2] % n).tolist()
    tid_v = (c[:, 3] % num_theta).tolist()
    theta_v = [float(t) for t in thetas.to(compute_dtype).tolist()]
    pauli_v = (pauli_obs.to(torch.int64) % 4).tolist()

    # 1) normalization (operator semantics: any random input state is valid)
    psi = state.to(compute_dtype)
    norm = torch.sqrt((psi * psi).sum())
    psi = psi / (norm + 1e-12)

    # 2) forward action for all gates
    for g in range(num_gates):
        psi = _apply_gate(psi, n, gate_v[g], qa_v[g], qb_v[g], theta_v[tid_v[g]])

    # 3) |phi> = O |psi>，expval = Re<phi|psi>
    phi = _apply_pauli(psi, n, pauli_v)
    expval = _re_inner(phi, psi).reshape(1)

    # 4) Reverse Playback with Accompanying Method
    grads = torch.zeros(num_theta, dtype=compute_dtype, device=state.device)
    for g in range(num_gates - 1, -1, -1):
        gate, qa, qb, tid = gate_v[g], qa_v[g], qb_v[g], tid_v[g]
        theta = theta_v[tid]
        psi = _apply_gate_dagger(psi, n, gate, qa, qb, theta)   # Back to the state before gate g
        if gate == 1:
            dpsi = _apply_1q(psi, n, qa, _drz_mat(theta))
            grads[tid] = grads[tid] + 2.0 * _re_inner(phi, dpsi)
        elif gate == 2:
            dpsi = _apply_1q(psi, n, qa, _drx_mat(theta))
            grads[tid] = grads[tid] + 2.0 * _re_inner(phi, dpsi)
        phi = _apply_gate_dagger(phi, n, gate, qa, qb, theta)
    return expval, grads


def statevector_adjoint_gradient(
    state: torch.Tensor,
    circuit: torch.Tensor,
    thetas: torch.Tensor,
    pauli_obs: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantum Vector Simulation + Added Law Gradient (plain gold = bench: fp32 calculation)

    Args:
        state: [2 ^, 2] float32 input state (real/fiction separation, internalization of the algorithm), n by sape
        circuit: [G, 4] int32 The wiring directive, which takes the code from line to line (anything not negative is legal), is that it is not the same as the other way around.
            Assessment range [0, 1073741823])
        thetas: [T] float32 Rotation door parameters (scale of values assessed) [-3.14159, 3.14159] ），
            Multiple commands can share the same parameter (gravitation added)
        pauli_obs: [n] int32 Observable volume of square size (%) 0 I、 1 X、 2 Y、 3 Z, assess the range of values [0, 3] ）

    Returns:
        expval: [1] float32 Expectations < psi_G |O| psi_G >
        grads: [T] float32 Attaching law gradients d expval / d belows
    """
    expval, grads = _statevector_adjoint_gradient_core(
        state, circuit, thetas, pauli_obs, torch.float32)
    return expval.to(state.dtype), grads.to(state.dtype)


def statevector_adjoint_gradient_oracle(
    state: torch.Tensor,
    circuit: torch.Tensor,
    thetas: torch.Tensor,
    pauli_obs: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Oracle(g): dtype-agnostic, calculate accuracy following state (fp64_cpu down to fp64 real value), uncoded.float()."""
    return _statevector_adjoint_gradient_core(
        state, circuit, thetas, pauli_obs, state.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

n, G, T = 16, 128, 32

state = torch.rand(1 << n, 2, dtype=torch.float32, device="npu") * 2 - 1
circuit = torch.randint(0, 1073741824, (G, 4), dtype=torch.int32, device="npu")
thetas = torch.empty(T, dtype=torch.float32, device="npu").uniform_(-3.14159, 3.14159)
pauli_obs = torch.randint(0, 4, (n,), dtype=torch.int32, device="npu")

expval, grads = statevector_adjoint_gradient(state, circuit, thetas, pauli_obs)
# expval.shape: [1]，grads.shape: [T]
```

### Properties that can be used for self-checking (all numerically verified)

- **Total I observables**: expval = 1 (normalized direct consequence), grads = 0
- **Orthogonality**: After any circuit actions $\lVert\psi\rVert = 1$;$H^2 = \mathrm{CNOT}^2 = \mathrm{CZ}^2 = I$
- **Parametric circuits**(Only for H/ CNOT/ CZ): grads are always equal to total 0
- **Anticommutativity**RZ -only circuit + all Z observables, all diagonal matrices are commutative, expval and $\theta$ Irrelated. grads = 0
- **Shared tid additivity**: Two doors shared $tid$ Gradient of = split into two independent components $tid$(Same value) Sum of the last two components
- **Gradient comparison**: grads and central difference $(E(\theta+\varepsilon)-E(\theta-\varepsilon))/2\varepsilon$ The output dtype must be consistent with...

### References

- Jones, T., Gacon, J. (2020). "Efficient calculation of gradients in classical simulations of variational quantum algorithms". arXiv: 2009.02823 (Source of adjoint gradient algorithm)
- Bergholm, V. et al. (2018). "PennyLane: Automatic differentiation of hybrid quantum-classical computations". arXiv: 1811.04968 (lightning.qubit adjoint backend)
- NVIDIA cuQuantum SDK: cuStateVec adjoint expectation gradients (Engineering implementation precedent)
