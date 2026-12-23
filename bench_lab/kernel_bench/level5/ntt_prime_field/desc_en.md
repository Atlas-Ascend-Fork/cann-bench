# NttPrimeField Operator API

## 1. Operator Overview

Number Theoretical Transform on the prime domain Z_p (NTT): performing discrete Fourier transform on integers modulo p in a finite field. NTT is the core computational primitive for zero-knowledge proofs (zk-STARK's FRI commitment, zk-SNARK's polynomial operations), post-quantum lattice cryptography (polynomial ring multiplication), and all-or-nothing encryption. These technologies are converging with LLM infrastructure (verifiable reasoning, privacy reasoning). UniNTT (ASPLOS 2025) and CGO 2025's GPU multi-word modulus arithmetic code generation work all center around it.

Two constraints distinct from floating-point operators:

1. **Zero tolerance in the integer domain**The result is uniquely determined by modulo operation. The output is a precise bit-by-bit comparison (int32 threshold 0). A single bit error results in failure, and there is no tolerance for floating-point errors.
2. **No native instructions available, must be replaced**The vector/matrix units of the AI accelerator are designed around floating-point arithmetic, without modular multiplication/addition instructions. When p ≈ 2 ^ 31, the product reaches 62 bits, and the mantissa of any floating-point approximation path is insufficient. Operations in the prime domain must be implemented using existing integer multiplication/addition/shifting primitives. It is usually necessary to convert the operands to a representation that facilitates reduction (§ 2 mathematical reference provides a complete definition of the Montgomery domain).

**Main Use Cases**:
- zk-STARK / zk-SNARK. This document demonstrates how to perform polynomial commitments and evaluations within the system. (Domain BabyBear: 2013265921; Default domains for RISC, Plonky3, etc.: zkVM.)
- Negative cycles/cyclic convolutions in post-quantum lattice cryptography and homomorphic encryption (Polynomial multiplication = NTT → point-wise multiplication → inverse NTT)
- Exact convolutions in competitions and general large integer/polynomial libraries (Classic NTT prime numbers such as 998244353)

**Operator Characteristics**:
- Difficulty level: L5 (FusedComposite)
- Single input x [B, N] int32 + two attributes (modulus, inverse), single output y [B, N] int32
- Integer operations modulo p throughout the entire process, with zero tolerance for output; the same butterfly structure is used for both forward and inverse transformations
- N is a power of 2, and N | (p− 1); five built-in NTT-friendly prime numbers (all < 2 ^ 31)

**Why L5**:
- **Performance barriers, not mathematical barriers**This document provides the complete mathematical definitions and all required identities. The summation over each point according to the definitions has an O(N²) complexity, which is four orders of magnitude slower when N = 2 ^ 20. Even with an O(N log N) butterfly algorithm, if integer division is used for modulus operations, the throughput will still be one order of magnitude worse. Efficient implementation requires a butterfly data flow and efficient modulus reduction (§ 2 provides the mathematical definition of Montgomery reduction; any bit-by-bit equivalent method by Barrett et al. is also acceptable). The memory access span at each stage of the butterfly algorithm varies according to the power index of 2 (adjacent intervals → N/2 spacing). The multi-core partitioning and data rearrangement for large N single batches and small N multiple batches are the main engineering challenges.
- **Range reasoning with zero tolerance**It is necessary to rigorously verify the correctness of when the intermediate value decreases and where overflows occur (p² < 2 ^ 62, summation approximation 2 ^ 63). A single error in the boundary conditions can lead to a failure bit by bit, and this will inevitably occur under large-scale random inputs.
- **Hidden test set**: The evaluation includes undisclosed use cases (all five types of modulus, degenerate N = 1 / 2 / 4, full 0 / full p− 1 extreme values, N = 2 ^ 22 large-scale, large batch with small N, etc.). The implementation must be based on these specifications, not on visible use cases.

## 2. Operator Definition

### Formula

Let p be a prime number, g be the primitive root of p, and N be the power of 2 such that N | (p− 1). The main N-th root:

$$
\omega = g^{(p-1)/N} \bmod p
$$

**Forward transformation** (inverse = False):

$$
y_j = \sum_{i=0}^{N-1} x_i \cdot \omega^{ij} \bmod p, \qquad 0 \le j < N
$$

**Inverse transformation**(inverse = True, N^{ -1 } is the modular inverse of N):

$$
y_j = N^{-1} \cdot \sum_{i=0}^{N-1} x_i \cdot \omega^{-ij} \bmod p
$$

Both input and output are**In natural order**(Bit inverse order is not required). When N = 1, y = x (this applies to both forward and inverse transformations).

### Primitive root table (part of the operator contract)

ω is uniquely determined by the following table, and the output must be bit-by-bit consistent with the transformation of this ω:

| modulus p | Decomposition | Primitive root g | Maximum N |
|-----------|------|--------|--------|
| 2013265921 (BabyBear, default) | 15·2^27 + 1 | 31 | 2^27 |
| 998244353 | 119·2^23 + 1 | 3 | 2^23 |
| 167772161 | 5·2^25 + 1 | 3 | 2^25 |
| 469762049 | 7·2^26 + 1 | 3 | 2^26 |
| 754974721 | 45·2^24 + 1 | 11 | 2^24 |

### Properties that can be used for self-checking

- Inverse transformation is inverse to the forward transformation: inverse(forward(x)) = x
- The forward transformation for all 1 inputs = N·δ _0 (y_0 = N mod p, the rest are 0); the inverse transformation = δ _0
- Linearity with modulo addition: NTT (a·x + b·z) = a· NTT (x) + b· NTT (z) (mod p)

### Mathematical reference (the following identities have been numerically verified; any bit-by-bit equivalent implementation path is acceptable)

**(a) Radix-2 Cooley–Tukey decomposition**(mod p identity). Let E, O be the N/2 points NTT (roots ω²) of even/odd subscript sequences

$$
X_j = E_j + \omega^j O_j \bmod p, \qquad X_{j+N/2} = E_j - \omega^j O_j \bmod p \qquad (0 \le j < N/2)
$$

Where used $\omega^{N/2} \equiv -1 \pmod p$Iterative form: First perform a bit reverse order permutation (rev(i) = log2 (N) bit binary flip of i), then proceed through log2 (N) stages; for stage s (block size m = 2 ^s, within-block index j ∈ [0, m/2]),$\omega_m = \omega^{N/m}$) is a butterfly shape

$$
u' = (u + \omega_m^j \cdot w) \bmod p, \qquad w' = (u - \omega_m^j \cdot w) \bmod p
$$

The output is in natural order after all stages are completed.

**(b) Montgomery reduction**(REDC, R = 2 ^ 32; verified for all five p values). Precomputation $p' = -p^{-1} \bmod R$. $0 \le T < R \cdot p$:

$$
m = (T \cdot p') \bmod R, \qquad t = \frac{T + m \cdot p}{R} \ (\text{the division is exact}), \qquad \text{if } t \ge p\text{, set } t \leftarrow t - p
$$

Then $t = T \cdot R^{-1} \bmod p$ And $0 \le t < p$Range: Conditional subtraction before $t < 2p$; when T is the product of two [0, p) values $T + m \cdot p < p^2 + R \cdot p < 2^{64}$(Exceeds signed 64 bit range, handled as unsigned 64 bits or split processing). Domain mapping:$\bar{a} = a \cdot R \bmod p$(Incoming domain available $\text{REDC}(a \cdot (R^2 \bmod p))$,$R^2 \bmod p$ Precomputed); multiplication within the domain is closed $\text{REDC}(\bar{a} \cdot \bar{b}) = (a \cdot b) \cdot R \bmod p$; out of range $\text{REDC}(\bar{a}) = a$.

**(c) Modular inverse (Fermat's little theorem)**:$\omega^{-1} = \omega^{p-2} \bmod p$,$N^{-1} = N^{p-2} \bmod p$.

## 3. API Specification

### Prototype

```python
ntt_prime_field(Tensor x, int modulus=2013265921, bool inverse=False) -> Tensor y
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| x | Tensor | Yes | int32 | [B, N] | Batch input sequence, values in [0, modulus−1]; N is the power of 2 and N \| (modulus−1) |
| modulus | int | No (default 2013265921) | - | Scalar | NTT: Friendly prime number p, value range: § 2: Five types of roots in the table |
| inverse | bool | No (default False) | - | Scalar | True: Perform inverse transformation (result multiplied by N^{-1} mod p) |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| y | int32 | [B, N] | Transformation result, value range: [0, modulus - 1], natural order |

### Data Types

| x dtype | y dtype | Internal calculations. |
|---------|---------|----------|
| int32 | int32 | Integer modulo operation (golden: int64 + modulo after each multiplication; kernel: any bit-by-bit equivalent path) |

### Constraints

- N is a power of 2 (including N = 1), and N | (modulus - 1); guaranteed by cases, operator is not responsible for inputs that violate this rule
- x value range: [0, modulus - 1] (guaranteed by value_range of cases)
- Modulus range: Five prime numbers in the 2 root table; ω is uniquely determined by the root table
- Output value range: [0, modulus - 1], natural order (no requirement for bit inverse order)
- Each row within batch dimension B is independent
- Result zero tolerance: Consistent with mathematical definition bit by bit (see § 4)

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 4096 | cases.csv measured for 1 to 4096 |
| `N`(Transformation length) | 1 ~ 2 ^ 22 (power of 2) | Measured 1 ~ 2 ^ 22 for cases.csv |
| `B · N` | ≤ 2^24 | Control single case memory |
| `modulus` | Five types (§ 2 root table) | Public set mainly based on BabyBear |
| `inverse` | false / true | Both types are covered |
| `x` Value range. | [0, modulus−1] | Upper bound varies with modulus; special case values use sub-intervals such as [0,0] / [1,1] |

## 4. Accuracy Requirements

**Zero tolerance.**Output is int32, with a precision threshold of 0 —— the evaluation framework uses an exact comparison path for integer outputs (torch.equal, which requires element-by-element equality).**One bit of error means failure.**Not applicable to MERE / MARE floating-point error metrics, no small range/complementary protection.

Golden is implemented with integer precision (intermediate precision of int64 + modulo after each multiplication, no floating points throughout), and the plain golden result is completely consistent with the oracle result. The fp64 golden path evaluated in this specification does not change the integer input (the framework only increases the precision for floating point inputs), thus the reference result is bit-for-bit identical to the mathematical definition of this specification.

## 5. Standard Golden Code

```python
import torch

# Built-in prime numbers → root table (both satisfy p < 2 ^ 31, p- 1 contains large 2 - power factors)
_PRIMITIVE_ROOTS = {
    2013265921: 31,   # BabyBear: 15 · 2 ^ 27 + 1, commonly used domain for zk- STARK
    998244353: 3,     # 119 · 2 ^ 23 + 1, commonly used in competitions/polynomial multiplication
    167772161: 3,     # 5 · 2^25 + 1
    469762049: 3,     # 7 · 2^26 + 1
    754974721: 11,    # 45 · 2^24 + 1
}


def _ntt_prime_field_core(x, modulus, inverse):
    """Core calculation: radix-2 Cooley-Tukey (DIT), int64 simulation."""
    p = int(modulus)
    if p not in _PRIMITIVE_ROOTS:
        raise ValueError(f"unsupported modulus {p}, expected one of {sorted(_PRIMITIVE_ROOTS)}")
    Bsz, N = x.shape
    if N & (N - 1) != 0:
        raise ValueError(f"N must be a power of two, got {N}")
    if (p - 1) % N != 0:
        raise ValueError(f"N={N} does not divide p-1={p - 1}")

    logn = N.bit_length() - 1
    v = x.to(torch.int64)

    # The principal N-th root ω = g^((p- 1)/N); inverse transformation uses ω^{ -1 } = ω^{p- 2 } (Fermat's little theorem)
    omega = pow(_PRIMITIVE_ROOTS[p], (p - 1) // N, p)
    if inverse:
        omega = pow(omega, p - 2, p)

    if N > 1:
        idx = torch.arange(N, dtype=torch.int64, device=x.device)

        # Bitwise reverse permutation (input order of DIT), log2 (N)-dimensional vectorized bit operation
        rev = torch.zeros_like(idx)
        for i in range(logn):
            rev = (rev << 1) | ((idx >> i) & 1)
        v = v[:, rev]

        # Global twiddle table tw[k] = ω^k (0 ≤ k < N/ 2), vectorized modular exponentiation (for cyclic exponents)
        e = idx[: N // 2]
        tw = torch.ones(N // 2, dtype=torch.int64, device=x.device)
        base = omega % p
        for i in range(logn):
            tw = torch.where((e >> i) & 1 == 1, (tw * base) % p, tw)
            base = (base * base) % p

        # log2 (N)-dimensional butterfly stages: block size m for stage s = 2 ^s, twiddle within blocks is (ω^{N/m})^k = tw[k·N/m]
        for s in range(1, logn + 1):
            m = 1 << s
            half = m >> 1
            w = tw[:: N // m][:half]                        # [half]
            blocks = v.reshape(Bsz, N // m, m)
            u = blocks[:, :, :half]                         # [B, N/m, half]
            t = (blocks[:, :, half:] * w) % p               # Product < p^ 2 < 2 ^ 62, int64 has no overflow
            v = torch.cat([(u + t) % p, (u - t) % p], dim=-1).reshape(Bsz, N)

    if inverse:
        n_inv = pow(N, p - 2, p)                            # N^{-1} mod p
        v = (v * n_inv) % p

    return v.to(torch.int32)


def ntt_prime_field(
    x: torch.Tensor,
    modulus: int = 2013265921,
    inverse: bool = False,
) -> torch.Tensor:
    """
    Field NTT Golden reference (integer exact operation, zero tolerance)

    Args:
        x: [B, N] int32 Enter, take value [0, modulus-1];N with 2 The N-shirt (modulus-) 1)
        modulus: NTT friendly prime number p (inline root table supports 2013265921 / 998244353/
            167772161/ 469762049/ 754974721, all < 2 ^ 31), default BabyBear
        inverse: False It's a forward shift. True For reverse transformation (results multiplied by N^) -1 } mod p）

    Returns:
        y: [B, N] int32, value [0, modulus-1] Natural order
    """
    return _ntt_prime_field_core(x, modulus, inverse)


def ntt_prime_field_oracle(
    x: torch.Tensor,
    modulus: int = 2013265921,
    inverse: bool = False,
) -> torch.Tensor:
    """Oracle (g): exact operation in integer domain, identical to plain golden, directly reused from core"""
    return _ntt_prime_field_core(x, modulus, inverse)
```

## 6. Additional Information

### Examples

```python
import torch

B, N = 4, 1 << 16
p = 2013265921  # BabyBear

x = torch.randint(0, p, (B, N), dtype=torch.int32, device="npu")

# Typical usage of polynomial multiplication: forward NTT → point-by-point modular multiplication → inverse NTT
xf = ntt_prime_field(x, modulus=p, inverse=False)
# ... point-by-point modular multiplication...
xr = ntt_prime_field(xf, modulus=p, inverse=True)
# torch.equal (xr, x) == True (mutually inverse, zero error)
```

### References

- Cooley, J. W. & Tukey, J. W. (1965). "An Algorithm for the Machine Calculation of Complex Fourier Series". Mathematics of Computation 19 (90) (Source of Butterfly Decomposition).
- Montgomery, P. L. (1985). "Modular Multiplication Without Trial Division". Mathematics of Computation 44 (170) (Source of § 2 Mathematics Reference (b)).
- UniNTT (ASPLOS 2025): Unified acceleration research of NTT on multiple types of hardware (Background of this operator's architecture).
- CGO 2025: Code generation for GPU multi-word arithmetic (Background of modular arithmetic representation in floating-point vector hardware).
- Domain of BabyBear: RISC Zero / Plonky3 and other zk-STARK systems' default prime domain.
