# IsingGibbsPhilox Operator API

## 1. Operator Overview

Gibbs update operator for a checkerboard pattern on a 2D periodic lattice:**Bit-exact stochastic simulation – Counter RNG + parallel update sequence as specification, with zero tolerance for errors.**The random numbers for each grid point do not come from any stateful random number streams, but are calculated in real-time by counter-based RNG, Philox4x32, 10 according to the (sweep, color, batch, site) quartet. Randomness is a deterministic function of the input (seed, counter), ensuring that the entire simulation result is uniquely determined bit by bit. Evaluation is performed with zero tolerance accuracy according to int8.

The checkerboard decomposition is a standard approach for parallel MCMC: the lattice is colored based on the parity of (i+j), such that all four neighbors of adjacent cells are of different colors. Therefore, all cells within a single color can be updated in any order (including fully parallel) without changing the result.**Updates can be performed in any order (including full parallelism), while the result remains unchanged.**, so the parallel update order is part of the specification. Counter-based RNG (the Random123 lineage, SC 2011 best paper) is a standard primitive for massively parallel random simulation on GPU and accelerators. It is stateless, supports random access, and generates each lattice site's values independently. It underlies parallel RNG in cuRAND / JAX and similar frameworks. Together these algorithms define a deterministic L5 operator that must generate random values efficiently on chip.

`accept_table` Is a table of unsigned threshold values for 32 based on [2, 5]: rows = current spin, columns = neighbors and indices. It defines "flip" as a single integer comparison.**Any random table is valid.**——This table defines a deterministic cellular automaton. The Boltzmann acceptance probability table for the physical Ising model (normalized to exp(−ΔE/T) is just a special case. Evaluation does not require physicality.

**Main Use Cases**:
- Large-scale parallel Monte Carlo simulations for statistical physics/spin systems (Ising/Potts/spin glass)
- Accelerator primitives for probability calculation and combinatorial optimization (simulated annealing, Boltzmann machine sampling)
- Parallel random number generation (counter-based RNG) and correctness benchmarks for reproducible random simulations

**Operator Characteristics**:
- Difficulty level: L5 (FusedComposite)
- Dual tensor input (spins int8, accept_table, int64) + three integer attributes (num_sweeps, seed_hi, seed_lo), single output spins_out, int8
- Integer computing (Philox + comparison + flip), no floating points, zero tolerance for output
- Sequential dependency of double-color alternation: white cells must see black cells updated after this sweep

**Why L5**:
- **Specification self-sufficiency, no knowledge required**Philox4x32 - 10's all constants, wheel functions, key scheduling, and counter mappings are provided in § 2 along with verified test vectors. No additional research is required for implementation. The challenge lies in converting a "grid-point-defined" random simulation into high-throughput on-chip computing.
- **Correctness does not equal speed (performance barrier)**: Translating literally according to § 2 (per color, a full lattice traversal is performed once, random numbers are calculated point by point, or all random numbers are materialized into a random field) is completely correct. However, the performance can only be anchored at the naive baseline level (expected score ~ 0.5 level). Materializing all random numbers requires an additional GM of traffic, which is B·H·W·num_sweeps × 4 bytes (supporting an upper limit of approximately 128 to MiB). This turns RNG from a computational problem into a memory access problem. Efficient implementation is necessary.**Instantaneous generation of random numbers on-chip based on counters**(Philox performs integer multiplication/XOR at each 10 point, using pure register calculations and zero memory accesses), and handles the inter-core synchronization caused by the alternating use of two colors (each color phase is a global synchronization point, 2 × num_sweeps phases), as well as the interval memory access pattern of the checkerboard pattern.
- **Bit-level reasoning under zero tolerance**: The product of 32 and 32 reaches the magnitude of 2 ^ 64, exceeding the signed 64 bit range; the implementation path of mulhi/mullo (division, carry) must be correct bit by bit—a single incorrect carry means a failure bit by bit, and it will definitely trigger under large-scale random inputs.
- **Implement specifications rather than overly visible tests**: Specified dimensions outside of public sets, including hidden evaluation sets covering the minimum lattice H=W= 2 (where neighbors in periodic boundaries are reduced to two grid points each counted twice), H≠W, all 0 / all 1 tables and spins, seed=(0, 0), non-2 power even-dimensional structures.

## 2. Operator Definition

### Lattice and checkerboard decomposition

Spin field $\mathrm{spins} \in \{0, 1\}^{B \times H \times W}$(0 represents spin) $\sigma = -1$, 1 represents $\sigma = +1$, that is $\sigma = 2 \cdot \mathrm{spin} - 1$). The lattice takes neighbors along the periodic boundary (torus);**Both H and W are even numbers**(Odd-dimensional dimensions will disrupt the two-color checkerboard pattern at the periodic boundary, see "Rules and Constraints"). The color of grid point (i, j) = (i + j) mod 2 (0 black, 1 white). Each lattice within the batch dimension B is independent of each other.

### Definition of a sweep

A sweep executes two color phases in sequence:**First**Update all black grids (c = 0),**Then**Update all white grids (c = 1). The four neighbors of a grid of the same color are all different colors, so the updates within a color phase are independent and the results are the same regardless of the order in which they are executed; however, for white grids, the update is done after the black grid phase is completed in this sweep.**After the black lattice phase update is completed in this sweep**Spin field. The entire operator performs num_sweeps sweeps (sweep number s = 0.. num_sweeps − 1).

### Update rules for individual grid points

For sweep s, color phase c, grid point (b, i, j) (satisfying (i+j) mod 2 = c):

1. Four-neighbor spin sum (periodic boundary):

$$
\mathrm{nsum} = \sum_{(i',j') \in \mathcal{N}(i,j)} \big(2 \cdot \mathrm{spin}[b,i',j'] - 1\big), \qquad
\mathcal{N} = \{(i{\pm}1 \bmod H,\, j),\ (i,\, j{\pm}1 \bmod W)\}
$$

nsum ∈ {−4, −2, 0, 2, 4}, index $k = (\mathrm{nsum} + 4) / 2 \in \{0, 1, 2, 3, 4\}$.

2. Generate a 32-bit random number (x0 is the first word output by Philox):

$$
r = \mathrm{Philox4x32\text{-}10}\big(\mathrm{key} = (\mathrm{seed\_hi}, \mathrm{seed\_lo}),\ \mathrm{counter} = (s,\ c,\ b,\ i \cdot W + j)\big).x_0
$$

3. Flip determination (unsigned 32-bit integer comparison):

$$
\text{if } r < \mathrm{accept\_table}[\mathrm{spin}[b,i,j],\ k] \text{, then } \mathrm{spin}[b,i,j] \leftarrow 1 - \mathrm{spin}[b,i,j]
$$

### Complete specification for Philox4x32 - 10

The status is 4. There are 32 bits in this unsigned counter. $(c_0, c_1, c_2, c_3)$ Compared with 2, 32 is a key word. $(k_0, k_1)$. Mapping of this operator**In this order**):

$$
(c_0, c_1, c_2, c_3) = (s,\ c,\ b,\ i \cdot W + j), \qquad (k_0, k_1) = (\mathrm{seed\_hi},\ \mathrm{seed\_lo})
$$

Constant: multiplier $M_0 = \mathtt{0xD2511F53}$,$M_1 = \mathtt{0xCD9E8D57}$;key increment $W_0 = \mathtt{0x9E3779B9}$,$W_1 = \mathtt{0xBB67AE85}$.

Definition for a 32-bit unsigned number $\mathrm{mullo}(a, x) = (a \cdot x) \bmod 2^{32}$,$\mathrm{mulhi}(a, x) = \lfloor (a \cdot x) / 2^{32} \rfloor$(Exact 64-bit product of lower/higher 32 bits)

**A total of 10 rounds**Each round performs (all operations mod $2^{32}$, ⊕ is the bitwise XOR operation):

$$
(c_0, c_1, c_2, c_3) \leftarrow \big(\mathrm{mulhi}(M_1, c_2) \oplus c_1 \oplus k_0,\ \ \mathrm{mullo}(M_1, c_2),\ \ \mathrm{mulhi}(M_0, c_0) \oplus c_3 \oplus k_1,\ \ \mathrm{mullo}(M_0, c_0)\big)
$$

$$
k_0 \leftarrow (k_0 + W_0) \bmod 2^{32}, \qquad k_1 \leftarrow (k_1 + W_1) \bmod 2^{32}
$$

(In each round, first complete the permutation with the current key, then increment the key; the key increment after the 10th round has no effect on the output.) Output $x_0$ = Output after the 10th round $c_0$.

**Test vectors**((c0, c1, c2, c3; k0, k1) → Output after the 10th round (x0, x1, x2, x3), consistent with Random123 reference implementation, all have been numerically verified):

| counter | key | Output |
|---------|-----|------|
| (00000000, 00000000, 00000000, 00000000) | (00000000, 00000000) | (6627e8d5, e169c58d, bc57ac4c, 9b00dbd8) |
| (ffffffff, ffffffff, ffffffff, ffffffff) | (ffffffff, ffffffff) | (408f276d, 41c83b0e, a20bc7c6, 6d5451fd) |
| (243f6a88, 85a308d3, 13198a2e, 03707344) | (a4093822, 299f31d0) | (d16cfe09, 94fdcceb, 5001e420, 24126ea1) |

**Implementation Hint (Bit-level Accuracy)**: The maximum product of 32 and 32 $(2^{32}-1)^2 \approx 1.8 \times 10^{19}$, exceeding the upper bound of the signed 64 bit $2^{63}-1 \approx 9.2 \times 10^{18}$; If intermediate arithmetic operations involve signed 64 bits, the multiplication must be split according to 16 bits (or finer). For example $a \cdot x = a \cdot x_{hi} \cdot 2^{16} + a \cdot x_{lo}$, all intermediate variables < $2^{49}$), or using unsigned 64 bits. Any path that is bit-for-bit equivalent is acceptable.

### accept_table semantics

$\mathrm{accept\_table} \in [0, 2^{32}-1]^{2 \times 5}$(int64 carries): Row index = current spin ∈ {0, 1}, Column index = neighbor and index k ∈ {0..4}.$r < \mathrm{table}[\mathrm{spin}, k]$ Flip occurs at time, so the table value 0 indicates that the state never flips, while the table value $2^{32}-1$ indicates a probability of $(2^{32}-1)/2^{32}$ flipping. The table is arbitrary:**Evaluation does not require the table to have physical meaning**(Physical Boltzmann table—such as heat-bath rules $\mathrm{table}[\mathrm{spin}, k] = \lfloor 2^{32} \cdot p_{\mathrm{flip}} \rfloor$——Just a special case.)

## 3. API Specification

### Prototype

```python
ising_gibbs_philox(Tensor spins, Tensor accept_table, int num_sweeps, int seed_hi, int seed_lo) -> Tensor spins_out
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| spins | Tensor | Yes | int8 | [B, H, W] | Initial spin field, values {0, 1}; H, W are both even numbers |
| accept_table | Tensor | Yes | int64 | [2, 5] | Unsigned threshold table for 32 bits, values [0, 2 ^ 32 − 1], any random table is valid |
| num_sweeps | int | Yes | - | Scalar | Number of sweeps (one sweep = black cell phase + white cell phase), evaluation values range from 1 to 64 |
| seed_hi | int | Yes | - | Scalar | Philox key word k0, interpreted according to unsigned 32 bits |
| seed_lo | int | Yes | - | Scalar | Philox key word k1, interpreted according to unsigned 32 bits |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| spins_out | int8 | [B, H, W] | Spin field after num_sweeps sweeps, values {0, 1} |

### Data Types

| spins dtype | accept_table dtype | spins_out dtype | Internal calculations. |
|-------------|--------------------|-----------------|----------|
| int8 | int64 | int8 | Integer values (golden is int64 intermediate values + 16 bit-wise multiplication; kernel can use any bit-for-bit equivalent path) |

### Constraints

- **Both H and W are even numbers**(≥ 2): Odd-dimensional boundaries will cause (i+j) parity coloring to be adjacent at the edge, disrupting the checkerboard two-coloring—this constraint is guaranteed by cases, and the operator is not responsible for odd-dimensional inputs
- The values of spins are {0, 1}, and the values of accept_table are [0, 2 ^ 32 − 1] (guaranteed by value_range).
- The color phase order is fixed: within each sweep, black (c=0) comes before white (c=1); the white-phase cells must read the spin field updated from the black-phase cells of the current sweep.
- The update order within the same color phase is arbitrary (including full parallelism), but the result is unique.
- All counter values must be within the unsigned range of 32: s < num_sweeps ≤ 64, c ∈ {0, 1}, b < B, i·W+j < H·W.
- Under degenerate lattices where H = W = 2, neighbors are taken according to the periodic boundary (up/down neighbors are the same cell, counted once; left/right neighbors are the same).
- The result has zero tolerance: consistent with the mathematical definition bit by bit (see §4); the output must be a contiguous tensor.

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 64 | cases.csv measured for 1 to 64 |
| `H`,`W`(Lattice dimensions) | 2 ~ 512 (even numbers). | cases.csv is measured against 2 ~ 512, including cases where H ≠ W and non-power even numbers of 2. |
| `num_sweeps` | 1 ~ 64 | cases.csv measured for 1 to 64 |
| `B·H·W·num_sweeps` | ≤ 2^25 | Controls the computational complexity for a single case. |
| `seed_hi` / `seed_lo` | [0, 2^32−1] | Includes (0, 0). |
| `spins` Value range. | {0, 1} | Special value cases use [0,0] / [1,1]. |
| `accept_table` Value range. | [0, 2^32−1] | Special value cases use [0,0] (never flipped)/[2 ^ 32 − 1, 2 ^ 32 − 1] (almost always flipped). |

## 4. Accuracy Requirements

**Zero tolerance.**Output is int8, with a precision threshold of 0 —— the evaluation framework uses an exact comparison path for integer outputs (torch.equal, which requires element-by-element equality).**One bit of error means failure.**Not applicable to MERE / MARE floating-point error metrics, no small range/complementary protection.

The golden implementation is a fully integer-precision one (int64 intermediate values + 16 bit-split multiplication, with no floating-point numbers throughout). The plain golden result is completely consistent with the oracle result. The fp64 golden path used in evaluation does not change the integer inputs (the framework only increases the precision for floating-point inputs), so the reference result is bit-for-bit identical to the mathematical definition of this specification.

## 5. Standard Golden Code

```python
import torch

_M0 = 0xD2511F53
_M1 = 0xCD9E8D57
_W0 = 0x9E3779B9
_W1 = 0xBB67AE85
_MASK32 = 0xFFFFFFFF


def _mulhilo32(m, x):
    """32 × 32 bit product, (hi, lo) 32 bit words. m is a python integer constant, x is a int64 tensor (value < 2 ^ 32)

    Direct multiplication will exceed int64 ((2 ^ 32 − 1) ^ 2 > 2 ^ 63 − 1), split by 16 bits:
    m·x = m·x_hi · 2 ^ 16 + m·x_lo, all intermediate values < 2 ^ 49
    """
    x_hi = x >> 16
    x_lo = x & 0xFFFF
    p_hi = m * x_hi                      # < 2^48
    p_lo = m * x_lo                      # < 2^48
    t = p_lo + ((p_hi & 0xFFFF) << 16)   # < 2^49
    lo = t & _MASK32
    hi = (p_hi >> 16) + (t >> 32)        # < 2^32
    return hi, lo


def _philox4x32_10_x0(c0, c1, c2, c3, k0, k1):
    """Philox4x32 - 10, return the first word of the output, x0. c0..c3 are int64 tensors (can be broadcast), k0/k1 are python integers"""
    for _ in range(10):
        hi0, lo0 = _mulhilo32(_M0, c0)
        hi1, lo1 = _mulhilo32(_M1, c2)
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        k0 = (k0 + _W0) & _MASK32
        k1 = (k1 + _W1) & _MASK32
    return c0


def _ising_gibbs_philox_core(spins, accept_table, num_sweeps, seed_hi, seed_lo):
    """Core calculation: full-integer chessboard Gibbs update, return int8 spins_out"""
    Bsz, H, W = spins.shape
    if H % 2 != 0 or W % 2 != 0:
        raise ValueError(f"H and W must be even for checkerboard 2-coloring, got {H}x{W}")
    dev = spins.device
    seed_hi = int(seed_hi) & _MASK32
    seed_lo = int(seed_lo) & _MASK32

    s_flat = spins.to(torch.int64).reshape(Bsz, H * W)      # [B, HW], where the value ∈ {0, 1}
    table = accept_table.to(torch.int64).reshape(10)        # Flattening [2, 5] → spin*5 + k

    ii = torch.arange(H, dtype=torch.int64, device=dev).view(H, 1).expand(H, W)
    jj = torch.arange(W, dtype=torch.int64, device=dev).view(1, W).expand(H, W)
    site = (ii * W + jj).reshape(H * W)                     # The counter word of c3 = i·W + j
    # The flat index of the four neighbors at the cycle boundary of [HW, 4] (up, down, left, right)
    nb = torch.stack([
        ((ii - 1) % H) * W + jj,
        ((ii + 1) % H) * W + jj,
        ii * W + (jj - 1) % W,
        ii * W + (jj + 1) % W,
    ], dim=-1).reshape(H * W, 4)

    color = ((ii + jj) % 2).reshape(H * W)
    b_idx = torch.arange(Bsz, dtype=torch.int64, device=dev).view(Bsz, 1)

    per_color = []
    for c in (0, 1):
        sites_c = torch.nonzero(color == c, as_tuple=False).reshape(-1)   # [HW/2]
        per_color.append((sites_c, nb[sites_c], site[sites_c]))

    for s in range(int(num_sweeps)):
        for c in (0, 1):
            sites_c, nb_c, ctr3 = per_color[c]
            sigma = 2 * s_flat - 1                                        # [B, HW]
            nsum = sigma[:, nb_c].sum(dim=-1)                             # [B, HW/2]
            k = (nsum + 4) >> 1                                           # ∈ {0..4}
            cur = s_flat[:, sites_c]                                      # [B, HW/2]
            thr = table[cur * 5 + k]                                      # [B, HW/2]
            r = _philox4x32_10_x0(
                torch.tensor(s, dtype=torch.int64, device=dev),
                torch.tensor(c, dtype=torch.int64, device=dev),
                b_idx, ctr3.unsqueeze(0), seed_hi, seed_lo)               # [B, HW/2]
            s_flat[:, sites_c] = torch.where(r < thr, 1 - cur, cur)
    return s_flat.reshape(Bsz, H, W).to(torch.int8)


def ising_gibbs_philox(
    spins: torch.Tensor,
    accept_table: torch.Tensor,
    num_sweeps: int,
    seed_hi: int,
    seed_lo: int,
) -> torch.Tensor:
    """
    Chessboard Gibbs + Philox4x32 - 10 golden reference (full-integer precision operation, zero tolerance output)

    Args:
        spins: [B, H, W] int8, values {0, 1} (0 represents spin − 1, 1 represents +1); H and W are even numbers
        accept_table: [2, 5] int64 Threshold table, values ranging from [0, 2 ^ 32 − 1], row = current spin, column = neighbors
            Index k = (nsum + 4) / 2; any random table is valid (defines a deterministic cellular automaton)
        num_sweeps: Number of sweeps (one sweep = black cell phase + white cell phase)
        seed_hi: Philox key, high 32 bitword (interpreted according to unsigned 32 bits)
        seed_lo: Philox key, low 32 bitword (interpreted according to unsigned 32 bits)

    Returns:
        spins_out: Spin field after [B, H, W] int8, num_sweeps sweeps (zero-tolerance accurate comparison)
    """
    return _ising_gibbs_philox_core(spins, accept_table, num_sweeps, seed_hi, seed_lo)


def ising_gibbs_philox_oracle(
    spins: torch.Tensor,
    accept_table: torch.Tensor,
    num_sweeps: int,
    seed_hi: int,
    seed_lo: int,
) -> torch.Tensor:
    """Oracle (g): exact operation in integer domain, identical to plain golden, directly reused from core"""
    return _ising_gibbs_philox_core(spins, accept_table, num_sweeps, seed_hi, seed_lo)
```

## 6. Additional Information

### Examples

```python
import torch

B, H, W = 4, 256, 256

spins = torch.randint(0, 2, (B, H, W), dtype=torch.int8, device="npu")
accept_table = torch.randint(0, 1 << 32, (2, 5), dtype=torch.int64, device="npu")

spins_out = ising_gibbs_philox(spins, accept_table, num_sweeps=16,
                               seed_hi=0x12345678, seed_lo=0x9ABCDEF0)
# spins_out.shape: [B, H, W], int8, with values {0, 1}
```

### Properties that can be used for self-checking (all numerically verified)

- accept_table is always 0 under any input, spins_out == spins
- accept_table is always 2 ^ 32 − 1, with each update flipping with probability (2 ^ 32 − 1)/2 ^ 32 (randomly flipping within the next phase almost always)
- The update order within the same color phase is arbitrary: serially processing point by point (any order, including immediate writing) results in bit-for-bit identical results as fully parallel processing
- The results of two calls with the same (spins, table, num_sweeps, seeds) are bit-for-bit identical (stateless, reproducible)
- § Three Philox test vectors for 2

### References

- Salmon, J. K., Moraes, M. A., Dror, R. O., Shaw, D. E. (2011). "Parallel Random Numbers: As Easy as 1, 2, 3". SC 2011 (Source of the Philox / Random123 counter RNG; this operator's § 2 specification is consistent with its reference implementation bit by bit)
- Preis, T., Virnau, P., Paul, W., Schneider, J. J. (2009). "GPU accelerated Monte Carlo simulation of the 2D and 3D Ising model". Journal of Computational Physics 228 (12) (A classic approach for parallel Ising simulation with chessboard decomposition)
- Geman, S. & Geman, D. (1984). "Stochastic Relaxation, Gibbs Distributions, and the Bayesian Restoration of Images". IEEE TPAMI 6 (6) (Source of Gibbs sampling)
- The parallel RNG of cuRAND / JAX uses the Philox lineage (counter RNG as the background of the accelerator random simulation standard)
