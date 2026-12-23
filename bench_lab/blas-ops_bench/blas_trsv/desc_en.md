# Trsv Operator API

## 1. Operator Overview

Trsv (Triangular matrix Solve) for solving triangular linear systems. `op(A) * x = b`, is one of the core routines in BLAS (corresponding to cuBLAS) `trsv` / LAPACK `trtrs`). ops-blas provides two interfaces: single-precision real numbers (`aclblasStrsv`, FP32) and single-precision complex numbers (`aclblasCtrsv`, complex64) Two APIs, which overwrite the right-hand vector b in-place.

**Main Use Cases**:
- Solving linear equations (LU/backward substitution after Cholesky decomposition).
- Substeps of the least squares problem and matrix inversion.
- Dense linear algebra pipelines in scientific computing and signal processing.

**Operator Characteristics**:
- Difficulty level: L3 (Contraction) – multi-attribute combination (2 × 3 × 2), triangular-dependent serial solving segments, panel partitioning, and multi-core collaboration.
- Two-input (A, x), in-place output (x is overwritten).
- Supports two precision levels: FP32 and complex64.

## 2. Operator Definition

### Formula

$$
op(A) \cdot x = b
$$

where:
- `uplo=UPPER`: Only the upper triangular of A is referenced.`uplo=LOWER`: Only the lower triangular of A is referenced.
- `trans` Determines op(A):`N` → A;`T` → Aᵀ;`C` → Aᴴ (Complex conjugate transpose, equivalent to T in FP32).
- `diag=UNIT`: The diagonal element of op(A) is regarded as 1 (the diagonal values stored in A are ignored);`diag=NON_UNIT`: The diagonal element is read from A

The solution method is triangular substitution: LOWER uses forward substitution (x_i = (b_i − Σ_{j<i} A_ij · x_j) / A_ii), while UPPER uses backward substitution.

### Special Cases

| Input | Behavior |
|------|------|
| n = 0 | No operation performed; directly returns success. |
| diag = UNIT | The diagonal elements are fixed at 1. The diagonal stored values of A are not involved in the calculation. |
| incx < 0 | x is stored in reverse order (BLAS pointer convention): the vector element i is located at x[(n - 1 - i)·].\|incx\|] |
| It's not an uplo triangular matrix. | Only the triangular matrix that is referenced is involved in the calculation. The content of the other triangular matrix does not affect the result. |
| Illegal parameters (uplo/trans/diag out of bounds, lda < max(1, n), incx = 0, n < 0, null pointer) | Returns ACLBLAS_STATUS_INVALID_VALUE |

## 3. API Specification

### Prototype

```python
cann_bench.trsv(Tensor A, Tensor x, str uplo, str trans, str diag, int incx) -> Tensor x
```

Underlying C API (from ops-blas README):

```cpp
aclblasStatus_t aclblasStrsv(aclblasHandle_t handle, aclblasFillMode_t uplo,
    aclblasOperation_t trans, aclblasDiagType_t diag, int n,
    const float *A, int lda, float *x, int incx);
aclblasStatus_t aclblasCtrsv(aclblasHandle_t handle, aclblasFillMode_t uplo,
    aclblasOperation_t trans, aclblasDiagType_t diag, int n,
    const aclblasComplex* A, int lda, aclblasComplex* x, int incx);
```

### Parameters

| Parameter | Input/Output | Description |
|--------|----------|------|
| uplo | Input | ACLBLAS_UPPER (121) upper triangular; ACLBLAS_LOWER (122) lower triangular |
| trans | Input | ACLBLAS_OP_N(111); ACLBLAS_OP_T(112) Aᵀ; ACLBLAS_OP_C(113) Aᴴ |
| diag | Input | ACLBLAS_NON_UNIT(131); ACLBLAS_UNIT(132) |
| n | Input | Matrix order, n ≥ 0, n = 0 - no operation |
| A | Input | n×lda triangular matrix in row-major order. Only the triangle selected by uplo is accessed. |
| lda | Input | Leading dimension of A, lda ≥ max(1, n) |
| x | Input/Output | Input stored on the right side, b, output overwritten in-place; buffer length (n - 1)\|incx\|+1, accessed with incx step size |
| incx | Input | Storage increment of x, incx ≠ 0 (can be positive or negative) |

Note:`n`,`lda` As a underlying C API parameter, the cann_bench python API (proto schema) is not exposed separately—n is implied by the lengths of A.shape and [0], and lda is implied by A.shape and [1]. The attrs key name for cases.yaml /csv corresponds only to the proto-defined uplo/trans/diag/incx (contributing.md § 4.2).

### Data Types

| Input dtype (A / x) | Output dtype (in-place overwriting of x) | Corresponding to C API |
|---------------------|--------------------------|------------|
| float32             | float32                  | aclblasStrsv |
| complex64           | complex64                | aclblasCtrsv |

Dtypes of A and x must be the same; output overwrites x in-place, output dtype matches input. All current benchmark cases are float32 (complex64 covers gaps as described in § 8)

## 4. Constraints description (from ops-blas README)

- n ≥ 0, n == 0 - returns success directly
- uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER
- trans must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C
- diag must be ACLBLAS_NON_UNIT or ACLBLAS_UNIT
- lda ≥ max(1, n)
- incx ≠ 0 (can be positive or negative)
- When n > 0, A and x cannot be nullptr

## 5. Standard Golden Code

Torch Golden reference implementation (consistent with `golden.py` solution `op(A) * sol = b`, override in place to return the x buffer):

```python
import torch


def trsv(
    A: torch.Tensor,
    x: torch.Tensor,
    uplo="LOWER",
    trans="N",
    diag="NON_UNIT",
    incx: int = 1,
) -> torch.Tensor:
    """Solve op(A) * sol = b, and return the overwritten x buffer

    Args:
        A: n×lda triangular matrix (row-major order), only the upper triangle is referenced in uplo
        x: Buffer for the right-hand vector b, length (n - 1)*|incx|+1, accessed in steps of incx
        uplo: UPPER/LOWER；trans: N/T/C；diag: NON_UNIT/UNIT
        incx: Storage increment of x (non-zero, can be negative)
    """
    incx = int(incx)
    n = int(A.shape[0])
    if n == 0:
        return x.clone()

    # op(A): N -> A; T -> A^T; C -> A^H (real conj is identity)
    # uplo describes the storage triangle of A; clears the other side before transposing (the triangle flips naturally after transposing)
    M = A[:, :n]
    M = M.triu() if uplo == "UPPER" else M.tril()
    if trans == "T":
        M = M.t()
    elif trans == "C":
        M = M.t().conj()
    is_upper = (uplo == "UPPER") ^ (trans in ("T", "C"))

    # Extracts the right-side vector at incx steps
    # incx < 0 uses the BLAS reverse storage convention: vec[i] = x[(n-1-i)*|incx|]
    # (Torch slicing does not support negative step sizes; equivalent implementation using flip(0) + positive step size)
    if incx > 0:
        vec = x[::incx]
    else:
        vec = x.flip(0)[::(-incx)]

    # Higher-precision calculation: Solving FP32 / complex64 with FP64 / complex128 as reference to reduce the golden error
    compute_dtype = torch.complex128 if A.is_complex() else torch.float64
    sol = torch.linalg.solve_triangular(
        M.to(compute_dtype),
        vec.to(compute_dtype).unsqueeze(-1),
        upper=is_upper,
        unitriangular=(diag == "UNIT"),
        left=True,
    ).squeeze(-1).to(x.dtype)

    # In-place overwrite semantics: Only the strided positions are written as solutions; other positions retain the input values
    out = x.clone()
    if incx > 0:
        out[::incx] = sol
    else:
        out = out.flip(0)
        out[::(-incx)] = sol
        out = out.flip(0)
    return out
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# LOWER / N / NON_UNIT: Forward substitution, incx = 1 for continuous access
n = 1024
A = torch.randn(n, n, dtype=torch.float32, device="npu")  # Only the specified triangle is referenced during uplo
x = torch.randn(n, dtype=torch.float32, device="npu")     # Input stored on the right side b, output is overwritten in-place as a solution
sol = cann_bench.trsv(A, x, uplo="LOWER", trans="N", diag="NON_UNIT", incx=1)

# UPPER / T / UNIT: Backward substitution + incx = 2 for stepwise access; x buffer length (n - 1)*|incx| +1
n = 512
A = torch.randn(n, n, dtype=torch.float32, device="npu")
x = torch.randn((n - 1) * 2 + 1, dtype=torch.float32, device="npu")
sol = cann_bench.trsv(A, x, uplo="UPPER", trans="T", diag="UNIT", incx=2)
```

## 7. Implementation reference points (arch22 / DAV_2201 actual source code behavior)

The following points are taken from the host/kernel source code for implementation and evaluation: `ops-blas/blas/trsv/arch22/` A is stored in column-major order.

- **A is the main sequence of the row, n×lda**: kernel `CopyIn` In the middle of OP_N, it follows `aOffset = row*lda + col`, OP_T is used `aOffset = col*lda + row` (Note that this is different from Trsv's row-major order).`strsv_kernel.cpp`)
- **incx is gathered/scattered by the host side**: Before entering the kernel `xHost[i] = x[i*incx]`, completed `x[i*incx] = xHost[i]` (`strsv_host.cpp`); processed as a continuous vector within the kernel
- **strsv (FP32)**: Single core (numBlocks = 1), tiling by 8 element blocks (32B/4B)
- **ctrsv (complex64)**: Panel partitioning algorithm (b= 64), diagonal blocks UB are processed in serial for solving + off-diagonal parts are vectorized for updating; Multi-core useCoreNum =min(8, nBlocks), cross-core SyncAll uses barrier synchronization
- **The triangle solving segment is strictly serial along the diagonal**(n steps, mathematical constraints), it is the main performance bottleneck on arch22

## 8. Evaluation notes should be consistent with the example design description

- **In-place overwrite semantics**: The solution is written only to the positions accessed in steps of incx. The remaining positions of the x buffer remain unchanged from the input values. Both the golden output and the kernel output must adhere to this semantics.
- **Numerical stability and domain design**: The solution size for solving random triangular matrices increases exponentially with n (measured experimentally, when n = 64 and A∈[1,10], the solution has reached ~1e9, and when n≥128, there is overflow). Therefore, the task case is constructed as follows:
  - **For cases where n ≥ 63, it is uniformly diag= UNIT, and A ∈ [-0.01, 0.01].**: The equivalent matrix is I+E (where E is a small random matrix). The condition number is O(1). The measured accuracy error for fp32 is ≤ 1.1e-5 (threshold 0.005). This far exceeds the threshold.
  - **NON_UNIT is only covered for small n (≤ 5)**: At this time, the size of the solution is controllable.
  - The values of large n cases do not affect performance measurement (fixed calculation mode). UNIT + perturbation construction does not affect performance metrics.
- **Trans=C's coverage design**README specifies that FP32, OP_C, and OP_T are equivalent (real number Aᴴ=Aᵀ). Case 9 (LOWER /C/ NON_UNIT), case 10 (UPPER /C/ NON_UNIT, incx=2, the last line of text≠1 C path), and case 12 (UPPER /C/ UNIT) cover the aclblasStrsv dispatch path that accepts C(113), and the real number semantics can be accurately mapped to the e2e reference implementation.
- **Explanation of coverage gaps in complex64 (aclblasCtrsv)**: The current stack (CANN 9.0.0 + torch_npu) has no NPU executable reference path for complex triangular solve (solve_triangular reports 161002; complex mm/tril is missing; linalg.solve falls back to the host for complex inputs, taking 33.7ms for one 128 × 128 call). All leaderboard cases are therefore float32 for now. The proto still declares complex64 support. Add accuracy and performance cases for the complex path once a reference implementation is available.
- **Baseline testability**: baseline_perf_us for all 20 cases comes from measurements on TTK e2e hardware (20 / 20 PASS). Compute t_hw_us using the roofline method in the hap-ascend-910b2-v2 skill. All cases are limited by hbm_read.
- **precision_thresholds**float32 = 0.005, complex64 = 0.01 (Triangular solution is a serial division + accumulation process. The error increases with n. Refer to the loose threshold convention for division operators.)
- **Baseline specifications**README performance table (TC_PF_1001 ~ 1003) is based on the measurement of ctrsv arch22. There are confirmed architectural generational differences between arch22 and GPU, as well as between cuBLAS and benchmarks (approximately 107 ~ 140 ×. For details, refer to ops-blas README performance description). Please pay attention to the scope when evaluating the baseline for ranking.
