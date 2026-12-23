# Trmv Operator API

## 1. Operator Overview

Trmv (Triangular Matrix-Vector Multiplication) implements the multiplication of a triangular matrix with a vector. `x := op(A) * x`This is one of the core routines of BLAS (corresponding to cuBLAS) `trmv` / LAPACK `trmv`). ops-blas provides two interfaces: single-precision real numbers (`aclblasStrmv`, FP32) and single-precision complex numbers (`aclblasCtrmv`, complex64). The result overwrites the input vector in place.

**Main Use Cases**:
- Iterative steps for solving triangular linear equations (combined with Trsv for matrix-vector multiplication).
- Triangular transformations in sparse/structured linear algebra.
- Forward/backward propagation calculations in numerical algorithms.

**Operator Characteristics**:
- Difficulty level: L2 (Contraction) – Attribute combination and block memory access, but the output elements are independent of each other (no serial dependencies in triangular solving).
- Two-input (A, x), in-place output (x is overwritten).
- Supports two precision levels: FP32 and complex64.

## 2. Operator Definition

### Formula

$$
x := op(A) \cdot x
$$

where:
- `uplo=UPPER`: Only the upper triangular of A is referenced.`uplo=LOWER`: Only the lower triangular of A is referenced.
- `trans` Determines op(A):`N` → A;`T` → Aᵀ;`C` → Aᴴ (Complex conjugate transpose, equivalent to T in FP32).
- `diag=UNIT`: Diagonal elements are considered 1 (The diagonal values stored in A are ignored).`diag=NON_UNIT`: The diagonal element is read from A

Unlike Trsv (triangular solve), Trmv is a pure matrix-vector multiplication: each output element is calculated. `y_i = Σ_j op(A)_ij · x_j` The operations are independent of each other and can be performed in parallel. There are no division operations, and no diagonal non-zero constraints.

### Special Cases

| Input | Behavior |
|------|------|
| n = 0 | It's an empty operation; it directly returns success (Strmv). Ctrmv has the constraint n ∈ [1, 8192]. |
| diag = UNIT | The diagonal elements are fixed at 1. The diagonal stored values of A are not involved in the calculation. |
| incx < 0 | x is stored in reverse order (BLAS pointer convention): the vector element i is located at x[(n - 1 - i)·].\|incx\|(Ctrmv only supports incx > 0) |
| It's not an uplo triangular matrix. | Only the triangular matrix that is referenced is involved in the calculation. The content of the other triangular matrix does not affect the result. |
| Illegal parameters (incx = 0, lda < n, n out of bounds) | Returns ACLBLAS_STATUS_INVALID_VALUE |

## 3. API Specification

### Prototype

```python
cann_bench.trmv(Tensor A, Tensor x, str uplo, str trans, str diag, int incx) -> Tensor x
```

Underlying C API (from ops-blas README):

```cpp
aclblasStatus_t aclblasStrmv(aclblasHandle_t handle, aclblasFillMode_t uplo,
    aclblasOperation_t trans, aclblasDiagType_t diag, int n,
    const float *A, int lda, float *x, int incx);
aclblasStatus_t aclblasCtrmv(aclblasHandle_t handle, aclblasFillMode_t uplo,
    aclblasOperation_t trans, aclblasDiagType_t diag, int64_t n,
    aclblasComplex *A, int64_t lda, aclblasComplex *x, int64_t incx);
```

### Parameters

| Parameter | Input/Output | Description |
|--------|----------|------|
| uplo | Input | ACLBLAS_UPPER (121) upper triangular; ACLBLAS_LOWER (122) lower triangular |
| trans | Input | ACLBLAS_OP_N(111); ACLBLAS_OP_T(112) Aᵀ; ACLBLAS_OP_C(113) Aᴴ |
| diag | Input | ACLBLAS_NON_UNIT(131); ACLBLAS_UNIT(132) |
| n | Input | The order of matrix A (i.e., the length of the vector), n ≥ 0. |
| A | Input | n×lda triangular matrix, stored in column-major order. Only the uplo triangular matrix is accessed. |
| lda | Input | The main dimension length of matrix A, lda ≥ n. |
| x | Input/Output | Vector, with the original vector as input and the result overwritten in place; buffer length (n - 1)·.\|incx\|+1 |
| incx | Input | The step size between consecutive elements in x cannot be 0. |

Note:`n`,`lda` As a underlying C API parameter, the cann_bench python API (proto schema) is not exposed separately—n is implied by the lengths of A.shape and [0], and lda is implied by A.shape and [1]. The attrs key name for cases.yaml /csv corresponds only to the proto-defined uplo/trans/diag/incx (contributing.md § 4.2).

## 4. Constraints description (from ops-blas README)

- n ≥ 0 (Ctrmv: n ∈ [1, 8192])
- incx ≠ 0 (Ctrmv: incx > 0)
- lda ≥ n (Ctrmv: lda > 0)
- Illegal parameters return ACLBLAS_STATUS_INVALID_VALUE

## 5. Implementation reference points (arch22 / DAV_2201 actual source code behavior)

The following points are taken from the host/kernel source code for implementation and evaluation: `ops-blas/blas/trmv/arch22/` A is stored in column-major order.

- **A is the column major order**: Kernel OP_N based on `gm_A + row + k*lda`, OP_T is used `gm_A + k + row*lda` (Note that this is different from Trsv's row-major order).`strmv_kernel.cpp`Note that the row major order is different from that of Trsv)
- **incx is directly accessed by the kernel device side.** (`gm_X + M0*incx*k_idx`), different from Trsv's host-side gather/scatter
- **strmv (FP32)**: Panel tiling (M0 blocks), diagonal blocks processed according to uplo mask (`mask_invalid`) to handle diag semantics
- **Block-based parallel processing**: MTE2 loading (A block + x vector) → Vector matrix-vector multiplication (`matrix_vector_muls_notrans`) → Write back, double buffering
- Each element is output independently, supports multi-core parallelism, no diagonal serial bottleneck like Trsv

## 6. Evaluation notes should be consistent with the example design description

- **In-place overwrite semantics**: Results are only written to positions accessed by incx steps, other positions in the x buffer remain unchanged. Both golden output and kernel output must adhere to this semantics
- **Column-major interpretation**: Both golden and kernel outputs follow `A_bl(i,j) = buf[i + j*lda]` Interpretation A; for torch's column-major [n, lda] tensor T `A_bl = T.t()[:n,:n]`. Review and implementation should not follow Trsv's column-major convention
- **Value domain design**: Trmv has no division, each element is independently output, no Trsv's exponential amplification problem, value range coverage is more natural. Large n cases use a full positive value domain (A∈ [1,10], x∈ [0.5,1.5]) to eliminate accumulation and cancellation. The relative error of fp32 accuracy measurement compared to 0 (threshold 0.005); UNIT cases have diagonal freedom
- **Explanation of coverage gaps in complex64 (aclblasCtrmv)**The current stack (CANN, 9.0.0, torch_npu) does not contain an executable complex matrix-vector multiplication reference path for NPU (basic operators such as mm/tril are missing; for linalg.solve, complex numbers are backed by the host). Therefore, all benchmark cases currently use float32. The proto still declares the capability of complex64, and the assessment of complex path functionality will be added after the implementation is available.
- **Baseline specifications**: torch's matmul operation without triangular awareness, where e2e serves as the reference baseline for the full matrix. GEMV serves as the reference baseline for torch.matmul. This operation involves approximately 2 × triangular memory access/calculation. It falls under the limitations of the torch API. Evaluation can be considered based on 2 × criteria. All 20 test cases are based on TTK, e2e, and real-machine measurements (20/20/PASS). t_hw is calculated using the hap-ascend-910b2-v2 skill's roofline method (only triangular consumption bytes are counted). All hbm_read bottlenecks are also considered.
- **precision_thresholds**float32 = 0.005, complex64 = 0.01 (Refer to the relaxed threshold convention for division operators)
