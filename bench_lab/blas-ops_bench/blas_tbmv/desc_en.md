# Tbmv Operator API

## 1. Operator Overview

Tbmv (Triangular Band Matrix-Vector Multiplication) implementation for triangular operations**Banded layout**Matrix and vector multiplication `y = op(A) * x`This is one of the core routines of BLAS (corresponding to cuBLAS) `tbmv`Compared to dense triangular multiplication (Trmv), A only stores the diagonal within half the bandwidth k, reducing the number of accesses from n² to (k+1)·n. ops-blas provides a single-precision real number API. `aclblasStbmv`(And earlier APIs) `aclblasStbmv_legacy`).

**Main Use Cases**:
- Iterative solvers for banded linear systems (such as tridiagonal/fourth-diagonal difference equations)
- Spline interpolation, scientific and engineering calculations with banded sparse structures

**Operator Characteristics**:
- Difficulty level: L2 (Contraction) – Banded memory access pattern + attribute combination; the output elements are independent of each other, with no serial dependencies
- **The semantics of arch22 are x/y separation of output**(Mathematical expression for README: "y = A * x (arch22, input-output separation); arch35 covers x in-place: x = op(A)*x")
- Only FP32 API (README does not define the complex Tbmv API)

## 2. Operator Definition

### Formula

$$
y = op(A) \cdot x, \quad A \in \mathbb{R}^{n \times n} \text{ is triangular banded with half-bandwidth } k
$$

- `uplo=UPPER`: Only reference the upper diagonal of A's 0..k items;`uplo=LOWER`: Only the 4th line from the right, 0..k, is being cited.
- `trans` Determines op(A):`N` → A;`T` → Aᵀ;`C` → Aᴴ (real number lower bound equivalent to T)
- `diag=UNIT`: The diagonal elements are considered as 1;`diag=NON_UNIT`: The diagonal element is read from A
- `k=0` Degrades to pure diagonal multiplication`k=n-1` Degrades to full triangular Trmv

### Special Cases

| Input | Behavior |
|------|------|
| n ≤ 0 | Empty operation, directly returns success (legacy host verification: n ≤ 0 returns SUCCESS) |
| diag = UNIT | Diagonal elements are fixed at 1 (multiplication factor, storing diagonal values does not affect validity) |
| incx < 0 | x is stored in reverse (BLAS pointer convention), kernel supports positive and negative step sizes through XPhysicalPos |
| k = 0 | Only diagonals participate in calculations |
| Illegal parameters (uplo/trans/diag out of bounds, incx = 0) | Returns ACLBLAS_STATUS_INVALID_VALUE |

## 3. API Specification

### Prototype

```python
cann_bench.tbmv(Tensor A, Tensor x, str uplo, str trans, str diag, int k, int incx) -> Tensor y
```

Underlying C API (from ops-blas README):

```cpp
aclblasStatus_t aclblasStbmv(aclblasHandle_t handle, aclblasFillMode_t uplo,
    aclblasOperation_t trans, aclblasDiagType_t diag, int n, int k,
    const float *A, int lda, float *x, int incx);
// arch22 is implemented as a legacy signature (x/y separation):
aclblasStatus_t aclblasStbmv_legacy(aclblasHandle_t handle, aclblasFillMode uplo,
    aclblasOperation trans, aclblasDiagType diag, const float* a, int64_t lda,
    const float* x, float* y, int64_t n, int64_t k, int64_t incx);
```

### Parameters

| Parameter | Input/Output | Description |
|--------|----------|------|
| uplo | Input | ACLBLAS_UPPER (121) upper triangular; ACLBLAS_LOWER (122) lower triangular |
| trans | Input | ACLBLAS_OP_N(111); ACLBLAS_OP_T(112) Aᵀ; ACLBLAS_OP_C(113) Aᴴ |
| diag | Input | ACLBLAS_NON_UNIT(131); ACLBLAS_UNIT(132) |
| n | Input | The order of matrix A, n ≥ 0 |
| k | Input | Half bandwidth, k ≥ 0 |
| A | Input | lda×n banded packed buffer, column-major banded storage (see below). |
| lda | Input | Main dimension length, lda ≥ k + 1 |
| x | Input | Vector, length (n - 1)·\|incx\|+1, accessed with incx step size |
| y | Output | Result vector (separated output for arch22) |
| incx | Input | Storage increment for x, cannot be 0 |

Note:`n`,`lda` are formal parameters of the underlying C API function. The cann_bench Python API (proto schema) does not expose them separately: n is inferred from A.shape [1] and the length of x; lda is inferred from A.shape [0] (A is a [lda, n] packed band buffer with the opposite layout from the [n, lda] layout of Trsv/Trmv). The cases.yaml /csv attrs keys correspond only to uplo/trans/diag/k/incx declared in the proto (contributing.md section 4.2).

### Belted packaging layout (decoding verification of README call example)

Example: n=4, k=1, lda=2`hA = {4,1, 5,2, 6,3, 7,0}` The corresponding logical matrices A(0, 0) = 4, A(1, 0) = 1, A(1, 1) = 5, A(2, 1) = 2, A(2, 2) = 6, A(3, 2) = 3, A(3, 3) = 7 —— that is **BLAS Standard Column Principal Order Strip Packing**:

- Lower triangular:`A(i,j) = buf[(i-j) + j*lda]`(Packaging the b=i-j row stores the bth lower diagonal line)
- Upper triangular:`A(i,j) = buf[(k+i-j) + j*lda]`(Packaging the k-d row stores the dth upper diagonal line, according to BLAS standard)

## 4. Constraints description (from ops-blas README)

- n ≥ 0 (Legacy host: n ≤ 0 returns success directly)
- k ≥ 0
- lda ≥ k+1
- incx ≠ 0
- Illegal parameters return ACLBLAS_STATUS_INVALID_VALUE

## 5. Implementation reference points (arch22 / DAV_2201 actual source code behavior)

- **x/y separated output**: Implementation of arch22 host `aclblasStbmv_legacy(a, lda, x, y, n, k, incx)`,y is an independent output pointer`stbmv_host.cpp`); The differences between README mathematical expression annotation and arch22 and arch35 (in-place)
- **Belt packaging**: The packed buffer is organized in (k+ 1) diagonal lines. The UNIT semantics are achieved by overwriting the packed diagonal lines with 1 (kernel) `diag == ACLBLAS_UNIT && bandIdx == 0` branch)
- **⚠️ arch22 packaging convention is different from the golden version of this task**: arch22 kernel index `a[bandIdx*lda + col]`(Diagonal major order, lda is the step length between diagonals, official test used) `(k+1)*lda` Buffered and implicit lda ≥ n); this task's golden version is consistent with README "dimension lda×n, lda ≥ k+ 1", and arch35 fallback (`buf[(k+i-j)+j*lda]`), and the official cblas ColMajor golden agree on BLAS column-major band packing. Decode this operator using the golden/BLAS formula; do not copy arch22 indexing, because these layouts are transposes of each other.
- **Multi-core tiling**taskCount = k + 1 (one task per diagonal), useCoreNum = min(taskCount, 8) (when incx == 1); when incx ≠ 1, single-core
- **x-step access**: The kernel supports positive and negative incx with XPhysicalPos; y is accumulated diagonally (sum across diagonals).

## 6. Evaluation notes should be consistent with the example design description

- **x/y separation semantics**: The golden function returns a dense vector of length n, without overwriting x; the incx of y is only for storage layout purposes, and the mathematical result is independent of incx.
- **k coverage design**:k= 0 (pure diagonal), k= 1, medium bandwidth, k=n- 1 (full triangular degeneration) all have usage cases; performance anchor point scanning k/n ratio (n/ 8 and n- 1 extremes)
- **Value domain design**: Bandwise multiplication without division, with independent output of each element, solving the explosion problem without solutions. For large n cases, a positive value domain (A∈ [1,10], x∈ [0.5,1.5]) is used to eliminate cumulative cancellation; UNIT case uses diagonal freedom.
- **Baseline specifications**: torch has no banded matrix-vector operation. The baseline therefore composes operators (the cann-bench convention is to compose some baselines where the torch API is limited): sliding windows (as_strided), elementwise multiplication, and sum reduction. This is mathematically equivalent to banded multiplication, with O((k+1)·n) work and about 3 times the ideal banded memory traffic. Collect the mean synchronized wall-clock time with warmup=5 and repeat=20.
- **t_hw**: Calculated using the roofline method with hap-ascend-910b2-v2 skill. Only the in-band bytes consumed are counted (Σ_{b=0}^{k}(n-b)·4). All cases involve a bottleneck of hbm_read.
- **precision_thresholds**: float32 = 0.005 (Refer to the relaxed threshold convention for division operators).
