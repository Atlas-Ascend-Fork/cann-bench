# Spmv Operator API

## 1. Operator Overview

SpMV (Sparse Matrix - Dense Vector Multiplication) calculates the multiplication of a sparse matrix A in CSR format with a dense vector x, and `y_out = alpha * op(A) * x + beta * y` Combined with the input vector y (when beta = 0, it is a pure SpMV; the transpose mode when alpha = beta = 1 is equivalent to Aᵀx). Corresponding to the ops-sparse repository. `sparse/spmv/arch22` Implemented `aclsparseSpMV` API (refer to cuSPARSE) `cusparseSpMV` Semantically, it supports both non-transpose and transpose modes.

**Main Use Cases**:
- Core sparse linear algebra kernels: Iterative solvers (such as conjugate gradient method, GMRES, etc.) perform matrix-vector multiplication and eigenvalue calculations at each iteration (Lanczos/Arnoldi method).
- Graph neural networks and graph computing: Multiplication of sparse adjacency matrices with node features (weighted aggregation in a message-passing manner).
- Recommendation systems and scientific computing: Sparse projections, gradients of sparse regularization terms, PageRank power iteration.

**Operator Characteristics**:
- Difficulty level: L3 (Contraction)
- Input is a CSR three-array `(csr_row_ptr, csr_col_ind, csr_val)` For dense vectors x and y, the output is a dense vector of the same shape as y.
- Non-transpose: x [N], y [M]; Transpose: x [M], y [N]; csr_row_ptr, [M+1], csr_col_ind/csr_val, [nnzA].
- Variable-length row decomposition + cross-core reduction (transpose mode via AtomicAdd scattering accumulation). Uneven row distribution and extreme sparsity/high density are key dimensions for performance evaluation.

## 2. Operator Definition

### Formula

$$
y\_out = \alpha \cdot op(A) \cdot x + \beta \cdot y
$$

Where A is an M×N CSR sparse matrix, op(A) represents A (non-transpose) or Aᵀ (transpose). Element-wise form:

$$
\text{Without transpose: } y\_out_i = \alpha \sum_{j \in row(i)} A_{ij} x_j + \beta y_i, \qquad
\text{With transpose: } y\_out_j = \alpha \sum_{i: A_{ij} \neq 0} A_{ij} x_i + \beta y_j
$$

The CSR format is represented by three arrays:`csr_row_ptr[i]`(Offset of the first non-zero element in the i-th row in the value array, length M+1, monotonically increasing, with the last element being nnzA),`csr_col_ind`(Column index of non-zero elements, strictly ascending order within the row and unique),`csr_val`(Value of non-zero elements).

## 3. API Specification

### Prototype

```python
cann_bench.spmv(csr_row_ptr, csr_col_ind, csr_val, x, y, alpha=1.0, beta=0.0, transpose=False) -> Tensor y_out
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| csr_row_ptr | Tensor | Required | CSR row offset array, int32, shape [M+1], monotonically non-decreasing, csr_row_ptr[M] = nnzA |
| csr_col_ind | Tensor | Required | CSR column index array, int32, shape [nnzA], strictly ascending order within the row and unique, value [0, N-1]. |
| csr_val | Tensor | Required | CSR non-zero element values, float16/float32/bfloat16, shape [nnzA], consistent with the dtype of x. |
| x | Tensor | Required | Input dense vector, non-transpose [N], transpose [M], consistent with the dtype of csr_val. |
| y | Tensor | Required | Input dense vector (subvector of beta*y), non-transpose [M], transpose [N]. |
| alpha | float | 1.0 | Scalar coefficients, multiplied with op(A)*x. |
| beta | float | 0.0 | Scalar coefficients, multiplied with input y. |
| transpose | bool | false | true = op(A) = Aᵀ (transpose mode), false = op(A) = A |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y_out | Same as y | Same as input y | Result vector; FP16 / BF16 input values are accumulated in FP32 format and written back to y dtype |

### Data Types

| Input dtype (csr_val / x) | Output dtype (y / y_out) |
|---------------------------|------------------------|
| float32 | float32 |
| float16 | float16 or float32 |
| bfloat16 | bfloat16 or float32 |

> csr_row_ptr / csr_col_ind always equals int32. Must be consistent `proto.yaml` The dtype list for inputs/outputs is exactly the same.

### Constraints

- The structure of CSR must be well-defined: csr_row_ptr must be monotonically non-decreasing, and csr_row_ptr[M] must equal nnzA; the column indices within the row must be strictly ascending and unique, with the value being [0, N-1] (canonical CSR, this evaluation is guaranteed by golden standards). `get_input` The caller of aclsparseSpMV must meet the corresponding guarantee items.
- Dimension matching: Non-transpose x length ≥ N, y length ≥ M; Transpose x length ≥ M, y length ≥ N; nnzA ≤ M*N
- Corresponding to `aclsparseSpMV` Fixed API constraints: The format only supports CSR, and the index type only supports `ACL_SPARSE_INDEX_32I`idxBase only supports b/c, and only supports a compact row-major layout (with ld=cols; does not support column-major or padded ld). `ACL_SPARSE_INDEX_BASE_ZERO`Only supported by alg `ACL_SPARSE_SPMV_ALG_DEFAULT`
- Accumulation accuracy: computeType is fixed. `ACL_FLOAT`—— After input FP16 / BF16 is cast to FP32, multiplication is performed. ReduceSum has fixed float precision. Alpha/beta is involved in the calculation using FP32, and the result is written back to y dtype (original API's int32 for precise integer calculations) `computeType=ACL_INT32` Not covered by this task)
- When nnzA = 0 (empty matrix), y_out = beta * y
- The maximum number of non-zero elements per row is limited by the capacity of kernel UB (approximately tens of thousands for float calculations). Case design avoids this limitation`maxTileLength ≈ (UB_SIZE - 4KB) / 20B`The calculation of float values is approximately in the tens of thousands of 1), and the use case design has taken this into account.
- Differences from similar operators:`torch.mv` Requires dense matrices (O(M*N) memory access); SpMV has only read-only non-zero elements (O(nnzA) memory access + gather/scatter). However, it needs to handle variable-length row decomposition and scatter accumulation in transpose mode. Compared to SpMM (matrix-matrix), there is no second dense matrix dimension; compared to SpVV (vector-vector dot product), SpVV is a single-row calculation unit derived from SpMV row decomposition

## 4. Standard Golden Code

```python
import torch

"""
PyTorch golden reference implementation of Spmv.

Rare Matrix - Weightness Vector Multiplication (SpMV, Sparse Matrix - Dense Victor Multiplication, CSR format)
Formula: y_out = alpha * op(A) * x + beta * y
      Non-transfer op(A)=A: y_out[i] = alpha * sum_ {j in row(i)} A[i,j] * x[j] + beta * y[i]
      == sync, corrected by elderman == y_out[j] = alpha * sum_ {i: A[i,j]!= 0 } A[i,j] * x[i] + beta * y[j]

The output dtype corresponds to the input y (FP16/ BF16 entered at computeType = ACL_FLOAT multiplied by FP32).
"""


def _expand_rows(row_ptr: torch.Tensor, nnz: int) -> torch.Tensor:
    """Ask for a line number for each non-zero dollar (by CSR linear position 0.nz-1).

    row_ptr[1:] is the end of each line, and the non-zero k k belongs to the r line and only as row_ptr[r] < = k < row_ptr[r+1],
    r = #ends < = k} = received (ends, k, right = True). Empty lines (ends equal) are automatically skipped.
    """
    return torch.searchsorted(row_ptr[1:].contiguous(), torch.arange(nnz), right=True)


def spmv(
    csr_row_ptr: torch.Tensor,
    csr_col_ind: torch.Tensor,
    csr_val: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 0.0,
    transpose: bool = False,
) -> torch.Tensor:
    """SpMV synonym (bench, b) - faithful replicating hardware

    aclsparseSpMV It's... computeType Fixed ACL_FLOAT ： FP32 Enter Direct FP32 (b) Multiply; FP16 / BF16
    Enter the first Cast to FP32 and then multiplication, ReduceSum fixed float precision, alpha/beta participated in the calculation with FP32,
    The result returns the dtype of y. This function raises csr_val/ x/y to FP32 and does FP32 times the cum of index_add
    FP32 'cumulator corresponding to ReduceSum / AtomicAdd 's FP32 core, and finallycast back to y.dtype, and hardware
    The accuracy of the path is agreed; input.to (float32) for FP32 is a constant equivalent transformation.

    Formula: y_out = alpha * op(A) * x + beta * y

    Args:
        csr_row_ptr: CSR line offset array, int32, Shape [M+1], uncooperative
        csr_col_ind: Index array for CSR columns, int32, Shape [nnzA], strictly ascending and unique in line
        csr_val: CSR Non-zero value, float16 / float32 / bfloat16 ，shape [nnzA]
        x: Enter a dense vector, float16/ float32/ bfloat16 (non-transfer [N], transposed [M])
        y: Enter a dense vector, float16/ float32/ bfloat16 (non-transfer [M], transposed [N])
        alpha: Scalar coefficients, multiplied with op(A)*x.
        beta: Scalar coefficients, multiplied with input y.
        transpose: false=op(A)=A，true=op(A)=Aᵀ

    Returns:
        Results vector y_out, dtype corresponds to y, Shape is the same as y
    """
    row_ptr = csr_row_ptr.to(torch.int64)
    col_idx = csr_col_ind.to(torch.int64)
    vals = csr_val.to(torch.float32)
    nnz = int(csr_val.shape[0])
    acc = torch.zeros(int(y.shape[0]), dtype=torch.float32)
    if transpose:
        # Gather x by row number, accumulate by column number: y_out[j] += A[i,j] * x[i]
        prod = vals * x.to(torch.float32)[_expand_rows(row_ptr, nnz)]
        acc.index_add_(0, col_idx, prod)
    else:
        # Gather x by column number, accumulate by row number: y_out[i] += A[i,j] * x[j]
        prod = vals * x.to(torch.float32)[col_idx]
        acc.index_add_(0, _expand_rows(row_ptr, nnz), prod)
    out = alpha * acc + beta * y.to(torch.float32)
    return out.to(y.dtype)


def spmv_oracle(
    csr_row_ptr: torch.Tensor,
    csr_col_ind: torch.Tensor,
    csr_val: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 0.0,
    transpose: bool = False,
) -> torch.Tensor:
    """Oracle: SpMV mathematical real value (g). dtype-agnostic - uncodified. float(=float32),
    fp64 will be extracted into fp32, and the whole gather/mul/ index_add will follow the input accuracy; in
    golden_precision = fp64_cpu It's real. fp64 oracle。

    .to (torch.float32) for plain `spmv ' is the syntax of hardware (computeType = ACL_FLOAT: FP16 / BF16)
    Operating with a number of litres of FP32, FP32 add and write back y dtype) is itself a standard synametric reference (b) —evaluator
    Bench path (`get_bench_function (rel_path) or golden_func `) is missing _bench
    plain gold is correct, so the calculation defaults that the plain gold is also bench and only adds oracle. The only pathology is
    .to (float32) also seals fp64 oracle into fp32, resulting in |b-oracle|=0, small area/screen
    Branch by mistake; correction of oracle as real fp64 adds FP32 of plain-golden bench to each other (positive and negative)
    The offset, line and close to 0 has a non-zero error against fp64 and the strict branch is relaxed by |b-g.

    Formula: y_out = alpha * op(A) * x + beta * y

    Args:
        csr_row_ptr: CSR line offset array, int32, Shape [M+1], uncooperative
        csr_col_ind: Index array for CSR columns, int32, Shape [nnzA], strictly ascending and unique in line
        csr_val: CSR Non-zero value, float16 / float32 / bfloat16 ，shape [nnzA]
        x: Enter a dense vector, float16/ float32/ bfloat16 (non-transfer [N], transposed [M])
        y: Enter a dense vector, float16/ float32/ bfloat16 (non-transfer [M], transposed [N])
        alpha: Scalar coefficients, multiplied with op(A)*x.
        beta: Scalar coefficients, multiplied with input y.
        transpose: false=op(A)=A，true=op(A)=Aᵀ

    Returns:
        Result vector (fp64_cpu down to fp64) with the same result vector as y
    """
    row_ptr = csr_row_ptr.to(torch.int64)
    col_idx = csr_col_ind.to(torch.int64)
    nnz = int(csr_val.shape[0])
    acc = torch.zeros(int(y.shape[0]), dtype=csr_val.dtype)
    if transpose:
        prod = csr_val * x[_expand_rows(row_ptr, nnz)]
        acc.index_add_(0, col_idx, prod)
    else:
        prod = csr_val * x[col_idx]
        acc.index_add_(0, _expand_rows(row_ptr, nnz), prod)
    return alpha * acc + beta * y


def get_input(
    csr_row_ptr: torch.Tensor,
    csr_col_ind: torch.Tensor,
    csr_val: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    transpose: bool = False,
    **kwargs,
) -> list:
    """Rebuilds the CSR structure (row_ptr is undefeated, the inline column index is strictly up and unique) so that SpMV is well defined.

    cases.yaml can only be expressed as an index in a single compartment value_range, and the General Generator is selected independently by the Landsint -
    row_ptr is unorthodox, col_ind lines repeat/discretion almost inevitably. And CSR is a good definition requirement
    row_ptr single-telephone and csr_row_ptr[M] = nnzA, and the only strict index upgrade in the row (canonical CSR)
    kernel's line break/diverse is dependent on this structure) and no real single account can reproduce behaviour under a disorderly structure.

    Strategy (maintain nnzA, M, N in line with the used declaration, csr_val/ x/ y as it is):
    1. nnzA Non-zero-dollar fixed seeds drop at random in M-line (multiple distribution, allowing empty lines)
       Cumsum gets row_ptr - a random, close-to-real, thin matrix of lines;
    2. Index in rows: Sample per non-zero dollar u∈[0, 1], Quantified by u in rows to [0, N-maxc)
       (maxc = maxc) with a line inline — a quantitative numeric line not to fall, and a strictly incremental thallium will be strictly applied
       Incremental, falling within [0, N-1], with no repetition in rows, and almost even distribution;
    3. Fixed seed guarantees the replicability of the eval operation (the structure remains unchanged when the precision is replaced with a new value).

    kernel_eval to call this function as a keyword and to return value (signed by gold)
    Tensor Order) replaces gold with candidate input, so it is more equitable.

    Returns:
        [csr_row_ptr, csr_col_ind, csr_val, x, y], in the same order as the spmv signed Tensor parameter.
    """
    nnz = int(csr_val.shape[0])
    if transpose:
        m_rows, n_cols = int(x.shape[0]), int(y.shape[0])
    else:
        m_rows, n_cols = int(y.shape[0]), int(x.shape[0])
    g = torch.Generator().manual_seed(0)  # Fixed seeds: Must be reproducible across evaluations
    if nnz == 0:
        row_ptr = torch.zeros(m_rows + 1, dtype=torch.int32)
        col_ind = torch.empty(0, dtype=torch.int32)
        return [row_ptr, col_ind, csr_val, x, y]

    # Row distribution of 1: nnzA non-zero elements are evenly distributed across M rows (polynomial distribution, empty lines allowed)
    row_ids = torch.randint(0, m_rows, (nnz,), generator=g)
    counts = torch.bincount(row_ids, minlength=m_rows)
    maxc = int(counts.max())
    assert maxc <= n_cols, (
        f"The maximum row length {maxc} exceeds the column count {n_cols}, so unique column indices within a row are impossible. "
        "Adjust M, N, or nnzA so that nnzA/M is significantly smaller than N.")

    # Strictly ascending unique column indices within each row of 2: Quantized after stable sorting by (row, u) pair + row-wise rank
    u = torch.rand(nnz, generator=g)
    order = torch.argsort(u, stable=True)              # Secondary keys u are sorted in ascending order
    order = order[torch.argsort(row_ids[order], stable=True)]  # Primary key row numbers are stably sorted
    u_o, rows_o = u[order], row_ids[order]
    starts = counts.cumsum(0) - counts                 # Starting position of each row (exclusive prefix sum)
    rank = torch.arange(nnz) - starts[rows_o]          # Row-wise rank 0.. c_r - 1
    col_ind = ((u_o * (n_cols - maxc)).to(torch.int64) + rank).to(torch.int32)

    # 3) row_ptr = [0, cumsum(counts)], monotonically non-decreasing, last element = nnzA
    row_ptr = torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)]).to(torch.int32)
    return [row_ptr, col_ind, csr_val, x, y]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

M, N, nnzA = 1024, 2048, 65536
# Structure of CSR: row_ptr is monotonically non-decreasing and the last element is nnzA, column indices within each row are strictly ascending unique (canonical CSR)
csr_row_ptr = torch.zeros(M + 1, dtype=torch.int32)
csr_col_ind = torch.randint(0, N, (nnzA,), dtype=torch.int32).sort().values
csr_row_ptr[1:] = torch.linspace(0, nnzA, M + 1).to(torch.int32)  # Illustration: Actually needs to be split by row
csr_val = torch.randn(nnzA, dtype=torch.float32)
x = torch.randn(N, dtype=torch.float32)
y = torch.randn(M, dtype=torch.float32)

y_out = cann_bench.spmv(csr_row_ptr, csr_col_ind, csr_val, x, y,
                        alpha=1.0, beta=0.0, transpose=False)
# y_out: shape matches [M], dtype same as y
# Equivalent dense operation: A = Sparseification(csr_row_ptr, csr_col_ind, csr_val); y_out = A @ x
```

### Key implementation points (refer to ops-sparse arch22 kernel)

- Type-independent compilation: 7 dtype combinations (fp32/fp16/bf16 × fp32 output, int32) instantiate template kernels separately`trans` Scalar control for non-transpose/transpose distribution
- Row parallel strategy: Each AI Core processes several entire rows, workload is evenly distributed among cores; transpose mode results are written atomically to avoid core contention
- CopyIn → Compute → CopyOut three-level pipeline, inner product accumulations are reused through UB buffering; mixed precision is completed through vector casting, ReduceSum has fixed float precision
- Host-side D2H reads row_ptr for maximum row length calculation, checks UB capacity (returns for exceeding limit) `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`)
