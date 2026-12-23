# Spmm Operator API

## 1. Operator Overview

SpMM (Sparse Matrix - Dense Matrix Multiplication) calculates the multiplication of a sparse matrix A in CSR format with a dense matrix op(B), and `c_out = alpha * op(A) * op(B) + beta * c` Combined with the input matrix c (when beta = 0, it becomes pure SpMM);`op(A)=Aᵀ`,`op(B)=Bᵀ` The combination of sparse versions `torch.nn.Linear` The core operation). Corresponding to the ops-sparse repository `sparse/spmm/` Implemented `aclsparseSpMM` API (refer to cuSPARSE) `cusparseSpMM` Semantically, it adopts a three-stage call sequence: GetBufferSize → Preprocess (row reordering + binning) → SpMM, which is supported. `op(A)` and `op(B)` It involves non-transpose/transpose combination.

**Main Use Cases**:
- Gradient aggregation corresponds to GCN = true. `Â·X` Message passing core operator); in backpropagation, `Aᵀ·dY` Gradient aggregation corresponds to transpose_a = true.
- Input is a three-dimensional array of CSR; output is a dense matrix of the same shape as c.`X·Wᵀ`(When transpose_b = true)
- Recommendation system and scientific computing: Sparse coefficient matrices and multi-column right-hand terms (iterative solver batch residuals, sparse attention score aggregation)

**Operator Characteristics**:
- Difficulty level: L3 (Contraction)
- Input is a CSR three-array `(csr_row_ptr, csr_col_ind, csr_val)` Output is a dense matrix of the same shape as c, with respect to dense matrices b and c
- A is always stored as an M×K CSR description (irrelevant to transpose_a); c is a [P, N], P=M (transpose_a = false) or K (true); b is taken as [op(A) number of columns, N] or [N, op(A) number of columns] according to transpose_a/transpose_b
- Variable-length row decomposition × multi-column inner products (N-dimensional vectorization). Row rearrangement/binning load balancing and row distribution imbalance are key dimensions for performance evaluation; fp16 must maintain the FP32 accumulator; in transpose_a mode, scattered accumulation (column numbers are output row numbers) leads to atomic write competition.

## 2. Operator Definition

### Formula

$$
c\_out = \alpha \cdot op(A) \cdot op(B) + \beta \cdot c, \quad
op(A) = \begin{cases} A & \text{transpose\_a=false} \\ A^\mathsf{T} & \text{true} \end{cases}, \quad
op(B) = \begin{cases} B & \text{transpose\_b=false} \\ B^\mathsf{T} & \text{true} \end{cases}
$$

Here, A is a stored M×K CSR sparse matrix, represented element by element (non-zero elements denoted as `(i, c_p, v_p)`That is, stores the row i, column c_p, value v_p)

$$
\text{op(A)=A:} \quad c\_out_{i,j} \mathrel{+}= \alpha \, v_p \cdot op(B)_{c_p,j}, \qquad
\text{op(A)=A}^\mathsf{T}\text{:} \quad c\_out_{c_p,j} \mathrel{+}= \alpha \, v_p \cdot op(B)_{i,j}
$$

Dimension matching: For op(A), the number of rows P = M (transpose_a = false) or K (true), and the number of columns D = K or M. For op(B), it always equals D×N (when transpose_b = false, b stores [D, N]; when true, b stores [N, D]). For c/c_out, it always equals P×N.

The CSR format is represented by three arrays:`csr_row_ptr`(Row offset, length M+ 1, monotonically non-decreasing with the last element being nnzA),`csr_col_ind`(Non-zero element column index, strictly ascending and unique within a row, value [0, K-1], based on the stored M×K),`csr_val`(Non-zero element value). The b/c has a fixed row-major compact layout (`ACL_SPARSE_ORDER_ROW` and ld = cols).

## 3. API Specification

### Prototype

```python
cann_bench.spmm(csr_row_ptr, csr_col_ind, csr_val, b, c, alpha=1.0, beta=0.0, transpose_a=False, transpose_b=False) -> Tensor c_out
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| csr_row_ptr | Tensor | Required | CSR row offset array, int32, shape [M+1], monotonically non-decreasing, csr_row_ptr[M] = nnzA |
| csr_col_ind | Tensor | Required | CSR column index array, int32, shape [nnzA], strictly ascending and unique within a row, value [0, K-1] (based on the stored M×K) |
| csr_val | Tensor | Required | CSR non-zero element value, float16 / float32, shape [nnzA], consistent with the dtype of b/c |
| b | Tensor | Required | Input dense matrix (row-major compact layout), transpose_b = false then [D, N], true then [N, D], D=op(A) number of columns |
| c | Tensor | Required | Input dense matrix (beta*c multiplicand matrix), shape [P, N], P=op(A) number of rows |
| alpha | float | 1.0 | Scalar coefficient, multiplied by op(A)*op(B) |
| beta | float | 0.0 | Scalar coefficient, multiplied by input c |
| transpose_a | bool | false | false=op(A)=A (M×K), true=op(A)=Aᵀ (A still stored as M×K CSR, logical transpose as K×M) |
| transpose_b | bool | false | false=op(B)=B (b stored as [D, N]), true=op(B)=Bᵀ (b stored as [N, D]) |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| c_out | [P, N], same as c | Same as input c | Result matrix; FP16 input is accumulated in FP32 and written back to c dtype |

### Data Types

| Input dtype (csr_val / b / c) | Output dtype |
|-------------------------------|-----------|
| float32 | float32 |
| float16 | float16 (accumulated in FP32) |

> csr_row_ptr / csr_col_ind always equals int32. Must be consistent `proto.yaml` The dtype list for inputs/outputs is exactly the same.

### Constraints

- The structure of CSR must be well-defined: csr_row_ptr must be monotonically non-decreasing, and csr_row_ptr[M] must equal nnzA; the column indices within the row must be strictly ascending and unique, with the value being [0, K-1] (canonical CSR, this evaluation is guaranteed by golden standards). `get_input` The caller of aclsparseSpMM must meet the corresponding guarantee items.
- Dimension matching: op(A).cols == op(B).rows (D), op(A).rows == c.rows (P), op(B).cols == c.cols (N); nnzA <= M*K (based on the stored M×K).
- Corresponding to `aclsparseSpMM` Fixed API constraints: The format only supports CSR, and the index type only supports `ACL_SPARSE_INDEX_32I`idxBase only supports b/c, and only supports a compact row-major layout (with ld=cols; does not support column-major or padded ld). `ACL_SPARSE_INDEX_BASE_ZERO`,b/c only supports row-major compact layout`ACL_SPARSE_ORDER_ROW` with ld=cols; does not support column-major or padded ld).
- opA/opB support. `NON_TRANSPOSE` and `TRANSPOSE`(Conjugate transpose is not supported); this task is modeled according to the operator's mathematical contract, without considering temporary support differences between different implementations.
- Accumulation accuracy: computeType is fixed. `ACL_FLOAT`—— In FP16, input casting to FP32 followed by multiplication. ReduceSum has fixed float precision. Alpha/beta are used in FP32 for calculations, and the result is written back to the dtype of c (the original int8 → int32 exact integer path is not covered by this task). `computeType=ACL_INT32` Not covered by this task)
- When nnzA = 0 (empty matrix), c_out = beta * c; when beta = 0, the hardware skips reading c (fast path).
- Differences from similar operators:`torch.mm` It is required to have dense A (O(M*K*N) computational cost); SpMM only traverses non-zero elements (O(nnzA *N)), while when nnzA << M*K, the computational cost is significantly reduced. However, it needs to handle variable-length row decomposition, non-contiguous memory access during op(B) transpose, scattered accumulation during op(A) transpose, and cross-core reduction. Compared to SpMV, SpMV has a single column vector (N= 1), while SpMM extends this to N-column dense matrices and can share the traversal with CSR.

## 4. Standard Golden Code

```python
import torch

"""
PyTorch golden reference implementation of Spmm.

Rare Matrix - Weight Matrix Multiplication (SpMM, Sparse Matrix - Dense Matrix Multiplication, CSR format)
Formula: c_out = alpha * op(A) * op(B) + beta * c
      Note that A is stored as MXK CSR, op(A) line P = M (transpose_a = false) or K (true),
      op(A) column D = K (transpose_a = false) or M (true):
      c_out[r,j] = alpha * sum_ {p in op(A) line}op(A) [r,x_p] * op(B) [x_p,j] + beta * c[r,j]
      Op(A)=A: Non-zero (i), c_p, v_p Contribution v_p * op(B) [c_p, j] Present. c_out[i, j]
      Op(A) = AT: Non-zero (i), c_p, v_p Contribution v_p * op(B) [i, j] Present. c_out[c_p, j]
      op(B)=B（ transpose_b = false, b storage [D, N] ）: op(B) [x, j] = b[x, j]
      op(B) =BT (transpose_b = true,b store [N, D]): op(B)[x, j] = b[j, x]

The output dtype corresponds to the input c (FP16 input press computeType = ACL_FLOAT to be written back by FP32 times added).
"""


def _expand_rows(row_ptr: torch.Tensor, nnz: int) -> torch.Tensor:
    """Ask for a storage line number for each non-zero dollar (by CSR linear position 0..nz-1).

    row_ptr[1:] is the end of each line, and the non-zero k k belongs to the r line and only as row_ptr[r] < = k < row_ptr[r+1],
    r = #ends < = k} = received (ends, k, right = True). Empty lines (ends equal) are automatically skipped.
    """
    return torch.searchsorted(row_ptr[1:].contiguous(), torch.arange(nnz), right=True)


def spmm(
    csr_row_ptr: torch.Tensor,
    csr_col_ind: torch.Tensor,
    csr_val: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 0.0,
    transpose_a: bool = False,
    transpose_b: bool = False,
) -> torch.Tensor:
    """SpMM synonym (bench, b) - faithful replicating hardware

    aclsparseSpMM It's... computeType Fixed ACL_FLOAT ： FP32 Enter Direct FP32 (b) Multiply; FP16 Enter
    First Cast to FP32 and then multiplication, ReduceSum fixes fload accuracy, alpha/beta participates in FP32,
    The result returns the dtype of c. This function raises csr_val/ b/c to FP32 and does FP32 times the cum of index_add
    FP32 'cumulator corresponding to ReduceSum / AtomicAdd 's FP32 core, and finallycast back to c.dtype, and hardware
    The accuracy of the path is agreed; input.to (float32) for FP32 is a constant equivalent transformation.

    Formula: c_out = alpha * op(A) * op(B) + beta * c

    Args:
        csr_row_ptr: CSR Line Offsets, int32, Shape [M+1], single tones (based on stored MXK)
        csr_col_ind: CSR column index array, int32, shape [nnzA], strictly ascending order within the row and unique, value [0, K-1].
        csr_val: CSR Non-zero value, float16 / float32 ，shape [nnzA]
        b: Enter a dense matrix (clip-down layout of the main line), float16/ float32;
           transpose_b = false [D, N], transpose_b = true [N, D], D=op(A) column
        c: Enter a dense matrix, float16 / float32 ，shape [P, N],P=op(A) rows
        alpha: Scalar coefficient, multiplied by op(A)*op(B)
        beta: Scalar coefficient, multiplied by input c
        transpose_a: false=op(A)=A, tru=op(A)=AT (A is still stored in MxK CSR)
        transpose_b: false=op(B)=B，true=op(B)=Bᵀ

    Returns:
        Results matrix c_out,dtype and c,shape [P, N]
    """
    row_ptr = csr_row_ptr.to(torch.int64)
    col_idx = csr_col_ind.to(torch.int64)
    vals = csr_val.to(torch.float32)
    bf = b.to(torch.float32)
    nnz = int(csr_val.shape[0])
    row_ids = _expand_rows(row_ptr, nnz)   # Storage row numbers for each non-zero element
    # Logical view of op(B) [x, j]: Non-transpose takes b itself, [D, N]; Transpose takes the transpose of b
    gb = bf if not transpose_b else bf.t()
    # op(A)=A: Takes the row of op(B) by column number, accumulates by storage row number; op(A)=Aᵀ: Takes the row of op(B) by storage row number, accumulates by column number
    if transpose_a:
        prod = vals[:, None] * gb[row_ids]     # [nnz, N]，[p, j] = op(B)[i_p, j]
        acc = torch.zeros(int(c.shape[0]), int(c.shape[1]), dtype=torch.float32)
        acc.index_add_(0, col_idx, prod)       # Contribution to c_out[c_p, j]
    else:
        prod = vals[:, None] * gb[col_idx]     # [nnz, N]，[p, j] = op(B)[c_p, j]
        acc = torch.zeros(int(c.shape[0]), int(c.shape[1]), dtype=torch.float32)
        acc.index_add_(0, row_ids, prod)       # Contribution to c_out[i_p, j]
    out = alpha * acc + beta * c.to(torch.float32)
    return out.to(c.dtype)


def spmm_oracle(
    csr_row_ptr: torch.Tensor,
    csr_col_ind: torch.Tensor,
    csr_val: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 0.0,
    transpose_a: bool = False,
    transpose_b: bool = False,
) -> torch.Tensor:
    """Oracle: SpMM mathematical real value (g). dtype-agnostic - uncodified. float(=float32),
    fp64 will be extracted into fp32, and the whole gather/mul/ index_add will follow the input accuracy; in
    golden_precision = fp64_cpu It's real. fp64 oracle。

    .to (torch.float32) for plain 's `spmm ' is the syntax of hardware (computeType = ACL_FLOAT: FP16)
    Operating with FP32, FP32 add and write back c dtype) is itself a standard synametric reference (b) --evaluator
    .............. get_bench_function (rel_path) or golden_func `) Back off when missing _bench
    plain gold is right, so the math defaults that the plain gold is also bench and only adds oracle.
    .to (float32) also seals fp64 oracle into fp32, resulting in |b-oracle|=0, small area/ disassembly
    Strict branch by-kill; fix oracle to real fp64, plain-golden bench FP32 added to each other
    (positive and negative offsets, lines and proximity) 0) Relative fp64 There's a non-zero error, strict branch press |b-g| to relax.

    Formula: c_out = alpha * op(A) * op(B) + beta * c

    Args:
        csr_row_ptr: CSR Line Offsets, int32, Shape [M+1], single tones (based on stored MXK)
        csr_col_ind: CSR column index array, int32, shape [nnzA], strictly ascending order within the row and unique, value [0, K-1].
        csr_val: CSR Non-zero value, float16 / float32 ，shape [nnzA]
        b: Enter a dense matrix (clip-down layout of the main line), float16/ float32;
           transpose_b = false [D, N], transpose_b = true [N, D], D=op(A) column
        c: Enter a dense matrix, float16 / float32 ，shape [P, N],P=op(A) rows
        alpha: Scalar coefficient, multiplied by op(A)*op(B)
        beta: Scalar coefficient, multiplied by input c
        transpose_a: false=op(A)=A, tru=op(A)=AT (A is still stored in MxK CSR)
        transpose_b: false=op(B)=B，true=op(B)=Bᵀ

    Returns:
        Results matrix (following input accuracy, fp64_cpu Down fp64 ），shape [P, N]
    """
    row_ptr = csr_row_ptr.to(torch.int64)
    col_idx = csr_col_ind.to(torch.int64)
    nnz = int(csr_val.shape[0])
    row_ids = _expand_rows(row_ptr, nnz)
    gb = b if not transpose_b else b.t()
    if transpose_a:
        prod = csr_val[:, None] * gb[row_ids]
        acc = torch.zeros(int(c.shape[0]), int(c.shape[1]), dtype=csr_val.dtype)
        acc.index_add_(0, col_idx, prod)
    else:
        prod = csr_val[:, None] * gb[col_idx]
        acc = torch.zeros(int(c.shape[0]), int(c.shape[1]), dtype=csr_val.dtype)
        acc.index_add_(0, row_ids, prod)
    return alpha * acc + beta * c


def get_input(
    csr_row_ptr: torch.Tensor,
    csr_col_ind: torch.Tensor,
    csr_val: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    transpose_a: bool = False,
    transpose_b: bool = False,
    **kwargs,
) -> list:
    """Rebuilds the CSR structure (row_ptr is undefeated, the inline column index is strictly up and unique) so that SpMM is well defined.

    cases.yaml can only be expressed as an index in a single compartment value_range, and the General Generator is selected independently by the Landsint -
    row_ptr is unorthodox, col_ind lines repeat/discretion almost inevitably. And CSR is a good definition requirement
    row_ptr single-telephone and csr_row_ptr[M] = nnzA, and the only strict index upgrade in the row (canonical CSR)
    kernel relies on this structure for line break-down/box pre-processing) and no real single account can reproduce behaviour under a disorderly sequence structure.

    Storage dimension inversion (CSR is always stored as MXK Description A, not related to transpose_a):
    P = c.shape [0] (p(A) rows), D = op(A) column(s) transpose_b = false b.shape [0] ，
    True b.shape [1] ）； transpose_a =False M=P, K=D, True M=D, K=P.

    Strategy (maintain nnzA, M, K in line with the used statement, csr_val/b/c as it is):
    1. nnzA Non-zero-dollar fixed seeds drop at random in M-line (multiple distribution, allowing empty lines)
       Cumsum gets row_ptr - a random, close-to-real, thin matrix of lines;
    2. Index in rows: sample per non-zero dollar u∈[0, 1], quantified in u sorted in rows to [0, K-maxc)
       (maxc = maxc) with a line inline — a quantitative numeric line not to fall, and a strictly incremental thallium will be strictly applied
       Incremental, falling within [0, K-1], with no repetition in rows, and almost even distribution;
    3. Fixed seed guarantees the replicability of the eval operation (the structure remains unchanged when the precision is replaced with a new value).

    kernel_eval to call this function as a keyword and to return value (signed by gold)
    Tensor Order) replaces gold with candidate input, so it is more equitable.

    Returns:
        [csr_row_ptr, csr_col_ind, csr_val, b, c], in the same order as the spmm-signed Tensor parameter.
    """
    nnz = int(csr_val.shape[0])
    p_rows = int(c.shape[0])    # Number of rows for op(A) = number of rows for c
    d_cols = int(b.shape[1]) if transpose_b else int(b.shape[0])  # Number of columns for op(A)
    if transpose_a:
        m_rows, k_cols = d_cols, p_rows   # op(A)=Aᵀ: A is stored as M×K, M=D, K=P
    else:
        m_rows, k_cols = p_rows, d_cols   # op(A)=A：M=P、K=D
    g = torch.Generator().manual_seed(0)  # Fixed seeds: Must be reproducible across evaluations
    if nnz == 0:
        row_ptr = torch.zeros(m_rows + 1, dtype=torch.int32)
        col_ind = torch.empty(0, dtype=torch.int32)
        return [row_ptr, col_ind, csr_val, b, c]

    # Row distribution of 1: nnzA non-zero elements are evenly distributed across M rows (polynomial distribution, empty lines allowed)
    row_ids = torch.randint(0, m_rows, (nnz,), generator=g)
    counts = torch.bincount(row_ids, minlength=m_rows)
    maxc = int(counts.max())
    assert maxc <= k_cols, (
        f"The maximum row length {maxc} exceeds the column count {k_cols} of A, so unique column indices within a row are impossible. "
        "Adjust M, K, or nnzA so that nnzA/M is significantly smaller than K.")

    # Strictly ascending unique column indices within each row of 2: Quantized after stable sorting by (row, u) pair + row-wise rank
    u = torch.rand(nnz, generator=g)
    order = torch.argsort(u, stable=True)              # Secondary keys u are sorted in ascending order
    order = order[torch.argsort(row_ids[order], stable=True)]  # Primary key row numbers are stably sorted
    u_o, rows_o = u[order], row_ids[order]
    starts = counts.cumsum(0) - counts                 # Starting position of each row (exclusive prefix sum)
    rank = torch.arange(nnz) - starts[rows_o]          # Row-wise rank 0.. c_r - 1
    col_ind = ((u_o * (k_cols - maxc)).to(torch.int64) + rank).to(torch.int32)

    # 3) row_ptr = [0, cumsum(counts)], monotonically non-decreasing, last element = nnzA
    row_ptr = torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)]).to(torch.int32)
    return [row_ptr, col_ind, csr_val, b, c]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

M, K, N, nnzA = 1024, 2048, 64, 131072
# Structure of CSR: row_ptr is monotonically non-decreasing and the last element is nnzA, column indices within each row are strictly ascending unique (canonical CSR)
csr_row_ptr = torch.zeros(M + 1, dtype=torch.int32)
csr_col_ind = torch.randint(0, K, (nnzA,), dtype=torch.int32).sort().values
csr_row_ptr[1:] = torch.linspace(0, nnzA, M + 1).to(torch.int32)  # Illustration: Actually needs to be split by row
csr_val = torch.randn(nnzA, dtype=torch.float32)
b = torch.randn(K, N, dtype=torch.float32)   # transpose_b = false: b stores [K, N]
c = torch.randn(M, N, dtype=torch.float32)

c_out = cann_bench.spmm(csr_row_ptr, csr_col_ind, csr_val, b, c,
                        alpha=1.0, beta=0.0, transpose_a=False, transpose_b=False)
# c_out: Shape of [M, N] is the same as c's
# Equivalent dense operation: A = Sparse(csr_row_ptr, csr_col_ind, csr_val); c_out = A @ b
# When transpose_a = True, A is still stored as M×K CSR; c_out = Aᵀ @ op(B), shape [K, N]
```

### Key implementation details (refer to ops-sparse spmm kernel implementation)

- Three-step call: GetBufferSize queries the workspace → Preprocess performs greedy row packing/row rearrangement + binning on CSR (group rows with similar lengths into the same bucket to balance the workload across cores) → SpMM executes the operation.
- Row parallel strategy: Each AI core processes several entire rows, with vectorized inner products performed within each row by dividing into N columns; fp16 is converted to FP32 via Cast on UB, with ReduceSum maintaining float precision
- Transpose mode of op(A): Non-zero elements are scattered and accumulated along columns (c_p outputs row numbers); cross-core atomic writes become more competitive as K increases, which is a major performance consideration in the transpose path
- beta = fast path of 0: Skips reading input c; SpMM is an asynchronous API, callers must synchronize the stream themselves
- Compact row-major addressing: b/c is hardcoded `ld == cols` Row-major layout; non-compact layout is rejected during validation phase
