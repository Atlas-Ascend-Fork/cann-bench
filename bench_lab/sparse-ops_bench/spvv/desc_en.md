# Spvv Operator API

## 1. Operator Overview

SPVV (Sparse Vector - dense Vector dot Product) calculates the dot product of sparse vector x and dense vector y. Sparse vector x is represented by non-zero element pairs: `(indices, values)` Non-zero element pairs represent:`indices` Corresponding non-zero element values; the result is always a single int32 scalar. Corresponding to ops-sparse repository`values` The corresponding non-zero values; the result is always a single float32 scalar. This corresponds to the ops-sparse repository. `sparse/spvv/arch22` Implemented `aclsparseSpvv` API (refer to cuSPARSE) `cusparseSpvv` Semantics)

**Main Use Cases**:
- Core kernel for sparse linear algebra: SpMV (sparse matrix - dense vector multiplication) calculates dot products after row decomposition, vector inner products in iterative solvers such as conjugate gradient method/double conjugate gradient method
- Sparse retrieval and recommendation: Weight sum of selected items in embedding and dense query vector (gather + reduce)
- Graph and scientific computing: Inner product of sparse coefficients in discretization of sparse graph signals, finite element/finite difference separation

**Operator Characteristics**:
- Difficulty level: L2 (Reduction)
- Inputs are sparse vectors `(indices, values)` Non-zero element pairs and dense vector y, output is a single float32 scalar
- The shape of indices is [nnz], the shape of values is [nnz], the shape of y is [yLen], and the constraint is 0 <= nnz <= yLen; the output shape is [1].
- Cross-core reduction depends on atomic addition (AtomicAdd) or piecewise reduction, and the memory access pattern of gather is determined by the distribution of indices—when extremely sparse, it degenerates to a scalar gather, which is a key dimension in performance evaluation.

## 2. Operator Definition

### Formula

$$
result = \sum_{i=0}^{nnz-1} values[i] \cdot y[indices[i]]
$$

Here, x is a sparse vector consisting of nnz non-zero elements. `(indices[i], values[i])` It represents (the indices are strictly ascending and unique, with a value range of [0, yLen-1]); y is a dense vector of length yLen. An equivalent approach is to first gather nnz elements from y, then multiply them element by element and sum the results. `indices` Gather nnz elements from y, and multiply them with `values` each element before summing the results.

## 3. API Specification

### Prototype

```python
cann_bench.spvv(indices, values, y) -> Tensor result
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| indices | Tensor | Required | The indices of non-zero elements in the sparse vector x, int32, with a shape of [nnz], must be strictly ascending and unique, with values ranging from [0, yLen-1]. |
| values | Tensor | Required | The values of non-zero elements in the sparse vector x, float16 / float32, with a shape of [nnz], must have the same data type as y. |
| y | Tensor | Required | The dense vector, float16 / float32, has a shape of [yLen]. |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| result | [1] | float32 | The dot product scalar result has a data type of float32 (independent of the input data type). |

### Data Types

| The input data type (values / y). | Output dtype |
|--------------------------|-----------|
| float32 | float32 |
| float16 | float32 (cast input to FP32 before multiplication and accumulation). |

> The indices are always int32. It must be `proto.yaml` The dtype list for inputs/outputs is exactly the same.

### Constraints

- The indices must be in strict ascending order and unique. The value range is [0, yLen-1]; nnz <= yLen. Violations will result in undefined results or out-of-bounds reads (corresponding to aclsparseSpvv's caller guarantee item; this evaluation is conducted by golden). `get_input` Fixed interface constraints: op only supports
- Corresponding to `aclsparseSpvv` Fixed API constraints: op only supports `ACL_SPARSE_OP_NON_TRANSPOSE`idxType only supports b/c, and only supports a compact row-major layout (with ld=cols; does not support column-major or padded ld). `ACL_SPARSE_INDEX_32I`idxBase only supports b/c, and only supports a compact row-major layout (with ld=cols; does not support column-major or padded ld). `ACL_SPARSE_INDEX_BASE_ZERO`
- accumulation and output types are fixed to FP32.`computeType = ACL_FLOAT`): FP32 inputs directly, FP32 performs multiplication and accumulation; FP16 first casts to FP32 before multiplication and accumulation (FP32 product), to avoid precision loss in half×half operations.
- When nnz = 0 (empty sparse vector), the result is 0.
- Differences from similar operators:`torch.dot` / `torch.vdot` Both inputs are required to be dense vectors (O(yLen) memory access); SPVV requires only non-zero elements (O(nnz) memory access + gather). When nnz << yLen, the amount of memory required is significantly smaller, but there are preconditions for the orderliness and uniqueness of indices. Compared to SpMV, SPVV is its basic computational unit after being decomposed into rows (or blocks), without a row pointer structure.

## 4. Standard Golden Code

```python
import torch

"""
PyTorch golden reference implementation of Spvv.

Rare-discretion vector - dense vector point volume (SPVV, Sparse vector-dense Victor dot product)
Formula: result = sum_{i=0}^{nnz-1} values[i] * y[indices[i]]

Return a float32 tensor of shape [1], regardless of the input dtype.
"""


def spvv(
    indices: torch.Tensor,
    values: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """SPVV synonym (bench, b) - faithful replicating hardware

    aclsparseSpvv It's... computeType Fixed ACL_FLOAT ： FP32 Enter to do it directly FP32 (b) Multiply;
    FP16 input First Cast to FP32 and then multiplication and cumulation (FP32 product) with output constant to FP32.
    This function raises the values/y to FP32 and makes FP32 multiplied by the cumulation, FP32 output, with two hardware paths
    and the accuracy of the agreement; yes FP32 Enter.to() float32) is a constant transformation.

    Formula: result = sum_{i=0}^{nnz-1} values[i] * y[indices[i]]

    Args:
        indices: A non-zero-dollar index of thin vectors, int32, strictly ascending and only, to value [0, yLen-1]
        values: Rare-sorted vectors non-zero-dollar, float16/ float32, Shape [nnz]
        y: The dense vector, float16 / float32, has a shape of [yLen].

    Returns:
        The results are mixed. float32 ，shape [1]
    """
    idx = indices.to(torch.int64)
    prod = values.to(torch.float32) * y.to(torch.float32)[idx]
    return torch.sum(prod, dim=0, keepdim=True)


def spvv_oracle(
    indices: torch.Tensor,
    values: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """Oracle: SPVV mathematical real value (g). dtype-agnostic - uncodified. float(=float32),
    fp64 will be extracted as fp32, the whole gather/mul/sum follow input accuracy; at golden_precision = fp64_cpu
    It's real. fp64 oracle。

    .to (torch.float32) for plain `spv` is a hardware faithful semantic (computeType = ACL_FLOAT: FP16)
    Operating with a number of litres of FP32, FP32 cumulate) is in itself a standard equicurity reference (b) --evaluator 's bench path
    (`Qget_bench_function (rel_path) or golden_func `) Missing _bench retreats when plain gold is
    Correct, so the algorithm defaults to make plain gold a bench and fills it with oracle. The only pathology is plain
    .to (float32) also seals fp64 oracle into fp32, resulting in |b-oracle|=0, small area/closure strict branch
    By-election; after fixing oracle as real fp64, plain-golden bench FP32 is added to each other (positive-negative offset,
    The result was close to 0 with a non-zero error against fp64, and the strict branch was relaxed by |b-g.

    Formula: result = sum_{i=0}^{nnz-1} values[i] * y[indices[i]]

    Args:
        indices: A non-zero-dollar index of thin vectors, int32, strictly ascending and only, to value [0, yLen-1]
        values: Rare-sorted vectors non-zero-dollar, float16/ float32, Shape [nnz]
        y: The dense vector, float16 / float32, has a shape of [yLen].

    Returns:
        Point result (following input accuracy, fp64_cpu Down fp64 ），shape [1]
    """
    idx = indices.to(torch.int64)
    prod = values * y[idx]
    return torch.sum(prod, dim=0, keepdim=True)


def get_input(
    indices: torch.Tensor,
    values: torch.Tensor,
    y: torch.Tensor,
    **kwargs,
) -> list:
    """Recreates the indices as [0, yLen] strictly sequenced and only random subset to define SPVV.

    cases.yaml can only be expressed as an index in single-space value_range, and the General Generator presses the Landsint (0, yLen - 1)
    Independent sampling - repeat and disorder are almost inevitable. And aclsparseSpvv semantics require indices to be strictly sequenced and only
    (kernel relies on order for a two-point search of segment boundary) No real single number can be repeated/ repeated
    Indexed results.

    This is an example of a nnz. indices.shape [0]) with a fixed seed from [] 0, yLen) Randomly in exchange for front
    Min (nnz, yLen) item, ascending order - keep nz exactly (deregulated to reduce random water, intensive use example)
    nnz = yLen in particular) and cross eval run to repeat. Values/ y returns as you are.

    kernel_eval to call this function as a keyword and to return value (signed by gold)
    Tensor Order) replaces gold with candidate input, so it is more equitable.

    Returns:
        [indices, values, y] in the same order as the spvv signed Tensor parameter.
    """
    nnz = int(indices.shape[0])
    y_len = int(y.shape[0])
    n = min(nnz, y_len)
    g = torch.Generator().manual_seed(0)  # Fixed seeds: Must be reproducible across evaluations
    picked = torch.randperm(y_len, generator=g)[:n]
    new_indices = torch.sort(picked).values.to(torch.int32)
    return [new_indices, values, y]
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

yLen, nnz = 10240, 1000
# Sparse vectors: [0, yLen] must contain a strictly ascending and unique nnz number of indices (non-zero element positions).
indices = torch.randint(0, yLen, (nnz,), dtype=torch.int32).unique().sort().values.to(torch.int32)
values = torch.randn(indices.shape[0], dtype=torch.float32)
y = torch.randn(yLen, dtype=torch.float32)

result = cann_bench.spvv(indices, values, y)
# Result: Shape [1], float32, equivalent to torch.dot (values, y[indices.to(torch.int64)]).
```

### Key implementation points (refer to ops-sparse arch22 kernel)

- No direct copy + tiling of D2H: The kernel distributes cores evenly based on nnz, and the tiling data is passed as parameters to the kernel function.
- Core distribution based on nnz + cross-core coordination of AtomicAdd: The output is set to zero before launch, and the partial results of each core are accumulated atomically; each core has at least `SPVV_MIN_NNZ_PER_CORE`elements of 512 to reduce startup overhead.
- Vectorized Gather + Mul + ReduceSum: When the y segments within a tile are too long, they are segmented to 32B alignment; the orderliness of indices supports binary search for segment boundaries (O(log n)); extremely sparse segments revert to scalar gather.
- The FP16 path first casts to FP32 and then multiplies (FP32 product), eliminating cumulative errors due to half×half operations in large nnz cases.
