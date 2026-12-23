# TileLang CANN Example

Example of Ascend NPU operator based on TileLang and DSL, implemented with JIT for high-performance operators, packaged as `cann_bench` Python package for CANN Bench evaluation.

## Directory Structure

```text
tilelang_cann_example/
├── cann_bench/                 # Python packages
│   ├── __init__.py             # Export all operator APIs
│   ├── _common.py              # Shared configuration (pass_configs, dtype mapping)
│   ├── softmax.py              # Softmax operator (online softmax)
│   └── exp.py                  # Exp operator (element-wise exponential)
├── dist/                       # Building the output
│   └── cann_bench-1.0.0-py3-none-any.whl
├── build.sh                    # Build script
└── setup.py                    # Packaging configuration
```

## Build Instructions

```bash
bash build.sh           # Building the wheel package
```

---

## Evaluation Method

### Prerequisites

1. Install TileLang -Ascend (Ascend adaptation version for TileLang):

> **Note**: The example used `tilelang.PassConfigKey.TL_ASCEND_*` Configuration items are specific to TileLang -Ascend
> Upstream on PyPI `tilelang`(Current 0.1.x, such as 0.1.13)**Does not include** Ascend backend
> Directly `pip install tilelang` Will cause `import cann_bench` Errors. TileLang -Ascend must be installed:

```bash
# Method 1: Official pre-compiled wheel (recommended)
# After obtaining the wheel package from https://github.com/tile-ai/tilelang-ascend:
pip install tilelang-*.whl

# Method 2: Compile and install from source code
git clone --recursive https://github.com/tile-ai/tilelang-ascend.git
cd tilelang-ascend
bash install_ascend.sh

# Method 3: Inject the existing tilelang-ascend source code directory through PYTHONPATH
export PYTHONPATH=/path/to/tilelang-ascend:$PYTHONPATH
```

Environmental requirements (TileLang -Ascend official documentation): CANN ≥ 8.3.RC1, torch-npu ≥ 2.6.0.RC1.

2. Install cann-bench dependencies:

```bash
pip install -r requirements.txt
```

### Evaluate individual operators

```bash
# Evaluation of Exp operator
PYTHONPATH=/path/to/tilelang-ascend:$PYTHONPATH \
./scripts/run_evaluation.sh \
  --bench-name cann \
  --task-dir tasks/level1 \
  --operator Exp \
  --source-dir examples/tilelang_cann_example \
  --device-id 0

# Evaluation of Softmax operator
PYTHONPATH=/path/to/tilelang-ascend:$PYTHONPATH \
./scripts/run_evaluation.sh \
  --bench-name cann \
  --task-dir tasks/level2 \
  --operator Softmax \
  --source-dir examples/tilelang_cann_example \
  --device-id 0
```

### Evaluation of all operators

```bash
PYTHONPATH=/path/to/tilelang-ascend:$PYTHONPATH \
./scripts/run_evaluation.sh \
  --bench-name cann \
  --task-dir tasks \
  --source-dir examples/tilelang_cann_example \
  --device-id 0
```

The evaluation framework will automatically scan `cann_bench` Operators exported from the package, matching `tasks/` with the evaluation tasks in the directory, evaluating each operator individually.

---

## Detailed steps for adding a new operator

### Step 1: Create the operator file

```bash
# Taking the addition of GELU operator as an example
touch cann_bench/gelu.py
```

### Step 2: Write the TileLang Kernel

#### gelu.py

Each operator file consists of three parts: Kernel definition, Kernel cache, and Python API functions.

```python
import torch
import tilelang
from tilelang import language as T
from ._common import PASS_CONFIGS, torch_dtype_to_tl

_kernel_cache = {}


@tilelang.jit(out_idx=[1], pass_configs=PASS_CONFIGS)
def _gelu_kernel(M, N, block_M, block_N, dtype="float16"):
    """TileLang JIT Compiled GELU kernel"""
    m_num = T.ceildiv(M, block_M)
    n_num = T.ceildiv(N, block_N)
    VEC_NUM = 2
    sub_block_M = block_M // VEC_NUM

    @T.prim_func
    def main(
        A: T.Tensor([M, N], dtype),
        B: T.Tensor([M, N], dtype),
    ):
        T.func_attr({"enable_auto_sync": True})
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            bx = cid // n_num
            by = cid % n_num

            a = T.alloc_ub([sub_block_M, block_N], dtype)
            b = T.alloc_ub([sub_block_M, block_N], dtype)

            row_start = bx * block_M + vid * sub_block_M
            col_start = by * block_N

            T.copy(
                A[row_start : row_start + sub_block_M, col_start : col_start + block_N],
                a,
            )
            # GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
            # ... implementation logic of the kernel
            T.copy(
                b,
                B[row_start : row_start + sub_block_M, col_start : col_start + block_N],
            )

    return main


def _get_kernel(M, N, tl_dtype):
    """Kernel after press (M, N, dtype) Cache"""
    key = (M, N, tl_dtype)
    if key not in _kernel_cache:
        block_M = 128
        block_N = 128
        _kernel_cache[key] = _gelu_kernel(M, N, block_M, block_N, dtype=tl_dtype)
    return _kernel_cache[key]


def gelu(x: torch.Tensor) -> torch.Tensor:
    """GELU Calculator Python API

    The signature must be consistent with the schema in the tabs/ level1/ gelu/ proto.yaml:
        gelu(Tensor x) -> Tensor y
    """
    original_shape = x.shape
    x_flat = x.contiguous().reshape(-1, x.size(-1))
    M, N = x_flat.shape

    tl_dtype = torch_dtype_to_tl(x.dtype)
    kernel = _get_kernel(M, N, tl_dtype)
    out_flat = kernel(x_flat)

    return out_flat.reshape(original_shape)
```

### Step 3: Register and export

Edit `cann_bench/__init__.py`:

```python
__version__ = "1.0.0"

from .softmax import softmax
from .exp import exp
from .gelu import gelu       # Addition
```

### Step 4: Rebuild

```bash
bash build.sh
```

**No need to modify setup.py or build.sh!** `find_packages()` All modules below will be automatically detected. `cann_bench/` The operator file structure specification

---

## Each operator file follows a unified three-section structure:

Kernel cache

| Part | Responsibilities | Examples |
|------|------|------|
| **Kernel definition** | `@tilelang.jit` Decorated JIT compilation function | `_gelu_kernel(M, N, ...)` |
| **Kernel Cache** | Cache compilation results by shape/dtype to avoid duplicate JIT | `_get_kernel(M, N, tl_dtype)` |
| **Public functions matching the schema** | and `proto.yaml` Public functions matching the schema | `gelu(x) -> Tensor` |

### Key points for Kernel writing (Ascend NPU)

```python
@tilelang.jit(out_idx=[1], pass_configs=PASS_CONFIGS)
def my_kernel(M, N, block_M, block_N, dtype="float16"):
    @T.prim_func
    def main(
        A: T.Tensor([M, N], dtype),    # Input
        B: T.Tensor([M, N], dtype),    # Output (out_idx = [1] indicates the 2th parameter is the output)
    ):
        T.func_attr({"enable_auto_sync": True})
        with T.Kernel(m_num * n_num, is_npu=True) as (cid, vid):
            # Allocate UB buffer for 1
            a = T.alloc_ub([sub_block_M, block_N], dtype)
            b = T.alloc_ub([sub_block_M, block_N], dtype)

            # 2. GM → UB Data Transfer
            T.copy(A[...], a)

            # Key 3 comparisons (Ascend vs UB)
            T.tile.exp(b, a)

            # 4. UB → GM Data Transfer
            T.copy(b, B[...])

    return main
```

**Key comparison between API (Ascend) and CUDA**:

| Operations | Ascend TileLang | CUDA TileLang |
|------|----------------|---------------|
| Memory Allocation | `T.alloc_ub()` | `T.alloc_shared()` |
| Kernel Launch | `T.Kernel(..., is_npu=True)` | `T.Kernel(..., threads=128)` |
| Data Transfer | `T.copy(src, dst)` Explicit | Implicit (Shared Memory) |
| Vectorized Computing | `T.tile.add/exp/sub/...` | `T.Parallel()` |
| Reduction | `T.reduce_max/sum` | `T.reduce_sum` |
| Broadcasting | `T.tile.broadcast()` | Manual Indexing |
| Padding | `T.tile.fill()` | Manual Assignment |

---

## Python API

```python
import cann_bench

# Softmax Operator
y = cann_bench.softmax(x, dim=-1)

# Exp Operator
y = cann_bench.exp(x, base=-1.0, scale=1.0, shift=0.0)

# New operators added
y = cann_bench.gelu(x)
```

---

## Evaluation process.

```text
run_evaluation.sh --source-dir examples/tilelang_cann_example
  │
  ├─ build.sh → cann_bench-1.0.0.whl
  ├─ pip install --force-reinstall --no-deps cann_bench-1.0.0.whl
  ├─ *Import cann_bench → Scan API: softmax, exp*
  ├─ *Match operator definitions in tasks/*
  │
  └─ *Evaluate each operator individually:*
      ├─ *Load cases.yaml examples*
      ├─ *Generate input data*
      ├─ *Execute golden reference (CPU fp64)*
      ├─ *Execute AI operators (NPU + Profiler)*
      ├─ *Accuracy comparison (MERE / MARE)*
      └─ *Performance score (SOL -Score)*
```

---

## Summary of file responsibilities

| File | Responsibilities |
|------|------|
| `_common.py` | Sharing `PASS_CONFIGS`,`torch_dtype_to_tl()` Basic configuration |
| `<op>.py` | Kernel definition + caching + Python API (Signature matches proto.yaml schema) |
| `__init__.py` | Export all operators, evaluation framework passed `import cann_bench` Discover APIs |
| `setup.py` | Pure Python package configuration`find_packages()` Automatically discover modules |
| `build.sh` | Build wheel packages |
