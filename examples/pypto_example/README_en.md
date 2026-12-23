# PyPTO CANN Example

Ascend NPU operator example based on PyPTO (Python-to-NPU compiler), through `@pypto.frontend.jit` Compiling the operator, packaging as `cann_bench` Python package for CANN Bench evaluation.

## Directory Structure

```text
pypto_example/
├── cann_bench/                 # Python packages
│   ├── __init__.py             # Top-level thin forwarder (aggregates all operator entrances)
│   └── swi_glu/                # Operator sub-packages: SwiGlu (L1)
│       ├── __init__.py         # from .dispatcher import swi_glu
│       ├── dispatcher.py       # Multi-class (ndim, dtype) distributor
│       └── c1/ ~ c8/           # Kernel signed for each class (ndim, dtype)
│           └── swi_glu_impl.py # @pypto.frontend.jit kernel + host wrapper
├── build.sh                    # Build script
├── setup.py                    # Packaging configuration
└── README.md
```

## Isolation convention for multiple operators

Each operator occupies a separate subpackage. `cann_bench/<op>/` The subpackage contains:
- `__init__.py`: Export the entry function from the dispatcher
- `dispatcher.py`: Multi-class distributor (by) `(ndim, dtype)` signature routing; single-class operators can be omitted and directly `__init__.py` exported in the wrapper).
- `c{N}/<op>_impl.py`: Each class `@pypto.frontend.jit` kernel + host wrapper (`c{N}/` Not a Python package, but `package_data` packaged and lazily loaded by the dispatcher based on file paths.

Top-level `cann_bench/__init__.py` Write a thin forwarder for each operator, and the evaluation framework `dir(cann_bench)` scans all operator APIs. When adding a new operator, simply:
1. Create a new `cann_bench/<op>/` subpackage (copy the above structure).
2. Top-level `__init__.py` Add a forwarder.
3. `setup.py` of `packages` and `package_data` Add the subpackage.

## Operator description.

**SwiGlu** (SwiGLU activation function):`output = SiLU(x0) * x1`, where `x0, x1 = input.chunk(2, dim)`.

- Category: Elementwise (L1)
- Supported dtype: float16, float32, bfloat16
- Supports 2D~5D inputs, with 8 classes (c1 ~ c8) covering different (ndim, dtype) signatures.

## Build Instructions

```bash
bash build.sh           # Build a wheel package in dist/.
```

## Evaluation Method

### Prerequisites

1. PyPTO is already installed.`pip install pypto`)
2. NPU devices are available (Ascend 910B series).

### Evaluate the SwiGlu operator.

```bash
# Use direct Python CLI (supports --perf-metric-strategy).
PYTHONPATH=src python -m kernel_eval.cli eval \
  --bench-name cann \
  --task-dir tasks/level1/swi_glu \
  --source-dir examples/pypto_example \
  --device-id 0 \
  --perf-metric-strategy trace_view
```

**Important: The PyPTO operator must use `--perf-metric-strategy trace_view`**, extracted from PyPTO. `trace_view.json` Extract `aicore_e2e` As performance data, not the default value `kernel_details.csv` The wall-clock time on the host side (the latter includes the overhead of Python/framework, resulting in higher time consumption and lower scores).

### Report output location

The report is saved to the default location. `<project_root>/reports/`Includes three formats:
- `{eval_code}.json` — Complete structured data (including per-case elapsed_us, accuracy, trace_view metrics)
- `{eval_code}.md`   — Markdown summary (overview table + details table for each operator)
- `{eval_code}.html` — Independent visual report

Available through `--reports-dir` Specify the output directory.

### Evaluation process.

```text
python -m kernel_eval.cli eval --source-dir examples/pypto_example
  │
  ├─ build.sh → cann_bench-1.0.0-py3-none-any.whl
  ├─ pip install --no-deps cann_bench-1.0.0-py3-none-any.whl
  ├─ *Import cann_bench → Scan API: swi_glu*
  ├─ *Match operator definitions in tasks/ level1 / swi_glu*
  │
  └─ *Evaluate per-case:*
      ├─ *Load cases.yaml cases (20 cases)*
      ├─ *Generate input data*
      ├─ *Execute golden reference (CPU fp64)*
      ├─ *Execute AI operator (NPU + Profiler)*
      ├─ *Accuracy comparison (MERE / MARE)*
      ├─ *Performance: trace_view.json → aicore_e2e*
      └─ *Performance score (SOL -Score)*
```

## Call chain

```text
cann_bench/__init__.py
  → swi_glu() thin forwarder        # Entrance point
  → swi_glu/__init__.py             # from .dispatcher import swi_glu
  → swi_glu/dispatcher.py           # Match c1 ~ c8 by (ndim, dtype) signature
  → swi_glu/c1/swi_glu_impl.py      # Actual kernel
```

## PyPTO Kernel structure

Each `swi_glu/c{1-8}/swi_glu_impl.py` Includes two parts:

| Part | Responsibilities | Examples |
|------|------|------|
| **Kernel definition** | `@pypto.frontend.jit` Decorated JIT compilation function | `swi_glu_kernel_npu(input, output, split_dim)` |
| **Host wrapper** | Allocate output memory, call JIT | `swi_glu_impl(input, dim=-1)` |

PyPTO kernel passes through `pypto.view()` Read in blocks,`pypto.cast()` Perform accuracy conversion,`pypto.assemble()` Write back to output.

Parameters of JIT decorator:

```python
@pypto.frontend.jit(
    runtime_options={"run_mode": pypto.RunMode.NPU, "valid_shape_optimize": 1},
    pass_options={"vec_nbuffer_setting": {"DEFAULT": 8}},
)
```

## Multi-Class distribution mechanism

`cann_bench/swi_glu/dispatcher.py` in `_CLASSES` The table routes the input tensor's `(ndim, dtype)` signature to the corresponding class's kernel. Dispatcher processes it `importlib` lazily by file path for the corresponding class's `swi_glu_impl.py`entry function, with the search order being `swi_glu` → `swi_glu_wrapper`:

| Class | ndim | dtype  |
|-------|------|--------|
| c1    | 2D   | float16 |
| c2    | 2D   | float32 |
| c3    | 2D   | bfloat16 |
| c4    | 3D   | bfloat16 |
| c5    | 4D   | float32 |
| c6    | 5D   | float16 |
| c7    | 3D   | float32 |
| c8    | 5D   | float32 |

## Performance data difference between trace_view and kernel_details

| Source of metrics | Meaning of elapsed_us | Typical values (case1) | Corresponding scores |
|----------|----------------|---------------|---------|
| `kernel_details`(Default) | Host-side wall-clock (including Python+framework overhead) | ~157us | ~53.8 |
| `trace_view` (--perf-metric-strategy trace_view) | Pure computation time of ASCI Core vs E2E (`aicore_e2e`) | ~80us | ~61.8 |

`trace_view` Excluding Python scheduling and framework overhead, this provides a more accurate reflection of the kernel's actual performance on AI Core, hence a higher score.
