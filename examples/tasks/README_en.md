# Sample Evaluation Tasks (tasks)

> **Scope**: This directory contains **sample fixtures** for the evaluation pipeline, not production evaluation targets.
> The official operators, such as mish and exp, are in `tasks/`. This directory provides only two lightweight operators, add and sqrt.
> Use them to understand the evaluation task directory structure and to verify that the pipeline works.

## Directory Structure

```text
examples/tasks/
├── level1/                  # L1 basic operators.
│   └── sqrt/                # Sqrt operator (single-input elementwise).
│       ├── proto.yaml       # Operator prototype.
│       ├── golden.py        # PyTorch reference implementation.
│       ├── cases.yaml       # Evaluation case definitions.
│       ├── cases.csv        # Evaluation cases in CSV format.
│       └── desc.md          # Operator API documentation.
├── level2/                  # L2 intermediate operators.
│   └── add/                 # Add operator (two-input elementwise).
│       ├── proto.yaml
│       ├── golden.py
│       ├── cases.yaml
│       ├── cases.csv
│       └── desc.md
├── metadata/                # Baseline performance data.
│   ├── 910b2.json           # 910b2 platform baseline (fixture with 0.0 placeholders).
│   └── VERSION              # Version information.
└── README.md                # Chinese version of this document.
```

## Evaluation Cases

All `baseline_perf_us` and `t_hw_us` values for both operators in `metadata/910b2.json` are `0.0` placeholders. These fixtures validate how the pipeline works. They do not measure actual performance.

| Operator | Level | Inputs | dtype | Cases | Purpose |
|------|-------|------|-------|--------|------|
| Sqrt | L1 | x (single input) | float16, float32, bfloat16 | 4 | Demonstrates evaluation of a single-input operator. |
| Add | L2 | x, y (two inputs) | float16, float32, bfloat16, int32 | 5 | Demonstrates evaluation of a two-input operator. |

## Usage

The sample's `metadata/VERSION` is `1.0.0`, which selects scoring weight profile `1` by default. The major version of the active suite determines the profile. For older or custom fixtures, set `CANN_BENCH_SCORE_WEIGHTS=1` before the command to select it explicitly. The performance data contains placeholders for `--no-perf` workflow validation only. Do not use it to measure performance.

### 1. Use the Evaluation Script

```bash
# Evaluate the add operator.
./scripts/run_evaluation.sh --source-dir examples/aclnn_launch_example \
    --task-dir examples/tasks/level2/add --no-perf

# Evaluate the sqrt operator.
./scripts/run_evaluation.sh --source-dir examples/aclnn_launch_example \
    --task-dir examples/tasks/level1/sqrt --no-perf

# Evaluate all sample operators in the directory (add + sqrt).
./scripts/run_evaluation.sh --source-dir examples/aclnn_launch_example \
    --task-dir examples/tasks --no-perf
```

### 2. Use the kernel_eval CLI

```bash
PYTHONPATH=src python -m kernel_eval.cli eval \
    --source-dir examples/aclnn_launch_example \
    --task-dir examples/tasks/level2/add \
    --no-perf --case-id 1
```

### 3. Use auto_pipeline

```python
from auto_pipeline.core import CannBenchClient

client = CannBenchClient()
add_case = client.load_case("cann", "examples/tasks/level2/add")
sqrt_case = client.load_case("cann", "examples/tasks/level1/sqrt")
```

## Relationship to Production Evaluation Tasks

| Directory | Purpose | baseline/t_hw | Cases |
|------|------|---------------|--------|
| `tasks/levelN/<op>/` | Official evaluation suite | Measured values | 20+ |
| `examples/tasks/levelN/<op>/` | Pipeline fixtures | `0.0` placeholders | 4-5 |

To add a production evaluation operator, follow [`docs/guide/contributing.md`](../../docs/guide/contributing_en.md) and place the operator directory under `tasks/levelN/`.

## Relationship to Sample Operator Projects

| Directory | Purpose | Contents |
|------|------|------|
| `examples/direct_launch_example/` | Operator **implementation** sample | C++ kernel and Python bindings (compile, install, and call) |
| `examples/aclnn_launch_example/` | ACLNN operator **implementation** sample | ACLNN operator project |
| `examples/tasks/` | Operator **evaluation** sample | proto.yaml, golden.py, cases.yaml, and metadata/ (define and evaluate) |

`direct_launch_example` and `aclnn_launch_example` show how to write an operator. `examples/tasks` shows how to evaluate an operator.
