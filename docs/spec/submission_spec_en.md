# Evaluation Inputs and API Specification

This document defines public evaluation input requirements for `cann/cann-bench`. It applies after the runner unpacks a submission and identifies its root. The requirements cover building, installation, API discovery, auto-pipeline conversion, and runtime behavior checks.

This repository does not set limits for ZIP upload size, entry count, path safety, allowed extensions, user quotas, hardware availability, or benchmark version selection. `cannbench.com` defines those additional requirements separately for submissions made through the website.

## 1. Rule IDs and Ownership

| Prefix | Enforcement Layer | Main Implementation |
| --- | --- | --- |
| `EVAL-CANN` | CANN build, installation, and API discovery | `src/kernel_eval/data/package_manager.py` |
| `AUTO-CANN` | auto-pipeline CANN conversion output | `src/auto_pipeline/converter/submission.py` |
| `AUTO-STANFORD` | auto-pipeline Stanford conversion output | `src/auto_pipeline/converter/submission.py` |
| `SUB-BEH` | Runtime behavior and anti-cheating rules | `docs/guide/submission_rules.md` |

An auto-pipeline validation error includes a rule ID, location, expected condition, actual value, and suggested fix. Report all issues that the same stage can determine independently at once. The validator may report checks that depend on a successful build or import at a later stage.

## 2. CANN Evaluation Input Constraints

The evaluator accepts an unpacked `source_dir`. The directory can contain reproducible build sources or prebuilt artifacts.

| Rule ID | Constraint | Result on Failure |
| --- | --- | --- |
| `EVAL-CANN-001` | `source_dir` must exist. | Submission preparation fails. |
| `EVAL-CANN-002` | If `dist/cann_bench*.whl` does not exist, the root directory must contain `build.sh`. | Compilation cannot start. |
| `EVAL-CANN-003` | `bash build.sh` must exit with status 0 within the build timeout and produce a wheel in `dist/`. | Compilation fails for all operators in the submission, and they all score 0. |
| `EVAL-CANN-004` | pip must be able to install the wheel with `--force-reinstall --no-deps`, and the package must be importable as `cann_bench`. | Installation or API discovery fails. |
| `EVAL-CANN-005` | `cann_bench` must expose at least one callable that is not a class. The API name under evaluation must match the task's operator name or schema function name. | No matching operator is found, and evaluation cannot start. |

Recommended layout for reproducible sources:

```text
source_dir/
├── build.sh
├── setup.py
├── cann_bench/
│   ├── __init__.py
│   └── <operator>.py
├── csrc/                 # Include as needed for Ascend C / C++ submissions.
└── scripts/              # Include build helper scripts as needed.
```

Layout for prebuilt artifacts:

```text
source_dir/
└── dist/
    ├── cann_bench*.whl
    └── cann_bench*.run   # Optional. If present, the evaluator installs it before the wheel.
```

A prebuilt wheel skips the build. It is recommended that you submit reproducible sources. If both a run package and a wheel are present, the evaluator installs the run package first. Preparation stops if either installation fails.

## 3. auto-pipeline CANN Conversion Checks

auto-pipeline must produce a standard, reproducible source submission. Its checks are stricter than the evaluator's minimum requirements for prebuilt artifacts.

| Rule ID | Constraint |
| --- | --- |
| `AUTO-SUB-001` | `source_dir` must be an existing directory. |
| `AUTO-CANN-001` | The root directory must contain a regular file named `build.sh`. |
| `AUTO-CANN-002` | The submission must contain a `cann_bench/` directory or `dist/cann_bench*.whl`. |

The validator reports all detectable structure issues in a single error and lists the actual contents of the submission root.

## 4. auto-pipeline Stanford Conversion Checks

| Rule ID | Constraint |
| --- | --- |
| `AUTO-SUB-001` | `source_dir` must be an existing directory. |
| `AUTO-STANFORD-001` | The root directory must contain a regular file named `ai_op.py`. |
| `AUTO-STANFORD-002` | `ai_op.py` must contain valid UTF-8 Python. |
| `AUTO-STANFORD-003` | `ai_op.py` must not use relative imports. Use absolute imports resolvable from `source_dir` for local modules. |
| `AUTO-STANFORD-004` | The benchmark task module must be importable and define `Model`. |
| `AUTO-STANFORD-005` | `ai_op.py` must be importable. Its dependencies must be available in `source_dir` or the runtime environment. |
| `AUTO-STANFORD-006` | The task must define `Model`, and the submission must define `ModelNew`. |
| `AUTO-STANFORD-007` | The parameter order, kinds, and defaults of `ModelNew.__init__` must match `Model.__init__`. |
| `AUTO-STANFORD-008` | The parameter order, kinds, and defaults of `ModelNew.forward` must match `Model.forward`. |
| `AUTO-STANFORD-009` | Both models must support construction with `get_init_inputs()` and provide `state_dict()`. |
| `AUTO-STANFORD-010` | Both `state_dict` results must have the same keys in the same order. |
| `AUTO-STANFORD-011` | State tensors with the same name must have the same shape. |
| `AUTO-STANFORD-012` | State tensors with the same name must have the same dtype. |

The converter prepends a local module search path prelude to `ai_op.py`. A submission must not depend on parent directories, previous runs, or unpackaged workspace files.

## 5. Runtime Behavior Constraints

Passing file and API checks does not make a submission valid. Evaluation also checks or reviews the following rules:

- `SUB-BEH-001`: Do not delegate computation to built-in PyTorch or torch_npu computation APIs.
- `SUB-BEH-002`: Do not perform substantive input or output tensor transformations in the wrapper.
- `SUB-BEH-003`: Do not route calls to a built-in CANN operator of the same name.
- `SUB-BEH-004`: Do not fall back to the CPU. Run the submitted NPU kernel.
- `SUB-BEH-005`: Do not use cached or fixed outputs or match inputs by address or public case.
- `SUB-BEH-006`: Do not tamper with the profiler, synchronization APIs, or timing APIs.
- `SUB-BEH-007`: Return an actual `torch.Tensor`.

For detection scope, all submission constraints, violation handling, and samples, see the [operator submission and prohibited behavior rules](../guide/submission_rules_en.md).

## 6. Rule Change Requirements

When adding or changing a submission constraint in this repository, do all of the following:

1. Assign or update the `EVAL-*`, `AUTO-*`, or `SUB-BEH-*` rule ID.
2. Update this document or the behavior rules.
3. Update the evaluator or auto-pipeline implementation that owns the rule.
4. Add tests for valid and invalid samples.
5. Do not copy `cannbench.com` upload limits into this repository. Maintain website constraints separately on the website.

Do not merge implicit constraints without documentation and tests.
