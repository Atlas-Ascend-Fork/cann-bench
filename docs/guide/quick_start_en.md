# Quick Start

**Documentation version: See the [changelog](../changelog_en.md)**

This guide shows how to use the benchmark to evaluate generated operator code.

## Prerequisites

- Python 3.10+
- PyTorch 2.10.0 and torch_npu 2.10.0.post4. The x86_64 pip requirements use torch 2.10.0+cpu.
- A Linux Ascend environment. Some Python CLI modules import torch_npu. `--device cpu` does not make every CLI path work in a CPU-only environment without the extension.
- CANN 9.1.0 or later (NPU mode)

> Use CANN 9.1.0 or later. The ACLNN sample (examples/aclnn_launch_example) uses `aclnn_kernels/contiguous.h`, which is available only in CANN 9.1.0+. Source the environment script for that version. Verify that `ASCEND_HOME_PATH` points to the CANN 9.1.0+ installation directory:
>
> ```bash
> source /usr/local/Ascend/ascend-toolkit/set_env.sh   # Adjust the path for your installation.
> ```
>
> ⚠️ **Known issue in CANN 9.2.0**: Installation validation for the `.run` package built by the ACLNN sample can report `undefined symbol: aclnnInnerMlaPrologV3V1`. In 9.2.0, `libopapi_transformer.so` provides this symbol instead of `libopapi.so`. `import cann_bench` still fails if you skip validation with `--force`. To work around the issue, install with `--force` and preload the library before running the sample:
>
> ```bash
> ./dist/cann_bench_*.run --quiet --force
> export LD_PRELOAD="$ASCEND_HOME_PATH/$(uname -m)-linux/lib64/libopapi_transformer.so:${LD_PRELOAD}"
> ```
>
> CANN 9.1.0 does not have this issue. For a quick trial, use CANN 9.1.0 when possible.

## Install Dependencies

To run from a checkout, you usually do not need to install the project package. Install the dependencies and configure `PYTHONPATH`:

```bash
pip install -r requirements.txt
export PYTHONPATH="$(pwd)/src:${PYTHONPATH}"
```

> The repository includes `pyproject.toml`, but `PYTHONPATH=src` remains the recommended way to run from a checkout.
> If you use `pip install -e .`, pip resolves all dependencies, including `torch` and `torch_npu`. Verify that the Python, CANN, and NPU dependency versions are compatible.

## Evaluation Commands

Before writing or generating operators, read the [evaluation inputs and API specification](../spec/submission_spec_en.md). It covers the unpacked `source_dir`, `build.sh` and wheel constraints, API discovery, and auto-pipeline validation rule IDs. Then read the [operator submission and prohibited behavior rules](submission_rules_en.md) for detection scope, submission constraints, violation handling, and samples. For submissions through `cannbench.com`, also follow its ZIP upload rules.

### Evaluation Session

Use a separate terminal without a custom vendor environment for each evaluation, including Golden self-validation, and for `bash scripts/run_test.sh`. Activate only the required Python environment and source the matching CANN base environment. Do not reuse a terminal where you loaded a vendor environment to call an operator directly. A subshell started from that terminal inherits its environment.

The ACLNN sample's `libcust_opapi.so` contains an `aclnnAdd` with the same name as a built-in operator. After you manually load a vendor environment, its paths in `ASCEND_CUSTOM_OPP_PATH` and `LD_LIBRARY_PATH` may route native NPU calls to the custom implementation. This can cause segmentation faults during evaluation or testing. Verify that startup scripts do not load an old vendor environment in the new terminal. Start a new Python process in the clean environment. Uninstalling the wheel does not clear these variables.

### Try the Sample Evaluation Tasks

Use the two lightweight evaluation fixtures, Add and Sqrt, to verify that the evaluation pipeline works:

```bash
# Evaluate the add operator.
./scripts/run_evaluation.sh --source-dir examples/aclnn_launch_example \
    --task-dir examples/tasks/level2/add --no-perf

# Evaluate all fixture operators in the directory (add + sqrt).
./scripts/run_evaluation.sh --source-dir examples/aclnn_launch_example \
    --task-dir examples/tasks --no-perf
```

The sample's `metadata/VERSION` is `1.0.0`, which selects scoring weight profile `1` by default. The major version of the active suite determines the profile. For older or custom fixtures, set `CANN_BENCH_SCORE_WEIGHTS=1` before the command to select it explicitly. The performance data contains placeholders for `--no-perf` workflow validation only. Do not use it to measure performance.

See [examples/tasks/README_en.md](../../examples/tasks/README_en.md) for details.

After evaluation succeeds, load the vendor environment installed by the `.run` package in the current terminal before calling `cann_bench.add` from a separate Python process. Environment changes made inside the evaluation script do not propagate back to the terminal:

```bash
# Source the CANN set_env.sh first. Adjust the vendor directory to match the .run installation output.
export CANN_BENCH_VENDOR_DIR="${ASCEND_OPP_PATH:-${ASCEND_HOME_PATH}/opp}/vendors/custom_ops"
source "${CANN_BENCH_VENDOR_DIR}/bin/set_env.bash"
```

Then start Python and call the operator. If an older installation lacks the environment script, see [Install and use the ACLNN sample](../../examples/aclnn_launch_example/README_en.md#installation-and-usage) for manual setup and shared library troubleshooting.

When calling operators directly, compute the numerical reference on the CPU, for example, `x.cpu() + y.cpu()`. Return to a [clean session](#evaluation-session) for later evaluations and repository tests.

### Evaluate from a Source Directory (Recommended)

Automatically discover, compile, and install AI-generated operator source code:

```bash
./scripts/run_evaluation.sh --source-dir /path/to/ai_ops
```

When you pass a source directory with `--source-dir` or as the first positional argument, the script first uninstalls `cann_bench` and `cann_bench_golden` from the current Python environment. This prevents operator registration conflicts with the newly built package. It also removes any Golden or ACLNN sample wheel that you installed manually. The script does not restore those packages after evaluation succeeds or fails.

### Evaluate Specific Operators

The following commands omit `--source-dir` and use the `cann_bench` package in the current Python environment. First install a wheel containing the target operator implementation. If you just evaluated a source directory, reinstall the required wheel. The Add/Sqrt sample package can evaluate only the operators it implements. For Golden self-validation, first run:

```bash
./scripts/utils/build_golden_wheel.sh --install
```

To evaluate your own implementation, run `python -m pip install --force-reinstall --no-deps /path/to/cann_bench.whl` again, replacing the path with your actual wheel. Alternatively, pass the corresponding source directory with `--source-dir`.

The official suite changes with each release. Run `./scripts/run_evaluation.sh -a list` to see the current operators. In the following commands, set `TASK_DIR` to the actual `tasks/levelN/<op>` directory. Set `OPERATOR_NAME` to `operator.name` in its `proto.yaml`. Later commands reuse these variables.

```bash
# Evaluate the specified directory.
./scripts/run_evaluation.sh --task-dir tasks/level1

# Evaluate a single operator directory.
./scripts/run_evaluation.sh --task-dir "$TASK_DIR"

# Filter by operator name.
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME"

# Evaluate a single case.
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME" --case-id 1

# Check accuracy only, without collecting performance data.
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME" --no-perf

# Set warmup and repeat counts.
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME" --warmup 5 --repeat 10
```

### Evaluate in Parallel on Multiple Cards

Omit `--device-id` to use all available NPU cards automatically:

```bash
# Run in parallel on automatically detected cards.
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME"

# Set the number of processes per card.
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME" --processes-per-card 4

# Set the process timeout.
./scripts/run_evaluation.sh --operator "$OPERATOR_NAME" --timeout-per-process 600
```

### Evaluate on One Card

```bash
# Set the device ID for single-card mode.
./scripts/run_evaluation.sh --device-id 0 --operator "$OPERATOR_NAME"
```

### View Operator Information

```bash
# List all operators.
./scripts/run_evaluation.sh -a list

# View operator details.
./scripts/run_evaluation.sh -a info --operator "$OPERATOR_NAME"

# View the configuration.
./scripts/run_evaluation.sh -a config
```

## Advanced Options

`./scripts/run_evaluation.sh` supports the following options:

| Option | Description | Default |
|------|------|--------|
| `--device <type>` | Device type (cpu/npu) | npu |
| `--device-id <id>` | NPU device ID (omit for parallel evaluation on multiple cards) | None |
| `--processes-per-card <n>` | Processes per card (multi-card mode) | 2 |
| `--timeout-per-process <n>` | Timeout per process in seconds, equivalent to CLI `--timeout-per-operator` | 300 |
| `--warmup <n>` | Warmup count | 3 |
| `--repeat <n>` | Collection count | 5 |
| `--no-perf` | Disable performance collection and check accuracy only | False |
| `--perf-batch-cases` | Profile cases in a TaskUnit together. Fall back to per-case profiling when attribution is uncertain. | True |
| `--no-perf-batch-cases` | Disable case batching and profile each case separately | False |
| `--perf-batch-case-memory-limit-mb <mb>` | Peak VmRSS limit per case during correctness checks. Profile a case separately if it exceeds the limit or sampling fails. | 32768 |
| `--profiler-level <level>` | Profiler level (Level1/Level2) | Level1 |
| `--reports-dir <path>` | Report output directory | reports/ or reports/&lt;bench_name&gt;/ |
| `--eval-seed <n>` | Input generation seed | 0 (automatically deterministic) |
| `--input-dist <dist>` | uniform / normal (alias: norm) | uniform |
| `--build-timeout <seconds>` | Build timeout in positive integer seconds. Precedence: CLI > CANN_BENCH_BUILD_TIMEOUT_SEC > default. | 600 |

> The shell script supports `--reports-dir`, `--eval-seed`, `--input-dist`, and `--build-timeout`. Call the CLI directly for other options such as `--op-timeout-sec`, `--no-iterative-compile`, and `--eval-code`:
>
> ```bash
> PYTHONPATH=src python -m kernel_eval.cli eval --source-dir /path/to/ai_ops \
>     --op-timeout-sec 480
> ```
>
> For current options, see `bash scripts/run_evaluation.sh --help` and `PYTHONPATH=src python -m kernel_eval.cli eval --help`. Option tables in design documents describe the design at the time of writing.

## Golden Self-Validation

Package the Golden functions in a `cann_bench` wheel. Use `run_evaluation.sh` to compare Golden (NPU) against Golden (CPU fp64) for accuracy:

Before you start, use a clean terminal as described in [Evaluation Session](#evaluation-session). This prevents a previously loaded custom vendor environment from changing native NPU operations in Golden.

Run `./scripts/run_evaluation.sh -a list` to see the current suite. Replace `<op_name>`, `level<N>`, and `<op_dir>` below with actual values before running the commands. Set `OP_NAME` to `operator.name` in the selected `proto.yaml`, and set `TASK_DIR` to the same operator's directory. The operator name and directory name may differ. Do not construct the path directly from the operator name.

```bash
# 1. Replace the placeholders with values for the same operator in the current suite.
OP_NAME="<op_name>"
TASK_DIR="tasks/level<N>/<op_dir>"

# 2. Build and install the Golden wheel for the selected operator.
./scripts/utils/build_golden_wheel.sh --operator "$OP_NAME" --install

# 3. Evaluate Golden as the AI operator, with Golden (CPU fp64) as the reference.
./scripts/run_evaluation.sh --task-dir "$TASK_DIR" --no-perf
```

To verify another operator, change both the build's `--operator` and the evaluation's `--task-dir`. Omit the build's `--operator` option to package all Golden implementations. The evaluation path in the completion banner is also a placeholder. Replace it with the actual directory of the packaged operator, or use the corresponding path for a custom task suite. After installation, omit `--source-dir` to use the Golden wheel.

> ⚠️ **`cann_bench` package name conflict**: The Golden wheel and the wheel from [examples/aclnn_launch_example](../../examples/aclnn_launch_example/README_en.md) both use the name `cann_bench`. You cannot install both at the same time. The Golden wheel is a pure Python package that provides only the active suite's Golden operators under `torch.ops.cann_bench`. It **does not include** the sample's `cann_bench.add` or `cann_bench.sqrt`. To use the sample operators after Golden self-validation, uninstall the Golden wheel. Then install the sample wheel or add the sample directory to `PYTHONPATH`:
>
> ```bash
> pip uninstall -y cann_bench
> pip install --force-reinstall --no-deps examples/aclnn_launch_example/dist/cann_bench-*.whl
> # Or: export PYTHONPATH="$(pwd)/examples/aclnn_launch_example:${PYTHONPATH}"
> ```

## Evaluation Reports

The default NPU script runs correctness, performance, and final aggregation stages. `--no-perf` does not request the performance stage. Accuracy failure, candidate runtime failure, incomplete performance evaluation, and `reference_invalid` are distinct outcomes. An invalid reference makes the score indeterminate. Do not treat it as a zero score for the candidate. For exit code behavior, see the [benchmark specification](../spec/benchmark_spec_en.md).

After evaluation, the script writes reports to `reports/`, or `reports/<bench_name>/` for other suites. Filenames combine a descriptive prefix, stage, and timestamp in the form `<bench>_<stage>_eval_<*timestamp*>.{json,md,html}`. Staged cann evaluation produces `cann_correctness_eval_*`, `cann_performance_eval_*`, and `cann_final_eval_*`:

- `<...>.json`: Detailed JSON report
- `<...>.md`: Markdown report
- `<...>.html`: HTML report
- `reports/prof_data/`: Performance data

When rebuilding HTML from an existing JSON report, the script still defaults to `tasks/description.html`, which does not exist. Specify the archived template explicitly:

```bash
JSON_REPORT="reports/cann_final_eval_YYYYMMDD_HHMMSS.json"  # Replace with the actual filename.
bash scripts/utils/gen_report.sh --json "$JSON_REPORT" \
  --template archives/season1/tasks/description.html
```

The template is from Season 1. Use the JSON fields and the specification for current scoring. Rebuilding does not yet carry over all new diagnostic and scoring fields. Do not overwrite the original JSON or treat the rebuilt HTML as a new score.

## Next Steps

- [Evaluation inputs and API specification](../spec/submission_spec_en.md): Unpacked directory, build, API, and validation rule IDs
- [Operator submission and prohibited behavior rules](submission_rules_en.md): Detection scope, submission constraints, violation handling, and samples
- [Contribution guide](contributing_en.md): How to submit new operator evaluation tasks
- [Benchmark specification](../spec/benchmark_spec_en.md): Operator definitions and accuracy standards
- [Evaluator design](../design/evaluator_design_en.md): Evaluator architecture
- [Performance collection design](../design/perf_collection_design_en.md): How performance collection works
