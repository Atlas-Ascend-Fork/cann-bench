# Scripts

English | [简体中文](./README.md)

This directory contains evaluation project run scripts and tool scripts.

**Directory Structure**:

```text
scripts/
├── run_evaluation.sh        # Evaluation of AI operator source code (complete process: compilation→installation→evaluation)
├── run_auto_pipeline.sh     # The python -m wrapper entry for auto_pipeline
├── run_test.sh              # Test run (ut/ e2e)
├── utils/
│   ├── build_golden_wheel.sh # Packaging Golden whl (Shell entry)
│   ├── build_golden_wheel.py # Packaging Golden whl (Python logic)
│   ├── yaml_to_csv.py       # Conversion from YAML to CSV
│   └── yaml_block_to_flow.py  # Format conversion from YAML blocks to flows
└── README.md
```

---

## run_auto_pipeline.sh

Shell wrapper for auto_pipeline, equivalent to setting in the root directory of the repository `PYTHONPATH=src` Execution after processing
`python -m auto_pipeline.cli`.

### Usage

```bash
export PTO_TILE_LIB_CODE_PATH=/path/to/pto-isa
./scripts/run_auto_pipeline.sh run \
  --config path/to/config.yaml \
  --workspace /path/to/agent/repo \
  --model deepseek/deepseek-v4-pro \
  --devices 0 \
  --parallel 1
```

`run_auto_pipeline.sh` settings. `PYTHONPATH=src`Ensure `cann_bench_utils` Availability; local agents/skills will be registered when the corresponding PyPTO workspace layout is detected, and then forwarded to `python -m auto_pipeline.cli`.
Currently, `auto_pipeline` For usage instructions, see
[`docs/guide/auto_pipeline_usage.md`](../docs/guide/auto_pipeline_usage_en.md) For implementation details, see
[`docs/design/benchmark_orchestrator_architecture.md`](../docs/design/benchmark_orchestrator_architecture_en.md).

---

## run_evaluation.sh

AI generates evaluation scripts for operator source code, supporting the entire process (scanning → compiling → installing → evaluation)

### Usage

```bash
./scripts/run_evaluation.sh [source-directory] [options]
```

### Command line options

#### Operation options

| Options. | Description |
|------|------|
| `-a, --action <action>` | Operation types:`eval`(Evaluation),`list`(List),`info`(Details),`config`(Configuration), Default:`eval` |
| `--source-dir <dir>` | Directory of AI-generated operator source code (automated scanning, compiling, and installation) |

#### Directory configuration

| Options. | Description |
|------|------|
| `--task-dir <path>` | Specify the evaluation directory, default:`tasks`Support:`tasks`,`tasks/level1`,`tasks/level1/exp` etc. |
| `--reports-dir <path>` | Set the report output directory |

#### Device configuration

| Options. | Description |
|------|------|
| `--device <type>` | Device types:`cpu`,`npu`(Default:`npu`) |
| `--device-id <id>` | Specify NPU device as ID (single-card mode). If not specified, all available cards will be used (multi-card parallel processing) |

#### Multi-process Parallel Configuration

| Options. | Description |
|------|------|
| `--processes-per-card <n>` | Number of processes per card (Default: 2) |
| `--timeout-per-process <n>` | Single-process timeout (Seconds, Default: 300)**Equivalent to cli `--timeout-per-operator`**;Shell passes through command line parameters, does not depend on an environment variable named `KERNEL_BENCH_TIMEOUT_PER_PROCESS` environment variable |

#### Case Filtering

| Options. | Description |
|------|------|
| `--operator <name>` | Filter by operator name |
| `--case-id <id>` | Filter by case number |

#### Performance configuration

| Options. | Description |
|------|------|
| `--warmup <n>` | Number of warm-ups (Default: 3) |
| `--repeat <n>` | Number of collections (Default: 5) |
| `--no-perf` | Stop performance collection for accuracy verification only |
| `--profiler-level <level>` | Profiler level:`Level1`,`Level2`(Default:`Level1`) |

#### Other options

| Options. | Description |
|------|------|
| `-v, --verbose` | Detailed output |
| `-h, --help` | Display help information |

> Supported by shell `--reports-dir`,`--eval-seed`,`--input-dist` and `--build-timeout`. Required `--op-timeout-sec` / `--no-iterative-compile` / `--eval-code` For other options, directly call CLI;`--no-subprocess-isolation` Not current parameter. Actual supported options are specified in the script and Python CLI `--help` As required.

### Examples

#### Evaluation from source code directory (Recommended)

```bash
# Position parameter method
./scripts/run_evaluation.sh /path/to/ai_ops

# Explicitly specify --source-dir
./scripts/run_evaluation.sh --source-dir /path/to/ai_ops

# Specify operators for evaluation
./scripts/run_evaluation.sh /path/to/ai_ops --operator Exp

# Evaluate a single case
./scripts/run_evaluation.sh /path/to/ai_ops --operator Exp --case-id 1
```

#### Specify evaluation directory

```bash
# Evaluate tasks directory (Default)
./scripts/run_evaluation.sh

# Evaluate specified level directory
./scripts/run_evaluation.sh --task-dir tasks/level1

# Evaluate a single operator directory
./scripts/run_evaluation.sh --task-dir tasks/level1/exp

# Filter by operator name
./scripts/run_evaluation.sh --operator Exp
```

#### Device configuration

```bash
# CPU Evaluation
./scripts/run_evaluation.sh --device cpu --operator Exp

# Evaluation for a single card NPU
./scripts/run_evaluation.sh --device-id 0 --operator Exp

# Multi-card parallel evaluation (automatically detects all available cards)
./scripts/run_evaluation.sh --operator Exp
```

#### Performance configuration

```bash
# Only accuracy verification (disables performance collection)
./scripts/run_evaluation.sh --no-perf --operator Exp

# Customize the number of warm-ups and collections
./scripts/run_evaluation.sh --warmup 5 --repeat 10 --operator Exp

# Use Level2 Profiler (more detailed)
./scripts/run_evaluation.sh --profiler-level Level2 --operator Exp
```

#### View operator information

```bash
# List operators
./scripts/run_evaluation.sh -a list

# View operator details
./scripts/run_evaluation.sh -a info --operator Exp

# View operator details in the Season1 archived task suite
./scripts/run_evaluation.sh -a info --task-dir archives/season1/tasks --operator Mish

# View configuration
./scripts/run_evaluation.sh -a config
```

### Output

Evaluation reports are saved in `reports/` Table of Contents:
- CANN default phased reports are in `cann_correctness_eval_*`,`cann_performance_eval_*`,`cann_final_eval_*`format, with JSON / Markdown / HTML output separately
- Other bench tests are usually located in `reports/<bench_name>/`;`--reports-dir` A specified root directory can be specified
- Whether the report is successful should be determined by combining the exit code, stage status, and failure categories; it cannot be judged solely by checking if the file exists

---

## build_golden_wheel.sh

Golden whl packaging script, packages golden.py functions under tasks/ into a pure Python whl package `cann_bench` whl package
Registered in `torch.ops.cann_bench` A namespace to verify the accuracy consistency between golden (NPU) and golden (CPU, fp64)

### Usage

```bash
# Build all operators and install them
./scripts/utils/build_golden_wheel.sh --install

# Only package specified operators
./scripts/utils/build_golden_wheel.sh --operator Exp --install

# Only package operators at specified levels
./scripts/utils/build_golden_wheel.sh --level 1 --install

# Evaluate through run_evaluation after building
./scripts/run_evaluation.sh --task-dir tasks/level1/exp --no-perf
```

See details in `scripts/utils/build_golden_wheel.py` Complete parameter description in

---

## run_test.sh

Test run script, based on pytest, supports unit tests (ut) and end-to-end tests (e2e)

### Usage

```bash
./scripts/run_test.sh [ut|e2e] [options]
```

- `ut`: Only run unit tests (tests/ut/)
- `e2e`: Only end-to-end tests are performed (tests/ e2e/)
- No specification: Run all tests (ut + e2e); continue with other types of tests if some fail, then summarize and exit with the exit code.

### Command line options

| Options. | Description |
|------|------|
| `-v, --verbose` | Detailed mode, showing the name of each test and the results. |
| `-q, --quiet` | Silent mode, showing only the final statistics. |
| `-k, --keyword <kw>` | Filter tests by keyword (pytest -k). |
| `-f, --file <name>` | Specify the test file (e.g., test_config.py), and the system will automatically locate it in the corresponding tests sub-directory. |
| `-t, --test <spec>` | Specify the test method (e.g., TestConfig:: test_default_config). |
| `-x, --fail-fast` | Stop upon the first failure. |
| `-s, --no-capture` | Do not capture stdout/stderr (for debugging purposes). |
| `-j, --jobs <n>` | Execute in parallel; additional installation is required. `pytest-xdist` |
| `--pdb` | Enter the pdb debugger upon failure. |
| `-h, --help` | Display help. |

Using `-j` Before running the tests, execute in the same Python environment as the tests. `python -m pip install pytest-xdist`The default development dependencies of the repository do not include this plugin. No installation is required for serial execution.

### Examples

```bash
# All tests (ut + e2e).
./scripts/run_test.sh

# Only run unit tests.
./scripts/run_test.sh ut

# Unit tests + detailed mode.
./scripts/run_test.sh ut -v

# Unit tests + filtered by keyword.
./scripts/run_test.sh ut -k "config"

# Specify the test file.
./scripts/run_test.sh ut -f test_config.py

# Specify the test method.
./scripts/run_test.sh ut -f test_config.py -t TestConfig::test_default_config

# End-to-end tests + detailed mode.
./scripts/run_test.sh e2e -v

# All tests + stop upon failure + detailed output.
./scripts/run_test.sh -x -v

# No capture + failure debugging.
./scripts/run_test.sh ut -s --pdb
```

---

## utils/yaml_to_csv.py

Convert cases.yaml to cases.csv format.

### Usage

```bash
python scripts/utils/yaml_to_csv.py <input.yaml> [-o <output.csv>]
```

### Command line options

| Options. | Description |
|------|------|
| `input_file` | Enter the file path of YAML. |
| `-o, --output <path>` | Output the file path of CSV, with the default name but the extension changed to.csv. |

### Examples

```bash
# Convert to CSV with the same name.
python scripts/utils/yaml_to_csv.py tasks/level1/exp/cases.yaml

# Specify the output path.
python scripts/utils/yaml_to_csv.py tasks/level1/exp/cases.yaml -o output.csv
```

---

## utils/yaml_block_to_flow.py

Convert the block format array in the YAML file to flow format.

### Usage

```bash
python scripts/utils/yaml_block_to_flow.py <input.yaml> [-o <output.yaml>] [-s <style>]
```

### Command line options

| Options. | Description |
|------|------|
| `input_file` | Enter the file path of YAML. |
| `-o, --output <path>` | Output the file path of YAML, default to output to the console |
| `-i, --indent <n>` | Number of indentation spaces (Default: 2) |
| `-s, --style <style>` | Conversion style:`all`(All lists),`selective`(Only simple lists),`smart`(Smart selection), Default:`selective` |

### Examples

```bash
# Convert to flow format (Output to console)
python scripts/utils/yaml_block_to_flow.py cases.yaml

# Save to file
python scripts/utils/yaml_block_to_flow.py cases.yaml -o cases_flow.yaml

# Convert all lists to flow format
python scripts/utils/yaml_block_to_flow.py cases.yaml -s all

# Smart conversion
python scripts/utils/yaml_block_to_flow.py cases.yaml -s smart
```

---

## Script comparison

| Scripts | Purpose | Underlying entry point | Input | Output |
|------|------|----------|------|------|
| `run_evaluation.sh` | Complete evaluation of AI operator | `src/kernel_eval/cli.py` | Source code directory of AI / tasks directory | Evaluation report |
| `run_test.sh` | Tests (ut/ e2e) | pytest | tests/ut + tests/ e2e directory | pytest output |
| `utils/build_golden_wheel.sh` | Packaging Golden whl | `scripts/utils/build_golden_wheel.py` | tasks directory | cann_bench whl |
| `utils/gen_report.sh` | Generate evaluation report | `kernel_eval.report.html_generator` | eval JSON file | HTML report |

**Responsibilities of the underlying entry point**:

| Entrance point | Responsibilities | Core capabilities |
|------|------|----------|
| `cli.py` | **Evaluation core** | `--task-dir`Multi-card parallelization`--no-perf`,`--source-dir`,`--profiler-level` |

**Unified parameter description**:

`run_evaluation.sh` Support the following parameters:

| Parameter | Description |
|------|------|
| `--task-dir <path>` | Specify the evaluation directory. Write evaluations by level `tasks/levelN` (This script does not have) `--level`(See explanation below) |
| `--device-id <id>` | Single-card mode: Specify the device; if not specified, multiple cards will run in parallel |
| `--processes-per-card <n>` | Number of processes per card when multiple cards run in parallel |
| `--warmup <n>` | Number of warm-ups |
| `--repeat <n>` | Number of collections |
| `--no-perf` | Disable performance collection, only accuracy verification |
| `--operator <name>` | Filter by operator name |
| `--profiler-level <level>` | Profiler level (Level1 / Level2) |

**About `--level`**: `kernel_eval` of `eval` / `list` / `info` The three sub-commands include `--level`, but
`run_evaluation.sh` **None** In the default combination of --NPU + cann, it is distributed to `kernel_eval.staged_eval`,
The latter's parameter list does not contain `--level`. Please use this script for level-based evaluation `--task-dir tasks/levelN`; required
`--level` Directly call when needed `python -m kernel_eval.cli eval --level N`.

---

## Related documents

- [Evaluation benchmark specifications](../docs/spec/benchmark_spec_en.md)
- [Evaluation engineering design](../docs/design/evaluator_design_en.md)
- [Performance collection design](../docs/design/perf_collection_design_en.md)
- [Quick start guide](../docs/guide/quick_start_en.md)
