# CANN Bench: Benchmarking for CANN

English | [简体中文](./README.md)

CANNBot is the infrastructure agent layer for the [CANN](https://www.hiascend.com/eng/cann) community. It uses agents for operator development with Ascend C, PyPTO, TileLang, and Triton, as well as model migration and inference optimization. It also extends to other CANN development scenarios, such as graph mode and Runtime.

This repository (cann-bench) hosts CANNBot's benchmarks. The repository group also includes [cannbot](https://gitcode.com/cann/cannbot), [cannbot-skills](https://gitcode.com/cann/cannbot-skills), [cannbot-knowledge](https://gitcode.com/cann/cannbot-knowledge), [cannbot-dsl](https://gitcode.com/cann/cannbot-dsl/blob/master/README_en.md), and [cannbot-sentry](https://gitcode.com/cann/cannbot-sentry), as shown below.

![CANNBot repository map](docs/figures/cannbot-repo-map_en.png)

CANN Bench evaluates how well AI handles CANN coding tasks, including operator generation and optimization. It supports model selection and training evaluation, standardizes quantitative evaluation, and identifies gaps in agent capabilities. The goal is to provide a common platform for tracking how AI capabilities in CANN evolve.

📖 [Read the full technical report](docs/technical-report.pdf)

## 👋 Task Description

The benchmark evaluates the ability of AI models to generate Ascend C operator code. Season 2 is the current suite, with 60 operators grouped into five levels by complexity. The original 53 tasks are archived in [Season 1](archives/season1/README_en.md). For the current suite, platform limitations, and performance data status, see the [Season 2 migration notes](docs/guide/season2_migration_en.md).

- **Level 1**: Basic Operators (Element-wise, Activation)
  Basic element-wise computations, such as Exp and SwiGLU
- **Level 2**: Intermediate Operators (Normalization, Reduction, Gather/Scatter)
  Multiple inputs, lightweight broadcasting, reductions, and indexing, such as Gather, Softmax, and ImageResizeNormalize
- **Level 3**: Advanced Operators (Conv, Pooling, MoE)
  Multidimensional reductions and a choice of tiling strategies, such as TopK, Conv2D, Matmul, and NMS
- **Level 4**: Complex Operators (Attention, RNN)
  Matrix operations, multi-operator fusion, and complex data flows, such as LSTM, SelectiveScan, and LinearCrossEntropy
- **Level 5**: Challenge Operators (Stateful / Sparse Attention / Tensor Programs)
  Complex data dependencies, coordination across stages, or data-driven control flow, such as KimiDeltaAttention, LactTttChunk, and TensorProgramVm

## ⚖️ Evaluation

### Three-Layer Evaluation Framework

- **Data Layer**: Benchmark tasks (operator descriptions, Golden implementations, test cases, and generalization validation sets)
- **Evaluation Layer**: Evaluation criteria (compilation correctness, functional accuracy, and performance optimization)
- **Application Layer**: Evaluation reports, CI pipelines, issue resolution, and the evaluation results website

### Core Evaluation Metrics

| Dimension | Metric | Weight | Description |
| --------- | ------ | ------ | ----------- |
| Compilation Correctness | Pass/Fail | w_c=0.2 | Whether compilation succeeds (once per operator). |
| Functional Correctness | Accuracy case pass | w_f=0.3 | Whether each case meets the accuracy standard. |
| Performance Optimization | Performance case score (HAP) | w_p=0.5 | See the formula below. |

**Per-Case HAP (Hardware-Anchored Performance)**: HAP scores a candidate kernel against the theoretical hardware performance upper bound $T_{\text{HW}}$, which serves as its anchor.

$$
\text{HAP}_i = \frac{T_{\text{baseline},i} - T_{\text{HW},i}}{(T_{\text{cand},i} - T_{\text{HW},i}) + (T_{\text{baseline},i} - T_{\text{HW},i})}
$$

For the same hardware and test case, `T_cand` is the measured runtime of the candidate kernel. `T_baseline` (`baseline_perf_us`) is the reference runtime, and `T_HW` (`t_hw_us`) is the theoretical minimum runtime estimated by the hardware model. The benchmark provides the last two values for each hardware platform. For the main suite, see [tasks/metadata](tasks/metadata).

An **AI baseline** is an AI-generated reference implementation that has not been extensively tuned. When its measured runtime is the baseline, a speedup above 1 means the candidate runs faster. Some reference implementations combine multiple operators because of PyTorch API limitations.

For example, suppose a case has a baseline runtime of 90 μs, a theoretical minimum runtime of 30 μs, and a measured candidate runtime of 45 μs.

| Per-Case Metric | Sample Computation | Interpretation |
| --- | --- | --- |
| Speedup Relative to Baseline | `T_baseline / T_cand = 90 / 45 = 2.00×` | The candidate takes half as long as the baseline. |
| Theoretical Speedup | `T_HW / T_cand = 30 / 45 ≈ 0.67×` | The candidate takes 1.5 times the theoretical minimum runtime. |
| HAP (Formula Above) | `(90 - 30) / ((45 - 30) + (90 - 30)) = 0.80` | A performance score, not a speedup ratio. |

**How do you verify the baseline source?** Check how the reference implementation was generated and how the baseline runtime was obtained separately. Read the benchmark documentation and the source fields in its metadata. For example, the [Season 2 910c metadata](tasks/metadata/910c.json) lists cases with estimated baseline runtimes in `imputed_baseline_cases`. Its `imputed_baseline_formula` sets the imputed baseline runtime to 3 times the theoretical minimum runtime before rounding. The baseline's own theoretical speedup is therefore about 1/3. This estimation rule does not limit the candidate's speedup.

MC2 A5 has 300 fixed measured baselines for 950DT and 180 for 950PR. The theoretical lower bound `t_hw_us` and measured runtimes are maintained separately. For sources, applicability, and self-check commands that do not require an NPU, see the [MC2 A5 model notes](docs/hap_thw_model/mc2_a5_en.md).

> **HAP is a saturating metric, not a speedup.** It measures how close a candidate kernel is to the theoretical hardware performance limit, not how much faster it is than the baseline. If the baseline itself is slow ($T_{\text{baseline}} \gg T_{\text{HW}}$), HAP approaches 1 even for very large speedups over that baseline. HAP exceeds 1 only when $T_{\text{cand}} < T_{\text{HW}}$ (faster than the theoretical hardware limit).
>
> **Boundary and invalid values.** The current implementation returns `None` and excludes a case from performance scoring if an anchor is invalid ($T_{\text{cand}} \le 0$ or $T_{\text{HW}} \le 0$). It also excludes the case when the denominator $(T_{\text{cand}}-T_{\text{HW}}) + (T_{\text{baseline}}-T_{\text{HW}}) \le 0$, which is rare. For example, this can occur when $T_{\text{baseline}} \approx T_{\text{HW}}$ and $T_{\text{cand}} < T_{\text{HW}}$. It **never outputs $\pm\infty$ or a negative score**.
> ![Sample HAP curve](docs/figures/perf_score_en.png)
> **Composite Score per Operator**:

$$
\text{EachOperatorScore} = \left[ w_c \cdot \delta_{\text{pass}} + \sum_{i \in \text{cases}} \frac{\delta_{\text{accuracy},i} (w_f + w_p \cdot \text{HAP}_i)}{|\text{cases}|} \right] \cdot 100
$$

- In the usual physically valid range $T_{\text{cand}} \ge T_{\text{HW}}$, a full operator score is about 100. If a candidate is faster than the theoretical hardware limit ($T_{\text{cand}} < T_{\text{HW}}$), HAP is not capped, and the operator score **can exceed 100**. A compilation failure sets `δ_pass=0`, so the entire operator scores 0. An accuracy failure only removes that case's contribution (`δ_accuracy,i=0`), and the HAP computation uses the total number of cases.
- **Compilation Failures (Whole-Batch Zero, No Isolation or Recovery)**: When `build.sh` compiles multiple operators in one submission, a failure gives **all operators in the submission a compilation failure and a score of 0**. The framework summarizes errors (see `_compile.log`) but **does not isolate failed operators or modify submitted source code**. This supports **parallel evaluation**. The earlier iterative isolation approach moved or recompiled source code, creating serial dependencies between operators. Operators can now compile and run evaluations independently in parallel. Runtime and functional failures still use case-level isolation. On compilation failure, the evaluation process **returns a nonzero exit code** for CI/CD, and the report assigns the affected operators 0 and includes a compilation error summary. See [docs/spec/benchmark_spec.md §4.3](docs/spec/benchmark_spec_en.md).
  > ⚠️ **Verify compilation locally before submitting** (run `bash build.sh` and check for compilation errors). If any operator fails to compile, the **entire batch scores 0**. This is an easy way to lose points through oversight.
  >
- Level-N score = sum of EachOperatorScore for operators in that level
- Total benchmark score = sum of EachOperatorScore for all operators (= Level1 + Level2 + Level3 + Level4 + Level5)

## 🔍 Directory Structure

```text
cann-bench/
├── tasks/                  # Main suite (algo desc / golden / cases / proto).
│   ├── level1/             # L1 basic operators (Elementwise / Activation).
│   ├── level2/             # L2 intermediate operators (Norm / Reduce / Gather/Scatter).
│   ├── level3/             # L3 advanced operators (Conv / Pool / MoE).
│   ├── level4/             # L4 complex operators (Attention / RNN).
│   └── level5/             # L5 challenge operators.
├── archives/season1/tasks/ # Original 53 tasks and metadata; not the default suite.
├── bench_lab/              # Experimental tasks; move them to tasks after local tests pass.
├── examples/               # Operator project samples and benchmark task samples.
│   ├── aclnn_launch_example/    # ACLNN custom operator sample.
│   ├── direct_launch_example/   # Direct launch operator sample.
│   ├── tasks/                    # Benchmark task samples (add/sqrt fixtures for pipeline validation).
│   ├── tilelang_cann_example/   # TileLang → CANN operator sample.
│   ├── triton_ascend_cann_example/ # Triton-Ascend → CANN operator sample.
│   ├── cannbot_dsl_example/     # CANNBot-DSL operator samples (add/sqrt, with examples/tasks for pipeline smoke tests).
│   └── stanfordbench_example/   # Stanford benchmark sample.
├── docker/                 # Images.
│   ├── eval/               # Evaluation image: run with Docker (pinned harness + tasks).
│   ├── base/               # Toolkit-only base (FROM for eval).
│   └── dev/                # Full AscendHub CANN image for interactive and CI debugging.
├── docs/                   # Specifications / designs / guides.
├── scripts/                # Evaluation and test entry points.
│   ├── run_evaluation.sh   # AI operator evaluation (compile → install → evaluate).
│   ├── run_test.sh         # Test entry point (unit and E2E tests).
│   └── utils/              # Utilities.
│       ├── gen_report.sh   # Generate an evaluation report from JSON.
├── src/                    # Source code.
│   ├── kernel_eval/        # Operator evaluation module (CLI / data / evaluation / reports / security).
│   └── auto_pipeline/      # Operator generation pipeline (core / prompt / generator / converter).
├── tests/                  # Test code (including docs/test_report.md).
├── requirements.txt        # Python dependencies.
├── LICENSE                 # License.
└── README.md               # Chinese version of this document.
```

## 🔧 Setup

### Environment Requirements

- 910B / 910_93 / 950 development environment
- **CANN 9.1.0 or later**. For installation, see [CANN Installation and Deployment](https://www.hiascend.com/en-sg/cann/download). Select a **weekly build** for development or to try the latest features on master. Select a **stable release** to use a published version. Both must meet this repository's minimum version requirement.

  Select packages for your product, CPU architecture, and operating system, and follow the installation commands on the page. Evaluation requires the NPU driver, the CANN toolkit package, and a CANN ops package for your chip. After installation, configure the environment variables:

  ```bash
  # This example uses the default installation directory. Adjust the path if necessary.
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  # Or set the CANN installation directory explicitly so the build scripts can find the toolchain.
  export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
  ```

  > **Why CANN 9.1.0 or later is required**: The operator code in the ACLNN sample ([examples/aclnn_launch_example/](examples/aclnn_launch_example/README_en.md)) includes `aclnn_kernels/contiguous.h`, which is available only in CANN 9.1.0 or later. If `ASCEND_HOME_PATH` points to CANN 9.0.1 or another older version, `cann_bench_utils` and the ACLNN sample fail to compile. Switch to 9.1.0 or later and source the corresponding `set_env.sh` again. (CMake 3.31 or later also passes `--dependency-file` to the linker by default. The bisheng linker does not support this option. The build scripts include a workaround; see `src/cann_bench_utils/QUICKSTART.md`.)
  >

**Basic Dependencies:**

- python >= 3.7.0
- gcc >= 7.3.0
- cmake >= 3.16.0
- dos2unix
- make
- patch

## 🚀 Quick Start

> **Before running an evaluation**: The [evaluation inputs and API specification](docs/spec/submission_spec_en.md) covers source directories, build outputs, API discovery, and auto-pipeline checks. The [operator submission and prohibited behavior rules](docs/guide/submission_rules_en.md) cover detection scope, submission requirements, violation handling, and samples. Submissions to `cannbench.com` must also meet that site's ZIP upload limits.

### 1. Configure the Environment

1. **Clone the Repository**

   ```bash
   git clone https://gitcode.com/cann/cann-bench.git
   cd cann-bench
   ```

2. **Install Dependencies**

- Install the CANN development environment (**9.1.0 or later**; see "Environment Requirements" above) and the TorchNpu extension.
- Install the Ascend C operator development toolchain.

```bash
# Install dependencies.
pip install -r requirements.txt
```

### 2. Generate Operator Code

Use the operator project samples in examples to generate an Ascend C operator project from the operator description (for example, `generated_project/`).

- **ACLNN Operator Project Sample**: [examples/aclnn_launch_example/](examples/aclnn_launch_example/README_en.md)
- **Direct Launch Operator Project Sample**: [examples/direct_launch_example/](examples/direct_launch_example/README_en.md)

### 3. Run the Evaluation

1. **Prepare the Test Cases**
   `tasks/levelN/<op>/` already includes `proto.yaml`, `golden.py`, `cases.yaml`, `cases.csv`, and `desc.md`. Do not generate them again.
2. **Run the Evaluation** in one of two ways:

   **A. Docker (Recommended)**: The image pins the harness and `tasks/`, and the tag identifies
   the benchmark version. No local CANN/torch_npu installation is required. Mount only the submission source and report directories:

   ```bash
   # Set OPERATOR_NAME to operator.name from proto.yaml in the current benchmark.
   bash docker/eval/build.sh                              # First run: build the evaluation image.
   bash docker/eval/run.sh generated_project              # Run the evaluation.
   bash docker/eval/run.sh generated_project --operator "$OPERATOR_NAME" --no-perf
   ```

   See [docker/eval/README.md](docker/eval/README_en.md) for details.

   **B. Run the Script Directly** (requires a local CANN development environment):

   ```bash
   # Evaluate the AI-generated source tree (scan, compile, install, and evaluate automatically).
   ./scripts/run_evaluation.sh --source-dir generated_project

   # Or use a positional argument.
   ./scripts/run_evaluation.sh generated_project
   ```

   Reports go to `reports/` (`reports/<bench_name>/` for other benchmark suites). File names follow `<bench>_<stage>_eval_<*timestamp*>.{json,md,html}`. Staged cann evaluation produces `cann_correctness_eval_*`, `cann_performance_eval_*`, and `cann_final_eval_*`.

   For more options, see [docs/guide/quick_start_en.md](docs/guide/quick_start_en.md).

   For tasks with expensive CPU references, such as LCE, explicitly select a prebuilt input and reference output cache.
   This is disabled by default and does not change the accuracy checks. For the container format, dtype policy, and build and usage commands, see the
   [optional tensor cache](docs/design/tensor_cache.md).
3. **Generate an Evaluation Report** (from existing JSON)

   ```bash
   # Use the default template (tasks/description.html).
   ./scripts/utils/gen_report.sh reports/cann/eval_xxx.json

   # Specify a custom template.
   ./scripts/utils/gen_report.sh --json eval.json --template custom/index.html
   ```

## 📋 Test Case Structure

Each operator directory contains the following inputs for operator development:

| File | Description |
| ---- | ----------- |
| `cases.csv` | Test cases in CSV format. |
| `cases.yaml` | Test cases in YAML format (same content as CSV, easier for agents to read). |
| `golden.py` | PyTorch reference implementation for verifying results. |
| `proto.yaml` | Operator prototype definition. |
| `desc.md` | Detailed operator description. |

### Operator Project and Benchmark Task Samples

The project provides several samples:

**Operator Implementation Samples** (how to write an operator):

1. **ACLNN Launch Sample**: [examples/aclnn_launch_example/](examples/aclnn_launch_example/README_en.md)
2. **Direct Launch Sample**: [examples/direct_launch_example/](examples/direct_launch_example/README_en.md)
3. **Triton-Ascend Submission Sample**: [examples/triton_ascend_cann_example/](examples/triton_ascend_cann_example/)
4. **CANNBot-DSL Operator Sample**: [examples/cannbot_dsl_example/](examples/cannbot_dsl_example/README_en.md). Implements add/sqrt with CANNBot-DSL and runs through the pipeline with the fixture below.

**Benchmark Task Samples** (how to evaluate an operator):

5. **Benchmark Task Fixture**: [examples/tasks/](examples/tasks/README_en.md). Provides definitions for two lightweight operators, Add and Sqrt (proto.yaml + golden.py + cases.yaml + metadata/), to verify the evaluation pipeline.

To use a custom operator, follow the ACLNN sample's [installation and usage instructions](examples/aclnn_launch_example/README_en.md#installation-and-usage) to build the sample and install the `.run` package and wheel.

Load the installed vendor environment in the current terminal before starting Python. The following commands use the default `custom_ops`. For a custom installation path or vendor name, adjust the commands to match the `.run` output:

```bash
# First source set_env.sh for your CANN version and verify that ASCEND_HOME_PATH is set.
export CANN_BENCH_VENDOR_DIR="${ASCEND_OPP_PATH:-${ASCEND_HOME_PATH}/opp}/vendors/custom_ops"
source "${CANN_BENCH_VENDOR_DIR}/bin/set_env.bash"
```

The environment that the evaluation script loads in its process does not propagate back to your terminal. Even if evaluation installed the `.run` package, configure each new terminal before running the code below outside the script. If an older installation lacks `set_env.bash`, follow the sample's [installation and usage instructions](examples/aclnn_launch_example/README_en.md#installation-and-usage) to set `LD_LIBRARY_PATH` and `ASCEND_CUSTOM_OPP_PATH` manually.

```python
import torch
import torch_npu
import cann_bench

x = torch.randn(10, 32, dtype=torch.float32).npu()
y = torch.randn(10, 32, dtype=torch.float32).npu()
expected = x.cpu() + y.cpu()  # Use the CPU reference so a vendor operator with the same name cannot affect native NPU addition.
result = cann_bench.add(x, y)
torch.testing.assert_close(result.cpu(), expected)
```

Manually loading the vendor environment leaves `ASCEND_CUSTOM_OPP_PATH`, `LD_LIBRARY_PATH`, and related settings in the current terminal. An operator library with the same name can affect later native NPU calls and cause a segmentation fault. Before running another evaluation (including Golden self-validation) or `bash scripts/run_test.sh`, use a [clean session](docs/guide/quick_start_en.md#evaluation-session) that loads only the required Python and base CANN environment.

> ⚠️ **Precaution: `cann_bench` package name conflict**. This repository has two Python packages named `cann_bench`. They are **mutually exclusive**. Install only one at a time:
>
> - **Golden Reference Wheel**: `./scripts/utils/build_golden_wheel.sh` packages golden.py from `tasks/` as a pure Python package. It provides the current suite's Golden operators (registered with `torch.ops.cann_bench`) and is only for Golden self-validation.
> - **ACLNN Sample Wheel**: [examples/aclnn_launch_example/](examples/aclnn_launch_example/README_en.md) builds this wheel (`dist/cann_bench-*.whl`), which provides custom operators such as `cann_bench.add` and `cann_bench.sqrt`.
>
> `run_evaluation.sh --source-dir ...` (or the same command with a positional source directory) first uninstalls
> `cann_bench` and `cann_bench_golden` from the current Python environment, including manually installed wheels, to avoid operator registration conflicts.
> It does not restore those packages after evaluation succeeds or fails. Before later running without `--source-dir`,
> reinstall the wheel that provides your operator. For Golden self-validation, run `./scripts/utils/build_golden_wheel.sh --install`.
> For a custom implementation, use `python -m pip install --force-reinstall --no-deps /path/to/cann_bench.whl`
> (substitute the actual wheel path), or continue to evaluate with `--source-dir`.
>
> If the Golden wheel is installed, calling `cann_bench.add()` raises `module 'cann_bench' has no attribute 'add'`. Uninstall the Golden wheel and install the ACLNN sample wheel, or add the sample project directory to `PYTHONPATH` to import the correct package:
>
> ```bash
> pip uninstall -y cann_bench
> pip install examples/aclnn_launch_example/dist/cann_bench-*.whl
> # Or use PYTHONPATH to import the sample package after building the sample.
> export PYTHONPATH="$(pwd)/examples/aclnn_launch_example:${PYTHONPATH}"
> ```

## 👥 Community Contributions

Contribute new benchmark tasks to expand CANN coverage. The following steps describe how to contribute a benchmark task:

### Contribution Workflow

1. **Create the Operator Directory**
   Create a directory under `tasks/levelN/` (for example, `tasks/level2/my_op/`). Alternatively, start in `bench_lab/` and open a PR to move the task into the main suite after tests pass. See [docs/guide/contributing.md](docs/guide/contributing_en.md) for details.
2. **Prepare the Core Files**. Include the following inputs in each operator directory:

   | File | Description |
   | ---- | ----------- |
   | `proto.yaml` | Operator prototype, including input and output tensor shapes, data types, and attributes. |
   | `golden.py` | PyTorch reference implementation for functional verification. It must cover every test scenario. |
   | `desc.md` | Detailed operator documentation, including the description, formulas, implementation constraints, and references. |
   | `cases.csv` or `cases.yaml` | Test cases with input shapes, dtypes, attributes, and value ranges (YAML is recommended). Performance baselines are kept in `<bench>/metadata/<hardware>.json`. |
3. **Open a PR**. Submit the operator directory to the upstream repository and include:

   - Complete operator evaluation files
   - A brief description and test results
   - (Optional) A proposed operator difficulty level (Level 1-4)

### Contribution Requirements

- **Operator Prototype**: Follow Ascend C operator development requirements and support features such as dynamic shapes and data type compatibility.
- **Reference Implementation**: Use official PyTorch APIs and verify correct operation in CPU/NPU environments.
- **Test Cases**: Cover typical scenarios.
- **Documentation**: Explain the operator, its use cases, and how it differs from similar operators.

## 🛣️ Roadmap

- Evaluation Infrastructure

  - [ ] Build a CI pipeline for continuous evaluation
  - [ ] Launch the official evaluation website
  - [ ] Visualize results and provide easy-to-use analysis tools
- Benchmark Suites

  - [ ] Cover more operator types
  - [ ] Build separate leaderboard suites by domain, use case, and operator characteristics
- Evaluation Standards

  - [ ] Develop accuracy standards and metrics
  - [ ] Develop methods for theoretical performance evaluation
  - [ ] Refine the scoring algorithm (operator leveling and classification) to assess generation capabilities
  - [ ] Develop an anti-cheating system

## 🪪 License

CANN Open Software License Agreement Version 2.0
