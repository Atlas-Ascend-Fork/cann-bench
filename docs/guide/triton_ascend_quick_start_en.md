# Verify Triton-Ascend

Use this guide to check whether CANN Bench can run Triton operators, even if you are new to operator development.

## How It Works

Submit Triton operators as a standard `cann_bench` Python wheel:

```text
cann_bench.exp(x)
  -> The Python wrapper allocates the output tensor
  -> _exp_kernel[grid](...) compiles on the first specialization and reuses the cached result on later calls
  -> The kernel runs on an Ascend NPU
  -> CANN Bench compares the result with Golden and collects profiler data
```

CANN Bench does not need a separate Triton runner. The evaluation image supplies a Triton-Ascend compiler and runtime that match CANN.
For the complete call chain and source code, see
[CANN Bench Triton-Ascend Integration](../design/triton_ascend_integration_implementation_en.md).

## 1. Build the Environment

The CANN 9.0.0 and Triton-Ascend 3.2.1 commands below document a historical standalone JIT smoke test. They do not specify the minimum requirements for the current full evaluation workflow. The `docker/dev` image now defaults to CANN 9.1.0. Before running the ACLNN sample and supported kernels in CANN Bench, verify the software combination using the [current environment guide](quick_start_en.md) and the [Docker development image guide](../../docker/dev/README_en.md). Then validate it on the target hardware. Passing the standalone Triton smoke test does not validate the full evaluation harness.

```bash
cd docker/dev
docker build --network=host \
  --build-arg CANN_VERSION=9.0.0 \
  --build-arg DEVICE=950 \
  --build-arg TRITON_ASCEND_VERSION=3.2.1 \
  -t cann-bench:cann9.0.0-950-triton3.2.1 .
```

For a 910B environment, change `DEVICE=950` to `DEVICE=910b`.

## 2. Run the Environment Smoke Test

```bash
IMAGE=cann-bench:cann9.0.0-950-triton3.2.1 bash run.sh smoke
```

The smoke test checks imports, uses JIT to compile a vector addition kernel, and runs the kernel. On success, look for the following output:

```text
[OK]   [5] triton-ascend 3.2.1, target=..., vector add passed
ALL CHECKS PASSED
```

## 3. Run the Exp Sample

From the repository root, first run an accuracy case:

```bash
./scripts/run_evaluation.sh \
  --bench-name cann \
  --source-dir examples/triton_ascend_cann_example \
  --task-dir tasks/level1/exp \
  --operator Exp \
  --case-id 1 \
  --device-id 0 \
  --processes-per-card 1 \
  --no-perf
```

Example of successful output:

```text
Scanned cann_bench APIs:
  1. exp(...)

level1/exp_1: ... float16[y]: ... MERE=0.000000, MARE=0.000000
```

Then enable performance collection:

```bash
./scripts/run_evaluation.sh \
  --bench-name cann \
  --source-dir examples/triton_ascend_cann_example \
  --task-dir tasks/level1/exp \
  --operator Exp \
  --case-id 1 \
  --device-id 0 \
  --processes-per-card 1 \
  --warmup 3 \
  --repeat 5
```

The accuracy check must pass, and the measured duration must not be `N/A`. The `kernel_details.csv` file in the profiler archive
must include `_exp_kernel`.

## 4. Set Up a Local Python Environment

When you are not using Docker, install the optional dependencies in a separate virtual environment:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements-triton.txt
```

Check that Triton loads the NPU backend:

```bash
.venv/bin/python -c \
  'from triton.runtime import driver; print(driver.active.get_current_target())'
```

The `backend` value in the output must be `npu`.

## 5. Troubleshooting

### Imports Succeed but Kernel Compilation Fails

The Triton-Ascend wheel includes the NPU-IR compiler components. If CANN and Triton-Ascend do not match,
compilation can fail at `bishengir-compile` or `bisheng`. Verify that you are using the CANN 9.0.0 release
with Triton-Ascend 3.2.1, then run the image smoke test. A successful import alone does not validate the environment.

### The Scan Finds Operators from an Earlier Submission

Check the installation path in the log. It must point to the new wheel in the current Python environment. CANN Bench installs the submission with
`--force-reinstall --no-deps` so that an older package with the same `cann_bench==1.0.0` version does not shadow it.

### The Accuracy Check Passes but the Duration Is `N/A`

The `--no-perf` mode does not collect timings. Rerun without that option, then check
`prof_data/.../kernel_details.csv` in the report directory for the candidate Triton kernel.
