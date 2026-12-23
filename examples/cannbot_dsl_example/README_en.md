# CANNBot DSL Example

This sample shows how to develop Ascend NPU operators with CANNBot-DSL. Write operators in Python using JIT compilation without a build system such as CMake, then package them as `cann_bench` for evaluation.

The DSL implementation provides two lightweight elementwise operators, `add` and `sqrt`. They demonstrate the project structure and run a smoke test of the cann-bench evaluation pipeline using the fixture tasks under `examples/tasks/`.

## Directory Structure

```text
cannbot_dsl_example/
├── build.sh            # Build script generates dist/cann_bench-1.0.0-*.whl
├── setup.py            # Packaging configuration (find_packages automatically discovers modules)
└── cann_bench/         # Python package
    ├── __init__.py     # Export operator APIs (add, sqrt)
    ├── add.py          # Add operator (@host/@kernel implemented by JIT)
    └── sqrt.py         # sqrt operator (@host/@kernel implemented by JIT)
```

## Prerequisites

- Python 3.10 ~ 3.12
- Ascend 950PR / 950DT NPU
- The CANN toolkit is installed, and its environment variables are sourced in the current shell:

  ```bash
  source "${CANN_INSTALL_DIR:?Set CANN_INSTALL_DIR to the CANN installation path}/set_env.sh"
  ```

- Install `torch` and `torch_npu`.
- Install `cannbot-dsl` 0.7.0:

  - This wheel is not available in the public pip repository.
  - Download the matching wheel from the artifacts directory on the CANNBot-DSL CI dashboard at <http://60.204.199.242/>, then run:

  ```bash
  pip install "${CANNBOT_DSL_WHEEL:?Set CANNBOT_DSL_WHEEL to the downloaded wheel path}"
  ```

## Build Instructions

In the root directory of the project (`examples/cannbot_dsl_example`), execute:

```bash
bash build.sh
```

After successful construction, the required wheel packages for evaluation will be generated in the `dist/` directory:

```text
dist/cann_bench-1.0.0-*.whl
```

## Evaluation Method

In the root directory of the cann-bench repository, execute:

```bash
./scripts/run_evaluation.sh --source-dir examples/cannbot_dsl_example --task-dir examples/tasks/level2/add --device-id 0
./scripts/run_evaluation.sh --source-dir examples/cannbot_dsl_example --task-dir examples/tasks/level1/sqrt --device-id 0
```

Brief description of the evaluation process:

1. Call the `build.sh` within the project to build the wheel (generate `dist/cann_bench-1.0.0-*.whl`);
2. Install this wheel in the current Python environment;
3. `import cann_bench`, automatically discover APIs with the same name according to the task schema (such as `cann_bench.add`,`cann_bench.sqrt`);
4. Run the reference implementation and sample implementation on the specified device for accuracy comparison and performance scoring.

## Important constraint: The host side must not rely on other kernels

**The code on the operator host side is not allowed to call built-in torch kernels (such as `torch.nn.functional.pad`,`torch.zeros`,`copy_` ) to perform GM alignment padding or other calculations.** This is the submission requirement of benchsite (the operator must be self-contained and not rely on other kernel implementations); at the same time, built-in kernels like PadV3 do not have corresponding binaries in the runner's CANN 9.1.0 / 950PR environment, and calling them will directly result in an error.

The correct approach is: Do not perform any padding on the host side, directly pass `x.reshape(n)` and `out.reshape(n)` to the DSL kernel; the end-block alignment is handled by DSL's `tile_slice` tail-aware cropping (automatically shifting the last block when it is less than a full tile) combined with the `mask_counter` / `update_mask` mask processing within the kernel. Both sample operators in this project are implemented in this way, and can be directly referenced.

## Key points of standard writing

`add.py` / `sqrt.py` Follow the following standard practices, and implement new operators accordingly:

1. **Query the core count dynamically**: Obtain the launch block_dim from `cannbotdsl.get_platform_info().core_num` at runtime to detect the stream's core quota. Do not hardcode it.
2. **Dynamic shapes**: Do not embed a shape as a Python integer in the kernel. That causes recompilation for each shape. Use `cannbotdsl.compile(host_fn, TensorSpec((Dim("n"),), dtype), ...)` for ahead-of-time compilation and pass the shape at runtime. One compiled artifact serves all shapes.
3. **Compilation cache**: The in-memory cache is enabled by default. Set `CANNBOTDSL_CACHE_DIR` before importing cannbotdsl (the sample defaults to `~/.cache/cannbotdsl`) to reuse the on-disk cache across processes and evaluation runs.

## New operator steps

Using `add` For examples, adding a new operator only requires four steps:

### Step 1: Create a new operator file

In `cann_bench/` Create a new operator file in the directory, for example:

```text
cann_bench/<op>.py
```

### Step 2: Implement the kernel and Python API

In the new file, use the CANNBot-DSL `@host` and `@kernel` decorators to implement the kernel and Python API. Match the API signature to the corresponding task's proto.yaml schema. For `add`, the schema is:

```text
add(Tensor x1, Tensor x2) -> Tensor y
```

where:

- `add` adds `x1` and `x2` elementwise and returns one tensor, `y`.
- Elementwise operators do not require extra parameters such as `epsilon`.

### Step 3: Register and Export New Operators

Edit `cann_bench/__init__.py`Import and export new operator APIs in this file (such as `add`,`sqrt`), so that `import cann_bench` can directly access the corresponding APIs.

### Step four: Rebuild

Execute in the root directory of the project:

```bash
bash build.sh
```

No modifications required `setup.py` or `build.sh`:`setup.py` Using `find_packages` Automatically discover new modules, and after rebuilding, the new operators can be packaged into a wheel.
