# Implementation and operation principle of CANN Bench for Triton-Ascend integration

## 1. Conclusion

CANN Bench does not directly call the Triton compiler, nor does it add anything new `TritonRunner`. It treats the user-submitted
Triton operators as ordinary Python callables: installs the user's `cann_bench` wheel, finds
`cann_bench.exp`, places the input into NPU, and then executes:

```python
outputs = func(**updated_params)
```

What is inside the user function `_exp_kernel [grid](...)` is the boundary for entering Triton-Ascend JIT and NPU launch
.`@triton.jit` Only create `JITFunction`when importing modules, no immediate generation of NPU binary
Only query the cache and compile as needed during the first launch of a certain specialization

This approach follows the existing submission contract: user submission `cann_bench` wheel, CANN Bench invocation
Public Python functions; the differences in compilation and launch between Triton-Ascend are left to the user wrapper and platform runtime.

## 2. End-to-end invocation chain

```text
*User source code directory*
  |
  *| build.sh: Only packages Python source code, does not compile NPU kernel*
  v
cann_bench-1.0.0-py3-none-any.whl
  |
  | pip install --force-reinstall --no-deps
  v
*Import cann_bench -> Scan public callable -> Match proto.yaml*
  |
  | OpRunner: outputs = func(**updated_params)
  v
cann_bench.exp(x, base, scale, shift)
  |
  | _exp_kernel[grid](...)
  v
JITFunction.run
  *|-- In-process cache hit ---------------------------> Launch*
  *`-- Missed hit -> triton.compiler.compile*
                  *|-- Disk cache hit --------------> Load + Launch*
                  *`-- Missed hit -> TTIR -> ttadapter -> npubin*
                                                -> load -> NPU stream
```

There are two "compilation" processes with similar names but different functions:

| Stage | Trigger location | Actual execution |
|---|---|---|
| Submission construction | `bash build.sh` | Setuptools process `.py` Encapsulating files into wheels |
| kernel JIT | `_exp_kernel [grid](...)` | Triton-Ascend generates NPU binaries for the current specialization |

## 3. What the user submits

The minimum submission structure is as follows:

```text
submission/
├── build.sh
├── setup.py
└── cann_bench/
    ├── __init__.py
    └── exp.py
```

Submission requirements:

1. The Python package name must be `cann_bench`.
2. `cann_bench/__init__.py` Task functions must be exported.
3. The function name, parameter names, default values, and output semantics must match those of the task's `proto.yaml` Consistent.
4. Functions receive NPU Tensors and return NPU Tensors; core numerical calculations must be performed within the DSL kernel.
5. Wheels do not carry or install `torch`,`torch_npu`,`triton-ascend`; these are provided by the evaluation image.
6. A wheel can contain multiple operators, and CANN Bench will scan all public callable.

The exported code for this example is:

```python
from .exp import exp
from .masked_scale import masked_scale
from .mish import mish
from .sigmoid import sigmoid
from .swi_glu import swi_glu

__all__ = ["exp", "masked_scale", "mish", "sigmoid", "swi_glu"]
```

Note:`__all__` It is the API contract explicitly declared for the submitted package; the current scanner actually uses it.
`dir(cann_bench)`Therefore, any callable that does not start with an underscore may be detected.

## 4. CANN Bench: How to load the submission?

### 4.1: Install the wheel.

This modification is located at `src/kernel_eval/data/package_manager.py`.All submissions usually use
`cann_bench==1.0.0`Therefore, it is necessary to force overwrite the old package of the same version, and at the same time, prohibit submission from modifying platform dependencies:

```python
result = subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--force-reinstall",
        "--no-deps",
        whl_path,
    ],
    capture_output=True,
    text=True,
    timeout=60,
)
```

### 4.2: Clean up the old modules and identify APIs.

Only the top-level modules need to be deleted. `cann_bench` Not enough, because `cann_bench.exp` The equal sub-module may still point to the previous commit.
The current implementation will clean up the entire module cache and then re-import it:

```python
for module_name in list(sys.modules):
    if module_name == "cann_bench" or module_name.startswith("cann_bench."):
        del sys.modules[module_name]
importlib.invalidate_caches()

import cann_bench

for name in dir(cann_bench):
    if name.startswith("_"):
        continue
    attr = getattr(cann_bench, name)
    if callable(attr) and not isinstance(attr, type):
        interfaces.append(
            InterfaceInfo(name=name, callable=attr, signature=...)
        )
```

### 4.3: Name matching.

`OperatorMatcher.load_ai_operator()` Construct candidate names based on task names. For example `Exp` Will match
`exp` As well as the function names declared in the schema. It first checks `torch.ops.cann_bench`, then check the user module:

```python
import cann_bench

for name in candidates:
    if hasattr(cann_bench, name):
        func = getattr(cann_bench, name)
        self._ai_op_cache[cache_key] = func
        return func
```

This Triton wheel is a pure Python package, without `.so` And custom `torch.ops` Registration, therefore in practice
The matching result is `cann_bench.exp`.

## 5. CANN The location where the user function is called in Bench

When no profiler is collected,`src/kernel_eval/eval/op_runner.py` When the profiler is not collected, the core path is:

```python
device_tensors = self.device_manager.to_device_batch(input_tensors)
updated_params = self._update_params(params, device_tensors)

with capture_output() as (cap_out, cap_err):
    outputs = func(**updated_params)
    self.device_manager.synchronize()
```

There are also external factors `TorchOpGuard` and `DeviceResidencyGuard`Which respectively limit the invocation of the prohibited PyTorch
Built-in calculation and data transfer back to CPU to avoid evaluation. For `Exp`,`func` That is
`cann_bench.exp`So it is equivalent to:

```python
outputs = cann_bench.exp(
    x=npu_tensor,
    base=base,
    scale=scale,
    shift=shift,
)
```

## Where exactly does 6. JIT occur?

### Our trigger code for 6.1

`examples/triton_ascend_cann_example/cann_bench/exp.py` This sentence triggers the launch:

```python
_exp_kernel[grid](
    x,
    output,
    n_elements,
    scale,
    shift,
    math.log(base) if base > 0 else 0.0,
    HAS_BASE=base > 0,
    BLOCK_SIZE=_BLOCK_SIZE,
)
```

### In 6.2 Triton-Ascend `[]` What was done?

The following code comes from the verified environment installation.
`.venv/lib/python3.12/site-packages/triton/runtime/jit.py`Correspondingly,
`triton-ascend==3.2.1`,`triton==3.2.0`:

```python
class KernelInterface(Generic[T]):
    run: T

    def __getitem__(self, grid) -> T:
        return lambda *args, **kwargs: self.run(
            grid=grid, warmup=False, *args, **kwargs
        )
```

Therefore, `_exp_kernel[grid]` First, return a closure that records the grid; only then `(...)` will the call be made.
`JITFunction.run()`.

### 6.3 processes caching and compilation branches

In the same file.`JITFunction.run()` The core logic is as follows:

```python
bound_args, sig_and_spec, constexpr_vals, non_constexpr_vals, excess_kwargs = \
    self.binder(*args, **kwargs)

key = ''.join(sig_and_spec) + str((constexpr_vals, excess_kwargs))
kernel = self.cache[device].get(key, None)

if kernel is None:
    kernel = self._do_compile(
        key, signature, device, backend, target,
        constants, options, configs[0], warmup,
    )

kernel.run(
    grid_0, grid_1, grid_2, stream,
    kernel.function, kernel.packed_metadata, launch_metadata,
    self.CompiledKernel.launch_enter_hook,
    self.CompiledKernel.launch_exit_hook,
    *non_constexpr_vals,
)
```

The first layer here is the in-process cache. `self.cache[device]`.This example will generate different results based on the following information at least
Specialization: tensor type/signature, Triton automatic specialization information,
`HAS_BASE`,`BLOCK_SIZE` as well as compilation options.`scale`,`shift` and `log_base` It is a regular
runtime scalar, not `tl.constexpr`Changing them themselves does not generate new kernel source code.

### 6.4 disk cache and Ascend compilation pipeline

After a miss within the process,`triton.compiler.compile()` the disk cache will also be queried. The disk key includes
Triton version/implementation, kernel AST /source, signatures/constants, backend, compilation options, and environment variables that cause the cache to become invalid. When a hit occurs, it is directly constructed;
when a miss occurs, the Ascend backend `CompiledKernel`; when missed, handled by Ascend backend
adds the following stages:

```python
def add_stages(self, stages, options):
    if self.target.backend == "npu":
        stages["ttir"] = lambda src, metadata: make_ttir(
            src, metadata, options
        )
        stages["ttadapter"] = lambda src, metadata: ttir_to_linalg(
            src, metadata, options, named_ops=True
        )
        stages["npubin"] = lambda src, metadata: \
            linalg_to_bin_enable_npu_compile_910_95(
                src, metadata, options
            )
```

For different devices/modes, another path may be chosen; `npubin` Compiled directly from TTIR, but currently has been tested and runs properly.
The actual generation is done in the Exp cache.

```text
_exp_kernel.ttir
_exp_kernel.ttadapter
_exp_kernel.npubin
_exp_kernel.json
__grp___exp_kernel.json
```

Fixed in Docker.

```dockerfile
ENV TRITON_CACHE_DIR=/tmp/cann-bench-triton-cache
RUN mkdir -p ${TRITON_CACHE_DIR} && chmod 1777 ${TRITON_CACHE_DIR}
```

If not set, this version uses the default setting. `TRITON_CACHE_DIR`this version uses the default path;
`$HOME/.triton/cache`The disk cache allows new processes to reuse the compiled binary; the in-process cache is only
The current Python process is valid.

## 7. Why doesn't the profiler count the first JIT time?

Performance path reuse. `PerfEvaluator`.It enters `torch_npu.profiler` Before entering the context, it executes user functions once and synchronously.
A user function and synchronizes:

```python
# Outside the profiler: For cold specialization, this call completes JIT.
fn()
self._synchronize_profile_step()

with torch_npu.profiler.profile(
    schedule=torch_npu.profiler.schedule(
        wait=0, warmup=warmup, active=repeat, repeat=1
    ),
    ...,
) as prof:
    for i in range(warmup + repeat):
        fn_exc = self._run_profile_step(fn, prof)
```

default `warmup=3`,`repeat=5`Therefore, the first JIT for the same case, the same specialization, is located at
In addition to the profiler, the report uses the device time of the NPU kernel in the profiler, instead of the first call of Python.
The wall clock time.

Boundary conditions: If the input dtype, shape-dependent constexpr, or compilation options change during the profiler iteration, new specializations may still occur. Currently, the input specifications for each case are fixed;
When the options change, new specializations may still occur. Currently, the input specifications for each case are fixed.
When heterogeneous InputPool is enabled in the future, additional constraints or warm-up are required for all specializations.

## 8: We have submitted the complete Exp core source code of the example.

The following is the actual implementation that has been built into the wheel and run on NPU. `exp.py`:

```python
"""Triton-Ascend implementation of the CANN Bench Exp interface."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


_BLOCK_SIZE = 4096


@triton.jit
def _exp_kernel(
    x_ptr,
    output_ptr,
    n_elements,
    scale,
    shift,
    log_base,
    HAS_BASE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    value = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    value = value * scale + shift
    if HAS_BASE:
        value = value * log_base
    tl.store(output_ptr + offsets, tl.exp(value), mask=mask)


def exp(
    x: torch.Tensor,
    base: float = -1.0,
    scale: float = 1.0,
    shift: float = 0.0,
) -> torch.Tensor:
    """Return ``exp((x * scale + shift) * log(base))`` on an NPU tensor.

    ``base <= 0`` selects the natural-base form used by the task schema. The
    wrapper only prepares metadata and output storage; the numerical work runs
    in ``_exp_kernel``.
    """
    if not x.is_contiguous():
        x = x.contiguous()

    output = torch.empty_like(x)
    n_elements = x.numel()
    if n_elements == 0:
        return output

    grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
    _exp_kernel[grid](
        x,
        output,
        n_elements,
        scale,
        shift,
        math.log(base) if base > 0 else 0.0,
        HAS_BASE=base > 0,
        BLOCK_SIZE=_BLOCK_SIZE,
    )
    return output
```

Design boundaries: The wrapper is responsible for continuous layout, output allocation, number of elements, and grid;`load`, formula calculation,`exp`
and `store` are all executed in the Triton kernel.`base > 0` As a constexpr, it makes it base-dependent and naturally base-dependent.
The two paths branch during compilation, rather than being dynamically determined for each element.

## 9. Build the code

`build.sh` Only create a wheel:

```bash
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

rm -rf build dist cann_bench.egg-info
python setup.py bdist_wheel

test -n "$(find dist -maxdepth 1 -type f -name 'cann_bench*.whl' -print -quit)"
```

`setup.py` No platform dependencies declared:

```python
from setuptools import find_packages, setup


setup(
    name="cann_bench",
    version="1.0.0",
    description="Triton Ascend operators for CANN Bench",
    packages=find_packages(),
    python_requires=">=3.10",
)
```

Actual wheel used in this experiment:

```text
cann_bench/__init__.py
cann_bench/exp.py
cann_bench/masked_scale.py
cann_bench/mish.py
cann_bench/sigmoid.py
cann_bench/swi_glu.py
cann_bench-1.0.0.dist-info/{METADATA,WHEEL,top_level.txt,RECORD}
```

SHA256:

```text
32838d2eae06b513f2b88e9da40bf712d6882a39807dd875cf58116614b4ce14
```

This summary corresponds to the verification results for 2026 - 07 - 23. The current wheel includes file timestamps, and this summary should not be interpreted as a cross-machine reproducible build identifier.
Use it as a marker for reproducible build across machines.

Users can submit the source code directory, allowing CANN Bench to call it. `build.sh`; Or they can directly submit the built wheel.
Example build command:

```bash
cd examples/triton_ascend_cann_example
bash build.sh
unzip -l dist/cann_bench-1.0.0-py3-none-any.whl
```

First, run for correctness:

```bash
./scripts/run_evaluation.sh \
  --source-dir examples/triton_ascend_cann_example \
  --task-dir tasks/level1/exp \
  --operator Exp \
  --device-id 0 \
  --no-perf
```

Remove after passing the correctness check `--no-perf`, then proceed to pre-flight, JIT cache, and CANN profiler paths:

```bash
./scripts/run_evaluation.sh \
  --source-dir examples/triton_ascend_cann_example \
  --task-dir tasks/level1/exp \
  --operator Exp \
  --device-id 0
```

## 10:. What changes have we made to the code?

| File | Function |
|---|---|
| `requirements-triton.txt` | Fixed the optional Triton-Ascend runtime entry. |
| `docker/Dockerfile` | Added optional Triton-Ascend flavor and writable JIT cache. |
| `docker/test_env.py` | Not just import, but actually execute JIT and perform NPU vector addition. |
| `src/kernel_eval/data/package_manager.py` | For wheels of the same version, forced reinstallation and cleanup of all submission module caches. |
| `examples/triton_ascend_cann_example/**` | Example of a five-operator Triton wheel that can be submitted. |
| `tests/ut/test_triton_ascend_example.py` | Wheel structure, launch parameters, and optional real-machine NPU testing. |

`OperatorMatcher`,`OpRunner`Accuracy comparison and CANN profiler are already designed for general callable objects.
This time, they are directly reused without adding Triton-specific branches. This is the core of the integration solution: the differences between DSL remain in the user wrapper and platform runtime, while the evaluation lifecycle remains consistent.
How to know what is in the user's operator package?

## 11. How to know what is in the user's operator package

The wheel is ZIP. Before installation, you can enumerate the archive, read it, and check the types. After installation, you can scan for public callable objects and function signatures. The two layers of information are different. `METADATA`/`RECORD`, Check `.py`/`.so`
types; after installation, it is possible to scan for public callable functions and function signatures. The two layers of information are different:

| Hierarchical structure | Questions that can be answered | Current status |
|---|---|---|
| Static content of the wheel | What are the files and package names, and do they contain binaries? | This has been manually checked; the framework has not yet undergone a complete mandatory audit. |
| APIs after import | What callable functions have been exported, and what are their signatures? | `scan_interfaces()` Implemented |
| Running behavior | Are any illegal API calls made, and are data transferred back to CPU? | Torch/Device Guard has been implemented |

It must be clarified:`import cann_bench` The top-level Python code of the user will be executed, so "scan after import" is not applicable.
In production evaluations, additional measures should be taken before import:

1. Reject path traversal, symlinks, unknown top-level packages, and non-whitelist file types;
2. By default, submission files, executable files, and dependency packages are rejected; `.so`Exceptions can be made based on the type of task;
3. Verify wheel packages; `RECORD`Record the entire submission SHA256;
4. Perform policy checks on Python AST /import;
5. Execute import and evaluation in independent containers that are not root, have no network, and have limited resources.

`--no-deps`TorchOpGuard and DeviceResidencyGuard are necessary controls, but they cannot replace submission.
Container isolation and pre-import audits are required.

## 12. Environment, verification, and evidence

Actual readings from the real device verification environment:

```text
Python          3.12.9
torch           2.7.1+cpu
torch_npu       2.7.1.post6
triton-ascend   3.2.1
triton          3.2.0
backend         npu
target          Ascend950PR_9579
device count    1
```

Execution commands:

```bash
PYTHONPATH=src CANN_BENCH_RUN_TRITON_NPU=1 \
  .venv/bin/python -m pytest -q tests/ut/test_triton_ascend_example.py
```

Results: `10 passed`: 5 structure/contract tests, plus Exp, Sigmoid, Mish, MaskedScale,
SwiGLU 5 real NPU execution tests.

There is also a CANN profiler archive as proof `_exp_kernel` Identified as `AI_VECTOR_CORE` kernel;
`level1/exp_1` The accuracy error is 0, and the median of the five device times is `6.71 us`. This proves that what is being executed is not
Python simulation functions, but the NPU kernel that has been generated and launched.

The default targets of the Docker in the repository are CANN and 9.0.0, but Triton-Ascend has compatibility issues with CANN/drivers/devices.
It cannot be determined solely by import or version string. Each official image must meet the `docker/test_env.py` real
vector-add JIT / NPU smoke as an entry condition.

## Can 13 be modified for Triton-Ascend optimization?

Yes, but the modification locations should be determined hierarchically:

1. For individual operators, issues related to grid, block size, memory access, and address calculation should be prioritized for modification in submission.
2. If multiple operators share the same lowering, vector math, or redundant cast issues, then backend modification should be carried out, followed by building a new platform runtime wheel and integrating it into the Docker flavor. The user's
   Triton-Ascend backend.
3. After modifying the backend, a new platform runtime wheel is built and placed in the Docker flavor; the user's
   `cann_bench` submission contract remains unchanged.
4. After each backend modification, TTIR, ttadapter, npubin, and profiler should be saved for A/B testing. The five operators should be tested again to avoid only optimizing one kernel and causing a rollback in general codegen.
   operators, to avoid only optimizing one kernel and causing general codegen regression.

Currently, there is already a typical submission-level optimization: SwiGLU has changed from element-wise division/modulation addressing to two-dimensional grid.
For case 1, it has been changed from `642.72 us` to `21.16 us`. Such problems do not require modifying the compiler. Only Exp, Sigmoid,
Mish show the same lowering bottleneck, it is worth exploring the Triton-Ascend backend.

## Key source code locations for 14

- submission:`examples/triton_ascend_cann_example/cann_bench/exp.py`
- Construction:`examples/triton_ascend_cann_example/build.sh`
- Installation and scanning:`src/kernel_eval/data/package_manager.py`
- Name matching:`src/kernel_eval/benches/cann_matcher.py`
- Callable execution:`src/kernel_eval/eval/op_runner.py`
- JIT Pre-check and profiler:`src/kernel_eval/eval/perf_eval.py`
- Runtime smoke test:`docker/test_env.py`
- Triton JIT entry point:`.venv/lib/python3.12/site-packages/triton/runtime/jit.py`
- Triton compilation/disk cache:`.venv/lib/python3.12/site-packages/triton/compiler/compiler.py`
- Ascend backend:`.venv/lib/python3.12/site-packages/triton/backends/ascend/compiler.py`
