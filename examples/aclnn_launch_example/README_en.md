# ACLNN Launch Example

ACLNN custom operator example project based on the registry-invoke mode, supporting operator self-registration mechanism and Python API API.

## Directory Structure

```text
aclnn_launch_example/
├── cann_bench/         # Python packages
├── cmake/              # Common CMake configuration (does not consider operators)
│   ├── func.cmake      # Registration macro definitions
│   └── ...
├── csrc/
│   ├── extension.cpp   # Python extension entry
│   └── ops/            # Operator directory
│       ├── CMakeLists.txt  # Automatic operator discovery
│       ├── op_kernel/      # Unified kernel directory (hard link)
│       ├── add/            # Add operator
│       │   ├── CMakeLists.txt  # Operator self-registration
│       │   ├── op_host/
│       │   │   ├── add_def.cpp      # Operator Definition
│       │   │   ├── add_infershape.cpp # Shape derivation
│       │   │   └ arch22/add_tiling.cpp  # Tiling implementation
│       │   ├── op_kernel/
│       │   │   └ arch22/
│       │   │       ├── add.h            # Kernel header file
│       │   │       ├── add_tiling_data.h # Tiling data structure
│       │   │       └ add_tiling_key.h    # Tiling Key definition
│       │   ├── op_api/
│       │   │   ├── aclnn_add.cpp    # L2 API
│       │   │   └ add.cpp            # L0 API
│       │   └── op_plugin/
│       │       └ add_plugin.cpp     # Python bindings
│       └── sqrt/           # Square root operator (same structure)
├── dist/               # Optional; automatically generated if not configured:
│   ├── cann_bench_YYYYMMDD_linux_aarch64.run  # run Package
│   └── cann_bench-1.0.0-*.whl                  # Wheel package
├── scripts/            # Packaging script
│   ├── build_run.sh
│   └── build_wheel.sh
├── CMakeLists.txt      # Top-level CMake configuration
├── requirements.txt    # Python dependencies
├── build.sh            # Unified build entry
└── setup.py
```

## Build Instructions

> **Environmental requirements: CANN, 9.1.0, and above versions.** The operator code in this example references `aclnn_kernels/contiguous.h` Header files (see `csrc/ops/*/op_api/aclnn_*.cpp`), which only exist in CANN, 9.1.0 +; please source the environment script for the corresponding version before compilation. `source /usr/local/Ascend/ascend-toolkit/set_env.sh`Ensure that `ASCEND_HOME_PATH` points to the installation directory of 9.1.0 + CANN; otherwise, compilation will fail.

```bash
bash build.sh --soc=ascend910b
# Alternatively, specify another SoC, such as --soc=ascend910_93 / --soc=ascend950.
```

Output to `dist/` directory:
- `cann_bench_YYYYMMDD_linux_aarch64.run` - ACLNN operator installation package
- `cann_bench-1.0.0-cp38-abi3-linux_aarch64.whl` - Python wheel package

---

## Detailed steps for adding a new operator

> ℹ️ **Regarding the operators to be evaluated and the built-in operators**
>
> To ensure fairness, the CANN built-in kernel binaries of the operators to be evaluated are disabled during evaluation (see `scripts/anti_cheat/`),
> Therefore, submissions cannot use the stock operators with the same name ("steal") the built-in implementations—you must provide your own kernel.`aclnn<Op>`) "scooping" built-in implementation -- must have its own kernel.
> Note the difference: what is within the kernel `AscendC::Add` is**a device-side intrinsic**which is compiled into your kernel
> and is not affected by the built-in operator binaries. Take `Mul` as an example.

### Step 1: Create the operator directory structure

```bash
# Taking the addition of the Mul operator as an example
cd csrc/ops
mkdir -p mul/op_host/arch22
mkdir -p mul/op_kernel/arch22
mkdir -p mul/op_api
mkdir -p mul/op_plugin
```

**Directory description:**
| Directory | Purpose | Compiler |
|------|------|--------|
| `op_host/` | Operator definition, Shape derivation, Tiling | bisheng |
| `op_kernel/arch22/` | Kernel header files (tiling_data.h, tiling_key.h, *.h) | - |
| `op_api/` | ACLNN L2/L0 API | bisheng |
| `op_plugin/` | Python bindings (torch.library) | g++ |

### Step 2: Write the operator source files

#### In the 2.1 op_host directory

**op_host/mul_def.cpp** - Operator definition:

```cpp
#include "register/op_def_registry.h"

namespace ops {
OP_DEF(Mul)
    .Input("x1", TensorType({DT_FLOAT, DT_FLOAT16}))
    .Input("x2", TensorType({DT_FLOAT, DT_FLOAT16}))
    .Output("y", TensorType({DT_FLOAT, DT_FLOAT16}))
    .ExtendCfgInfo("opFile.value", "mul_arch22")
    .ExtendCfgInfo("opComputeUnit.value", "AiCore");
}
```

**op_host/arch22/mul_tiling.cpp** - Tiling implementation:

```cpp
#include "register/op_def_registry.h"
#include "../../op_kernel/arch22/mul_tiling_data.h"
#include "../../op_kernel/arch22/mul_tiling_key.h"

namespace optiling {
IMPL_OP_OPTILING(Mul).Tiling(MulTilingFunc).TilingParse<MulCompileInfo>(TilingParseForMul);
}
```

#### 2.2 op_kernel / arch22 Table of Contents

**mul_tiling_data.h** - Tiling Data Structure:

```cpp
struct MulTilingData {
    int64_t totalNum;
    int64_t blockFactor;
    int64_t ubFactor;
};
```

**mul_tiling_key.h** - Tiling Key Definition:

```cpp
// Definition of Kernel Selection Key
```

**mul.h** - Kernel Header File:

```cpp
#include "kernel_operator.h"
#include "mul_tiling_data.h"

namespace NsMul {
template <typename T, int BUFFER_MODE>
class Mul {
    // Kernel Implementation
};
}
```

#### In the 2.3 op_api directory

**op_api/aclnn_mul.cpp** - L2 API:

```cpp
#include "aclnn_mul.h"
// aclnnMulGetWorkspaceSize, aclnnMul Implementation
```

**op_api/mul.cpp** - L0 API:

```cpp
#include "mul.h"
namespace l0op {
const aclTensor* Mul(const aclTensor* x1, const aclTensor* x2, aclOpExecutor* executor);
}
```

#### In the 2.4 op_plugin directory

**op_plugin/mul_plugin.cpp** - Python bindings:

```cpp
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "../op_api/aclnn_mul.h"

namespace cann_bench {
TORCH_LIBRARY_FRAGMENT(cann_bench, m) {
    m.def("mul(Tensor x, Tensor y) -> Tensor");
}
// Meta and NPU Implementation...
}
```

### Step 3: Organize kernels by operator

The current sample places kernels in the respective operator directories, for example `csrc/ops/add/op_kernel/`No need to create a unified `csrc/ops/op_kernel/` or hard link. If the new Mul implementation is located `csrc/ops/mul/op_kernel/arch22/`Place the source code and header files in this directory, and explicitly register them in the next step.

Top-level `npu_op_kernel_library` of `SRC_BASE` is `csrc/ops`; registered `KERNEL_DIR` Should be filled relative to this root directory, not relative to the current operator directory.

### Step 4: Write the operator CMakeLists.txt

**csrc/ops/mul/CMakeLists.txt**:

```cmake
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------------------------------------

# Mul operator self-registration

# Host source file
set(MUL_HOST_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/mul_def.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/mul_infershape.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/arch22/mul_tiling.cpp
)

# API source file
set(MUL_API_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_mul.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/op_api/mul.cpp
)

# Register ACLNN operator
register_aclnn_op(
    Mul                      # Operator type name
    "${MUL_HOST_SRCS}"       # List of Host source files
    "${MUL_API_SRCS}"        # List of API source files
    mul/op_kernel/arch22     # Relative to the top-level SRC_BASE =csrc/ops
    mul_arch22.cpp           # Kernel entry file name
    op_kernel/arch22         # Tiling include directory
    op_api                   # API include directory
)

# Register Python plugin (optional)
set(MUL_PLUGIN_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/op_plugin/mul_plugin.cpp
)
register_aclnn_plugin("${MUL_PLUGIN_SRCS}" op_api)
```

### Step five: Rebuild

```bash
bash build.sh --soc=ascend910b
# Alternatively, specify another SoC, such as --soc=ascend910_93 / --soc=ascend950.
```

**No modification is required to any common CMakeLists.txt files!**

---

## Principle of operator self-registration mechanism

### Define registration macro (cmake/ func.cmake)

```cmake
# Register ACLNN operators to the global list
macro(register_aclnn_op OP_TYPE HOST_SRCS API_SRCS KERNEL_DIR KERNEL_FILE TILING_INCLUDE_DIR API_INCLUDE_DIR)
    # Add source files to global variables ALL_HOST_OPS_SRCS, ALL_API_OPS_SRCS
    # Add kernel information to ALL_KERNEL_OPS_INFO
    # Add the include directory to the global list
endmacro()

# Register Python plugin
macro(register_aclnn_plugin PLUGIN_SRCS PLUGIN_INCLUDE_DIR)
    # Add plugin source files to ALL_PLUGIN_SRCS
endmacro()
```

### Automatically discover operators (csrc/ops/ CMakeLists.txt)

```cmake
# Traverse all subdirectories, excluding the unified op_kernel directory
file(GLOB SUB_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(SUB_DIR ${SUB_DIRS})
    if(IS_DIRECTORY ${SUB_DIR} AND NOT DIR_NAME STREQUAL "op_kernel")
        add_subdirectory(${SUB_DIR})  # Call CMakeLists.txt to invoke operators
    endif()
endforeach()
```

### Common CMakeLists.txt does not recognize operators

Top-level `CMakeLists.txt` Only use global variables:

```cmake
# Build using registered source files
npu_op_code_gen(SRC ${ALL_HOST_OPS_SRCS} ...)
npu_op_library(cust_optiling TILING ${ALL_HOST_OPS_SRCS})
npu_op_library(cust_opapi ACLNN ${ALL_API_OPS_SRCS})
foreach(KERNEL_INFO ${ALL_KERNEL_OPS_INFO})
    npu_op_kernel_sources(all_kernels ...)  # Generate an ini file for each kernel
endforeach()
```

---

## Installation and Usage

### Install the run package

After building, execute in the example directory`--install-path` Specify the OPP root directory; the installer will generate the environment script in the actual vendor directory `bin/` Generate the environment script below:

```bash
# Fill in the actual vendor directory based on the installation output; the vendor name is EULA by default in this example
OPP_INSTALL_ROOT="${ASCEND_OPP_PATH:-${ASCEND_HOME_PATH}/opp}"
./dist/cann_bench_*.run --quiet --install-path="${OPP_INSTALL_ROOT}"

# Fill in the actual vendor directory according to the installation output; in this example, the default vendor name is custom_ops.
export CANN_BENCH_VENDOR_DIR="${OPP_INSTALL_ROOT}/vendors/custom_ops"
source "${CANN_BENCH_VENDOR_DIR}/bin/set_env.bash"
```

`LD_LIBRARY_PATH` The vendor root directory must be included. If the previous installation did not generate it, set it manually: `op_api/lib`,`ASCEND_CUSTOM_OPP_PATH` These configurations must be set before... `bin/set_env.bash`Manual configuration:

```bash
export ASCEND_CUSTOM_OPP_PATH="${CANN_BENCH_VENDOR_DIR}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
export LD_LIBRARY_PATH="${CANN_BENCH_VENDOR_DIR}/op_api/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
```

These configurations must be**Before starting Python**Completed; each new terminal needs to be reloaded. `scripts/run_evaluation.sh` During installation and evaluation, the vendor environment only takes effect within the evaluation process and its child processes; it does not modify the terminals that call it.

Manually loading the vendor terminal is used for independent invocation of this example; subsequent evaluations, Golden self-verification, or repository tests recommend switching to the clean session.[Clean session](../../docs/guide/quick_start_en.md#evaluation-session) to avoid inheriting the vendor environment here.

### Wheel package installation

```bash
python -m pip install dist/cann_bench-*.whl --no-deps
```

> Please proceed to the repository root directory before building. `requirements.txt` Install the matching package `torch` / `torch_npu`Build, install, and run in the same environment. The wheel reuses the native ABI of this environment; it does not install these two dependencies on its own. Also, keep them when reinstalling. `--no-deps`Avoid replacing versions that have already been matched.

> ⚠️ **Package name conflict prompt**: The wheel built in this example is self-verifying compared to the golden wheel of the repository.`scripts/utils/build_golden_wheel.sh` product), both called `cann_bench`Both cannot be installed simultaneously. If the golden wheel is already installed in the current environment, call `cann_bench.add()` will report `module 'cann_bench' has no attribute 'add'`, please wait `pip uninstall -y cann_bench` before installing this example's wheel; or add this project directory to `PYTHONPATH` to prioritize importing this package.

### Python API

Confirm that the above vendor environment has been loaded in the current terminal before starting Python. The values for Add are calculated on CPU:

```python
import torch
import torch_npu
import cann_bench

x = torch.rand(10, 32, dtype=torch.float32).npu()
y = torch.rand(10, 32, dtype=torch.float32).npu()
expected = x.cpu() + y.cpu()
z = cann_bench.add(x, y)
torch.testing.assert_close(z.cpu(), expected)
```

You can also use `torch.ops.cann_bench.add(x, y)` to call Add; the Sqrt API is `cann_bench.sqrt(x)`After completing the aforementioned Mul development, it can be called. `cann_bench.mul(x, y)`.

### for dynamic library loading troubleshooting.

- `Failed to load libcust_opapi.so`: Inspection `.run` actual installation directory, current terminal's `LD_LIBRARY_PATH` / `ASCEND_CUSTOM_OPP_PATH`, and re-load the vendor environment to start a new Python process. The error message contains `Dynamic loader error` retains the reasons for the underlying loading failure.
- The library file exists, but loading fails: Run `ldd "${CANN_BENCH_VENDOR_DIR}/op_api/lib/libcust_opapi.so"`Check if dependencies such as CANN are missing, and whether the CANN environment matches the one used during construction.
- `Required custom operator symbol ... was not found`Library loaded, but no required symbols available. Check `.run` whether the operator is included, and whether old packages or other packages are loaded due to multiple vendor libraries with the same name.
- The custom Add function works correctly, but the native NPU `x + y` raises a segmentation fault: This example `libcust_opapi.so` exports operators with the same name as built-in operators `aclnnAdd`After loading, it may cause native calls to be implemented according to custom rules. Refer to the CPU numerical correspondence above; subsequent evaluations and tests will be conducted according to [the instructions for clean sessions](../../docs/guide/quick_start_en.md#evaluation-session) Restart the process.
