# Direct Launch Example

Based on `<<<>>>` A syntax-based example of a custom operator AscendC, which supports an operator self-registration mechanism.

## Supported SOC Versions

| SOC | `NPU_ARCH` Value | Bisheng `--npu-arch` | AICore microarchitecture | Ascend Chip |
|------|---------------|----------------------|---------------|-------------|
| Ascend 910B | `ascend910b` | `dav-2201` | c220 (cube+vec) | 910B1/B2/B3/B4 |
| Ascend 910_93 | `ascend910_93` | `dav-2201` | c220 (shared 910B microarchitecture) | 910_93 series |
| Ascend 950 | `ascend950` | `dav-3510` | c310 (cube+vec) | 950 series |

## Directory Structure

```text
direct_launch_example/
├── cann_bench/         # Python packages
├── cmake/              # Common CMake configuration (does not consider operators)
│   ├── func.cmake      # Registration macro definitions
│   └── ...
├── csrc/
│   ├── extension.cpp   # Python extension entry
│   └── ops/            # Operator directory
│       ├── CMakeLists.txt  # Automatic operator discovery
│       ├── add/            # Add operator
│       │   ├── CMakeLists.txt  # Operator self-registration
│       │   ├── op_kernel/
│       │   │   ├── add_kernel.cpp  # Kernel+Tiling+Launch(bisheng)
│       │   │   └ add_launch.h      # Launch declaration (visible to g++)
│       │   └── op_plugin/
│       │       └ add_plugin.cpp    # Python bindings(g++)
│       └── sqrt/           # Square root operator (same structure)
├── dist/               # Optional; automatically generated if not configured:
│   └── cann_bench-1.0.0-cp38-abi3-linux_aarch64.whl
├── scripts/
│   └── build_wheel.sh
├── tests/
├── build.sh            # Unified build entry
└── setup.py
```

## Build Instructions

```bash
bash build.sh                              # Auto-detect SOC, build wheel
bash build.sh --soc=ascend910b             # Build for 910B explicitly
bash build.sh --soc=ascend910_93           # Build for 910_93
bash build.sh --soc=ascend950              # Build for 950
bash build.sh --soc=ascend910b --install   # Build + install for 910B
```

If SOC cannot be auto-detected, the script will exit with an error. Use `--soc=` to specify manually.

> **Version compatibility description for CMake**: It is required that CMake >= 3.16. CMake and 3.31 will be transmitted to the linker by default.
> `--dependency-file` Parameters (`CMAKE_LINK_DEPENDS_USE_LINKER=ON`), and Bi Sheng linker
> (cce-ld) does not support this parameter, resulting in linking failure. `_C.so` will report
> `ignoring unknown argument: --dependency-file=...` causes the build to fail.
> This project `CMakeLists.txt` has been set up in all `add_library()` previous settings.
> `CMAKE_LINK_DEPENDS_USE_LINKER=FALSE` Avoidance measures (no side effects for CMake < 3.31) are taken.
> No additional operations are required; if creating a new CMake project based on this one, please keep this setting.

---

## Detailed steps for adding a new operator

### Step 1: Create the operator directory structure

```bash
# Taking the addition of the Mul operator as an example
cd csrc/ops
mkdir -p mul/op_kernel
mkdir -p mul/op_plugin
```

**Directory description:**
| Directory | Purpose | Compiler |
|------|------|--------|
| `op_kernel/` | Kernel implementation + Tiling calculation + Launch function | bisheng (-xasc) |
| `op_plugin/` | Python bindings (torch.library) | g++ |

### Second step: Write the op_kernel file

#### 2.1 mul_kernel.cpp (compiled with BISENG)

This file consists of three parts: Kernel implementation, Tiling calculation, and Launch function declaration.

```cpp
/**
 * Mul operator - Kernel + Tiling + Launch
 */

#include <tuple>
#include <algorithm>
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"

constexpr static int64_t PIPELINE_DEPTH = 2;

// ========== Kernel implementation (AscendC) ==========
template <typename T>
__global__ __aicore__ void mul_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z,
    int64_t totalLength, int64_t blockLength, uint32_t tileSize)
{
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<T> xGm, yGm, zGm;
    AscendC::TQue<AscendC::QuePosition::VECIN, PIPELINE_DEPTH> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECIN, PIPELINE_DEPTH> inQueueY;
    AscendC::TQue<AscendC::QuePosition::VECOUT, PIPELINE_DEPTH> outQueueZ;

    pipe.InitBuffer(inQueueX, PIPELINE_DEPTH, tileSize);
    pipe.InitBuffer(inQueueY, PIPELINE_DEPTH, tileSize);
    pipe.InitBuffer(outQueueZ, PIPELINE_DEPTH, tileSize);

    xGm.SetGlobalBuffer((__gm__ T *)x + blockLength * AscendC::GetBlockIdx());
    yGm.SetGlobalBuffer((__gm__ T *)y + blockLength * AscendC::GetBlockIdx());
    zGm.SetGlobalBuffer((__gm__ T *)z + blockLength * AscendC::GetBlockIdx());

    // ... Kernel implementation logic
}

// ========== Tiling calculation function ==========
std::tuple<int64_t, int64_t, int64_t> calc_mul_tiling_params(int64_t totalLength)
{
    constexpr static int64_t MIN_ELEMS_PER_CORE = 1024;
    constexpr static int64_t BUFFER_NUM = 3;
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint64_t ubSize;
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    int64_t coreNum = ascendcPlatform->GetCoreNumAiv();
    if (coreNum <= 0) coreNum = 1;
    int64_t numBlocks = std::min(coreNum, (totalLength + MIN_ELEMS_PER_CORE - 1) / MIN_ELEMS_PER_CORE);
    int64_t blockLength = (totalLength + numBlocks - 1) / numBlocks;
    int64_t tileSize = ubSize / PIPELINE_DEPTH / BUFFER_NUM;
    return std::make_tuple(numBlocks, blockLength, tileSize);
}

// ========== Launch function (extern "C" for g++ call) ==========
extern "C" {

void launch_mul_kernel_float(GM_ADDR x, GM_ADDR y, GM_ADDR z,
    int64_t totalLength, int64_t numBlocks, int64_t blockLength, uint32_t tileSize, void* stream)
{
    mul_kernel<float><<<numBlocks, nullptr, stream>>>(x, y, z, totalLength, blockLength, tileSize);
}

void launch_mul_kernel_half(GM_ADDR x, GM_ADDR y, GM_ADDR z,
    int64_t totalLength, int64_t numBlocks, int64_t blockLength, uint32_t tileSize, void* stream)
{
    mul_kernel<half><<<numBlocks, nullptr, stream>>>(x, y, z, totalLength, blockLength, tileSize);
}

}
```

#### 2.2 mul_launch.h (header file, visible to g++)

```cpp
/**
 * Launch function declarations for g++
 */

#ifndef MUL_LAUNCH_H
#define MUL_LAUNCH_H

#include <cstdint>
#include <tuple>

#ifndef GM_ADDR
#define GM_ADDR void*
#endif

// Tiling function declaration
std::tuple<int64_t, int64_t, int64_t> calc_mul_tiling_params(int64_t totalLength);

// Launch function declarations
extern "C" {
void launch_mul_kernel_float(GM_ADDR x, GM_ADDR y, GM_ADDR z,
    int64_t totalLength, int64_t numBlocks, int64_t blockLength, uint32_t tileSize, void* stream);
void launch_mul_kernel_half(GM_ADDR x, GM_ADDR y, GM_ADDR z,
    int64_t totalLength, int64_t numBlocks, int64_t blockLength, uint32_t tileSize, void* stream);
}

// Convenience macros
#define MUL_KERNEL_LAUNCH_FLOAT(x, y, z, len, blocks, blkLen, tileSz, stream) \
    launch_mul_kernel_float(x, y, z, len, blocks, blkLen, tileSz, stream)

#define MUL_KERNEL_LAUNCH_HALF(x, y, z, len, blocks, blkLen, tileSz, stream) \
    launch_mul_kernel_half(x, y, z, len, blocks, blkLen, tileSz, stream)

#endif
```

### Third step: Write the op_plugin file

#### 3.1 mul_plugin.cpp (compiled with g++)

```cpp
/**
 * Mul Python bindings
 */

#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "../op_kernel/mul_launch.h"

namespace cann_bench {

// Schema registration
TORCH_LIBRARY_FRAGMENT(cann_bench, m)
{
    m.def("mul(Tensor x, Tensor y) -> Tensor");
}

// Meta function
torch::Tensor mul_meta(const torch::Tensor &x, const torch::Tensor &y)
{
    TORCH_CHECK(x.sizes() == y.sizes(), "Shapes must match.");
    TORCH_CHECK(x.scalar_type() == y.scalar_type(), "Dtypes must match.");
    return torch::empty_like(x);
}

TORCH_LIBRARY_IMPL(cann_bench, Meta, m)
{
    m.impl("mul", mul_meta);
}

// Implementation of NPU
torch::Tensor mul_npu(const torch::Tensor &x, const torch::Tensor &y)
{
    const c10::OptionalDeviceGuard guard(x.device());
    auto z = mul_meta(x, y);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);

    int64_t totalLength = x.numel();
    int64_t numBlocks, blockLength, tileSize;
    std::tie(numBlocks, blockLength, tileSize) = calc_mul_tiling_params(totalLength);

    auto x_ptr = (GM_ADDR)x.data_ptr();
    auto y_ptr = (GM_ADDR)y.data_ptr();
    auto z_ptr = (GM_ADDR)z.data_ptr();

    auto acl_call = [=]() -> int {
        if (x.scalar_type() == torch::kFloat32) {
            MUL_KERNEL_LAUNCH_FLOAT(x_ptr, y_ptr, z_ptr, totalLength, numBlocks, blockLength, tileSize, stream);
        } else if (x.scalar_type() == torch::kFloat16) {
            MUL_KERNEL_LAUNCH_HALF(x_ptr, y_ptr, z_ptr, totalLength, numBlocks, blockLength, tileSize, stream);
        }
        return 0;
    };

    at_npu::native::OpCommand::RunOpApi("Mul", acl_call);
    return z;
}

TORCH_LIBRARY_IMPL(cann_bench, PrivateUse1, m)
{
    m.impl("mul", mul_npu);
}

}
```

### Step 4: Write the operator CMakeLists.txt

**csrc/ops/mul/CMakeLists.txt**:

```cmake
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------------------------------------

# Mul operator self-registration

# Kernel source file (compiled with BISENG: --npu-arch and -xasc are centrally set from NPU_ARCH)
set(MUL_KERNEL_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/mul_kernel.cpp
)

# Plugin source file (compiled with g++)
set(MUL_PLUGIN_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/op_plugin/mul_plugin.cpp
)

# Registered in the global list
register_direct_launch_op(
    "${MUL_KERNEL_SRCS}"    # List of Kernel source files
    op_kernel               # Kernel include directory (relative path)
    "${MUL_PLUGIN_SRCS}"    # List of Plugin source files
    op_kernel               # Plugin include directory (relative path)
)
```

### Step five: Rebuild

```bash
bash build.sh --install
```

**No modification is required to any common CMakeLists.txt files!**

---

## Principle of operator self-registration mechanism

### Define registration macro (cmake/ func.cmake)

```cmake
macro(register_direct_launch_op KERNEL_SRCS KERNEL_INCLUDE_DIR PLUGIN_SRCS PLUGIN_INCLUDE_DIR)
    # Add Kernel source files to ALL_KERNEL_SRCS
    # Add Plugin source files to ALL_PLUGIN_SRCS
    # Add the include directory to the global list
endmacro()
```

### Automatically discover operators (csrc/ops/ CMakeLists.txt)

```cmake
file(GLOB SUB_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(SUB_DIR ${SUB_DIRS})
    if(IS_DIRECTORY ${SUB_DIR})
        add_subdirectory(${SUB_DIR})  # Call CMakeLists.txt to invoke operators
    endif()
endforeach()
```

### Common CMakeLists.txt does not recognize operators

Top-level `CMakeLists.txt` Only use global variables:

```cmake
# Kernel compilation (bisheng)
set_source_files_properties(${ALL_KERNEL_SRCS} PROPERTIES COMPILE_FLAGS "--npu-arch=${BISHENG_NPU_ARCH} -xasc")
add_library(all_kernels_obj OBJECT ${ALL_KERNEL_SRCS})

# Plugin compilation (g++)
add_library(all_plugins_obj OBJECT ${ALL_PLUGIN_SRCS})

# Merged into a shared library
add_library(_C SHARED $<TARGET_OBJECTS:all_kernels_obj> $<TARGET_OBJECTS:all_plugins_obj>)
```

---

## Python API

```python
import cann_bench
z = cann_bench.add(x, y)  # Add operator
r = cann_bench.sqrt(x)    # Square root operator
m = cann_bench.mul(x, y)  # New Mul operator added

# Or called through torch.ops
z = torch.ops.cann_bench.add(x, y)
m = torch.ops.cann_bench.mul(x, y)
```

---

## Summary of file responsibilities

| File | Compiler | Responsibilities |
|------|--------|------|
| `op_kernel/*.cpp` | bisheng | Kernel implementation + Tiling + Launch extern "C" |
| `op_kernel/*.h` | bisheng/g++ | Launch function declaration (visible to g++) |
| `op_plugin/*.cpp` | g++ | Registration of torch.library + Meta + Implementation of NPU |
| `CMakeLists.txt` | cmake | Call register_direct_launch_op () |
