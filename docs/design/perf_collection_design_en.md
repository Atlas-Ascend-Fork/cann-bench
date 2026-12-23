# Performance collection design document

> **Current implementation scope**: The performance execution entry is at `eval/perf_eval.py`The parsing strategy has been separated to `base/perf_strategy.py`It is not a single entity in the main text diagram `_parse_kernel_details` Method. The default candidate path is used `torch_npu.profiler`warmup= 3, repeat= 5; the script supports batch case collection and case-by-case rollback by default. `kernel_details` Metric statistics device kernel time consumption, not the end-to-end wall clock of Python call.
>
> `trace_view`,`msprof_summary` Different strategies have varying applicable scopes; they cannot be lumped under the same performance criteria. For the collection mode of the baseline script, see [Description of the current state at the top of the baseline design](baseline_collection_design_en.md) Parameters are based on [Usage guidelines](../guide/quick_start_en.md) and actual conditions `--help` As required.

**Document version: Refer to [changelog](../changelog_en.md)**

This document details the performance collection mechanism design of the evaluation project, including core mechanisms such as NPU Profiler collection, kernel_details.csv parsing, frequency-up cache clearing, and precise filtering of Warmup Kernels.

**For updates, refer to [changelog](../changelog_en.md)**:
- Profiling has been upgraded to Level1 (default)/Level2 (optional). Level0 support has been removed.
- Data source has been changed to kernel_details.csv (47 columns), supporting precise shape matching filtering for warmup.
- Removed `_suppress_cann_profiler_errors()`(Level1/Level2 has complete data, no need for suppression)
- Statistical metrics have been changed to median

---

## Design objectives of 1

The goal of the performance collection module is to obtain **kernel-only execution time of NPU**Used to calculate the acceleration ratio between the generated operator and the reference performance.

Design principles:

| Target | Description |
|------|------|
| **Precision** | Only measure the execution time of NPU kernels, excluding API calls and Host-side overhead |
| **Consistency** | Ensure stable measurement results through frequency-up cache clearing |
| **Anti-cheating** | InputPool prevents attacks that rely on data_ptr cache output |
| **Fault tolerance** | Downgrade to simple timing in case of Trace parsing failure |

---

## Core architecture of 2

```text
┌─────────────────────────────────────────────────────────────────┐
│                        OpRunner.run()                            │
│   ┌──────────────────────────────────────────────────────────┐  │
│   │  1. to_device_batch(input_tensors) → NPU tensors          │  │
│   │  2. _update_params(params, device_tensors)                │  │
│   └──────────────────────────────────────────────────────────┘  │
│                              │                                   │
│              ┌───────────────▼───────────────┐                   │
│              │    PerfEvaluator.run_profiled │                   │
│              │    ┌────────────────────────┐ │                   │
│              │    │ _prepare_warmup_tensors│ │ ← 10240×10240 fp16 │
│              │    │    *MatMul + ReduceMax │ │ Up-frequency Clear Cache │*
│              │    └────────────────────────┘ │                   │
│              │              │                │                   │
│              │    ┌─────────▼─────────────┐  │                   │
│              │    │ torch_npu.profiler    │  │ ← Level1/Level2   │
│              │    │ schedule(warmup,repeat│  │                   │
│              │    │   + freq_boost per step│  │                   │
│              │    └─────────┬─────────────┘  │                   │
│              │              │                │                   │
│              │    ┌─────────▼─────────────┐  │                   │
│              │    │ *kernel_details.csv │ │ ← 47 detailed data columns │*
│              │    │    (Input Shapes)     │  │                   │
│              │    └─────────┬─────────────┘  │                   │
│              │              │                │                   │
│              │    ┌─────────▼─────────────┐  │                   │
│              │    │ *_parse_kernel_details │ │ ← Exact shape matching │*
│              │    │    *+ _is_warmup_kernel │ │ Filter warmup │*
│              │    └─────────┬─────────────┘  │                   │
│              │              │                │                   │
│              │         PerfResult            │                   │
│              └──────────────┴────────────────┘                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. collection process

### 3.1 main process

```python
def run_profiled(case_id, func, *args, warmup=3, repeat=5):
    # 1. prepare up-frequency clear Cache tensors
    if freq_boost:
        _prepare_warmup_tensors()  # MatMul + ReduceMax tensors

    # 2. create profiling directory
    prof_dir = f"reports/prof_data/{level}/{op_name}/{caseid}/"

    # 3. execute warmup + repeat cycles (Level1 / Level2)
    with torch_npu.profiler.profile(
        schedule=schedule(wait=0, warmup=warmup, active=repeat),
        on_trace_ready=tensorboard_trace_handler(prof_dir),
        experimental_config=_ExperimentalConfig(
            profiler_level=ProfilerLevel.Level1,  # Default: Level1
        ),
    ):
        for _ in range(warmup + repeat):
            _boost_freq_and_clear_cache()  # Up-frequency before each call
            func(*args)
            prof.step()

    # 4. locate and parse kernel_details.csv (47 columns)
    csv_file = locate_kernel_details_csv(prof_dir)
    op_times, total_us = _parse_kernel_details_csv(csv_file)

    # 5. normalize by repeat count (using median)
    elapsed_us = median(op_times.values())
    return outputs, PerfResult(elapsed_us, op_times)
```

### 3.2 sequence diagram

```text
*Time ─────────────────────────────────────────────────────────────▶*

    ┌─────────────────────────────────────────────────────────────┐
    │ *torch_npu. profiler.profile () context │*
    └─────────────────────────────────────────────────────────────┘
          │
          │  ┌────────────┐  ┌────────────┐  ┌────────────┐
          │  │  Warmup 1  │  │  Warmup 2  │  │  Warmup 3  │
          │  │────────────│  │────────────│  │────────────│
          │  │ boost_freq │  │ boost_freq │  │ boost_freq │
          │  │ func()     │  │ func()     │  │ func()     │
          │  │ prof.step()│  │ prof.step()│  │ prof.step()│
          │  └────────────┘  └────────────┘  └────────────┘
          │
          │  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐
          │  │  Active 1  │  │  Active 2  │  │  Active 3  │  │  Active 4  │  │  Active 5  │
          │  │────────────│  │────────────│  │────────────│  │────────────│  │────────────│
          │  │ boost_freq │  │ boost_freq │  │ boost_freq │  │ boost_freq │  │ boost_freq │
          │  │ func()     │  │ func()     │  │ func()     │  │ func()     │  │ func()     │
          │  │ prof.step()│  │ prof.step()│  │ prof.step()│  │ prof.step()│  │ prof.step()│
          │  └────────────┘  └────────────┘  └────────────┘  └────────────┘  └────────────┘
          │
          ▼
    ┌─────────────────────────────────────────────────────────────┐
    │ on_trace_handler → trace_view.json                          │
    └─────────────────────────────────────────────────────────────┘
          │
          ▼
    ┌─────────────────────────────────────────────────────────────┐
    │ _parse_trace_file() → PerfResult                            │
    └─────────────────────────────────────────────────────────────┘
```

---

## 4. core components

### 4.1 PerfEvaluator

**Responsibilities**: NPU performance collection and Trace parsing.

**Key parameters**:

| Parameter | Type | Default | Description |
|------|------|--------|------|
| `enabled` | bool | False | Whether to enable Profiler |
| `warmup` | int | 3 | Number of warm-ups |
| `repeat` | int | 5 | Number of collections |
| `archive_prof` | bool | True | Whether to archive profiling data |
| `freq_boost` | bool | True | Whether to enable up-frequency clear Cache |

**Core methods**:

| Method | Responsibilities |
|------|------|
| `run_profiled()` | Main entry point, execute profiling and return results |
| `_prepare_warmup_tensors()` | Create MatMul + ReduceMax tensors for up-frequency clear Cache |
| `_boost_freq_and_clear_cache()` | Execute MatMul + ReduceMax up-frequency clear L2 Cache |
| `_profile()` | Execute torch_npu. profiler.profile () context |
| `_parse_trace_file()` | Parse Chrome Trace JSON |
| `_normalize_result()` | Normalize the results based on the number of repetitions |

### 4.2 OpRunner

**Responsibilities**: Coordinates the execution of operators with performance collection.

**Core methods**:

| Method | Responsibilities |
|------|------|
| `run()` | Execute the operator, automatically selecting the Profiler or performing simple timing. |
| `run_ai_op()` | Execute the AI operator, supporting enable_perf parameters. |
| `_run_simple()` | Perform simple timing execution (when Profiler is disabled). |
| `_update_params()` | Replace the CPU tensor in the device tensor parameters with a reference. |

### Memory protection and rollback for 4.3 batch sessions.

The three-stage evaluation processes in the correctness phase sample each case at a 50 ms interval.
`VmRSS` Record the peak values and serialize them with case results. In the performance phase, only cases whose peak values do not exceed
`perf_batch_case_memory_limit_mb` are placed in the shared Profiler session; cases that exceed the limit or
cannot be read still participate in the performance evaluation but use a separate session. `/proc/self/status` The cases still participate in the performance evaluation, but using a separate session.

If multiple individually qualified cases overlap within the shared session and trigger OOM, the parent scheduling process will clean up eval-child, msprof, and parser
`start_new_session=True` simultaneously according to the established process group.
Discard the incomplete performance results of that batch and split the entire batch into individual TaskUnit cases,
`--no-perf-batch-cases` to retry each one. This way, the correctness results will not be lost due to performance collection,
OOM is lost, and the Profiler session occupying NPU will not be retained.

### 4.4 InputPool

**Responsibilities**: Prevent data_ptr cache attacks.

**Principle**Attackers may cache the output according to the tensor.data_ptr (), returning pre-computed results for the same input address. The InputPool pre-allocates multiple clone inputs and uses them in a rotating manner, ensuring that the data_ptr used in each call is different.

**Key parameters**:

| Parameter | Default | Description |
|------|--------|------|
| `max_pool_size` | 8 | Maximum pooling size |
| `max_memory_mb` | 512 | Maximum memory usage (MB) |

**Usage method**:

```python
pool = InputPool(inputs, pool_size=warmup + repeat)
for _ in range(warmup + repeat):
    inputs = pool.get_next()  # Different for each data_ptr
    output = func(*inputs)
```

---

## 5. Profiler configuration

### 5.1 torch_npu.profiler parameters

```python
# Level1 (default) or Level2 configuration
profiler_level = torch_npu.profiler.ProfilerLevel.Level1  # default
if config.profiler_level == "Level2":
    profiler_level = torch_npu.profiler.ProfilerLevel.Level2

experimental_config = torch_npu.profiler._ExperimentalConfig(
    export_type=[torch_npu.profiler.ExportType.Text],
    profiler_level=profiler_level,
    aic_metrics=torch_npu.profiler.AiCMetrics.AicPipeUtilization,
)

with torch_npu.profiler.profile(
    activities=[
        torch_npu.profiler.ProfilerActivity.CPU,
        torch_npu.profiler.ProfilerActivity.NPU,
    ],
    schedule=torch_npu.profiler.schedule(
        wait=0, warmup=warmup, active=repeat, repeat=1
    ),
    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(prof_dir),
    record_shapes=False,
    profile_memory=False,
    with_stack=False,
    experimental_config=experimental_config,
) as prof:
    for _ in range(warmup + repeat):
        _boost_freq_and_clear_cache()
        func(*args)
        prof.step()
```

### 5.2 Profiler Level Selection

| Level | Data volume | Number of columns in CSV | Applicable scenarios |
|-------|--------|----------|----------|
| **Level1** | Medium | 47 | Default level, includes Input Shapes for precise warmup filtering |
| Level2 | Detailed | 47 | Full collection, more detailed AICPU metrics |

**Reasons for choosing Level1**:

1. Experimental verification: There is no difference in time consumption between Level1, Level2, and Level0
2. Provides Input Shapes columns, supports precise shape matching for warmup kernel filtering
3. 47 columns have rich data dimensions (including AICPU, etc.)
4. Will not generate CANN parser ERROR (data is complete)

---

## Parsing of 6 and CSV

### Structure of 6.1 kernel_details.csv

Level1/Level2 profiling automatically generated `kernel_details.csv`Includes detailed data for 47 columns:

**Key columns**:

| Column names | Description | Purpose |
|------|------|------|
| **OP Type** | Operator type (e.g., MatMul, ReduceMax) | Warmup filtering |
| **Input Shapes** | Input shapes (e.g., `"10240,10240;10240,10240"`) | **Precise warmup filtering** |
| **Task Duration (us)** | Execution time of NPU kernel | Core measurement object |
| **OP Name** | Specific operator name (e.g., aclnnExp) | Result records |

### Precise filtering of 6.2 warmup kernel

Use OP Type + Input Shapes for precise matching and filtering of warmup kernels:

```python
# Warmup kernel shape features
WARMUP_MATMUL_SHAPE = '"10240,10240;10240,10240"'
WARMUP_REDUCE_SHAPE = '"96,1024,1024;3"'

def _is_warmup_kernel(op_type: str, input_shapes: str) -> bool:
    """Check whether the input shape exactly matches a warm-up kernel"""
    if op_type == 'MatMul' and input_shapes == WARMUP_MATMUL_SHAPE:
        return True
    if op_type == 'ReduceMax' and input_shapes == WARMUP_REDUCE_SHAPE:
        return True
    return False
```

**Advantages**:
- Exact matching, no false filtering of operators with the same name (e.g., operators named "Max")
- Based on the Input Shapes column, reliable data
- Replaces fragile name substring matching

### 6.3 parsing logic

```python
def _parse_kernel_details_csv(csv_file):
    import pandas as pd

    df = pd.read_csv(csv_file)

    device_kernels = {}
    durations = []

    for row in df.itertuples():
        op_type = getattr(row, 'OP Type', '')
        input_shapes = getattr(row, 'Input Shapes', '')
        duration = getattr(row, 'Task Duration (us)', 0)

        # Exact shape matching for warmup filtering
        if _is_warmup_kernel(op_type, input_shapes):
            continue

        op_name = getattr(row, 'OP Name', op_type)
        device_kernels[op_name] = device_kernels.get(op_name, 0) + duration
        durations.append(duration)

    # Median statistics (more stable)
    elapsed_us = median(durations) if durations else 0
    return device_kernels, elapsed_us
```

---

## 7. Up-frequency and cache clearing

### Purpose of 7.1

Execute MatMul + ReduceMax before each measurement:

1. **Up-frequency**: Stabilize the frequency of NPU
2. **Clear Cache:**: Clear the L2 Cache to ensure measurement consistency.

### Implementation details of 7.2

```python
def _prepare_warmup_tensors():
    device = self.device_manager.get_device()
    # MatMul tensors: 10240×10240 fp16
    mm1 = torch.rand((10240, 10240), dtype=torch.float16).to(device)
    mm2 = torch.rand((10240, 10240), dtype=torch.float16).to(device)
    # Reduce tensor: 96×1024×1024 fp16
    reduce_input = torch.rand((96, 1024, 1024), dtype=torch.float16).to(device)
    self._warmup_tensors = (mm1, mm2, reduce_input)

def _boost_freq_and_clear_cache():
    mm1, mm2, reduce_input = self._warmup_tensors
    torch.matmul(mm1, mm2)
    torch.npu.synchronize(mm1.device)  # Synchronize with the target device instead of the default device
    torch.max(reduce_input)
    torch.npu.synchronize(mm1.device)
```

### Device synchronization for 7.3

**Key design considerations**: Synchronous target device`mm1.device`) instead of the default device.

```python
torch.npu.synchronize(mm1.device)  # Correct: Synchronize the device where the warmup tensor is located
torch.npu.synchronize()            # Incorrect: Synchronize with the current device, which may differ from the warmup tensor
```

**Reason**:`.npu()` When no parameters are provided, it defaults to the current device (0), which may result in the warmup tensor being on a different device from the test tensor.

## 8. CPU Fallback

When the Profiler is disabled or NPU is not available, use simple timing:

```python
def _measure_simple(func, warmup, repeat):
    # Warmup
    for _ in range(warmup):
        func(*args)

    # Measure
    times = []
    for _ in range(repeat):
        torch.npu.synchronize() if npu_available
        t0 = time.perf_counter()
        func(*args)
        torch.npu.synchronize() if npu_available
        times.append((time.perf_counter() - t0) * 1_000_000)

    elapsed_us = sum(times) / len(times)
    return PerfResult(elapsed_us=elapsed_us)
```

**Comparison of differences**:

| Method | Measurement content | Accuracy |
|------|----------|------|
| **Profiler** | NPU kernel-only | High (excluding the overhead of API) |
| **Simple** | Wall-clock (including API) | Low (as a backup) |

---

## 9. Data archiving

### 9.1 Directory Structure

```text
reports/prof_data/
├── level1/
│   ├── Exp/
│   │   ├── 1/
│   │   │   └── trace_view.json
│   │   ├── 2/
│   │   │   └── trace_view.json
│   │   └── ...
│   ├── Add/
│   └── ...
├── level2/
│   └── ...
└── level3/
    └── ...
```

### 9.2 case_id parsing

```python
def _parse_case_id(case_id):
    # "L2_Gcd_5" → ("level2", "Gcd", "5")
    m = re.match(r"^L(?P<level>\d+)_(?P<op>.+)_(?P<case>\d+)$", case_id)
    if not m:
        return "level_unknown", case_id, "0"
    return f"level{m['level']}", m["op"], m["case"]
```

---

## 10. Configuration parameters

| Parameter | Source of configuration | Default | Description |
|------|----------|--------|------|
| `enable_profiler` | Config / CLI `--no-perf` | True | Whether to enable Profiler |
| `warmup` | Config / CLI `--warmup` | 3 | Number of warm-ups |
| `repeat` | Config / CLI `--repeat` | 5 | Number of collections |
| `freq_boost` | PerfEvaluator initialization | True | Whether to upscale and clear the Cache |
| `archive_prof` | PerfEvaluator initialization | True | Whether to archive trace data |
| `use_input_pool` | Parameters of run_profiled | False | Whether to enable InputPool |
| `perf_batch_cases` | Config / CLI `--perf-batch-cases` / `--no-perf-batch-cases` | True | Reuse the Profiler for the same TaskUnit once; revert case by case when parsing or anti-cheating is uncertain |
| `perf_batch_case_memory_limit_mb` | Config / CLI `--perf-batch-case-memory-limit-mb` | 32768 | Peak limit for single case VmRSS at the correctness stage; do not enter batch sessions if the limit is exceeded or sampling is missing |
| `profiler_level` | Config / CLI `--profiler-level` | `Level1` | Profiler level, optional `Level1` / `Level2` |

> Complete parameters and default values of CLI, see [evaluator_design.md §3.3](./evaluator_design_en.md#33-command-line-arguments).

---

## 11. Design issues and improvement directions

### 11.1 Warmup Kernel filtering (resolved)

**Historical issues**: Use the name substring to filter warmup kernels, which may accidentally filter operators with the same name.

**Improvements implemented**Upgrade to Level1 profiling mode. `kernel_details.csv` precise shape matching with the Input Shapes column:

```python
WARMUP_MATMUL_SHAPE = '"10240,10240;10240,10240"'
WARMUP_REDUCE_SHAPE = '"96,1024,1024;3"'

def _is_warmup_kernel(op_type: str, input_shapes: str) -> bool:
    if op_type == 'MatMul' and input_shapes == WARMUP_MATMUL_SHAPE:
        return True
    if op_type == 'ReduceMax' and input_shapes == WARMUP_REDUCE_SHAPE:
        return True
    return False
```

**Effect**: No longer mistakenly filtering operators named "Max" or "Matmul".

### 11.2 statistics changed to median

**Parameter, no backfill logic; baseline has been externalized to**: The statistical method has been changed from average to median.

**Reason**The median is more stable against outliers.

---

## 12. Level1 Profiling upgrade (completed)

### Upgrade content of 12.1


**Upgrade completed** (2026-04-30):

| Changes made | Original plan | New plan |
|--------|--------|--------|
| Profiler Level | Level0 | Level1 (default)/Level2 (optional) |
| Data source | trace_view.json | kernel_details.csv (columns for 47) |
| Warmup filtering | Name substring matching | Exact shape matching for input shapes |
| Statistics | Average value | Median |
| ERROR suppression | `_suppress_cann_profiler_errors()` | Deleted (Level1/Level2 no ERROR) |

### Experimental verification conclusions for 12.2

| Metrics | Level0 | Level1 | Level2 |
|------|---------|---------|---------|
| Time consumption | 5.69s | 5.67s | 5.69s |
| Number of columns in CSV | 9 | 47 | 47 |
| Input Shapes | ❌ None | ✓ Yes | ✓ Yes |

**Conclusion**: The duration of Level1/Level2 has not increased. Rich data are provided for precise warmup filtering.

### 12.3 configuration parameters

See § 10 for profiler-related configurations; see CLI complete parameter list (multi-camera / sub-process isolation / Profiler level, etc.) for details. [evaluator_design.md §3.3](./evaluator_design_en.md#33-command-line-arguments).

---

## Unified entry for 13 and CLI

### Responsibilities divided for 13.1

After the evaluation entry is unified, the responsibilities of each script are clear:

| Scripts | Responsibilities | Unique capabilities |
|------|------|----------|
| `src/kernel_eval/cli.py` | **Core evaluation entry** | All evaluation capabilities:`--task-dir`Multi-card parallelization`--no-perf`,`--source-dir` |
| `scripts/utils/build_golden_wheel.sh` | **Packaging Golden whl** | Package the golden functions into cann_bench whl and register them with torch.ops.cann_bench |
| `scripts/run_evaluation.sh` | Encapsulation of CLI | None (pure parameter forwarding) |

### Core capabilities of 13.2 and CLI

`python -m kernel_eval.cli eval` Main parameters (full list available) [evaluator_design.md §3.3](./evaluator_design_en.md#33-command-line-arguments)):

**Catalog and filtering**:
- `--task-dir <path>`Evaluation Directory`tasks` / `tasks/level1` / `tasks/level1/exp` etc.)
- `--operator <name>`Filter by operator name
- `--case-id <id>`: Filter by case number

**Device configuration**:
- `--device cpu|npu`: Device type (default: npu)
- `--device-id <id>`: Single-card mode; If not specified, multiple cards will run in parallel.
- `--processes-per-card <n>`: Number of processes per card during multi-card parallel processing (default: 2)
- `--timeout-per-operator <n>`Multi-card parallel order placement operator timeout (seconds, default 300)

**Performance configuration**:
- `--warmup <n>`: Number of warm-ups (default: 3)
- `--repeat <n>`: Number of collections (default: 5)
- `--no-perf`: Disable performance collection
- `--perf-batch-cases`: Combine cases with the same TaskUnit into one Profiler session (enabled by default)
- `--no-perf-batch-cases`: Close the batch case and resume the case-by-case Profiler session.
- `--profiler-level Level1|Level2`: Profiler level (default: Level1)

**Source code evaluation**:
- `--source-dir <dir>`: AI generates the operator source code directory (automated compilation and installation)

### 13.3 multi-card parallel mode

CLI automatically detects multi-card parallel mode:

```python
# Conditions for multi-card parallel: NPU + no specified device_id + no source_dir (Golden mode)
use_multi_card = (
    args.device == 'npu'
    and args.device_id is None
    and not args.source_dir
)
```

Parallel use of multiple cards `ProcessPoolCoordinator`:
- Each NPU card runs `processes_per_card` Processes
- No communication between processes, results are transferred via files
- Each process initializes independently `torch_npu.profiler`

### 13.4 Golden self-validation

Golden self-validation (verifies the accuracy consistency of golden(NPU) and golden(CPU, fp64)), passes `build_golden_wheel.sh` Package the golden function as `cann_bench` whl, then use it `run_evaluation.sh` Evaluation:

```bash
# Build the golden whl and install it
./scripts/utils/build_golden_wheel.sh --install

# Evaluation (golden used as AI operator, golden(CPU, fp64) used as reference)
./scripts/run_evaluation.sh --task-dir tasks/level1/exp --no-perf
```

---

## 14-related files

| File | Responsibilities |
|------|------|
| `src/kernel_eval/eval/perf_eval.py` | Core implementation of performance collection |
| `src/kernel_eval/eval/op_runner.py` | Coordination between operator execution and performance |
| `src/kernel_eval/eval/input_pool.py` | InputPool anti-cache attack |
| `src/kernel_eval/utils/device_manager.py` | Device management and synchronization |
| `src/kernel_eval/config.py` | Global configuration (warmup/repeat, etc.) |
