# Design of Baseline performance collection script

**Versions: v3 -draft | Date: 2026 - 06 - 06 | Updates: refs migration strategy + golden.py vs refs distinction**

---

> **⚠️ Current implementation status (authoritative)**: The main text of this article is from an early design phase.`scripts/collect_baseline.py` The actual implementation differs from the original in three key aspects.**This section shall prevail.**:
>
> 1. **Profiler scope**: Actual implementation **ACL launch + msprof export + `MsProfSummaryStrategy`** (`enable_acl_launch_mode=True` / `enable_msprof_export=True` / `perf_metric_strategy_override="msprof_summary"`),**Not**As mentioned in several places in the text `torch_npu.profiler` + `KernelDetailsStrategy`Therefore, the baseline collection scope is `run_evaluation` exactly the same as the default scope**Not exactly the same**The collected values need to be manually verified.
> 2. **Default output**: Written to the isolation directory by default **`scripts/baseline/output/<hardware>.json`**(Clearly marked "not contaminating tasks/metadata/"),**needs to be manually reviewed before merging**to `<bench>/metadata/<hardware>.json` before it can be scored and loaded—not "the default output is already BaselineStore metadata that can be directly loaded".
> 3. **`--patch-yaml` Not implemented**: The script does not have this parameter, nor does it have a cases.yaml backfill logic; moreover, the baseline has been externalized (cases.yaml /csv no longer includes it). `baseline_perf_us`/`t_hw_us`Determined by `test_cases_yaml_csv_consistency` mandatory requirements), and the backfill scheme has been abolished.

## 1. Background

Current baseline performance data`baseline_perf_us` / `t_hw_us`) There are two independent implementations for the collection:

| System | Location | Profiler | Data parsing | Number of trials | Operator code |
|------|------|----------|----------|----------|----------|
| `inner/` | `cann-bench-dev/inner/baseline_perf_prof/scripts/` | ACL `acl.prof` + msprof | Pattern interval extraction (op_summary, CSV) | 20 | `refs/level{1-4}.py` Handwriting |
| `run_evaluation` | `cann-bench/src/kernel_eval/eval/perf_eval.py` | `torch_npu.profiler` Level1/Level2 | `KernelDetailsStrategy` (kernel_details CSV) | 5 (warmup=3) | Candidate operators (submission wheel) |

Both systems**Profiler API, data parsing scope, collection parameters**Completely different, resulting in different evaluations for the same operator under the same conditions `elapsed_us` Possible inconsistencies. Discrepancies between baseline calibration values and evaluation scores can affect the fairness of the scoring

**Target**: Design a `scripts/collect_baseline.py` script,**reuse the evaluation system `PerfEvaluator`**(Actually, it involves ACL launch + msprof export + `MsProfSummaryStrategy` collection, see the implementation status at the top), and at the same time**migrate the NPU reference operator code** (`refs/level{1-4}.py` + `ref_registry.py` + `inputs.py`) to `scripts/baseline/`, non-intrusive `src/kernel_eval/` changes to the code.

> **Updates for v3**: v2 incorrectly designed as `golden.py` serve as the baseline reference operator. In reality, **`golden.py` and `refs/` there are two different implementations**with different purposes:
>
> | File | Purpose | Execution Environment | Kernel topology |
> |------|------|----------|-----------------|
> | `golden.py` | **Accuracy Comparison**(Golden Reference Output) | CPU / fp64 (Avoid NPU Overflow) | Multiple Independent Kernels (Mul + Add + Exp, etc.) |
> | `refs/level{1-4}.py` | **Performance Baseline Collection**(Production-level Reference for NPU) | NPU / Original Accuracy | Fused Kernels (AutomaticBufferFusionOp, npu_swiglu, etc.) |
>
> Using `exp` Operators as Examples:
> - `golden.py`: `torch.exp(scale * x + shift)` → Mul + Add + Exp (3 Independent Kernels)
> - `refs/level1.py`: `exp_ref` To use `torch.compile` + torchair → `AutomaticBufferFusionOp`(1 Fused Kernels)
>
> To use `golden.py` Performing Baseline Collection Will Lead to **Kernel Topology Not Consistent with Production Environment**Baseline Values Are Overpriced (Multiple Small Kernels vs. One Large Fused Kernel), Incorrect Scoring Baseline.
>
> Therefore, v3 Should Be Revised to: `cann-bench-dev/inner/baseline_perf_prof/scripts/` The Below `ref_registry.py`,`refs/level{1-4}.py`,`inputs.py` **Migrate to `scripts/baseline/`**The Script Passes Through `sys.path` Importing the Migrated Code.

---

## 2. Design Principles

| Principles | Description |
|------|------|
| **Current Situation** | Reusing The Same `PerfEvaluator`, but the baseline collection is mandatory `MsProfSummaryStrategy`(ACL Single Operator Deployment), And `run_evaluation` The Default Situation Is Not Exactly The Same; Collection Values Need Manual Verification Before Acceptance (See Top Implementation Current Situation) |
| **Non-intrusive to src** | Used through import in the script `src/kernel_eval` Public classes, but no modifications made `src/` No files created |
| **Migrate refs** | Divide `inner/baseline_perf_prof/scripts/` The Below `ref_registry.py`,`refs/`,`inputs.py` Migrate to `scripts/baseline/`At the same level as the collection script, ref_registry.py maintains auto-discovery |
| **Metadata in JSON format** | Output and `BaselineStore` Compatible JSON; write to the isolation directory by default. `scripts/baseline/output/<hardware>.json`Requires manual review before merging into `<bench>/metadata/<hardware>.json` (`--patch-yaml` Not implemented, see implementation status at the top |
| **Single command execution** | One command is sufficient to collect the baseline for specified operators/levels, no need to manually combine multiple scripts |

---

## Overall architecture of 3

```text
scripts/collect_baseline.py
┌─────────────────────┐    ┌─────────────────────────────────────────┐
│ ref_registry.py     │    │ src/kernel_eval/                       │
│ + refs/level{1-4}.py│    │   eval/perf_eval.py   (PerfEvaluator) │
│ + inputs.py         │    │   eval/op_runner.py   (OpRunner)      │
│ *(Reference operator code for NPU) │ │ base/ perf_strategy.py │*
│ *(Migrated from inner) │ │ data/ data_generator.py │*
│                     │    │   config.py / device_manager.py        │
│                     │    │   benches/cann_loader.py               │
└─────────────────────┘    │   *(Performance collection + data loading logic) │*
         │                 └─────────────────────────────────────────┘
         ▼                                 │
  ref_fn(inputs, attrs)                    │
         │                                 ▼
         │               OpRunner.run(ref_fn, params,
         │               case_id_str, inputs,
         │               to_device=True, enable_profiler=True)
         │                                 │
         │                                 ▼
         │               PerfEvaluator.run_profiled()
         │                                 │
         │                                 ▼
         │               MsProfSummaryStrategy.parse()
         │                                 │
         │                                 ▼
         │               PerfResult.elapsed_us + metadata
         │                                 │
┌──────────────────────────────────────────▼──────────────────────────┐
│ Output Writer                                                        │
│ └─ *scripts/baseline/output/<hardware>.json (default, isolation directory) │*
│    *Requires manual review before merging into <bench>/metadata/<hardware>Only.json files are scored and loaded │*
└─────────────────────────────────────────────────────────────────────┘
```

> **Architecture description**: The core path is `ref_registry.get_ref()` Load the reference implementation of NPU → `inputs.py` Build input + handle NPU aliases → `OpRunner.run()` Execute the ref function (NPU mode + profiler) → `PerfResult.elapsed_us` Used as the baseline value. The difference from `run_evaluation` evaluating AI operators is **The difference lies in func**: The evaluation uses the AI operator, and the data collection uses the NPU reference.`OpRunner.run()` It is a general-purpose API that accepts any callable.

---

## 4. Reuse strategy

### 4.1 refs migration: from inner to `scripts/baseline/`

```bash
# Migration Command (One-Time Operation)
mkdir -p scripts/baseline/refs

# Copy Core Files
cp ../cann-bench-dev/inner/baseline_perf_prof/scripts/ref_registry.py scripts/baseline/
cp ../cann-bench-dev/inner/baseline_perf_prof/scripts/inputs.py        scripts/baseline/
cp ../cann-bench-dev/inner/baseline_perf_prof/scripts/refs/level1.py   scripts/baseline/refs/
cp ../cann-bench-dev/inner/baseline_perf_prof/scripts/refs/level2.py   scripts/baseline/refs/
cp ../cann-bench-dev/inner/baseline_perf_prof/scripts/refs/level3.py   scripts/baseline/refs/
cp ../cann-bench-dev/inner/baseline_perf_prof/scripts/refs/level4.py   scripts/baseline/refs/
```

After Migration `ref_registry.py` Maintain the original auto-discovery logic (scanning), no modification required—it will automatically align the paths after locating the refs directory. `refs/*.py`Keep the original auto-discovery logic (scanning), no modification required—it will automatically align the paths after locating the refs directory. `Path(__file__).resolve().parent / "refs"` Locate refs directory, and the paths will be automatically aligned after migration.

**Precautions for Migration**:
- `ref_registry.py` of `_load()` Function Usage `Path(__file__).resolve().parent / "refs"` Locate refs directory, and the paths will be automatically adapted to the new path after migration.
- `inputs.py` of `_apply_op_aliases` and `apply_npu_op_aliases` Keep as is – the unique input alias handling specific to these operators is part of refs
- `inputs.py` The seed of `0xC0FFEE + case_id * 31337` And the evaluation system `eval_seed` Different (see § 6.2)
- **Subsequent maintenance**: To add a new operator, simply `scripts/baseline/refs/` the corresponding level file `REGISTRY` by adding entries`ref_registry.py` No modifications required

### 4.2 Performance Collection: Direct import `PerfEvaluator` + `OpRunner`

```python
# scripts/collect_baseline.py
import sys
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from kernel_eval.eval.perf_eval import PerfEvaluator
from kernel_eval.eval.op_runner import OpRunner
from kernel_eval.config import Config
from kernel_eval.utils.device_manager import DeviceManager, DeviceConfig
from kernel_eval.base.perf_strategy import MsProfSummaryStrategy
from kernel_eval.data.data_generator import DataGenerator
from kernel_eval.utils.param_builder import ParamBuilder
```

**Solution Selection**: There are two collection paths—

| Solution | Description | Advantages | Disadvantages |
|------|------|------|------|
| **A. Usage `OpRunner.run()`** | Build the input → `OpRunner.run(ref_fn, params, case_id, inputs, to_device=True, enable_profiler=True)` | Fully reuse the execution + profiling path; OpRunner is internally called `PerfEvaluator.run_profiled()` | It is necessary to fully initialize DeviceManager and OpRunner; ref_fn needs to be packaged as `(inputs, attrs) → outputs` A signature that adapts the calling method of OpRunner |
| **B. Usage `PerfEvaluator.run_profiled()`** | Build the input → Package ref_fn → Directly call `PerfEvaluator.run_profiled(case_id, func, *args)` | More lightweight | Need to handle input construction, to_device, and profiler session manually |

**Recommendation A**.Reason:
- `OpRunner.run()` The logic of encapsulating to_device, enabling the profiler, and collecting output has been completed
- and `run_evaluation` The execution path is completely identical (the same code pipeline)
- The signature of ref_fn is `(inputs, attrs) -> outputs`, while OpRunner expects `func(*args, **kwargs)`, requires a wrapper (see § 4.3)

### Reference code for 4.3: import after migration `ref_registry.py`

```python
# scripts/collect_baseline.py
REFS_DIR = PROJECT_ROOT / "scripts" / "baseline"
sys.path.insert(0, str(REFS_DIR))

import ref_registry
ref_fn = ref_registry.get_ref("level2/cummin")
```

`ref_registry.py` Automatic loading `refs/level{1-4}.py` in `REGISTRY`, return `ref_fn(inputs, attrs) -> outputs` callable.

**Signature adaptation for ref_fn**:`OpRunner.run()` Expectations `func(*args, **kwargs)` In the form of a callable, but `ref_fn` The signature is `(inputs, attrs) -> outputs`(inputs are structured list/tensor-list). A wrapper is needed:

```python
# Signature adaptation wrapper (similar to GenericRefModule in bench_baseline.py)
def ref_fn_wrapper(ref_fn, attrs, *flat_args):
    """ref_fn signed (* flat_args)"""
    # flat_args may need to unflatten based on the structure
    # In simple cases, directly pass inputs=list(flat_args) + attrs
    inputs = list(flat_args)
    return ref_fn(inputs, attrs)
```

A more complete solution is to reuse `bench_baseline.py` of `_flatten_with_structure` + `GenericRefModule` Logic—flatten/unflatten nested inputs.

### 4.4 Input Construction: Two optional paths

| Preferred path | Description |
|----------|------|
| **A. Reuse `DataGenerator`** | import `kernel_eval.data.DataGenerator`Use the evaluation system's data generator directly, which is consistent with the input generation method `run_evaluation` B. Reuse |
| **Import the migrated data `inputs.py`** | Keep the inner input construction logic `inputs.py` (`build_inputs` / `to_device` / `apply_npu_op_aliases`Recommended path B |

**Recommended Path B**Use `inputs.py`Reason:
- `inputs.py` of `build_inputs` It is a supporting input builder for the refs system, and its input format is completely aligned with ref_fn
- `inputs.py` of `apply_npu_op_aliases` Made adjustments to be compatible with NPU input, such as `quant_matmul` of `npu_trans_quant_param` Pre-packaging,`mla` v=k_nope alias,`sparse_flash_attention` value=key[:Dv] alias), these logic are part of refs, not part of the evaluation system
- `inputs.py` The seed of `0xC0FFEE + case_id * 31337` Consistent with inner baseline collection, facilitating cross-system comparison

**Actual solution:**Use `inputs.py` to construct input + NPU alias processing, but**Optional**To use `DataGenerator` as an alternative (when `inputs.py` there are differences in dtype/ value_range parsing with a specific case).

```python
# scripts/collect_baseline.py
import inputs as bench_inputs  # Migrated inputs.py

inputs_cpu = bench_inputs.build_inputs(
    case["input_shape"], case["dtype"],
    case.get("value_range"), case_id, op_key=op_path,
)
inputs_npu = bench_inputs.to_device(inputs_cpu, f"npu:{device_id}")
inputs_npu = bench_inputs.apply_npu_op_aliases(inputs_npu, op_path, attrs)
```

### 4.5 Case found: Reuse `CannCaseLoader` + `CannTaskLoader`

```python
from kernel_eval.registry.loader_registry import get_case_loader, get_task_loader

case_loader = get_case_loader("cann", tasks_root=str(TASKS_ROOT))
task_loader = get_task_loader("cann", tasks_root=str(TASKS_ROOT))

# Obtain all cases of the specified operator
cases = case_loader.scan_by_operator("Cummin")  # → List[CannCaseSpec]

# Obtain operator definition information
op_info = task_loader.get_operator("level2/cummin")  # → CannTaskSpec
```

`CannCaseSpec` Include `input_shapes`,`dtypes`,`value_ranges`,`attrs`,`case_id`,`rel_path` and other fields, which are the structured representation of cases.yaml.

But **`inputs.py` of `build_inputs` Directly accept the original dict field of cases.yaml** (`input_shape`,`dtype`,`value_range`), rather than `CannCaseSpec`Therefore, there are two possible implementation paths in practice:
1. To use `CannCaseLoader` Discover the operator list → Directly read the case dict → `cases.yaml` Directly read case dict → `inputs.build_inputs(case_dict, ...)`
2. To use `CannCaseLoader` Obtain `CannCaseSpec` → Extract fields from `CannCaseSpec` → `inputs.build_inputs(...)`

The recommended path for 1 (simpler and consistent with the input reading method). `bench_baseline.py` The input reading method is consistent with that of).

### 4.6 does not intrude into the src's protection mechanism

| Protection mechanism | Description |
|----------|------|
| **Only imports, no modifications** | The script only imports the public classes, without patching any behaviors `src/kernel_eval` The public class, does not patch any behavior |
| **OpRunner.run() is naturally universal** | `run(func, params, case_id, inputs, ...)` Accepts any callable, no need to add new entry points for baseline collection |
| **Independent sys.path** | The script introduces src and refs during runtime, without contaminating the src's import structure `sys.path.insert` Introduce src and refs to avoid contaminating the import structure of src. |
| **Independent output format** | The data flow is completely independent `metadata/<hardware>.json`, and length matching with `src/kernel_eval` The data flow is completely independent |

---

## 5. Script design

### 5.1 command-line API

```bash
# Collect the baselines of all level1 operators
python scripts/collect_baseline.py --level 1

# Collect individual operators (per rel_path)
python scripts/collect_baseline.py --op level2/cummin

# Collect individual operators (matched by operator name)
python scripts/collect_baseline.py --op Cummin

# Specify case_id
python scripts/collect_baseline.py --op level2/cummin --cases 1,5,13

# Collect all levels
python scripts/collect_baseline.py --all

# Specify hardware and devices
python scripts/collect_baseline.py --level 1 --device-id 7

# Collect parameters (warmup/repeat aligned with run_evaluation default values)
python scripts/collect_baseline.py --op level1/exp --warmup 3 --repeat 5

# High-precision collection (more trials for calibration)
python scripts/collect_baseline.py --op level1/exp --warmup 5 --repeat 20

# Only output to metadata JSON (default behavior)
python scripts/collect_baseline.py --level 1

# Dry-run (only print the plan, no execution)
python scripts/collect_baseline.py --level 1 --dry-run

# Specify the root directory of the evaluation set
python scripts/collect_baseline.py --op level1/exp --bench-root /path/to/tasks
```

### Pseudocode for the core process of 5.2

```python
class BaselineCollector:
    """Baseline Capability Collector"""

    def __init__(self, config: Config, bench_root: Path):
        self.config = config
        self.bench_root = bench_root

        # Initialize evaluation system components (reuse the initialization logic of Evaluator)
        self.device_manager = DeviceManager(DeviceConfig(
            type=config.device_type, device_id=config.device_id,
        ))
        self.perf_evaluator = PerfEvaluator(
            config=config, device_manager=self.device_manager,
            warmup=config.warmup, repeat=config.repeat,
            archive_prof=True,
        )
        self.op_runner = OpRunner(self.device_manager, self.perf_evaluator)

        # Data loader (Case discovery + operator information)
        self.case_loader = get_case_loader("cann", tasks_root=str(bench_root))
        self.task_loader = get_task_loader("cann", tasks_root=str(bench_root))

    def collect_one_case(self, op_path: str, case: dict) -> dict:
        """Collects the baseline performance data for individual case

        Args:
            op_path: Calculator Path, e. g. "level2/cummin"
            case: cases.yaml
                   (including input_shape, dtype, value_range, attrs, case_id)
        """

        case_id = int(case["case_id"])
        case_id_str = f"{op_path}_{case_id}"
        attrs = _normalize_attrs(case.get("attrs") or {})

        # 1. Obtain the reference function
        ref_fn = ref_registry.get_ref(op_path)
        if ref_fn is None:
            return {"op_path": op_path, "case_id": case_id,
                    "skipped": True, "error": f"no ref registered for {op_path}"}

        # 2. Build the input (use inputs.py — the input builder for the reference system)
        try:
            inputs_cpu = bench_inputs.build_inputs(
                case["input_shape"], case["dtype"],
                case.get("value_range"), case_id, op_key=op_path,
            )
            inputs_npu = bench_inputs.to_device(
                inputs_cpu, f"npu:{self.config.device_id}"
            )
            inputs_npu = bench_inputs.apply_npu_op_aliases(
                inputs_npu, op_path, attrs
            )
            flat, structure = _flatten_with_structure(inputs_npu)
        except Exception as e:
            return {"op_path": op_path, "case_id": case_id,
                    "elapsed_us": None, "error_msg": f"input_build_FAIL: {e}"}

        # 3. Wrap the reference as a callable acceptable to OpRunner
        model = GenericRefModule(ref_fn, attrs, structure).npu()

        # 4. Execute the reference function + profiler
        run_result = self.op_runner.run(
            model, flat, case_id_str,
            inputs_npu, to_device=True, enable_profiler=True,
        )

        # 5. Summarize the results
        if not run_result.success:
            return {
                "op_path": op_path, "case_id": case_id,
                "elapsed_us": None, "error_msg": run_result.error,
            }

        perf_result = run_result.perf_result
        return {
            "op_path": op_path, "case_id": case_id,
            "elapsed_us": perf_result.elapsed_us,
            "aicore_e2e": perf_result.metadata.get("aicore_e2e"),
            "aicpukernel_gap": perf_result.metadata.get("aicpukernel_gap"),
            "aicore_e2e_jitter": perf_result.metadata.get("aicore_e2e_jitter"),
            "device_kernels": perf_result.op_times.get("device_kernels", {}),
            "data_source": perf_result.metadata.get("data_source"),
            "error_msg": perf_result.error_msg,
        }
```

> **Relationship with bench_baseline.py (current revision)**:`collect_baseline.py` Through `PerfEvaluator` Collection, but for single operator benchmark scenarios**Also enable ACL launch + msprof export** (`MsProfSummaryStrategy`), similar to the old `bench_baseline.py` ACL +msprof approach, while**No**earlier envisioned `torch_npu.profiler` + `KernelDetailsStrategy`. Therefore, it `run_evaluation` does not completely match the default criteria, and the collected values are verified manually.

### 5.3 Case discovery and batch collection

```python
def discover_ops(self, op_filter=None, level_filter=None):
    """Found list of algorithms to collect"""

    # Obtain all operators from CannTaskLoader
    all_ops = self.task_loader.list_operators()  # → List[CannTaskSpec]

    # Filter by level
    if level_filter:
        all_ops = [op for op in all_ops
                   if op.rel_path.startswith(f"level{level_filter}/")]

    # Filter by operator
    if op_filter:
        all_ops = [op for op in all_ops
                   if op.rel_path == op_filter or op.name == op_filter]

    return all_ops


def collect_op(self, op_path: str, cases_filter: set = None):
    """Collect all case of a single count"""

    # Load cases.yaml (Read directly, compatible with field format of inputs.py)
    cases_yaml = self.bench_root / op_path / "cases.yaml"
    with open(cases_yaml) as f:
        cases = yaml.safe_load(f)["cases"]

    if cases_filter:
        cases = [c for c in cases if int(c["case_id"]) in cases_filter]

    # Check for ref
    ref_fn = ref_registry.get_ref(op_path)
    if ref_fn is None:
        print(f"[SKIP] {op_path}: no ref registered")
        return []

    results = []
    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] Collecting {op_path}_{case['case_id']}...")
        result = self.collect_one_case(op_path, case)
        results.append(result)

        if result.get("elapsed_us") is not None:
            print(f"  ✅ elapsed_us={result['elapsed_us']:.2f}μs")
        else:
            print(f"  ❌ {result.get('error_msg', 'unknown error')}")

        # Clean up memory
        try:
            import torch_npu
            torch_npu.npu.empty_cache()
        except Exception:
            pass
        import gc
        gc.collect()

    return results
```

### Output format of 5.4

#### Metadata of JSON (Compatible with BaselineStore format; written by default) `scripts/baseline/output/<hardware>.json`)

```json
{
  "_metadata": {
    "description": "CANN baseline performance data collected by collect_baseline.py",
    "hardware": "910b2",
    "generated_at": "2026-06-06T15:30:00",
    "source": "collect_baseline.py (PerfEvaluator + MsProfSummaryStrategy + refs)",
    "warmup": 5,
    "repeat": 20,
    "profiler_level": "Level1",
    "input_builder": "inputs.py (seed=0xC0FFEE+case_id*31337)",
    "collection_method": "ref_func_profiling"
  },
  "level2": {
    "cummin": {
      "1": { "baseline_perf_us": 33429.0, "t_hw_us": 1.09 },
      "2": { "baseline_perf_us": 14.58, "t_hw_us": 8.74 }
    }
  }
}
```

Completely consistent with existing format `tasks/metadata/910b2.json` Can be loaded directly`BaselineStore` Can be loaded directly.

> **Note**:`t_hw_us` From the existing metadata JSON (or older cases.yaml), not collected output. Script collection starts from `BaselineStore` / `CannCaseSpec` Reading `t_hw_us`When writing metadata JSON, it should be carried along. Only newly collected cases will be updated. `baseline_perf_us`, without modifying the existing ones `t_hw_us`.

#### cases.yaml Backfilling`--patch-yaml`,**Current status: No script for this**)

> **Parameter, no backfill logic; baseline has been externalized to**: The script is empty. `--patch-yaml` Parameters: no backfilling logic; and the baseline has been externalized to `metadata/<hardware>.json`cases.yaml /csv no longer carries this information `baseline_perf_us`(Forced by) `test_cases_yaml_csv_consistency` The following backfill solutions are only early designs and have been abolished. Retained for historical reference.

Early concept (not implemented): Through regex-based line-level editing (reusing `apply_baselines.py` patch logic), backfill to `baseline_perf_us` Retain comments and format for line-level editing `cases.yaml`:

- Using `ruamel.yaml` Timestamps marked
- Retained. `baseline_source: auto` + `baseline_updated_at` cases are not covered (Must be regenerated after backfill)
- Retained. `baseline_source: manual` The case is not covered (required) `--force`)
- Regen after backfilling `cases.csv`(Call) `scripts/utils/yaml_to_csv.py`)

#### Collection report (readable for humans)

Output table, similar to inner `level{N}_baseline_compare.txt`:

```text
op                               cid  baseline_us  t_hw_us  elapsed_us  elapsed/base  k/call  kernels
-----------------------------------------------------------------------------------------------
cummin                            1     33429.0      1.09     33430.5      1.00x       2  cummin_custom×1+Cast×1
cummin                            2       14.58      8.74      14.60      1.00x       2  Cummin×1+Cast×1
```

---

## 6. Key details

### Selection of 6.1 trial quantities

`run_evaluation` Default warmup = 3, repeat = 5. Baseline collection requires more stable values; recommended:

| Scenarios | warmup | repeat | Description |
|------|--------|--------|------|
| **Quick verification** | 3 | 5 | Consistent with run_evaluation, used for quick comparison |
| **Standard calibration** | 5 | 20 | 20 trials close to inner, better statistical stability |

Script uses default settings **Standard calibration** (warmup = 5, repeat = 20), users can adjust through `--warmup` / `--repeat` Seed differences

### 6.2 `inputs.py` and `DataGenerator` Differences in seeds

Both use different deterministic seed mechanisms:

| Source | Seed formula | Purpose |
|------|----------|------|
| `inputs.py` | `torch.Generator().manual_seed(0xC0FFEE + case_id * 31337)` | Inner baseline collection, maintained consistent with inner comparison |
| `DataGenerator` | `eval_seed=0` → `SHA256(case_id_str) % 2^31` | `run_evaluation` Evaluation, maintained consistent with evaluation |

**Recommended**: Baseline collection is used `inputs.py` Seed mechanism (maintained consistent with inner baseline comparison), but `_metadata` Seed information is recorded for easy traceability.

> **Open questions**: Should it be unified? `DataGenerator` seed? Unified input data is completely consistent with evaluation, but it will result in different input values when compared with inner baseline. See § 14 Q6.

### 6.3 `apply_npu_op_aliases` Handling

`inputs.py` of `apply_npu_op_aliases` Made NPU-specific input compatibility adjustments. Operators involved:

| Operators | Alias processing | Description |
|------|----------|------|
| `level3/quant_matmul` | `_quant_matmul_prepack_scale` | fp32 scale → int64 prepack (`npu_trans_quant_param`), to avoid mixing TransQuantParamV2 kernels into the baseline time |

In addition,`inputs.py` of `_apply_op_aliases`(Alias for CPU) handles more operators:

| Operators | Alias for CPU | Description |
|------|------------|------|
| `level4/mla` | `v == k_nope` | KV cache sharing |
| `level4/sparse_flash_attention` | `value == key[..., :Dv]` | KV cache sharing |
| `level3/roi_align` | boxes[:, 0] = arange(N) % B | Constraints on batch_idx |
| `level3/moe_re_routing` | expert_token_num_per_rank partitioning | Sum == A constraint |

These logic are already included in the migrated `inputs.py` system,`collect_baseline.py` simply call `build_inputs(op_key=op_path)` → `apply_npu_op_aliases(op_path, attrs)` to use them.

### 6.4 `t_hw_us` Source

`t_hw_us`(Hardware theoretical lower limit) comes from manual calibration, not from data collection. When collecting data with scripts:

- **Metadata for JSON already exists**: From `BaselineStore.get_t_hw()` Read it, and retain it when writing new metadata
- **No metadata for JSON exists**(New case):`t_hw_us` Set as 0.0 (needs subsequent manual calibration)
- **cases.yaml exists**(Backfill mode): Read from cases.yaml `t_hw_us`

### Archive 6.5 Profiler data

and `run_evaluation` Consistent behavior: archive intermediate profiling data to `reports/prof_data/baseline/<op_path>/<case_id>/`for easier post-event diagnosis.

Archive path is controlled by `Config.reports_dir` + `PerfEvaluator.prof_data_dir` .

### 6.6 deterministic seeds

Two options (see § 14 Q6):
- **A. `inputs.py` Seed**:`0xC0FFEE + case_id * 31337` — Consistent with inner baseline comparison
- **B. `DataGenerator` Seed**:`SHA256(case_id_str) % 2^31` — Consistent with evaluation results

### 6.7 Anti-cheating Mechanism

Baseline collection is not required `Evaluator.evaluate_case` Anti-cheating mechanism:

- **TorchOpGuard**: The ref function is a trusted reference implementation and does not require monitoring.
- **accuracy_retry**: No need for secondary verification accuracy
- **InputPool**: No need to prevent data_ptr cache attacks

Script settings `torch_op_guard_mode = "off"`,`enable_accuracy_retry = False`.

### 6.8 Ref coverage

REGISTRY coverage for inner refs:

| Level | Number of covered operators | Operators not covered | Description |
|-------|-----------|-----------|------|
| level1 | 8/8 | 0 | Full coverage (exp, gelu, sigmoid, mish, masked_scale, swi_glu, foreach_norm, foreach_addcdiv_scalar) |
| level2 | 16/16 | 0 | Full coverage |
| level3 | 17/~20 | dilation_2d, engram_gate_fusion, mhc_sinkhorn, strided_slice | No equivalent implementation or significant semantic differences for torch/torch_npu |
| level4 | 8/8 | 0 | Full coverage (gqa, grouped_matmul_swiglu_quant, gru, lstm, mha, mla, mla_prolog, sparse_flash_attention) |

Operators not covered `ref_registry.get_ref()` Return `None`Script SKIP recorded with a warning

---

## 7. Directory structure

```text
scripts/
├── collect_baseline.py          # Main script (newly added this time)
├── baseline/                    # Migration directory for refs (copied from inner)
│   ├── ref_registry.py          # Migration: Reference operator registry (auto-discovery)
│   ├── inputs.py                # Migration: Input construction + NPU alias processing
│   ├── output/                  # Default output: <hardware>.json (isolated directory, merged into tasks/metadata/ after review)
│   └── refs/
│       ├── __init__.py          # Migration: Empty __init__
│       ├── level1.py            # Migration: level1 NPU reference implementation (8 operators)
│       ├── level2.py            # Migration: level2 NPU reference implementation (16 operators)
│       ├── level3.py            # Migration: level3 NPU reference implementation (17 operators)
│       └── level4.py            # Migration: level4 NPU reference implementation (8 operators)
├── migrate_baseline_to_data.py  # Existing: cases.yaml → metadata JSON migration
├── run_evaluation.sh            # Existing: Evaluation entry
├── utils/
│   ├── yaml_to_csv.py           # Existing: cases.yaml → cases.csv conversion
│   └── ...
└── ...

tasks/                           # Script not written (default output in scripts/baseline/output/)
├── metadata/
│   ├── 910b2.json               # Target merge: After manual review, merged from scripts/baseline/output/ (BaselineStore loading)
│   └── ...
├── level1/
│   ├── exp/
│   │   ├── cases.yaml           # Data source: Case definition
│   │   ├── golden.py            # Reference: Accuracy comparison (CPU side, not used for baseline collection)
│   │   ├── proto.yaml           # Data source: Operator definition
│   │   └── ...
│   └── ...
└── ...

src/kernel_eval/                 # No files modified
├── eval/
│   ├── perf_eval.py             # import: PerfEvaluator
│   ├── op_runner.py             # import: OpRunner
│   ├── evaluator.py             # Reference: Evaluator initialization + execution process
│   └── ...
├── base/
│   ├── perf_strategy.py         # import: MsProfSummaryStrategy
│   ├── result.py                # import: PerfResult
│   └── ...
├── data/
│   ├── data_generator.py        # Optional import: DataGenerator (to replace input construction)
│   └── ...
├── utils/
│   ├── device_manager.py        # import: DeviceManager
│   ├── baseline_store.py        # import: BaselineStore
│   ├── baseline_resolver.py     # import: DEFAULT_HARDWARE
│   └── ...
├── registry/
│   ├── loader_registry.py       # import: get_case_loader, get_task_loader
│   └── ...
├── benches/
│   ├── cann_loader.py           # import: CannCaseLoader, CannTaskLoader
│   └── ...
└── config.py                    # import: Config

../cann-bench-dev/inner/baseline_perf_prof/scripts/  # Source: Migration source from refs
├── ref_registry.py              # → scripts/baseline/ref_registry.py
├── inputs.py                    # → scripts/baseline/inputs.py
├── bench_baseline.py            # No migration (old script, will be deprecated later)
├── perf_engine.py               # No migration (old profiler engine, replaced with PerfEvaluator)
├── refs/
│   ├── level1.py                # → scripts/baseline/refs/level1.py
│   ├── level2.py                # → scripts/baseline/refs/level2.py
│   ├── level3.py                # → scripts/baseline/refs/level3.py
│   └── level4.py                # → scripts/baseline/refs/level4.py
└── ...
```

---

## Relationship between 8 and existing systems

### Inner of 8.1 `bench_baseline.py`

`collect_baseline.py` **Replacement** `bench_baseline.py` Function, but not deleted. Two systems coexist during the transition period, and the inner system will be gradually deprecated later `bench_baseline.py`.

| Replacement relationship | Old script of inner | New script |
|----------|--------------|--------|
| Operator code | refs/level{1 - 4}.py + ref_registry (in-place reference) | refs/level{1 - 4}.py + ref_registry (migration to scripts/baseline/) |
| Profiler | ACL acl.prof + msprof (perf_engine.py) | ACL launch + msprof export (PerfEvaluator,`enable_msprof_export`) |
| Data parsing | Pattern range (op_summary) | MsProfSummaryStrategy (msprof summary) |
| Input construction | inputs.py (in-place reference) | inputs.py (migration to scripts/baseline/) |
| Case discovery | Manual Enumeration (Hardcoded lists such as LEVEL1_OPS) | CannTaskLoader + CannCaseLoader (Automatically discovered) |
| Output Format | `baseline_perf_<soc>_<ts>.json` | `metadata/<hardware>.json` Format (Default: Written in the isolation directory scripts/baseline/output/) |

### 8.2 `apply_baselines.py` (inner/tests/)

`apply_baselines.py` The cases.yaml backfilling logic has been deprecated due to the externalization of the baseline.`--patch-yaml` Not implemented, see § 5.4); no equivalent replacement is needed anymore.

### 8.3 `migrate_baseline_to_data.py` (scripts/)

`migrate_baseline_to_data.py` The extract mode extracts existing baseline values from cases.yaml into metadata JSON.`collect_baseline.py` The default mode directly produces metadata JSON;**There is no need to write cases.yaml first and then extract it.**——The process is shorter.

The relationship between the two:
- `migrate_baseline_to_data.py`:**Migration**(Moved from cases.yaml to metadata JSON, data remains unchanged)
- `collect_baseline.py`:**Collection**(Re-executes the ref function + profiler, generates new baseline values)

### 8.4 `update_baseline_perf.py` (inner/)

`update_baseline_perf.py` Backfills cases.yaml from test_results.json.`collect_baseline.py` Directly collect + output; no need for intermediate JSON dumps anymore.

### 8.5 `perf_engine.py` (inner/)

`perf_engine.py` (`AdvancedPerformanceEngine`The old profiler engine (ACL profiling + msprof) is not migrated.`collect_baseline.py` To use `PerfEvaluator`(Same as ACL launch + msprof export;`MsProfSummaryStrategy`It is replaced.)

---

## 9. Error Handling and Fault Tolerance

### 9.1 operator execution failed

| Scenarios | Handling | Output |
|------|------|------|
| ref not registered | SKIP, records a warning | `{skipped: True, error: "no ref registered"}` |
| ref returns None (if dtype is not supported) | SKIP, records a warning | `{elapsed_us: None, error_msg: "ref returned None"}` |
| Input construction failed | SKIP, records an error | `{elapsed_us: None, error_msg: "input_build_FAIL"}` |
| ref execution exception (wrong shape / NPU exception) | SKIP, records error + traceback | `{elapsed_us: None, error_msg: ...}` |
| Profiler collection failed (CSV missing / parsing error) | SKIP, records an error | `{elapsed_us: None, error_msg: ...}` |
| NPU device exception | Progressive recovery (consistent with Evaluator.evaluate_operator), skip remaining cases if recovery fails | `{error_msg: "device unrecoverable"}` |

### Partially interrupted collection of 9.2 cases

Script support**Breakpoint continuation of collection**:
- Immediately append results to metadata JSON after each case is collected
- When restarted after interruption, cases with existing results are automatically skipped`--skip-existing`)
- Available through `--force-recollect` Force re-collection of all cases

### 9.3 has no NPU environment

Script when there is no NPU environment (mac / no torch_npu)**Graceful exit**:
- Detection `torch_npu` Whether can be imported
- Print clear prompt and exit (1) if not importable, without crashing
- CPU mode does not support profiler, unable to collect baseline performance data

### 9.4 memory management

and `Evaluator` Consistent:
- Executed after each case is completed `torch_npu.npu.empty_cache()` + `gc.collect()`
- Release outputs tensor
- Caution for large shape cases in OOM environment

---

## 10. Concurrency and resource management

### 10.1 single-process serial collection

Default single-process serial collection, consistent with profiler single-thread constraints `run_evaluation` The profiler's single-threaded constraints remain consistent`torch_npu.profiler` Internally uses global singleton `ProcessPoolExecutor`Multi-thread concurrency may cause Bus error)

### 10.2 Multi-Device Parallelism

Available through `--device-ids 0,1,2,3` Specify multiple NPU devices, with each device running independently:
- The main process distributes the operator list to multiple sub-processes (each bound to a different task): `device_id`)
- The sub-processes collect data serially, and the main process aggregates the results:

> **Note**Currently, multi-process parallel collection is not implemented for P3. Initially, only single-device serial collection is supported.

### 10.3 Timeout Control

and `Evaluator.evaluate_from_source` Consistent:
- Single case timeout:`--case-timeout`(Default: 240 seconds)
- Single operator timeout:`--op-timeout`(Default: 600 seconds)

---

## 11 Priority Implementation

| Priority | Functionality | Description |
|--------|------|------|
| P0 | Ref migration | Copy inner refs/inputs/ref_registry to scripts/baseline/ |
| P0 | Single operator collection | `--op level2/cummin` or `--op Cummin`– The most core function |
| P0 | Metadata output from JSON | Default output, aligned with BaselineStore |
| P0 | Case discovery | CannCaseLoader + CannTaskLoader, automatically discovers cases |
| P1 | Full-level collection | `--level 1` / `--all`– Batch collection |
| P1 | cases.yaml Backfill (Obsolete) | `--patch-yaml` Not implemented, see § 5.4 |
| P1 | Breakpoint continuation of collection | `--skip-existing`– Skips cases that have already been collected |
| P2 | Collection report | Human-readable tabular output |
| P2 | dry-run | `--dry-run`– Lists plans but does not execute them |
| P2 | Multi-hardware dict baseline | `baseline_perf_us: {910b2: 40.2, 910b1: 45.1}` |
| P3 | Multi-device parallel processing | `--device-ids 0,1,2,3`Parallel collection across multiple processes |
| P3 | Timeout control | `--case-timeout` / `--op-timeout` |

---

## 12. Acceptance criteria

1. **Verifiable format**:`collect_baseline.py` Using `MsProfSummaryStrategy`(ACL + msprof export) Collection `elapsed_us`; Due to `run_evaluation` The default format may not be completely consistent. The collected values must be manually verified against the existing baseline/ evaluation measurements before adoption.
2. **BaselineStore can be loaded**: Default output `scripts/baseline/output/<hardware>.json`(Compatible with `BaselineStore` Format); After manual review and merging into `<bench>/metadata/<hardware>.json` It can be `BaselineStore` loaded,`get_perf()` / `get_t_hw()` returning correct values
3. **cases.yaml backfilling (already invalidated, not considered acceptance criteria)**:`--patch-yaml` Not implemented; the baseline has been externalized to metadata JSON, cases.yaml/csv no longer carries it `baseline_perf_us`(Forced by) `test_cases_yaml_csv_consistency` Forced, therefore this item is no longer verified (see top implementation status and § 5.4)
4. **Non-intrusive to src**:`src/kernel_eval/` No files have been modified since
5. **ref_registry can be loaded**:`ref_registry.get_ref()` The returned callable is consistent with the inner old script's ref_fn
6. **refs coverage**: After migration, refs/level{1 - 4}.py covers the same set of operators as the inner script
7. **Input construction is consistent**:`inputs.build_inputs()` Input is consistent with the inner `bench_baseline.py` Input is consistent (same seed → same tensor)
8. **Mac compatibility**: When no NPU environment exists, the script gracefully exits without crashing

---

## 13. Test Plan

| Test Type | Test Content | Method |
|----------|----------|------|
| **UT: ref_registry** | `ref_registry.get_ref("level1/exp")` Return `exp_ref` callable | Import + Check REGISTRY |
| **UT: inputs.py** | `build_inputs(shape, dtype, range, case_id)` Output tensor consistent with inner | Compare tensor values with same seed |
| **UT: Output Format** | Metadata format of JSON is compatible with BaselineStore | `BaselineStore.load()` + `get_perf()` Verification |
| **UT: Retain t_hw_us** | t_hw_us values already exist in metadata JSON after collection | Compare JSON before and after collection |
| **UT: GenericRefModule** | Wrapper correctly handles `(inputs, attrs)` Signature adapted to `(*flat_args)` | Compare ref_fn (inputs, attrs) vs model(flat_args) output |
| **E2E: Single operator collection** | `collect_baseline.py --op level1/exp` Complete execution | Execute in NPU environment, verify output |
| **E2E: Full level dry-run** | `collect_baseline.py --all --dry-run` List all operators + cases | Check completeness of output plan |
| **E2E: Calibration comparison** | Same case,`collect_baseline.py` (MsProfSummaryStrategy)vs `run_evaluation`elapsed_us for (default caliber) | Manual verification and recording of deviation reasons; different profiler calibrations, no fixed deviation threshold |
| **E2E: Compare with inner** | Same case,`collect_baseline.py` vs `bench_baseline.py` Ref kernel topology | The name and quantity of the kernel are consistent. |
| **E2E: No NPU environment available.** | `collect_baseline.py` Gracefully exit in the absence of torch_npu environment. | Check exit code + output message. |
| **E2E: Resume collection from breakpoint.** | Re-run after interruption, but do not re-collect existing results. | Verification `--skip-existing` |

---

## 14:. Open-ended question.

| # | Problem. | Options. | Recommended |
|---|------|------|------|
| Q1 | Whether refs retains a copy of the inner original directory. | A. Only migrate to scripts/baseline/ (inner remains in place, will be deprecated later).<br>B. Delete the copy in inner after migration. | **A** — Two systems coexist during the transition period. |
| Q2 | `inputs.py` Is any adaptation required? | A. Migrate as is (no changes to seed, no changes to logic).<br>B. Use a common seed for SHA256 hash: DataGenerator. | Initial stage. **A**Consider later. **B** |
| Q3 | `TorchOpGuard` Is it enabled? | A. Off (ref is a trusted implementation).<br>B. Warn (for debugging purposes). | **A** |
| Q4 | Is cases.yaml backfilling enabled by default? | A. Defaultly disabled (optional).`--patch-yaml` B. Defaultly enabled.<br>B. Enabled by default | **A** — Metadata from JSON is the main output. |
| Q5 | Multi-hardware baseline format. | A. Single-hardware scalar (910b2.json).<br>B. Multi-hardware Dict | Initial stage. **A**, subsequent expansion B (P3) |
| Q6 | Input to construct the seed mechanism | A. `inputs.py` Seed (`0xC0FFEE + case_id * 31337`, consistent with inner comparison)<br>B. `DataGenerator` Seed (SHA256 hash, consistent with evaluation) | Initial stage. **A**, but `_metadata` Record seed information |
