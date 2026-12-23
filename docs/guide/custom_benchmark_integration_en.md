# Guide for integrating custom evaluation sets

> **Reading scope and pre-integration checks**: The text contains access design and sample code. The implemented classes in it cannot be directly regarded as current executable plugins. The actual signature is as follows `src/kernel_eval/base/`,`registry/bench_registry.py` and existing bench tests. The ordinary accuracy path also supports CPU execution, and performance collection still requires Ascend NPU.
>
> The new CANN style bundle should provide `<bench_root>/metadata/VERSION`, corresponding weight segments and platform metadata; do not silently borrow the main line set version. Refer to the output contract, version/weight, and command parameters respectively [contribution guide](contributing_en.md), [Version strategy](version_policy_en.md), [Quick start guide](quick_start_en.md) Unregistered frameworks/platforms require independent adaptation and verification.

## Overview

cann-bench supports integration with other evaluation systems. This document describes how to integrate custom evaluation sets.

**Important notes**:
- cann-bench is designed for **CANN/NPU** evaluation system, performance collection uses `torch_npu.profiler`
- Performance collection only supports **Ascend NPU**; There is also a CPU precision verification path, which does not support CUDA performance collection.
- When integrating with other evaluation sets, correctness verification and scoring calculation can be adapted, but performance collection must be executed on NPU

## Architecture hierarchy

```text
┌─────────────────────────────────────────────────────────────┐
│  *BenchRegistry Layer (Evaluation Set Configuration) │*
│  ├─ *BenchConfig (Unified Configuration) │*
│  └─ *Automatic Assembly: Loader + ScoringScheme + Checker │*
├─────────────────────────────────────────────────────────────┤
│  *Base Layer (Base Class Definition) │*
│  ├─ models.py: TaskSpec / CaseSpec / InputSpec / OutputSpec  │
│  ├─ result.py: AccuracyResult / PerfResult                   │
│  ├─ loaders.py: TaskLoader / CaseLoader / GoldenLoaderBase   │
│  ├─ *checker.py: CorrectnessChecker (Base Class) │*
│  ├─ matcher.py: OperatorMatcherBase                          │
│  └─ *scoring.py: ScoringScheme (Base Class) │*
├─────────────────────────────────────────────────────────────┤
│  *Benchmarks Layer (Specialized for CANN) │*
│  ├─ cann_loader.py: CannTaskLoader / CannCaseLoader          │
│  ├─ cann_spec.py: CannTaskSpec / CannCaseSpec                │
│  ├─ *Checker Implementation Located in Separate Checkers/, Not in Benchmarks/ │*
│  ├─ cann_matcher.py: OperatorMatcher                         │
│  ├─ cann_scoring.py: CannScoringScheme / SOL-Score           │
│  └─ *cann.py: Export + Registry Registration │*
├─────────────────────────────────────────────────────────────┤
│  *Registry Layer (Registration Mechanism) │*
│  ├─ *LoaderRegistry: Registration of TaskLoader / CaseLoader │*
│  ├─ *GoldenLoaderRegistry: Registration of GoldenLoader │*
│  ├─ *OperatorMatcherRegistry: Registration of Matcher │*
│  ├─ *CheckerRegistry: Registration of Checker │*
│  ├─ *ScoringSchemeRegistry: Registration of ScoringScheme │*
│  └─ *BenchRegistry: Aggregation of Evaluation Set Configuration │*
├─────────────────────────────────────────────────────────────┤
│  *Eval Layer (Evaluation Execution - Only for NPU) │*
│  ├─ *PerfEvaluator (Performance Collection - torch_npu.profiler) │*
│  ├─ *CorrectnessChecker (Accuracy Judgment - Plug-and-play) │*
│  └─ *Evaluator (Coordinator) │*
└─────────────────────────────────────────────────────────────┘
```

## Directory Structure

```text
src/kernel_eval/
├── base/                  # Base class layer │
│   ├── models.py          # TaskSpec, CaseSpec, InputSpec, OutputSpec, SolutionSpec
│   ├── result.py          # AccuracyResult, PerfResult, OutputResult
│   ├── loaders.py         # TaskLoader, CaseLoader, GoldenLoaderBase, OperatorDirMixin
│   ├── checker.py         # CorrectnessChecker (Base Class)
│   ├── matcher.py         # OperatorMatcherBase (Base Class)
│   ├── scoring.py         # ScoringScheme (Base Class)
│   └── enums.py           # Enumeration Definition
│
├── benches/               # Specialized Layers of CANN (Flat Structure)
│   ├── cann_loader.py     # CannTaskLoader, CannCaseLoader, GoldenLoader
│   ├── cann_spec.py       # CannTaskSpec, CannCaseSpec, CannInputSpec, CannOutputSpec
│   ├── cann_solution.py   # CannSolutionSpec
│   ├── cann_matcher.py    # OperatorMatcher
│   ├── cann_scoring.py    # CannScoringScheme, SimpleComparisonScheme, RecordingOnlyScheme
│   ├── cann.py            # Export All CANN Components + Registry Registration
│   └── __init__.py        # Aggregation Import
│
├── registry/              # Registration Mechanism
│   ├── loader_registry.py
│   ├── golden_registry.py
│   ├── matcher_registry.py
│   ├── checker_registry.py
│   ├── scoring_registry.py
│   └── bench_registry.py
│
├── data/                  # Data tool layer
│   ├── data_generator.py  # DataGenerator
│   └── package_manager.py # PackageManager
│
├── eval/                  # Evaluation execution layer
│   ├── evaluator.py
│   ├── op_runner.py
│   ├── accuracy_eval.py
│   ├── perf_eval.py
│   └── results.py
│
├── report/                # Report generation layer
│   └── report_generator.py
│
├── utils/                 # Tool Layer
│   ├── compare.py
│   ├── tensor_utils.py
│   └── ...
│
└── cli.py                 # CLI Entry Point
```

General Checkers Located at `src/kernel_eval/checkers/relative_error_checker.py` and `allclose_checker.py`; Thresholds Located at `utils/thresholds.py`.

## BenchRegistry: Unified Configuration Mechanism

By using BenchRegistry, all dependent components can be automatically assembled with just one specification: `--bench-name` Register custom evaluation sets

```python
from kernel_eval.registry.bench_registry import BenchRegistry, BenchConfig

# Register custom evaluation sets.
BenchRegistry.register('my_bench', BenchConfig(
    task_loader='my_task_loader',
    case_loader='my_case_loader',
    scoring_scheme='simple_comparison',
    checker='relative_error',
    golden_precision='fp64_cpu',  # Golden accuracy strategy (see below)
    precision_thresholds={'float16': 0.001, 'float32': 0.0001},
    description='Custom NPU benchmark suite',
))
```

**Use CLI**:

```bash
# Use evaluation sets (automatically load all configurations)
PYTHONPATH=src python -m kernel_eval.cli eval --bench-name my_bench

# Use the default CANN evaluation set
PYTHONPATH=src python -m kernel_eval.cli eval --bench-name cann
```

### golden_precision accuracy strategy

`BenchConfig.golden_precision` Control the calculation accuracy and devices of the Golden reference output. The strategy involves `Evaluator._apply_golden_precision()` Transforming input tensors before executing the golden version.

| Strategy | Input transformation | Execution device | Description |
|------|---------|---------|------|
| `fp64_cpu`(Default) | `tensors_to_fp64_cpu` | CPU, float64 | Increase accuracy to fp64 to avoid overflow contamination from NPU |
| `native_cpu` | `tensors_to_cpu` | CPU, original accuracy | Maintain the original accuracy for calculations on CPU |
| `native_npu` | Invariance | NPU, original accuracy | Maintain the original accuracy for calculations on NPU |

**Checker for three-way comparison**:

The checker receives three streams of data for accuracy judgment:

| Input | Meaning | Source |
|------|------|------|
| `ai_output` | Output of AI operator | Execute with the original accuracy of NPU |
| `golden_output` | Golden reference output | Derived from… `golden_precision` Strategy determination |
| `native_output` | Reference output with the same accuracy | Used for small value range judgment, with the same accuracy as the AI output |

`native_output` Acquisition strategy:
- `fp64_cpu` When the golden version is fp64 (different accuracy), run CPU separately for the same accuracy golden version
- `native_cpu` / `native_npu` When the golden version has the same accuracy, reuse it directly `golden_result.outputs` Avoid redundant calculations

```python
# Example: Selecting the appropriate golden_precision for different evaluation sets
BenchRegistry.register('kernel_triton', BenchConfig(
    ...
    golden_precision='fp64_cpu',   # Compare Triton kernel with fp64 golden version, with strict accuracy verification
))

BenchRegistry.register('quick_smoke', BenchConfig(
    ...
    golden_precision='native_npu', # Quick smoke testing, where the golden version runs directly on NPU
))
```

## Access Scenarios

### Scenario 1: New case format + built-in scoring scheme

Applicable: Case definition formats may differ, but scoring requirements are consistent with the built-in scheme

#### Step 1: Define data model (optional)

If the built-in scheme is sufficient `TaskSpec` / `CaseSpec` You can directly use metadata to store specialized fields:

```python
from kernel_eval.base import TaskSpec, CaseSpec

# Use the base class directly, with specialized fields stored in metadata
task = TaskSpec(
    task_id="my_op_001",
    name="MyOperator",
    metadata={
        'custom_field1': 'value1',
        'custom_field2': 'value2',
    }
)

case = CaseSpec(
    case_id="my_op_001_1",
    input_shapes=[[1024, 1024]],
    dtypes=["float32"],
    metadata={
        'baseline_perf_us': 100.0,  # Performance baseline
    }
)
```

If strong typing of specialized fields is required, define a subclass:

```python
from dataclasses import dataclass
from kernel_eval.base import TaskSpec, CaseSpec

@dataclass
class MyTaskSpec(TaskSpec):
    """Custom task specification"""
    custom_field1: str = ""
    custom_perf_baseline: float = 0.0

@dataclass
class MyCaseSpec(CaseSpec):
    """Custom case specification"""
    custom_perf_baseline: float = 0.0
```

#### Step 2: Implement the Loader subclass

```python
from pathlib import Path
from typing import List, Optional, Dict, Any
import yaml

from kernel_eval.base import TaskLoader, CaseLoader, TaskSpec, CaseSpec

class MyTaskLoader(TaskLoader):
    """Custom Task Loader"""

    def __init__(self, bench_root: str):
        self.bench_root = Path(bench_root)
        self._cache: Dict[str, TaskSpec] = {}

    def list_tasks(self) -> List[TaskSpec]:
        """List All Tasks"""
        tasks = []
        for task_file in self.bench_root.glob("**/my_task.yaml"):
            try:
                task_spec = self.get_task(str(task_file.parent.relative_to(self.bench_root)))
                if task_spec:
                    tasks.append(task_spec)
            except Exception as e:
                print(f"[WARN] Failed to load {task_file}: {e}")
        return tasks

    def get_task(self, task_id: str) -> Optional[TaskSpec]:
        """Get specified tasks"""
        if task_id in self._cache:
            return self._cache[task_id]

        task_file = self.bench_root / task_id / "my_task.yaml"
        if not task_file.exists():
            return None

        with open(task_file) as f:
            data = yaml.safe_load(f)

        task_spec = TaskSpec(
            task_id=task_id,
            name=data.get('name', ''),
            description=data.get('description', ''),
            metadata={
                'baseline_perf_us': data.get('baseline_us', 0.0),
            }
        )
        self._cache[task_id] = task_spec
        return task_spec

    def get_statistics(self) -> Dict[str, Any]:
        """Access to statistical information"""
        tasks = self.list_tasks()
        return {'total': len(tasks)}


class MyCaseLoader(CaseLoader):
    """Custom case loader"""

    def __init__(self, bench_root: str):
        self.bench_root = Path(bench_root)

    def scan_all(self) -> List[CaseSpec]:
        """Scan all cases"""
        cases = []
        for case_file in self.bench_root.glob("**/my_cases.yaml"):
            cases.extend(self._load_cases(case_file))
        return cases

    def scan_by_task(self, task_name: str) -> List[CaseSpec]:
        """Scan cases for the specified task"""
        all_cases = self.scan_all()
        return [c for c in all_cases if c.metadata.get('task_name', '').lower() == task_name.lower()]

    def _load_cases(self, case_file: Path) -> List[CaseSpec]:
        """Loading Case Files"""
        with open(case_file) as f:
            data = yaml.safe_load(f)

        rel_path = str(case_file.parent.relative_to(self.bench_root))
        cases = []

        for case_data in data.get('cases', []):
            case_spec = CaseSpec(
                case_id=f"{rel_path}_{case_data.get('id', 0)}",
                input_shapes=case_data.get('input_shapes', []),
                dtypes=case_data.get('dtypes', []),
                attrs=case_data.get('attrs', {}),
                value_ranges=case_data.get('value_ranges', []),
                metadata={
                    'task_name': case_data.get('task_name', ''),
                    'baseline_perf_us': case_data.get('baseline_us', 0.0),
                }
            )
            cases.append(case_spec)

        return cases

    def get_statistics(self) -> Dict[str, Any]:
        """Access to statistical information"""
        cases = self.scan_all()
        return {'total': len(cases)}
```

#### Step 3: Register the Loader

```python
from kernel_eval.registry.loader_registry import LoaderRegistry

# Register custom evaluation sets.
LoaderRegistry.register_task_loader("my_bench", MyTaskLoader)
LoaderRegistry.register_case_loader("my_bench", MyCaseLoader)
```

#### Step 4: Use it

```python
from kernel_eval.registry.loader_registry import LoaderRegistry
from kernel_eval.benches.cann_scoring import ScoringCalculator

# Obtain the custom Loader
task_loader = LoaderRegistry.get_task_loader("my_bench", bench_root="/path/to/my_bench")
case_loader = LoaderRegistry.get_case_loader("my_bench", bench_root="/path/to/my_bench")

# List tasks and cases
tasks = task_loader.list_tasks()
cases = case_loader.scan_all()

# Use the built-in scoring scheme
from kernel_eval.registry.scoring_registry import ScoringSchemeRegistry
scheme = ScoringSchemeRegistry.get("simple_comparison")  # Acceleration ratio scheme
```

---

### Scenario 2: New scoring scheme

Applicable: Different scoring formulas (e.g., custom baseline sources, custom scoring formulas)

#### Step 1: Implement the subclass of the scoring scheme

```python
from typing import Any, List, Optional
from kernel_eval.base import ScoringScheme, CaseScoreInfo, PerfResult

class HistoricalComparisonScheme(ScoringScheme):
    """Score by comparison with historical results.

    Use baselines from historical runs rather than from case definitions.
    Speedup = baseline_us / elapsed_us.
    """

    def get_scheme_name(self) -> str:
        return "historical_comparison"

    def get_scheme_description(self) -> str:
        return "Historical comparison: use the baseline from prior runs"

    def prepare_baseline(self, case_spec: Any) -> float:
        """Obtaining baselines from historical data files"""
        # Read from the historical JSON file
        import json
        from pathlib import Path

        history_file = Path("reports/history_perf.json")
        if history_file.exists():
            with open(history_file) as f:
                history = json.load(f)
            case_id = case_spec.case_id if hasattr(case_spec, 'case_id') else str(case_spec)
            return history.get(case_id, {}).get('avg_elapsed_us', 0.0)

        # Or obtain it from the case metadata
        if hasattr(case_spec, 'metadata'):
            return case_spec.metadata.get('baseline_perf_us', 0.0)

        return 0.0

    def calculate_case_score(self, perf_result: PerfResult, baseline_us: float) -> Optional[float]:
        """Calculate speedup"""
        elapsed_us = perf_result.elapsed_us

        if elapsed_us <= 0 or baseline_us <= 0:
            return None

        return baseline_us / elapsed_us

    def aggregate_operator_scores(
        self,
        case_scores: List[CaseScoreInfo],
        compile_passed: bool = True,
        total_cases: int = None
    ) -> float:
        """Aggregate the operator score."""
        if total_cases is None:
            total_cases = len(case_scores)

        passed_cases = [s for s in case_scores if s.passed]
        if not passed_cases:
            return 0.0

        scores = [s.score for s in passed_cases if s.score is not None]
        if not scores:
            return 0.0

        # Average acceleration ratio * pass_rate * 100
        avg_speedup = sum(scores) / len(scores)
        pass_rate = len(passed_cases) / total_cases

        return min(avg_speedup * pass_rate * 100, 100)
```

#### Step 2: Register the scoring scheme

```python
from kernel_eval.registry.scoring_registry import ScoringSchemeRegistry

ScoringSchemeRegistry.register("historical_comparison", HistoricalComparisonScheme())
```

---

### Scenario 3: Example of fully new evaluation set integration

The following example integrates a NPU evaluation set in a custom format:

```python
# my_npu_bench.py

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Any
import json

from kernel_eval.base import TaskSpec, CaseSpec, TaskLoader, CaseLoader, ScoringScheme, CaseScoreInfo, PerfResult
from kernel_eval.registry.loader_registry import LoaderRegistry
from kernel_eval.registry.scoring_registry import ScoringSchemeRegistry


# === Data model (using metadata to store specialized fields) ===

# No need to define a subclass; directly use TaskSpec/CaseSpec + metadata


# === Loader implementation ===

class LegacyTaskLoader(TaskLoader):
    """Loader for the legacy case format.

    The legacy format stores operator metadata and a list of cases in one JSON file per operator.
    """

    def __init__(self, bench_root: str):
        self.bench_root = Path(bench_root)
        self._cache: Dict[str, TaskSpec] = {}

    def list_tasks(self) -> List[TaskSpec]:
        tasks = []
        for op_file in self.bench_root.glob("**/operator.json"):
            rel_path = str(op_file.parent.relative_to(self.bench_root))
            task = self.get_task(rel_path)
            if task:
                tasks.append(task)
        return tasks

    def get_task(self, task_id: str) -> Optional[TaskSpec]:
        if task_id in self._cache:
            return self._cache[task_id]

        op_file = self.bench_root / task_id / "operator.json"
        if not op_file.exists():
            return None

        with open(op_file) as f:
            data = json.load(f)

        task_spec = TaskSpec(
            task_id=task_id,
            name=data.get('name', ''),
            description=data.get('description', ''),
            metadata={
                'baseline_perf_us': data.get('baseline_us', 0.0),
                't_hw_us': data.get('t_hw_us', 0.0),
                'category': data.get('category', ''),
            }
        )
        self._cache[task_id] = task_spec
        return task_spec

    def get_statistics(self) -> Dict[str, Any]:
        tasks = self.list_tasks()
        return {'total': len(tasks)}


class LegacyCaseLoader(CaseLoader):
    """Old version of the case loader"""

    def __init__(self, bench_root: str):
        self.bench_root = Path(bench_root)

    def scan_all(self) -> List[CaseSpec]:
        cases = []
        for op_file in self.bench_root.glob("**/operator.json"):
            rel_path = str(op_file.parent.relative_to(self.bench_root))
            cases.extend(self._load_cases(op_file, rel_path))
        return cases

    def scan_by_task(self, task_name: str) -> List[CaseSpec]:
        all_cases = self.scan_all()
        return [c for c in all_cases if c.metadata.get('operator', '').lower() == task_name.lower()]

    def _load_cases(self, op_file: Path, rel_path: str) -> List[CaseSpec]:
        with open(op_file) as f:
            data = json.load(f)

        cases = []
        for i, case_data in enumerate(data.get('test_cases', [])):
            cases.append(CaseSpec(
                case_id=f"{rel_path}_{i}",
                input_shapes=case_data.get('shapes', []),
                dtypes=case_data.get('dtypes', []),
                attrs=case_data.get('attrs', {}),
                value_ranges=case_data.get('value_ranges', []),
                metadata={
                    'operator': data.get('name', ''),
                    'rel_path': rel_path,
                    'baseline_perf_us': case_data.get('baseline_us', data.get('baseline_us', 0.0)),
                    't_hw_us': case_data.get('t_hw_us', data.get('t_hw_us', 0.0)),
                }
            ))
        return cases

    def get_statistics(self) -> Dict[str, Any]:
        cases = self.scan_all()
        return {'total': len(cases)}


# === Registration ===

LoaderRegistry.register_task_loader("legacy", LegacyTaskLoader)
LoaderRegistry.register_case_loader("legacy", LegacyCaseLoader)

# Use the CANN built-in scoring scheme (SOL -Score)
# Or register a custom scoring scheme
```

## Built-in scoring scheme

| Scheme name | Description | Applicable scenarios |
|--------|------|----------|
| `cann` | SOL-Score (baseline + t_hw) | CANN evaluation set (default) |
| `simple_comparison` | Acceleration ratio = baseline / elapsed time | Evaluation set with a baseline |
| `recording_only` | Only recorded, no scoring | Evaluation set without a baseline |

---

## Baseline adaptation method

The baseline (performance baseline) is a key reference point for scoring. The sources of baselines vary across different evaluation sets, and it is recommended to unify the method of storing and retrieving them. `CaseSpec.metadata` Classification of Baseline sources

### Baseline source classification.

| Source | Description | Adaptation method |
|------|------|----------|
| **Pre-defined use cases** | Pre-calibrated in the configuration file | Stored `cases.yaml`/`cases.csv`Parsed by Loader `metadata` |
| **Historical data** | Retrieved from historical run records | ScoringScheme `prepare_baseline()` Historical files read from |
| **Reference implementation run** | Real-time running reference implementation collected | Preprocessing before evaluation, or dynamically calculated in ScoringScheme |
| **Third-party library benchmarks** | Execution time of high-performance libraries | Stored as the "optimal achievable baseline" in the configuration |

### Scenario A: Pre-prepared Baseline for Use Cases

Applicable: The baseline has been pre-collected and solidified into the configuration file (the most recommended method)

#### Step 1: Configuration file format

```yaml
# Example of cases.yaml (pre-prepared baseline)
cases:
  - case_id: 1
    input_shape: [[1024, 1024]]
    dtype: [float32]
    baseline_perf_us: 1250.0    # Execution time of the pre-prepared reference implementation
    baseline_optimized_us: 800.0  # Execution time of the pre-prepared optimized implementation (optional)

  - case_id: 2
    input_shape: [[2048, 2048]]
    dtype: [float16]
    baseline_perf_us: 450.0
```

#### Step 2: Loader parsing to metadata

```python
from kernel_eval.base import CaseLoader, CaseSpec

class MyCaseLoader(CaseLoader):
    def _load_cases(self, case_file: Path) -> List[CaseSpec]:
        with open(case_file) as f:
            data = yaml.safe_load(f)

        cases = []
        for case_data in data.get('cases', []):
            case = CaseSpec(
                case_id=case_data.get('case_id', ''),
                input_shapes=case_data.get('input_shape', []),
                dtypes=case_data.get('dtype', []),
                # Baseline stored in metadata (unified API)
                metadata={
                    'baseline_perf_us': case_data.get('baseline_perf_us', 0.0),
                    'baseline_optimized_us': case_data.get('baseline_optimized_us', 0.0),
                }
            )
            cases.append(case)
        return cases
```

#### Step 3: Obtaining the baseline from ScoringScheme

```python
from kernel_eval.base import ScoringScheme, PerfResult

class SpeedupScoringScheme(ScoringScheme):
    def prepare_baseline(self, case_spec) -> float:
        """Get baseline from CaseSpec.metadata"""
        if hasattr(case_spec, 'metadata'):
            return case_spec.metadata.get('baseline_perf_us', 0.0)
        return 0.0

    def calculate_case_score(self, perf_result: PerfResult, baseline_us: float) -> Optional[float]:
        """Compute Speedup = baseline / elapsed."""
        elapsed_us = perf_result.elapsed_us
        if elapsed_us <= 0 or baseline_us <= 0:
            return None
        return baseline_us / elapsed_us
```

### Scenario B: Multiple Baseline Sources (dynamic selection)

Applicable: The same evaluation set requires support for multiple baseline sources (such as execution times of different reference implementations)

```python
from kernel_eval.base import ScoringScheme, PerfResult

class MultiBaselineScoringScheme(ScoringScheme):
    """Scoring scheme that supports multiple baseline sources."""

    def __init__(self, baseline_source: str = 'default'):
        self.baseline_source = baseline_source  # 'default' or 'optimized'

    def prepare_baseline(self, case_spec) -> float:
        """Select baseline source according to configuration"""
        if not hasattr(case_spec, 'metadata'):
            return 0.0

        metadata = case_spec.metadata
        if self.baseline_source == 'optimized':
            # Using the optimized baseline (e.g., high-performance libraries)
            return metadata.get('baseline_optimized_us',
                                metadata.get('baseline_perf_us', 0.0))
        else:
            # Using the standard baseline by default
            return metadata.get('baseline_perf_us', 0.0)

    def calculate_case_score(self, perf_result: PerfResult, baseline_us: float) -> Optional[float]:
        if perf_result.elapsed_us <= 0 or baseline_us <= 0:
            return None
        return baseline_us / perf_result.elapsed_us
```

### Scenario C: Historical Data Baseline

Applicable: The baseline is dynamically obtained from historical running data

```python
from kernel_eval.base import ScoringScheme

class HistoricalBaselineScheme(ScoringScheme):
    """Get baseline from history JSON files"""

    def __init__(self, history_file: str = "reports/history_perf.json"):
        self.history_file = Path(history_file)
        self._history_cache = None

    def _load_history(self) -> Dict[str, float]:
        if self._history_cache is None and self.history_file.exists():
            with open(self.history_file) as f:
                self._history_cache = json.load(f)
        return self._history_cache or {}

    def prepare_baseline(self, case_spec) -> float:
        history = self._load_history()
        case_id = case_spec.case_id if hasattr(case_spec, 'case_id') else str(case_spec)
        return history.get(case_id, {}).get('avg_elapsed_us', 0.0)
```

---

## Golden function loading adaptation

The source of Golden (reference implementation) varies depending on the evaluation system. The current architecture supports this `GoldenLoaderRegistry` Registration mechanism

### Classification of Golden sources

| Evaluation system | Golden sources | Files/functions |
|----------|-------------|-----------|
| **cann-bench** | golden.py within the operator directory | `tasks/{level}/{op}/golden.py` Functions within this |
| **External evaluation set A** | Standard implementation of PyTorch | `torch.matmul`,`torch.nn.functional.relu` etc. |
| **External evaluation set B** | Forward of the Model class | `validation/module.py` in `Model.forward` |
| **External evaluation set C** | Individual reference.py | `reference.py` Implementation functions within it |

### Scenario A: Inheriting a subclass of GoldenLoaderBase

Applicable: Golden file location or naming differs from cann-bench

```python
from pathlib import Path
import importlib.util
from kernel_eval.base import GoldenLoaderBase

class ExternalGoldenLoader(GoldenLoaderBase):
    """Load Model.forward from validation/module.py"""

    def __init__(self, bench_root: str):
        self.bench_root = Path(bench_root)

    def get_golden_function(self, task_id: str) -> Callable:
        """Loading forward method for Model class"""
        module_path = self.bench_root / task_id / "validation" / "module.py"
        if not module_path.exists():
            raise ImportError(f"Module not found: {module_path}")

        # Dynamic loading
        spec = importlib.util.spec_from_file_location("module", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # Accessing the Model class
        if not hasattr(module, 'Model'):
            raise AttributeError(f"Model class not found in the module")

        model_cls = getattr(module, 'Model')

        # Returning the forward method
        return model_cls().forward

    def get_input_function(self, task_id: str) -> Optional[Callable]:
        """Load get_inputs from prepare_inputs.py"""
        prep_path = self.bench_root / task_id / "validation" / "prepare_inputs.py"
        if not prep_path.exists():
            return None

        spec = importlib.util.spec_from_file_location("prepare_inputs", prep_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        return getattr(module, 'get_inputs', None)

    def get_output_function(self, task_id: str) -> Optional[Callable]:
        """Loading get_output (if any) from prepare_inputs.py"""
        prep_path = self.bench_root / task_id / "validation" / "prepare_inputs.py"
        if not prep_path.exists():
            return None

        spec = importlib.util.spec_from_file_location("prepare_inputs", prep_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        return getattr(module, 'get_output', None)
```

### Scenario B: Using the standard implementation of PyTorch as Golden

Applicable: Golden directly uses the built-in functions of PyTorch

```python
from typing import Callable, Dict
import torch

from kernel_eval.base import GoldenLoaderBase

class PyTorchRefLoader(GoldenLoaderBase):
    """Use the PyTorch reference implementation as the golden function."""

    # Standard function mapping table
    REFERENCE_MAP: Dict[str, Callable] = {
        'matmul': torch.matmul,
        'add': torch.add,
        'mul': torch.mul,
        'relu': torch.nn.functional.relu,
        'gelu': torch.nn.functional.gelu,
        'softmax': torch.nn.functional.softmax,
        'layer_norm': torch.nn.functional.layer_norm,
    }

    def __init__(self, bench_root: str = None):
        self.bench_root = bench_root  # May not be necessary

    def get_golden_function(self, op_name: str) -> Callable:
        """Returns to PyTorch standard according to a number of subnames"""
        op_key = op_name.lower().replace('_', '')
        if op_key in self.REFERENCE_MAP:
            return self.REFERENCE_MAP[op_key]

        # Attempting to obtain from torch directly
        if hasattr(torch, op_key):
            return getattr(torch, op_key)
        if hasattr(torch.nn.functional, op_key):
            return getattr(torch.nn.functional, op_key)

        raise ImportError(f"PyTorch reference implementation not found for {op_name}")

    def get_input_function(self, task_id: str) -> Optional[Callable]:
        """PyTorch standard realization usually does not require custom input generation"""
        return None

    def get_output_function(self, task_id: str) -> Optional[Callable]:
        """PyTorch reference outputs usually need no post-processing."""
        return None
```

### Scenario C: Registering a custom GoldenLoader

```python
from kernel_eval.registry.golden_registry import GoldenLoaderRegistry

# Registering a custom GoldenLoader
GoldenLoaderRegistry.register('pytorch_ref', PyTorchRefLoader)

# Using it within BenchConfig
from kernel_eval.registry.bench_registry import BenchRegistry, BenchConfig

BenchRegistry.register('kernelbench', BenchConfig(
    task_loader='kernelbench',
    case_loader='kernelbench',
    golden_loader='pytorch_ref',  # Using the standard implementation of PyTorch
    scoring_scheme='speedup',
    checker='allclose',
    ...
))
```

---

## Adaptation of OperatorMatcher

OperatorMatcher is responsible for loading and matching AI operator functions. AI operator sources vary across different evaluation systems, requiring adaptation.

### Classification of AI operator sources

| Evaluation system | Sources of AI operators | Loading methods |
|----------|-------------|----------|
| **cann-bench** | `torch.ops.cann_bench` or `cann_bench` Modules | Through `torch.ops` or `import` Loading |
| **KernelBench** | Triton kernel or `kernel_gen_ops` Modules | Triton compilation or module import |
| **Custom evaluation set A** | Dynamically compiled CUDA kernel | JIT is loaded after compilation |
| **Custom evaluation set B** | Python function submitted by user | Dynamically imported from the submission directory |

### Scenario A: Inheriting a subclass of OperatorMatcherBase

Applicable to AI operators whose source is different from cann-bench (e.g., Triton kernel)

```python
from typing import Callable, Dict, Optional
import importlib.util

from kernel_eval.base import OperatorMatcherBase
from kernel_eval.benches.cann_loader import CannTaskLoader

class TritonOperatorMatcher(OperatorMatcherBase):
    """Load AI-generated operators from Triton kernel files."""

    def __init__(self, operator_loader: CannTaskLoader):
        self.operator_loader = operator_loader
        self._kernel_cache: Dict[str, Callable] = {}

    def load_ai_operator(self, kernel_name: str) -> Callable:
        """Load Triton Kernel function

        Args:
            kernel_name: Kernel Name (e. g. problem_id)

        Returns:
            Triton Kernel function
        """
        cache_key = kernel_name.lower()
        if cache_key in self._kernel_cache:
            return self._kernel_cache[cache_key]

        # Load Triton kernel from the submission directory
        kernel_file = self.operator_loader.bench_root / kernel_name / "submission" / "kernel.py"
        if not kernel_file.exists():
            raise ImportError(f"Triton kernel file not found: {kernel_file}")

        spec = importlib.util.spec_from_file_location("kernel", kernel_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # Obtain kernel function (assuming a naming convention)
        kernel_func = getattr(module, 'triton_kernel', None)
        if kernel_func is None:
            # Try other naming conventions
            kernel_func = getattr(module, kernel_name.lower(), None)
            if kernel_func is None:
                raise AttributeError(f"Kernel function not found in {kernel_file}")

        self._kernel_cache[cache_key] = kernel_func
        return kernel_func

    def find_operator_info(self, operator_name: str) -> Optional:
        """Find information about the operator."""
        return self.operator_loader.get_task(operator_name)

    def clear_cache(self):
        """Clear Cache"""
        self._kernel_cache.clear()
```

### Scenario B: Load from torch.ops (general pattern)

Applicable: AI operator passes `torch.ops` Registration

```python
import torch
from typing import Callable, Dict, List, Optional

from kernel_eval.base import OperatorMatcherBase

class TorchOpsMatcher(OperatorMatcherBase):
    """Load AI-generated operators from torch.ops."""

    def __init__(self, operator_loader, ops_namespace: str = "custom_ops"):
        self.operator_loader = operator_loader
        self.ops_namespace = ops_namespace
        self._op_cache: Dict[str, Callable] = {}

    def load_ai_operator(self, op_name: str) -> Callable:
        """Load the operator from torch.ops.{namespace}."""
        cache_key = op_name.lower()
        if cache_key in self._op_cache:
            return self._op_cache[cache_key]

        # Obtain namespace
        if not hasattr(torch.ops, self.ops_namespace):
            raise ImportError(f"torch.ops.{self.ops_namespace} is not registered")

        namespace = getattr(torch.ops, self.ops_namespace)

        # Try various naming variations
        candidates = self._get_name_candidates(op_name)
        for name in candidates:
            if hasattr(namespace, name):
                func = getattr(namespace, name)
                self._op_cache[cache_key] = func
                return func

        raise AttributeError(f"torch.ops.{self.ops_namespace} has no operator named {op_name}")

    def _get_name_candidates(self, op_name: str) -> List[str]:
        """Generate a list of named candidates"""
        return [
            op_name.lower(),
            op_name.replace('_', ''),
            op_name.replace(' ', '_').lower(),
        ]

    def find_operator_info(self, operator_name: str) -> Optional:
        return self.operator_loader.get_task(operator_name)

    def clear_cache(self):
        self._op_cache.clear()
```

### Scenario C: Register using OperatorMatcherRegistry

Applicable: Register custom OperatorMatcher in the evaluation system

```python
from kernel_eval.registry.matcher_registry import OperatorMatcherRegistry
from kernel_eval.base import OperatorMatcherBase

# 1 defines a custom Matcher (as in Scenario A/B)

# 2 is registered in the Registry
OperatorMatcherRegistry.register("triton", TritonOperatorMatcher)
OperatorMatcherRegistry.register("torch_ops", TorchOpsMatcher)

# 3 specifies operator_matcher in BenchConfig
from kernel_eval.registry.bench_registry import BenchRegistry, BenchConfig

BenchRegistry.register('kernelbench', BenchConfig(
    task_loader='kernelbench',
    case_loader='kernelbench',
    golden_loader='torch_compile',  # torch.compile serves as the golden reference
    operator_matcher='triton',      # Triton kernel serves as the AI operator
    scoring_scheme='pass_at_k',     # Pass@k scoring
    checker='torch_compile',        # torch.compile correctness benchmark
    description='KernelBench Triton kernel evaluation',
))
```

### OperatorMatcherBase abstract API

```python
# src/kernel_eval/base/matcher.py

from abc import ABC, abstractmethod
from typing import Callable, Optional

class OperatorMatcherBase(ABC):
    """Abstract base class for AI operator matchers."""

    @abstractmethod
    def load_ai_operator(self, operator_name: str) -> Callable:
        """Load the AI-generated operator function.

        Args:
            operator_name: Operator name or identifier

        Returns:
            Callable operator function
        """
        pass

    @abstractmethod
    def find_operator_info(self, operator_name: str) -> Optional:
        """Find the operator definition.

        Args:
            operator_name: Operator name

        Returns:
            TaskSpec or similar object, containing information about the operator
        """
        pass

    @abstractmethod
    def clear_cache(self) -> None:
        """Clear the operator cache."""
        pass
```

### OperatorMatcherRegistry API

```python
# src/kernel_eval/registry/matcher_registry.py

class OperatorMatcherRegistry:
    """Registry for AI operator matchers."""

    @classmethod
    def register(cls, name: str, matcher_cls: Type[OperatorMatcherBase]) -> None:
        """Register Matcher Class"""

    @classmethod
    def get(cls, name: str = None, operator_loader = None) -> OperatorMatcherBase:
        """Instantiate and return the matcher."""

    @classmethod
    def get_cls(cls, name: str = None) -> Optional[Type[OperatorMatcherBase]]:
        """Return the matcher class without instantiating it."""

    @classmethod
    def list_matchers(cls) -> List[str]:
        """List registered matchers."""

    @classmethod
    def is_registered(cls, name: str) -> bool:
        """Check for registration"""

# Convenient function
def get_operator_matcher(eval_system: str = "cann", operator_loader = None) -> OperatorMatcherBase:
    """Fetch OperatorMatcher instance"""
```

---

## Correctness benchmark adaptation

The "golden reference" for correctness verification can also be adapted. In addition to the built-in ones, other reference sources can be integrated. `relative_error` and `allclose`Other reference sources can be added.

### Scenario A: Custom correctness benchmark

Applicable: Use custom correctness verification logic

```python
from kernel_eval.base import CorrectnessChecker, AccuracyResult

class CustomReferenceChecker(CorrectnessChecker):
    """Use a custom reference implementation for correctness checks."""

    def __init__(self, rtol: float = 1e-2, atol: float = 1e-2):
        self.rtol = rtol
        self.atol = atol

    def check(self, ai_output, ref_func, inputs, **kwargs) -> AccuracyResult:
        rtol = kwargs.get('rtol', self.rtol)
        atol = kwargs.get('atol', self.atol)

        import torch

        # Obtain golden output by executing reference implementation
        with torch.no_grad():
            golden_output = ref_func(*inputs)

        # allclose comparison
        passed = torch.allclose(ai_output, golden_output, rtol=rtol, atol=atol)

        # Calculate error statistics (optional)
        max_abs_err = 0.0
        max_rel_err = 0.0
        if isinstance(ai_output, torch.Tensor) and isinstance(golden_output, torch.Tensor):
            abs_diff = torch.abs(ai_output - golden_output)
            max_abs_err = abs_diff.max().item()
            rel_diff = abs_diff / (torch.abs(golden_output) + 1e-7)
            max_rel_err = rel_diff.max().item()

        return AccuracyResult(
            passed=passed,
            threshold=rtol,
            metadata={
                'max_abs_error': max_abs_err,
                'max_rel_error': max_rel_err,
            }
        )
```

Registration:

```python
from kernel_eval.registry.checker_registry import CheckerRegistry

CheckerRegistry.register("custom_ref", CustomReferenceChecker(rtol=1e-2, atol=1e-2))
```

**Note**: Refer to the implementation `ref_func` Execution must be completed on NPU to ensure that the output is compared with that of AI operators on the same device.

### Scenario B: Custom accuracy threshold (based on dtype)

Applicable: Different data types use different accuracy thresholds

```python
from kernel_eval.base import CorrectnessChecker, AccuracyResult

class DtypeAwareChecker(CorrectnessChecker):
    """Use different accuracy thresholds by dtype."""

    DEFAULT_THRESHOLDS = {
        'float16': {'rtol': 1e-2, 'atol': 1e-2},
        'bfloat16': {'rtol': 1e-2, 'atol': 1e-2},
        'float32': {'rtol': 1e-4, 'atol': 1e-4},
        'float64': {'rtol': 1e-5, 'atol': 1e-5},
    }

    def check(self, ai_output, ref_output, inputs, dtype: str = None, **kwargs) -> AccuracyResult:
        # Select threshold based on dtype
        thresholds = self.DEFAULT_THRESHOLDS.get(dtype or 'float32',
                                                   {'rtol': 1e-4, 'atol': 1e-4})
        rtol = kwargs.get('rtol', thresholds['rtol'])
        atol = kwargs.get('atol', thresholds['atol'])

        passed = torch.allclose(ai_output, ref_output, rtol=rtol, atol=atol)

        return AccuracyResult(passed=passed, threshold=rtol)
```

---

## Pass@k metric calculation

Applicable to scenarios requiring multiple sampling statistics (e.g., when the model generates multiple candidate kernels).

### Concept explanation

Pass@k: Estimated probability of at least one success in k attempts sampled from n attempts.

Formula:`Pass@k = 1 - C(n-c, k) / C(n, k)`where c represents the number of successes.

### Implementation

```python
from math import comb
from kernel_eval.base import ScoringScheme, CaseScoreInfo, PerfResult

class PassAtKScoringScheme(ScoringScheme):
    """Scoring scheme that supports the Pass@k metric."""

    def compute_pass_at_k(self, results: List[bool], k: int) -> float:
        """Calculating Pass@k

        Args:
            results: List of successes/failures per attempt
            k: Number of attempts sampled

        Returns:
            Pass@k Probability estimate[0, 1]
        """
        n = len(results)
        c = sum(results)  # Number of successes

        if n < k:
            return 0.0
        if c >= n - k + 1:  # Number of failures < k, which implies
            return 1.0

        # Pass@k = 1 - C(n-c, k) / C(n, k)
        return 1.0 - comb(n - c, k) / comb(n, k)

    def aggregate_operator_scores(
        self,
        case_scores: List[CaseScoreInfo],
        compile_passed: bool = True,
        total_cases: int = None
    ) -> float:
        """Aggregate operator scores for Pass@1, Pass@5, and Pass@10."""
        results = [s.passed for s in case_scores]

        # Return multiple Pass@k metrics
        return {
            'pass@1': self.compute_pass_at_k(results, 1),
            'pass@5': self.compute_pass_at_k(results, 5) if len(results) >= 5 else 0.0,
            'pass@10': self.compute_pass_at_k(results, 10) if len(results) >= 10 else 0.0,
        }
```

---

## Custom input generation

Some evaluation sets require custom input generation logic (e.g., specific initialization methods).

### Scenario A: Load input generation function from configuration file

```python
from pathlib import Path
from typing import Callable, List
import importlib.util
from kernel_eval.base import CaseSpec

class CustomInputGenerator:
    """Load input generation functions from prepare_inputs.py."""

    def __init__(self, bench_root: str):
        self.bench_root = Path(bench_root)

    def get_input_func(self, task_id: str) -> Optional[Callable]:
        """Loading the input generation function of the given task"""
        prep_file = self.bench_root / task_id / "prepare_inputs.py"
        if not prep_file.exists():
            return None

        # Dynamically load module
        spec = importlib.util.spec_from_file_location("prepare_inputs", prep_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # Obtain get_inputs function
        return getattr(module, 'get_inputs', None)

    def generate_inputs(self, case_spec: CaseSpec) -> List:
        """Generate input data"""
        task_id = case_spec.metadata.get('task_id', '')
        input_func = self.get_input_func(task_id)

        if input_func:
            # Use custom input generation
            param = {
                'shape': str(case_spec.input_shapes),
                'dtype': case_spec.dtypes[0] if case_spec.dtypes else 'float32',
            }
            return input_func(param, device='npu')

        # Use default DataGenerator
        from kernel_eval.data import DataGenerator
        generator = DataGenerator()
        return generator.generate_input_tensors_from_case(
            input_shapes=case_spec.input_shapes,
            dtypes=case_spec.dtypes,
            value_ranges=case_spec.value_ranges,
        )
```

---

## Complete integration example (including Baseline and Pass@k)

The following example demonstrates a complete evaluation set integration, including a pre-defined baseline, Pass@k metrics, and custom correctness benchmarks:

```python
# complete_bench_integration.py

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Any, Callable
from math import comb
import yaml
import json

from kernel_eval.base import TaskSpec, CaseSpec, TaskLoader, CaseLoader, ScoringScheme, CaseScoreInfo, CorrectnessChecker, AccuracyResult, PerfResult
from kernel_eval.registry.loader_registry import LoaderRegistry
from kernel_eval.registry.scoring_registry import ScoringSchemeRegistry
from kernel_eval.registry.checker_registry import CheckerRegistry
import torch


# === Loader implementation (baseline pre-defined) ===

class ExternalBenchTaskLoader(TaskLoader):
    def __init__(self, bench_root: str):
        self.bench_root = Path(bench_root)
        self._cache: Dict[str, TaskSpec] = {}

    def list_tasks(self) -> List[TaskSpec]:
        tasks = []
        for task_file in self.bench_root.glob("**/problem.yaml"):
            rel_path = str(task_file.parent.relative_to(self.bench_root))
            task = self.get_task(rel_path)
            if task:
                tasks.append(task)
        return tasks

    def get_task(self, task_id: str) -> Optional[TaskSpec]:
        if task_id in self._cache:
            return self._cache[task_id]

        task_file = self.bench_root / task_id / "problem.yaml"
        if not task_file.exists():
            return None

        with open(task_file) as f:
            data = yaml.safe_load(f)

        task_spec = TaskSpec(
            task_id=task_id,
            name=data.get('name', ''),
            description=data.get('description', ''),
            metadata={
                'level': data.get('level', 1),
                'category': data.get('category', ''),
            }
        )
        self._cache[task_id] = task_spec
        return task_spec

    def get_statistics(self) -> Dict[str, Any]:
        return {'total': len(self.list_tasks())}


class ExternalBenchCaseLoader(CaseLoader):
    def __init__(self, bench_root: str):
        self.bench_root = Path(bench_root)

    def scan_all(self) -> List[CaseSpec]:
        cases = []
        for task_file in self.bench_root.glob("**/problem.yaml"):
            rel_path = str(task_file.parent.relative_to(self.bench_root))
            cases.extend(self._load_cases(task_file, rel_path))
        return cases

    def scan_by_task(self, task_name: str) -> List[CaseSpec]:
        all_cases = self.scan_all()
        return [c for c in all_cases if c.metadata.get('task_name', '').lower() == task_name.lower()]

    def _load_cases(self, task_file: Path, rel_path: str) -> List[CaseSpec]:
        with open(task_file) as f:
            data = yaml.safe_load(f)

        cases = []
        for i, baseline_info in enumerate(data.get('baselines', [])):
            case = CaseSpec(
                case_id=f"{data['problem_id']}_{i}",
                input_shapes=[baseline_info.get('shape', [])],
                dtypes=[baseline_info.get('dtype', 'float32')],
                # Store the baseline in metadata
                metadata={
                    'task_name': data.get('name', ''),
                    'rel_path': rel_path,
                    'baseline_perf_us': baseline_info.get('baseline_us', 0.0),
                    'baseline_optimized_us': baseline_info.get('optimized_us', 0.0),
                    'level': data.get('level', 1),
                }
            )
            cases.append(case)
        return cases

    def get_statistics(self) -> Dict[str, Any]:
        return {'total': len(self.scan_all())}


# === Implementation of Checker (Custom correctness benchmark) ===

class CustomReferenceChecker(CorrectnessChecker):
    """Use a reference implementation for correctness checks."""

    def __init__(self, rtol: float = 1e-2, atol: float = 1e-2):
        self.rtol = rtol
        self.atol = atol

    def check(self, ai_output, ref_func, inputs, **kwargs) -> AccuracyResult:
        rtol = kwargs.get('rtol', self.rtol)
        atol = kwargs.get('atol', self.atol)

        with torch.no_grad():
            golden_output = ref_func(*inputs)

        passed = torch.allclose(ai_output, golden_output, rtol=rtol, atol=atol)

        return AccuracyResult(passed=passed, threshold=rtol)


# === Implementation of Scoring (Speedup + Pass@k) ===

class SpeedupWithPassAtKScheme(ScoringScheme):
    """Speedup scoring and the Pass@k metric."""

    def get_scheme_name(self) -> str:
        return "speedup_pass_at_k"

    def prepare_baseline(self, case_spec) -> float:
        if hasattr(case_spec, 'metadata'):
            return case_spec.metadata.get('baseline_perf_us', 0.0)
        return 0.0

    def calculate_case_score(self, perf_result: PerfResult, baseline_us: float) -> Optional[float]:
        elapsed_us = perf_result.elapsed_us
        if elapsed_us <= 0 or baseline_us <= 0:
            return None
        return baseline_us / elapsed_us

    def compute_pass_at_k(self, results: List[bool], k: int) -> float:
        n = len(results)
        c = sum(results)
        if n < k:
            return 0.0
        if c >= n - k + 1:
            return 1.0
        return 1.0 - comb(n - c, k) / comb(n, k)

    def aggregate_operator_scores(
        self,
        case_scores: List[CaseScoreInfo],
        compile_passed: bool = True,
        total_cases: int = None
    ) -> Dict[str, Any]:
        results = [s.passed for s in case_scores]
        scores = [s.score for s in case_scores if s.score is not None]

        return {
            'avg_speedup': sum(scores) / len(scores) if scores else 0.0,
            'pass@1': self.compute_pass_at_k(results, 1),
            'pass@5': self.compute_pass_at_k(results, 5) if len(results) >= 5 else 0.0,
            'pass@10': self.compute_pass_at_k(results, 10) if len(results) >= 10 else 0.0,
        }


# === Registration ===

LoaderRegistry.register_task_loader("external_bench", ExternalBenchTaskLoader)
LoaderRegistry.register_case_loader("external_bench", ExternalBenchCaseLoader)
CheckerRegistry.register("custom_ref", CustomReferenceChecker(rtol=1e-2, atol=1e-2))
ScoringSchemeRegistry.register("speedup_pass_at_k", SpeedupWithPassAtKScheme())

from kernel_eval.registry.bench_registry import BenchRegistry, BenchConfig

BenchRegistry.register('external_bench', BenchConfig(
    task_loader='external_bench',
    case_loader='external_bench',
    scoring_scheme='speedup_pass_at_k',
    checker='custom_ref',
    precision_thresholds={'rtol': 1e-2, 'atol': 1e-2},
    default_tasks_root='external_bench/problems',
    description='External benchmark with pre-computed baselines and Pass@k metrics',
))
```

---

## Key design considerations

### Why is the baseline stored uniformly in metadata?

- **Diverse sources**: Case preparation, historical data, reference implementation execution, framework compiler
- **Scoring formula can be customized**SOL -Score, acceleration ratio, custom formula
- **Unified API**:`CaseSpec.metadata['baseline_perf_us']` Allows all ScoringScheme to access it in the same way
- **Easy to extend**: To add a new baseline source, simply modify the Loader or ScoringScheme. prepare_baseline().

### Why should the correctness benchmark be abstracted?

- **Diverse reference sources**:
  - Pre-prepared golden functions (cann-bench)
  - Standard implementations of PyTorch (torch.matmul)
  - Custom reference implementations
- **Different accuracy standards**: MERE / MARE, allclose, custom threshold
- **Threshold based on dtype**: float16 / float32 / bfloat16 may require different precision requirements

### Why is PerfResult a unified class?

- **Unified performance collection**: NPU is in use `torch_npu.profiler`The collection methods are consistent.
- **elapsed_us is a universal metric**: All evaluation sets have running times
- **Specialized metrics are stored through metadata**: baseline, t_hw, roofline, etc.

### Why is the scoring scheme abstracted?

- **Differences in scoring formulas**SOL -Score, acceleration ratio, Pass@k
- **Baseline sources vary**: Use case definition, historical data, framework compiler
- **Different aggregation methods**: Average acceleration ratio, Pass@k, weighted combination

### Why is the Loader abstracted?

- **Differences in case format**YAML, JSON, CSV, Custom format
- **Differences in field naming**: The naming conventions for different evaluation sets are different.
- **Different pre-defined locations for baseline**: Use case file, historical data, separate configuration

### Why is the Golden adapted?

- **Differences in source locations**:
  - Within the operator directory (`golden.py`)
  - Within the verification directory (`validation/module.py`)
  - Standard implementation of PyTorch (`torch.matmul`)
  - Separate reference documents (`reference.py`)
- **Differences in naming**: Function name, class method`Model.forward`)
- **Differences in loading methods**:Dynamic import, direct reference, lookup in mapping table

### Why is OperatorMatcher adapted?

- **Differences in source of AI operators**:
  - torch.ops Registration`torch.ops.cann_bench`)
  - Triton kernel compilation
  - Dynamic import of user-submitted directories
  - Custom modules`cann_bench`)
- **Differences in naming conventions**: PascalCase, snake_case, Custom naming
- **Differences in loading methods**: torch.ops for searching, importlib for dynamic import, Triton JIT for compilation
- **Differences in caching strategies**: Different sources may have different caching requirements.

### Why is performance collection only supported for NPU?

- **Cann-bench localization**: A evaluation system designed specifically for CANN /Ascend NPU
- **Performance collection dependencies**: Use `torch_npu.profiler` Collecting performance data for NPU
- **Not supported on other platforms**: Hardware platforms such as CUDA and TPU are not within the support scope.
- **Correctness verification is adaptable**: The Checker layer can support various correctness benchmarks such as torch.compile. However, final performance collection must be performed on NPU.

## Integration cost

| Scenarios | Code volume | Time |
|------|--------|------|
| New case format (built-in scoring) | 100 - 200 lines | 1 - 2 hours |
| New scoring scheme | 50 - 100 lines | 0.5 - 1 hours |
| Complete new evaluation set | 200 - 300 lines | 2 - 3 hours |

## Usage of CLI

After integrating the new evaluation set, CLI commands will be used `--bench-name` Parameter specification for the evaluation set:

```bash
# List of registered evaluation sets (including descriptions)
PYTHONPATH=src python -m kernel_eval.cli config --list-benches

# List of operators for the CANN evaluation set
PYTHONPATH=src python -m kernel_eval.cli list --bench-name cann

# List of operators for custom evaluation sets
PYTHONPATH=src python -m kernel_eval.cli list --bench-name my_bench

# List of test cases
PYTHONPATH=src python -m kernel_eval.cli list --bench-name my_bench --cases

# View operator details
PYTHONPATH=src python -m kernel_eval.cli info --bench-name my_bench --operator MyOperator

# Execute evaluation (automatically load evaluation set configuration)
PYTHONPATH=src python -m kernel_eval.cli eval --bench-name my_bench

# Execute evaluation (filter operators)
PYTHONPATH=src python -m kernel_eval.cli eval --bench-name my_bench --operator MyOperator
```

### Current restrictions for CLI

`config --list-scoring-schemes` / `config --list-checkers` Although parameters have been declared, the current `cmd_config` still references old module paths, which may cause `ModuleNotFoundError`issues. Therefore, it cannot be used to determine plugin registration failures. The actual registry is located at `registry/scoring_registry.py`,`registry/checker_registry.py`; These two commands need to be verified after the import is fixed. This article does not modify the code defects.

### Parameters

| Parameter | Description | Default |
|------|------|--------|
| `--bench-name` | Name of the evaluation set (automatically load Loader, ScoringScheme, Checker) | `cann` |
| `--task-dir` | Evaluation directory | Configured tasks_root |
| `--operator` | Operator name filtering | None |
| `--level` | Difficulty level filtering (CANN) | None |
