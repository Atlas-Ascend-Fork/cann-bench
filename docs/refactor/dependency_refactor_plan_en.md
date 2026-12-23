# Dependency refactoring plan

> **Status description (archived)**This article is part of the early refactoring plan. The final implementation may differ from the "target structure" described here. Please refer to the actual code structure for accuracy. Known differences: None created. `core/` Package (`evaluator.py` / `perf_eval.py` / `process_pool.py` In `eval/`,`data_generator.py` / `package_manager.py` In `data/`);`GoldenLoaderBase` In `base/loaders.py` instead of `base/golden.py`;`benches/cann.py` Split into multiple components `cann_*.py` (`cann_loader.py` / `cann_matcher.py` / `cann_scoring.py` / ...).

## I. Current dependency analysis

### Incorrect dependency direction of 1.1

**Correct direction**Specialized classes → Dependencies → Common base classes
**Current issue**Common modules → Dependencies → Specialized classes (Error)

### List of illegal dependencies of 1.2 (Total of 14 items)

| File |Illegal imports | Specialized classes | Correction plan |
|------|------------|--------|----------|
| `data/loader_registry.py` | `from .cann_task_loader import CannTaskLoader` | CannTaskLoader | Remove hard-coded registration, use instead of `benches/cann.py` Registration |
| `data/loader_registry.py` | `from .cann_case_loader import CannCaseLoader` | CannCaseLoader | Same as above |
| `data/golden_loader_registry.py` | `from .golden_loader import GoldenLoader` | GoldenLoader | Remove hard-coded registration |
| `data/bench_registry.py` | `from .cann_task_loader import CannTaskLoader` | CannTaskLoader | Remove direct imports, obtain through Registry |
| `data/package_manager.py` | Depend on CannTaskLoader | CannTaskLoader | Switch to TaskLoader base class type |
| `eval/operator_matcher_registry.py` | Type annotations `CannTaskLoader` | CannTaskLoader | Switch to `TaskLoader` Base class type |
| `eval/evaluator.py` | `from ..data import CannCaseLoader, CannTaskLoader` | CannCaseLoader, CannTaskLoader | Through `get_bench_components()` Obtain |
| `eval/evaluator.py` | `from ..models import CannTaskSpec, CannCaseSpec` | CannTaskSpec, CannCaseSpec | Switch to `TaskSpec`, `CaseSpec` Base class type |
| `eval/process_pool.py` | `from ..models import CannCaseSpec` | CannCaseSpec | Switch to `CaseSpec` Base class type |
| `eval/process_pool.py` | `from ..data import CannCaseLoader` | CannCaseLoader | Obtain through Registry |
| `eval/failure_synthesizer.py` | `from ..models import CannTaskSpec` | CannTaskSpec | Switch to `TaskSpec` Base class type |

---

## II. Directory structure after refactoring

```text
src/kernel_eval/
├── base/                       #[New] All base class collections
│   ├── __init__.py             # Exporting all base classes │
│   ├── loaders.py              # TaskLoader + CaseLoader Base Class
│   ├── golden.py               # GoldenLoaderBase Base Class
│   ├── matcher.py              # OperatorMatcherBase Base Class
│   ├── checker.py              # CorrectnessChecker Base Class
│   ├── scoring.py              # ScoringScheme Base Class
│   ├── models.py               # TaskSpec + CaseSpec + Solution Base Class
│   └── result.py               # PerfResult + AccuracyResult Base Class
│
├── registry/                   # [New]In all registered collections
│   ├── __init__.py             # Export all Registrys + convenient functions
│   ├── loader_registry.py      # Register TaskLoader / CaseLoader
│   ├── golden_registry.py      # Register GoldenLoader
│   ├── matcher_registry.py     # Register OperatorMatcher
│   ├── checker_registry.py     # Register CorrectnessChecker
│   ├── scoring_registry.py     # Register ScoringScheme
│   └── bench_registry.py       # Register BenchConfig
│
├── benches/                    # [New]Specialized implementation for aggregation
│   ├── __init__.py             # Automatically load all benches
│   └── cann.py                 # All specialized versions + registration of CANN
│
├── core/                       # Common core logic (no specialized dependencies)
│   ├── evaluator.py            # Evaluation executor
│   ├── perf_eval.py            # Performance collection
│   ├── process_pool.py         # Process pool management
│   ├── data_generator.py       # Data generation
│   ├── package_manager.py      # Package management
│   └── report_generator.py     # Report generation
│
├── utils/                      # Common tools (unchanged)
├── security/                   # Security check (unchanged)
└── cli.py                      # CLI Entry Point
```

---

## III. Dependency direction correction scheme

### Correction of 3.1 Registry layer

**Principles**Registry does not directly import specialized classes; it only defines registration APIs.

```python
# registry/loader_registry.py (after correction)
from typing import Dict, Type, Optional
from kernel_eval.base.loaders import TaskLoader, CaseLoader

class LoaderRegistry:
    _task_loaders: Dict[str, Type[TaskLoader]] = {}
    _case_loaders: Dict[str, Type[CaseLoader]] = {}

    @classmethod
    def register_task_loader(cls, name: str, loader_cls: Type[TaskLoader]):
        cls._task_loaders[name] = loader_cls

    @classmethod
    def get_task_loader(cls, name: str, **kwargs) -> TaskLoader:
        if name not in cls._task_loaders:
            raise ValueError(f"Task loader '{name}' is not registered")
        return cls._task_loaders[name](**kwargs)

# Remove hardcoded registration at the end
# Registration is handled by benches/cann.py
```

### Correction of 3.2 Evaluator layer

**Principles**Components are obtained through Registry, and type annotations use base classes.

```python
# core/evaluator.py (after correction)
from typing import List, Dict, Any, Callable
from kernel_eval.base.models import TaskSpec, CaseSpec
from kernel_eval.base.result import PerfResult, AccuracyResult
from kernel_eval.registry import get_bench_components, BenchRegistry

class Evaluator:
    def __init__(self, config, bench_name: str = 'cann'):
        self.config = config
        self.bench_name = bench_name

        # Obtain components through Registry (do not directly import specialized classes)
        components = get_bench_components(bench_name, tasks_root=config.tasks_root)
        self.task_loader = components['task_loader']
        self.case_loader = components['case_loader']
        self.golden_loader = components['golden_loader']
        self.operator_matcher = components['operator_matcher']
        self.scoring_scheme = components['scoring_scheme']
        self.checker = components['checker']

    def evaluate_case(self, case: CaseSpec, ai_op_func: Callable = None) -> EvalCaseResult:
        # Type annotations use base class CaseSpec
        ...

    def _filter_cases(self, cases: List[CaseSpec], filter_dict: Dict) -> List[CaseSpec]:
        # Type annotations use base class CaseSpec
        ...
```

### 3.3 benches/ cann.py structure

```python
# benches/ cann.py (specialized implementation for aggregation)

from pathlib import Path
from typing import List, Optional, Dict, Any, Callable
import yaml
import torch

# Import base class
from kernel_eval.base.loaders import TaskLoader, CaseLoader
from kernel_eval.base.golden import GoldenLoaderBase
from kernel_eval.base.matcher import OperatorMatcherBase
from kernel_eval.base.checker import CorrectnessChecker
from kernel_eval.base.scoring import ScoringScheme
from kernel_eval.base.models import TaskSpec, CaseSpec
from kernel_eval.base.result import AccuracyResult

# Import from Registry
from kernel_eval.registry import (
    LoaderRegistry, GoldenLoaderRegistry, OperatorMatcherRegistry,
    CheckerRegistry, ScoringSchemeRegistry, BenchRegistry, BenchConfig
)

# === TaskLoader ===
class CannTaskLoader(TaskLoader):
    ...

# === CaseLoader ===
class CannCaseLoader(CaseLoader):
    ...

# === GoldenLoader ===
class CannGoldenLoader(GoldenLoaderBase):
    ...

# === OperatorMatcher ===
class CannOperatorMatcher(OperatorMatcherBase):
    ...

# === Checker ===
class RelativeErrorChecker(CorrectnessChecker):
    ...

class CannAccuracyResult(AccuracyResult):
    ...

# === ScoringScheme ===
class CannScoringScheme(ScoringScheme):
    ...

# === Models ===
class CannTaskSpec(TaskSpec):
    ...

class CannCaseSpec(CaseSpec):
    ...

# === Registration (at the end of the file) ===
LoaderRegistry.register_task_loader('cann', CannTaskLoader)
LoaderRegistry.register_case_loader('cann', CannCaseLoader)
GoldenLoaderRegistry.register('cann', CannGoldenLoader)
OperatorMatcherRegistry.register('cann', CannOperatorMatcher)
CheckerRegistry.register('relative_error', RelativeErrorChecker)
ScoringSchemeRegistry.register('cann', CannScoringScheme)

BenchRegistry.register('cann', BenchConfig(
    task_loader='cann',
    case_loader='cann',
    golden_loader='cann',
    operator_matcher='cann',
    scoring_scheme='cann',
    checker='relative_error',
    description='CANN NPU operator benchmark suite',
))
```

---

## IV. Corrected dependency diagram

```text
┌─────────────────────────────────────────────────────────────┐
│                    benches/                                  │
│  *benches/ cann.py ──→ Register specialized classes in Registry │*
│  *benches/ kernelbench.py ──→ Register specialized classes in Registry │*
└─────────────────────────────────────────────────────────────┘
                          │
                          │ *Import base class*
                          ↓
┌─────────────────────────────────────────────────────────────┐
│                     base/                                    │
│  *base/ loaders.py ──→ TaskLoader, CaseLoader base classes │*
│  *base/ models.py ──→ TaskSpec, CaseSpec base classes │*
│  *base/ checker.py ──→ CorrectnessChecker base class │*
│  ...                                                         │
│  *(No specialized dependencies) │*
└─────────────────────────────────────────────────────────────┘
                          │
                          │ *Referenced by Registry (type annotations)*
                          ↓
┌─────────────────────────────────────────────────────────────┐
│                    registry/                                 │
│  *registry/ loader_registry.py──→ Register API (no hardcoding) │*
│  *registry/ bench_registry.py──→ Manage BenchConfig │*
│  ...                                                         │
│  *(No specialized classes imported) │*
└─────────────────────────────────────────────────────────────┘
                          │
                          │ *Obtain components through bench_name*
                          ↓
┌─────────────────────────────────────────────────────────────┐
│                     core/                                    │
│  *core/ evaluator.py ──→ Obtain through get_bench_components () │*
│  *core/ process_pool.py──→ Type annotations using base class │*
│  ...                                                         │
│  *(No specialized classes imported) │*
└─────────────────────────────────────────────────────────────┘
```

**Dependency direction verification**:
- `benches/` → `base/`Correct (Specialized dependencies on base classes)
- `benches/` → `registry/`: Correct (specifically registered in Registry)
- `registry/` → `base/`: Correct (Type annotation references base class)
- `core/` → `registry/`: Correct (obtained through Registry)
- `core/` → `base/`: Correct (Type annotations use base class)
- `registry/` → `benches/`:**None**(Correct, no reverse dependencies)
- `core/` → `benches/`:**None**(Correct, no reverse dependencies)

---

## V. Refactoring execution steps

### Phase 1: Create a new directory structure (does not affect existing code)

1. Creation `base/` Directory, centralize all base classes
2. Creation `registry/` Directory, centralize all Registry
3. Creation `benches/` Directory

### Phase 2: Fix Registry (remove hardcoded registration)

1. `loader_registry.py` Remove `from .cann_task_loader import CannTaskLoader`
2. `golden_loader_registry.py` Remove `from .golden_loader import GoldenLoader`
3. `operator_matcher_registry.py` Remove type annotations for CannTaskLoader

### Phase 3: Fix Core module (access via Registry)

1. `evaluator.py` Through `get_bench_components()` Access components
2. `process_pool.py` Change type annotations `CaseSpec`
3. `failure_synthesizer.py` Change type annotations `TaskSpec`

### Phase 4: Create benches/cann.py (aggregation specialization + registration)

1. Combine all CANN specialization classes into one file
2. Perform registration at the end of the file

### Phase 5: Update __init__Export as.py

1. `base/__init__.py` Exporting all base classes │
2. `registry/__init__.py` Export all Registry + convenient functions
3. `benches/__init__.py` Automatically load all benches

### Phase 6: Run tests for verification

1. Run existing 404 tests to ensure functionality remains unchanged
2. Add dependency direction tests to ensure no reverse dependencies

---

## VI. Testing Strategy

### Existing 6.1 testing baseline

- Current: 404 passed
- After refactoring: Must maintain 404 passed

### Add dependency direction tests for 6.2

```python
# tests/ut/test_dependency_direction.py

def test_registry_no_cann_import():
    """Registry should not directly report CannTaskLoader"""
    import kernel_eval.registry.loader_registry as lr
    # Check module import statements
    ...

def test_evaluator_no_cann_import():
    """Evaluator should not be a direct iport-specific type"""
    import kernel_eval.core.evaluator as ev
    ...

def test_benches_import_base():
    """Benches should report base module"""
    import kernel_eval.benches.cann as cann
    # Verify CannTaskLoader inherits from TaskLoader
    assert issubclass(cann.CannTaskLoader, TaskLoader)
```

---

## VII. Risk Assessment

| Risks | Impact | Mitigation measures |
|------|------|----------|
| Import path changes | Existing code may report errors | Retain old path aliases (for compatibility during transition) |
| Changes in type annotations | Type hints for IDE may become ineffective | Base classes maintain compatible fields |
| Changes in registration timing | Registry is empty when benches are not imported | `benches/__init__.py` Automatic import |
| Risks of circular imports | Issues with module loading order | Delayed imports + registration at the end of the file |

---

## VIII. Acceptance criteria

1. ✓ All 404 existing tests passed
2. ✓ No Registry files found `from .cann_xxx import` Statements
3. ✓ Use base classes for Core file type annotations
4. ✓ `benches/cann.py` Include all CANN specialized classes and complete registration
5. ✓ Tests for dependency directions passed (no reverse dependencies)
