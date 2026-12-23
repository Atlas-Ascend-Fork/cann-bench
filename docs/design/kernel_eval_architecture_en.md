# Module architecture diagram of kernel_eval

> **Range**: This document retains the structural diagram from the architectural design phase, rather than the API list generated for each submission. The current ordinary CLI and staged scheduling are as follows: `src/kernel_eval/cli.py`,`staged_eval.py`; The version and weight of the question set are as follows [Version strategy](../guide/version_policy_en.md) The current entry can be found here.[Quick start guide](../guide/quick_start_en.md).

## Overall architecture

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                              *Entry layer of CLI │*
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                         cli.py                                       │    │
│  │  *Commands: eval | list | info | config | eval-child | simulate │ │*
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                      simulation.py                                   │    │
│  │  *Simulation evaluation entry for CPU (independent entry / equivalent to eval --device cpu) │ │*
│  └─────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              *Configuration + version layer │*
│  ┌──────────────────────────┐  ┌──────────────────────────────────────┐    │
│  │        config.py         │  │          _version.py                 │    │
│  │  *Config data classes: │ │ FRAMEWORK_VERSION (VERSION file) │ │*
│  │  - device_type/warmup    │  │  TASKS_VERSION (tasks/metadata/VERSION)       │    │
│  │  - bench_name/checker    │  │                                      │    │
│  │  - eval_seed             │  │                                      │    │
│  │  - torch_op_guard_mode   │  │                                      │    │
│  │  - perf_metric_strategy  │  │                                      │    │
│  │  - enable_accuracy_retry │  │                                      │    │
│  └──────────────────────────┘  └──────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              *Registry layer │*
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │LoaderRegistry│  │GoldenRegistry│  │MatcherRegistry│ │CheckerRegistry│   │
│  │ *Loader registration │ │ Golden registration │ │ Matcher registration │ │ Checker registration │ │*
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │ScoringRegistry│ │CaseSpecRegistry│ │PerfStrategyReg│ │ BenchRegistry │   │
│  │ *Scoring registration │ │ CaseSpec registration │ │ Performance strategy registration │ │ BenchConfig │ │*
│  └──────────────┘  └──────────────┘  └──────────────┘  │ *Aggregated configuration for evaluation sets│ │*
│                                                        └──────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              *Base layer (base class) │*
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │  models.py   │  │  result.py   │  │  loaders.py  │  │  checker.py  │    │
│  │ *TaskSpec │ │ AccuracyResult │ │ TaskLoader │ │ Checker base class │ │*
│  │ CaseSpec     │  │ PerfResult   │  │ CaseLoader   │  │              │    │
│  │ InputSpec    │  │ OutputResult │  │ GoldenLoader │  │              │    │
│  │ *OutputSpec │ │ (ABC + registry) │ │ OperatorDir │ │ │ │*
│  │ SolutionSpec │  │              │  │              │  │              │    │
│  │ AttrSpec     │  │              │  │              │  │              │    │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘    │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────────────────┐   │
│  │  matcher.py  │  │  scoring.py  │  │        perf_strategy.py          │   │
│  │ MatcherBase  │  │ ScoringBase  │  │  PerfMetricStrategy ABC          │   │
│  │              │  │ CaseScoreInfo│  │  ProfFileLocations               │   │
│  └──────────────┘  └──────────────┘  │  *KernelDetailsStrategy (default) │ │*
│                                       │  TraceViewStrategy (PYPTO)      │   │
│  ┌──────────────┐                     │  *MsProfSummaryStrategy (collection) │ │*
│  │  *enums.py │ │ Warmup filtering / CSV / trace parsing │ │*
│  │ *Enumeration definitions │ └─────────────────────────────────┘ │*
│  └──────────────┘                                                           │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                   *Benchmarks layer (CANN + Stanford multi-evaluation set) │*
│  ┌─────────────────────────────── *CANN evaluation set ──────────────────────────┐ │*
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │    │
│  │  │cann_loader.py│  │ cann_spec.py │  │cann_matcher.py│              │    │
│  │  │CannTaskLoader│  │CannTaskSpec  │  │OperatorMatcher│              │    │
│  │  │CannCaseLoader│  │CannCaseSpec  │  │              │              │    │
│  │  │GoldenLoader  │  │CannInputSpec │  │              │              │    │
│  │  │              │  │CannOutputSpec│  │              │              │    │
│  │  └──────────────┘  └──────────────┘  └──────────────┘              │    │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────────┐  │    │
│  │  │cann_scoring.py│ │cann_solution │  │       cann.py            │  │    │
│  │  │*CannScoringSch │ │ CannSolution │ │ Export + Bench registration (entry) │ │ │*
│  │  │SimpleCompar. │ │              │  │                          │  │    │
│  │  │RecordingOnly │ │              │  │                          │  │    │
│  │  └──────────────┘  └──────────────┘  └──────────────────────────┘  │    │
│  └───────────────────────────────────────────────────────────────────┘   │
│  ┌───────────────────── *Stanford evaluation set ──────────────────────────────┐ │*
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │    │
│  │  │stanford_loader│ │stanford_matcher│ │stanford_scoring│             │    │
│  │  │StanfordTaskL │ │StanfordMatch │ │StanfordScoring│             │    │
│  │  │StanfordCaseL │ │              │ │              │              │    │
│  │  │StanfordGolden│ │              │ │              │              │    │
│  │  └──────────────┘  └──────────────┘  └──────────────┘              │    │
│  │  ┌──────────────────────────────────────────────────────────────┐  │    │
│  │  │                     stanford.py                               │  │    │
│  │  │            *Export + Registry registration │ │ │*
│  │  └──────────────────────────────────────────────────────────────┘  │    │
│  └───────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                   *Checkers layer (general accuracy judge, not bound to evaluation set) │*
│  ┌──────────────────────────────┐  ┌──────────────────────────────┐         │
│  │  relative_error_checker.py   │  │    allclose_checker.py      │         │
│  │  RelativeErrorChecker        │  │    AllCloseChecker          │         │
│  │  RelativeErrorOutputResult   │  │    AllCloseOutputResult     │         │
│  │  *(MERE / MARE + small range + cancellation) │ │ (torch.allclose simplified) │ │*
│  │  *Registered name: relative_error │ │ Registered name: allclose │ │*
│  │  *Compatible name: cann_default │ │ │ │*
│  └──────────────────────────────┘  └──────────────────────────────┘         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              *Evaluation core layer │*
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                     eval/evaluator.py                                │    │
│  │              *Comprehensive evaluation scheduler (BenchConfig dependency injection) │ │*
│  │              *Three levels of Golden accuracy strategy + progressive device recovery │ │*
│  │              *Incremental output (OOM recovery) + anti-cheating secondary verification │ │*
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                      │                                       │
│          ┌───────────────────────────┼───────────────────────────┐          │
│          ▼                           ▼                           ▼          │
│  ┌──────────────┐          ┌──────────────┐          ┌──────────────┐      │
│  │ accuracy_eval│          │  perf_eval   │          │  op_runner   │      │
│  │  *Accuracy evaluation │ │ Performance evaluation │ │ Operator execution │ │*
│  │  *Checker with three inputs │ Strategy analysis │ TorchOpGuard │ │*
│  │  *AI /Golden/ │ │ ProfFileLoc │ │ Return value check │ │*
│  │  *Reference for the same accuracy │ │ │ │ │ │*
│  └──────────────┘          └──────────────┘          └──────────────┘      │
│                                      │                                       │
│          ┌───────────────────────────┼───────────────────────────┐          │
│          ▼                           ▼                           ▼          │
│  ┌──────────────┐          ┌──────────────┐          ┌──────────────┐      │
│  │ process_pool │          │input_pool    │          │  results     │      │
│  │ *Process pool coordination │ Input pool management │ Result data │ │*
│  │ *(TaskUnit scheduling │ (Anti-caching attack) │ │ (failure_type │ │*
│  │  *eval-child) │ │ │ Incremental output) │ │*
│  └──────────────┘          └──────────────┘          └──────────────┘      │
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────┐    │
│  │       failure_synthesizer + subprocess_utils                     │    │
│  │       *Failed synthesis (compilation/safety/OOM) + OOM protection + partial result recovery │ │*
│  └──────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              *Data tool layer │*
│  ┌──────────────┐  ┌──────────────────────────────────────────────────┐    │
│  │data_generator│  │              package_manager                     │    │
│  │  *Data generation │ │ Package management (iterative isolation compilation, installation, API scanning) │ │*
│  │ *(Deterministic seeds) │ │ │ │*
│  └──────────────┘  └──────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              *Tool support layer │*
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │device_manager│  │param_builder │  │path_resolver │  │baseline_resolver│  │
│  │  *Device management │ │ Parameter construction │ │ Path resolution │ │ Baseline analysis │ │*
│  │ *(Progressive recovery) │ │ (Signature parsing) │ │ (task-dir) │ │ (Multi-hardware) │ │*
│  │ *light→full │ │ │ │ │ (Platform alias) │ │*
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘    │
│                                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │baseline_store│  │   compare    │  │tensor_utils  │  │   naming     │    │
│  │ *Centralized storage │ │ Tensor comparison │ │ Tensor tools │ │ Name conversion │ │*
│  │ metadata/json│  │ (MERE/MARE+ │  │ (FP64/CPU)   │  │ (Pascal→snake│   │
│  │ *Multi-platform fallback │ │ Small range + cancellation) │ │ │ │ Multiple candidates) │ │*
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘    │
│                                                                              │
│  ┌──────────────┐  ┌──────────────┐                                         │
│  │dtype_mapper  │  │  thresholds  │                                         │
│  │  *Type mapping │ │ Accuracy threshold │ │*
│  │ *(str→dtype) │ │ (Single-source) │ │*
│  └──────────────┘  └──────────────┘                                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              *Report generation layer │*
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │report_generator│ │html_generator│ │   scoring    │  │ setup_info   │    │
│  │  *Report generation │ │ HTML rendering │ │ Score calculation │ │ Configuration collection │ │*
│  │ *(JSON / MD / │ │ (KPI + bar chart) │ │ (Eq. 3 / 4 / 5) │ │ (NPU / CANN / │ │*
│  │  *Summary) │ │ Authentication seal) │ │ │ │ PyTorch version)│ │*
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘    │
│  ┌──────────────┐                                                           │
│  │summary_gen   │                                                           │
│  │  *Summary generation │ │*
│  │  *(Geometric mean) │ │*
│  └──────────────┘                                                           │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              *Security protection layer │*
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                           api_guard                                  │   │
│  │              *Timing API protection (snapshot+verification+recovery) │ │*
│  └──────────────────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                        torch_op_guard                                │   │
│  │              *Torch operator guard (TorchFunctionMode + multi-path approximation) │ │*
│  │              *Mode: off / warn / block; pause() mechanism to exclude pre-warm calls │ │*
│  └──────────────────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                         type_checker                                 │   │
│  │              *Return value type checking (type() is torch.Tensor, reject FakeTensor) │ │*
│  └──────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Directory Structure

```text
src/kernel_eval/
├── __init__.py            # Package entry, export Config + version number
├── cli.py                 # CLI command entry (eval/list/info/config/eval-child/simulate)
├── config.py              # Global configuration (Config data class + global configuration instances)
├── simulation.py          # CPU simulation evaluation module │
├── _version.py            # Version management (dynamically read from VERSION files) │
│
├── base/                  # Base class layer (abstract definition, no specialized dependencies)
│   ├── __init__.py        # Exporting all base classes │
│   ├── enums.py           # DifficultyLevel, BackendType, SourceType, GoldenReference, EvaluationMode
│   ├── models.py          # AttrSpec, InputSpec, OutputSpec, TaskSpec, CaseSpec, SolutionSpec
│   ├── result.py          # OutputResult (ABC + registry), AccuracyResult, PerfResult, compute_speedup
│   ├── loaders.py         # TaskLoader, CaseLoader, GoldenLoaderBase, OperatorDirMixin
│   ├── checker.py         # CorrectnessChecker (abstract base class)
│   ├── matcher.py         # OperatorMatcherBase (abstract base class)
│   ├── scoring.py         # ScoringScheme, CaseScoreInfo (abstract base class)
│   └── perf_strategy.py   # PerfMetricStrategy ABC, ProfFileLocations,
│                           #   KernelDetailsStrategy, TraceViewStrategy, MsProfSummaryStrategy
│                           #   Warmup filtering / CSV / trace_view / msprof parsing functions
│
├── benches/               # Evaluation set plugin layer (CANN + Stanford multi-evaluation sets)
│   ├── __init__.py        # Aggregation import, import all evaluation set modules for registration
│   ├── cann.py            # Export + Registry registration (core entry)
│   ├── cann_loader.py     # CannTaskLoader, CannCaseLoader, GoldenLoader
│   ├── cann_spec.py       # CannTaskSpec, CannCaseSpec, CannInputSpec, CannOutputSpec
│   ├── cann_matcher.py    # OperatorMatcher (torch.ops.cann_bench or cann_bench module)
│   ├── cann_scoring.py    # CannScoringScheme, SimpleComparisonScheme, RecordingOnlyScheme
│                           #   ScoringCalculator, OperatorScoreInfo, per_case_sol_score, aggregate_eq4
│   ├── cann_solution.py   # CannSolutionSpec
│   ├── stanford.py        # Export + Registry registration
│   ├── stanford_loader.py # StanfordTaskLoader, StanfordCaseLoader, StanfordGoldenLoader
│   ├── stanford_matcher.py # StanfordMatcher
│   └── stanford_scoring.py # StanfordScoringScheme
│
├── checkers/              # Checker layer (general accuracy judge, not bound to evaluation sets)
│   ├── __init__.py
│   ├── relative_error_checker.py  # RelativeErrorChecker, RelativeErrorOutputResult
│   │                                # Registered name: relative_error + compatible name cann_default
│   └── allclose_checker.py        # AllCloseChecker, AllCloseOutputResult
│                                    # Registered name: allclose
│
├── registry/              # Registration mechanism layer
│   ├── __init__.py        # Export all Registrys + convenient access functions
│   ├── base.py            # BaseRegistry (generic base class: register/get/list_all/clear)
│   ├── loader_registry.py # LoaderRegistry: TaskLoader/CaseLoader registration
│   ├── golden_registry.py # GoldenLoaderRegistry: GoldenLoader registration
│   ├── matcher_registry.py # OperatorMatcherRegistry: Matcher registration
│   ├── checker_registry.py # CheckerRegistry: Checker registration
│   ├── scoring_registry.py # ScoringSchemeRegistry: ScoringScheme registration
│   ├── case_spec_registry.py # CaseSpecRegistry: CaseSpec subclass registration
│   ├── perf_strategy_registry.py # PerfStrategyRegistry: Performance strategy registration
│   └── bench_registry.py  # BenchRegistry + BenchConfig (Evaluation Set Configuration Aggregation)
│                            #   get_bench_config, get_bench_components
│
├── data/                  # Data tool layer
│   ├── __init__.py        # Export DataGenerator + PackageManager
│   ├── data_generator.py  # DataGenerator (Deterministic seed tensor generation)
│   └── package_manager.py # PackageManager (Iterative isolation for compilation, installation, and API scanning)
│                           #   PackageInfo, InterfaceInfo
│
├── eval/                  # Evaluation execution layer
│   ├── __init__.py        # Export all evaluation components
│   ├── evaluator.py       # Evaluator (Comprehensive scheduling: BenchConfig dependency injection + Progressive device recovery)
│                           #   Incremental output + Anti-cheating secondary verification + Golden accuracy strategy)
│   ├── op_runner.py       # OpRunner (Operator executor: TorchOpGuard + Return value checking)
│   ├── accuracy_eval.py   # AccuracyEvaluator (Accuracy evaluation: Checker with three input modes)
│   ├── perf_eval.py       # PerfEvaluator (Performance evaluation: Profiler + Strategy delegation parsing)
│   ├── results.py         # EvalCaseResult, EvalOperatorResult, EvalSessionResult
│                           #   summarize_case_results, CaseResultSummary, failure_type
│   ├── input_pool.py      # InputPool (Anti-cache attack: Clone pool + Memory limitation)
│   ├── process_pool.py    # ProcessPoolCoordinator (Multi-card parallelism: TaskUnit scheduling)
│                           #   ProcessConfig, TaskUnit, build_task_units
│   ├── failure_synthesizer.py # FailureSynthesizer (Compilation/security/subprocess/OOM failure synthesis)
│   └── subprocess_utils.py # OOM Protection + CANN Environment Variables + Partial Result Recovery
│                            #   _write_oom_score_adj, _is_oom_killed, _try_recover_partial_results
│
├── report/                # Report generation layer
│   ├── __init__.py
│   ├── report_generator.py # ReportGenerator (JSON + Markdown + Summary + HTML multi-format)
│   │                          #   EvalReport, OperatorReport; Semantic prefix naming
│   ├── html_generator.py   # render_html_report (4Section + KPI + Bar chart + Authentication seal)
│   ├── scoring.py          # per_case_sol_score (Eq.3), aggregate_eq4 (Eq.4)
│   │                          #   _fallback_baseline_from_hw
│   ├── summary_generator.py # SummaryGenerator (Geometric average acceleration ratio)
│   └── setup_info.py       # collect_setup_info (Metadata + Environment collection)
│
├── utils/                 # Tool Layer
│   ├── __init__.py
│   ├── device_manager.py   # DeviceManager, DeviceConfig (Progressive recovery: light→full→unrecoverable)
│   ├── param_builder.py    # ParamBuilder (Signature parsing + Parameter construction)
│   ├── path_resolver.py    # Path parsing
│   ├── baseline_resolver.py # BaselineResolver (Multi-hardware dict + Platform alias mapping)
│   ├── baseline_store.py   # BaselineStore (Metadata/<hw>.json centralized storage + Multi-platform fallback)
│   ├── compare.py          # compare_tensors (MERE / MARE + Narrow range + Complementation + Integer exact matching)
│   │                          #   SingleOutputResult, CompareResult
│   ├── thresholds.py       # PRECISION_THRESHOLDS (Accuracy threshold table, single source of truth)
│   ├── dtype_mapper.py     # dtype mapping (str→dtype)
│   ├── tensor_utils.py     # tensors_to_cpu, tensors_to_fp64_cpu
│   └── naming.py           # camel_to_snake, snake_case_candidates (multiple candidate fuzzy matching)
│
└── security/              # Security protection layer
    ├── __init__.py
    ├── api_guard.py        # APIGuard (Timing API snapshot + verification + recovery)
    ├── torch_op_guard.py   # TorchOpGuard (TorchFunctionMode + multi-path reduction + pause)
    │                          #   BUILTIN_COMPUTE_OPS, _LEAF_TO_CANONICAL
    └── type_checker.py     # Return Value Type Inspection
```

## Detailed module responsibilities

### 1. Base layer (base/)

Base class definition, providing abstract APIs and common data structures:

```text
┌─────────────────────────────────────────────────────────────────┐
│                         base/                                   │
│                       *Base class definition layer │*
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  enums.py:                                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  *DifficultyLevel - L1 / L2 / L3 / L4 (difficulty levels) │ │*
│  │  *BackendType - torch/ torch_npu / ascendc/… (backend) │ │*
│  │  SourceType        - file/code/module/generated          │   │
│  │  GoldenReference   - file/self/fp64_cpu/none             │   │
│  │  EvaluationMode    - accuracy/performance/full           │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│  models.py:                                                     │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  *AttrSpec - Operator attribute specifications │ │*
│  │  *TaskSpec - Task specification base class (including category/ precision_thresholds) │ │*
│  │  *CaseSpec - Sample specification base class (including baseline_perf_us / t_hw_us) │ │*
│  │  *InputSpec - Input specification base class │ │*
│  │  *OutputSpec - Output specification base class (including compare flag) │ │*
│  │  *SolutionSpec - Solution specification base class │ │*
│  │  *All support for to_dict / from_dict serialization │ │*
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│  result.py:                                                     │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  *OutputResult (ABC) - Single output result base class │ │*
│  │    *+ Registry: register_output_result / get_output_result_cls │ │*
│  │  *AccuracyResult - Accuracy result (passed/ output_results /metadata) │ │*
│  │  *PerfResult - Performance result (elapsed_us / op_times) │ │*
│  │    *+ Convenient methods: get_speedup / get_baseline_us / get_t_hw_us │ │*
│  │  *compute_speedup - Acceleration ratio calculation function │ │*
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│  loaders.py:                                                    │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  *TaskLoader - Task loader ABC (list_tasks / get_task)│ │*
│  │  *CaseLoader - Case loader ABC (scan_all / scan_by_task)│ │*
│  │  *GoldenLoaderBase - Golden loader ABC │ │*
│  │    (get_golden_function / get_input_function /           │   │
│  │     get_output_function)                                 │   │
│  │  *OperatorDirMixin - Operator directory scan (proto+cases+golden) │ │*
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│  checker.py:                                                    │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  *CorrectnessChecker - Accuracy judge ABC │ │*
│  │    *(get_name / check three-input mode) │ │*
│  │    *Auxiliary: _normalize_outputs / _ensure_cpu / │ │*
│  │          _check_output_count                             │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│  matcher.py:                                                    │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  *OperatorMatcherBase - AI operator matcher ABC │ │*
│  │    (load_ai_operator / find_operator_info / clear_cache)│   │
│  │    *(find_operator_info_by_snake — snake reverse search) │ │*
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│  scoring.py:                                                    │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  *ScoringScheme - Scoring scheme ABC │ │*
│  │    (prepare_baseline / calculate_case_score / aggregate) │   │
│  │  *CaseScoreInfo - Case-level scoring information │ │*
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│  perf_strategy.py:                                              │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  *PerfMetricStrategy - Performance metric strategy ABC │ │*
│  │    (parse / get_strategy_name)                           │   │
│  │  *ProfFileLocations - File location results (csv/trace/msprof) │ │*
│  │  *KernelDetailsStrategy - Default strategy (unique source of CSV) │ │*
│  │  *TraceViewStrategy - PYPTO caliber (to be incorporated) │ │*
│  │  *MsProfSummaryStrategy - Benchmarking collection (CSV → msprof fallback) │ │*
│  │  *Shared functions: │ │*
│  │    extract_warmup_names_from_csv / parse_trace_view_    │   │
│  │    kernels / parse_csv_kernels / parse_tilefwk_metrics │   │
│  │    parse_msprof_op_summary                              │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 2. Benchmarks layer (benches/) │

Implementation of multiple evaluation set plugins, each evaluation set registered independently: │

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           *benches/ Module architecture │*
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌───────────────────── *CANN Evaluation set ────────────────────────────────────┐ │*
│   │   *cann.py (Core entry): │ │*
│   │   ┌───────────────────────────────────────────────────────────────┐  │ │
│   │   │   *1. Import all CANN specialized components │ │ │*
│   │   │   *2. Register with Registry (Loader/Golden/Matcher/Checker/Scoring/ │ │ │*
│   │   │      CaseSpec/PerfStrategy/BenchConfig("cann"))                │  │ │
│   │   │   *3. Execute registered _register_cann_components () │ │ │*
│   │   └───────────────────────────────────────────────────────────────┘  │ │
│   │                                                                        │ │
│   │   cann_loader.py:                                                      │ │
│   │   ┌───────────────────────────────────────────────────────────────┐  │ │
│   │   │   *CannTaskLoader - CANN task loader (proto.yaml parsing) │ │ │*
│   │   │   *CannCaseLoader - CANN test case loader (cases.yaml parsing + verification) │ │ │*
│   │   │   *GoldenLoader - Golden function loader (dynamic import + name conversion) │ │ │*
│   │   └───────────────────────────────────────────────────────────────┘  │ │
│   │                                                                        │ │
│   │   cann_spec.py:                                                        │ │
│   │   ┌───────────────────────────────────────────────────────────────┐  │ │
│   │   │   *CannTaskSpec - CANN task specifications (inherited from TaskSpec) │ │ │*
│   │   │   *CannCaseSpec - CANN test case specifications (inherited from CaseSpec, │ │ │*
│   │   │     *Include baseline_perf_us dict / t_hw_us / golden_reference) │ │ │*
│   │   │   CannInputSpec / CannOutputSpec / CannSolutionSpec            │  │ │
│   │   └───────────────────────────────────────────────────────────────┘  │ │
│   │                                                                        │ │
│   │   cann_matcher.py:                                                     │ │
│   │   ┌───────────────────────────────────────────────────────────────┐  │ │
│   │   │   *OperatorMatcher - AI operator matcher │ │ │*
│   │   │   *(Loaded from torch.ops.cann_bench or cann_bench module) │ │ │*
│   │   └───────────────────────────────────────────────────────────────┘  │ │
│   │                                                                        │ │
│   │   cann_scoring.py:                                                     │ │
│   │   ┌───────────────────────────────────────────────────────────────┐  │ │
│   │   │   CannScoringScheme       - hardware-anchored Eq.3/4/5         │  │ │
│   │   │   *SimpleComparisonScheme - Acceleration ratio evaluation scheme │ │ │*
│   │   │   *RecordingOnlyScheme - Only record schemes │ │ │*
│   │   │   ScoringCalculator / OperatorScoreInfo / per_case_sol_score   │  │ │
│   │   │   *aggregate_eq4 - Eq. 4 aggregation calculation │ │ │*
│   │   └───────────────────────────────────────────────────────────────┘  │ │
│   │                                                                        │ │
│   │   cann_solution.py:                                                    │ │
│   │   ┌───────────────────────────────────────────────────────────────┐  │ │
│   │   │   *CannSolutionSpec - CANN solution specifications (inherited from SolutionSpec) │ │ │*
│   │   └───────────────────────────────────────────────────────────────┘  │ │
│   └───────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│   ┌───────────────────── *Stanford evaluation set ──────────────────────────────┐ │*
│   │   *stanford.py (Core entry): │ │*
│   │   ┌───────────────────────────────────────────────────────────────┐  │ │
│   │   │   *Register with Registry (BenchConfig ("stanford")) │ │ │*
│   │   └───────────────────────────────────────────────────────────────┘  │ │
│   │                                                                        │ │
│   │   stanford_loader.py:                                                  │ │
│   │   ┌───────────────────────────────────────────────────────────────┐  │ │
│   │   │   StanfordTaskLoader / StanfordCaseLoader / StanfordGoldenLoader │ │
│   │   └───────────────────────────────────────────────────────────────┘  │ │
│   │                                                                        │ │
│   │   stanford_matcher.py:                                                 │ │
│   │   ┌───────────────────────────────────────────────────────────────┐  │ │
│   │   │   StanfordMatcher                                              │  │ │
│   │   └───────────────────────────────────────────────────────────────┘  │ │
│   │                                                                        │ │
│   │   stanford_scoring.py:                                                 │ │
│   │   ┌───────────────────────────────────────────────────────────────┐  │ │
│   │   │   StanfordScoringScheme                                         │  │ │
│   │   └───────────────────────────────────────────────────────────────┘  │ │
│   └───────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3. Checkers layer (checkers/) │

General accuracy evaluator, not bound to any evaluation set, available for BenchConfig through registration mechanism:

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           *Checkers/ module architecture │*
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   relative_error_checker.py:                                                 │
│   ┌─────────────────────────────────────────────────────────────────────┐  │
│   │   *RelativeErrorChecker - Relative error accuracy evaluator │ │*
│   │   *(Inheriting from CorrectnessChecker) │ │*
│   │                                                                      │  │
│   │   *Judgment Criteria: │ │*
│   │   *- Floating-point: MERE < threshold → AND, MARE < 10 *threshold │ │*
│   │   *- Small range values: ErrorCount ratio criteria │ │*
│   │   *- Compensatory processing: CPU same-precision comparison criteria │ │*
│   │   *- Integers: Exact match │ │*
│   │   *- Multi-output support │ │*
│   │                                                                      │  │
│   │   *RelativeErrorOutputResult: Detailed output results per output │ │*
│   │   *Registered name: relative_error + compatible name cann_default │ │*
│   └─────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
│   allclose_checker.py:                                                       │
│   ┌─────────────────────────────────────────────────────────────────────┐  │
│   │   *AllCloseChecker - torch.allclose simplified comparison │ │*
│   │   AllCloseOutputResult                                              │  │
│   │   *Registered name: allclose │ │*
│   └─────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 4. Registry layer (registry/) │

Registration mechanism, supports multiple evaluation sets and dynamic component selection: │

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           *Registry/module architecture │*
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   base.py:                                                                  │
│   ┌─────────────────────────────────────────────────────────────────────┐  │
│   │   *BaseRegistry[T] - Generic registration base class │ │*
│   │   register(name, item) / get(name) / list_all() / clear()           │  │
│   └─────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
│   loader_registry.py:        golden_registry.py:                            │
│   ┌───────────────────┐    ┌───────────────────┐                          │
│   │ LoaderRegistry    │    │ GoldenLoaderReg   │                          │
│   │ *TaskLoader registration │ │ GoldenLoader registration │ │*
│   │ *CaseLoader registration │ │ │ │*
│   │ get_task_loader   │    │ get_golden_loader │                          │
│   │ get_case_loader   │    │                   │                          │
│   └───────────────────┘    └───────────────────┘                          │
│                                                                             │
│   matcher_registry.py:      checker_registry.py:                           │
│   ┌───────────────────┐    ┌───────────────────┐                          │
│   │ MatcherRegistry   │    │ CheckerRegistry   │                          │
│   │ *Matcher registration │ │ Checker registration │ │*
│   │ get_operator_match│    │ get_correctness_  │                          │
│   │                   │    │ register_correctn │                          │
│   └───────────────────┘    └───────────────────┘                          │
│                                                                             │
│   scoring_registry.py:      case_spec_registry.py:                         │
│   ┌───────────────────┐    ┌───────────────────┐                          │
│   │ ScoringRegistry   │    │ CaseSpecRegistry  │                          │
│   │ *ScoringScheme registration │ │ CaseSpec subclass registration │ │*
│   │ *get_scoring_scheme │ │ (For deserialization) │ │*
│   └───────────────────┘    └───────────────────┘                          │
│                                                                             │
│   perf_strategy_registry.py:                                                │
│   ┌───────────────────┐                                                    │
│   │ PerfStrategyReg   │                                                    │
│   │ *Performance strategy registration │ │*
│   │ get_perf_metric_  │                                                    │
│   │ strategy          │                                                    │
│   └───────────────────┘                                                    │
│                                                                             │
│   bench_registry.py:                                                        │
│   ┌─────────────────────────────────────────────────────────────────────┐  │
│   │   BenchRegistry                                                     │  │
│   │   BenchConfig:                                                      │  │
│   │     *- Name: str (Evaluation set name) │ │*
│   │     *- task_loader: str (TaskLoader registered name) │ │*
│   │     *- case_loader: str (CaseLoader registered name) │ │*
│   │     *- golden_loader: str (GoldenLoader registered name) │ │*
│   │     *- operator_matcher: str (Matcher registered name) │ │*
│   │     *- scoring_scheme: str (ScoringScheme registered name) │ │*
│   │     *- Checker: str (Checker registered name) │ │*
│   │     *- case_spec_cls: str (CaseSpec subclass registered name) │ │*
│   │     - golden_precision: str         (fp64_cpu/native_cpu/native_npu) │  │
│   │     *- precision_thresholds: dict (Custom accuracy thresholds) │ │*
│   │     - perf_metric_strategy: str     (kernel_details/trace_view/...) │  │
│   │     *- default_tasks_root: str (default data directory) │ │*
│   │     - description: str                                              │  │
│   │                                                                      │  │
│   │   Methods:                                                           │  │
│   │     - get_task_loader(**kwargs)                                      │  │
│   │     - get_case_loader(**kwargs)                                      │  │
│   │     - get_golden_loader(**kwargs)                                    │  │
│   │     - get_operator_matcher(operator_loader)                          │  │
│   │     - get_scoring_scheme()                                           │  │
│   │     - get_checker()                                                  │  │
│   │     - get_case_spec_cls()                                            │  │
│   │     - get_precision_thresholds()                                     │  │
│   │     - get_perf_metric_strategy()                                    │  │
│   │                                                                      │  │
│   │   *Convenient functions: │ │*
│   │     - get_bench_config(name)                                         │  │
│   │     - get_bench_components(name, tasks_root)                         │  │
│   └─────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 5. Evaluation core layer (eval/) │

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           *Module architecture of eval/ │*
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐  │
│   │                       Evaluator (evaluator.py)                      │  │
│   │                    *Comprehensive evaluation scheduler │ │*
│   │                                                                     │  │
│   │   *Construction: Config + dependency injection for BenchConfig │ │*
│   │   *Obtain all component instances through Registry │ │*
│   │                                                                     │  │
│   │   evaluate_case(case):                                              │  │
│   │   ┌─────────────────────────────────────────────────────────────┐  │  │
│   │   │ *1. Deterministic seeds (SHA256 hash + eval_seed) │ │ │*
│   │   │ *2. Generate input tensors (DataGenerator, seed=case_seed) │ │ │*
│   │   │ *2.5 get_input preprocessing (if any) │ │ │*
│   │   │ *3. Build call parameters (ParamBuilder or golden signature matching) │ │ │*
│   │   │ *4. Golden execution (accuracy strategy: fp64_cpu / native_cpu / native_npu) │ │ │*
│   │   │ *5. AI operator execution (TorchOpGuard monitoring + profiler collection) │ │ │*
│   │   │ *6. Same-precision reference (executed separately when fp64_cpu, reused golden for others) │ │ │*
│   │   │ *7. Post-processing of get_output (if any, for golden/AI/same-precision reference) │ │ │*
│   │   │ *8. Checker with three input modes (AI/Golden/same-precision reference) │ │ │*
│   │   │ *8.5. Anti-cheating secondary verification (enable_accuracy_retry, offset seeds + perturbation) │ │ │*
│   │   │ *9. Performance data (directly extracted from profiler execution) │ │ │*
│   │   │ *10. Generate EvalCaseResult │ │ │*
│   │   └─────────────────────────────────────────────────────────────┘  │  │
│   │                                                                     │  │
│   │   *run_cases (cases): Progressive device recovery │ │*
│   │   ┌─────────────────────────────────────────────────────────────┐  │  │
│   │   │ healthy → recovering → unrecoverable                        │  │  │
│   │   │ *If there are ≥ 3 failures → recover_light → recover_full │ │ │*
│   │   │ *Do not attempt recover_full when profiler is active │ │ │*
│   │   │ *Incremental output: Write incremental_output_path after each test case │ │ │*
│   │   └─────────────────────────────────────────────────────────────┘  │  │
│   └─────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │                    OpRunner (op_runner.py)                         │    │
│   │                      *Operator executor │ │ │*
│   │                                                                   │    │
│   │  *run(func, params,...) → OpRunResult (general execution) │ │ │*
│   │  *run_ai_op (op_func, params,...) → TorchOpGuard monitoring + profiler │ │ │*
│   │  *Return value type checking + device migration │ │ │*
│   └──────────────────────────────────────────────────────────────────┘    │
│                                                                             │
│   ┌──────────────────┐        ┌──────────────────────────────────┐         │
│   │ AccuracyEvaluator │        │       PerfEvaluator              │         │
│   │   (accuracy_eval) │        │       (perf_eval)                │         │
│   │                  │        │                                  │         │
│   │  *Accuracy comparison: │ │ Performance collection: │ │*
│   │  *- Checker with three inputs │ │ - Profiler running │ │*
│   │  *- AI /Golden/ │ │ - File positioning (_locate_prof_files) │ │*
│   │    *Reference for the same accuracy │ │ - Parsing delegated PerfMetricStrategy │ │*
│   │  *- Registration mechanism selection │ │ - Upgrading frequency and clearing cache + pause guard │ │*
│   └──────────────────┘        └──────────────────────────────────┘         │
│                                                                             │
│   ┌──────────────────┐        ┌──────────────────────────────────┐         │
│   │    Results       │        │      FailureSynthesizer          │         │
│   │    (results)     │        │   (failure_synthesizer)          │         │
│   │                  │        │                                  │         │
│   │  *Data structure: │ │ Failure result synthesis: │ │*
│   │  - EvalCaseResult│        │  - synthesize_compile_failure    │         │
│   │    (failure_type)│        │  - synthesize_security_failure   │         │
│   │  - EvalOperator  │        │  - synthesize_subprocess_failure │         │
│   │    (compile_pass)│        │  - synthesize_oom_failure       │         │
│   │  - EvalSession   │        │                                  │         │
│   └──────────────────┘        └──────────────────────────────────┘         │
│                                                                             │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │         ProcessPoolCoordinator (process_pool.py)                  │    │
│   │                       *Process pool coordinator │ │ │*
│   │                                                                   │    │
│   │  *Multi-camera × multi-process parallel architecture (TaskUnit scheduling): │ │ │*
│   │  ┌────────────────────────────────────────────────────────────┐  │    │
│   │  │  *TaskUnit = (operator, test case group, device_id) │ │ │*
│   │  │  *Distribute to each camera based on (operator×test case group) → Natural load balancing │ │ │*
│   │  │  *Sub-processes execute independently through eval-child sub-commands │ │ │*
│   │  │  *Dynamic scheduling of ThreadPoolExecutor + as_completed │ │ │*
│   │  │  *Force 1 process per camera when profiler is enabled │ │ │*
│   │  └────────────────────────────────────────────────────────────┘  │    │
│   │                                                                   │    │
│   │  *Exception handling: │ │ │*
│   │  *- Timeout: SIGTERM → 10s → SIGKILL; Restore some results │ │ │*
│   │  *- OOM killed: Restore incremental written results; Failure in synthesizing oom_killed │ │ │*
│   │  *- Sub-process abnormal exit: Failed to synthesize subprocess_failure │ │*
│   └──────────────────────────────────────────────────────────────────┘    │
│                                                                             │
│   ┌──────────────────┐        ┌──────────────────────────────────┐         │
│   │    InputPool     │        │      subprocess_utils            │         │
│   │   (input_pool)   │        │   (subprocess_utils)            │         │
│   │                  │        │                                  │         │
│   │  *Anti-caching attack: │ │ Protection by OOM Killer: │ │*
│   │  *- Pre-allocated clones │ │ - _write_oom_score_adj │ │*
│   │  *- Rotational usage │ │ - _is_oom_killed │ │*
│   │  *- Memory limitations │ │ Inheritance of CANN environment variables: │ │*
│   │                  │        │  - _CANN_ENV_VARS                │         │
│   │                  │        │  *Partial result recovery: │ │*
│   │                  │        │  - _try_recover_partial_results  │         │
│   │                  │        │  - _synthesize_failure_cases     │         │
│   └──────────────────┘        └──────────────────────────────────┘         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 6. Data tool layer (data/) │

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           *Module architecture of data/ │*
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   data_generator.py:                                                        │
│   ┌─────────────────────────────────────────────────────────────────────┐ │
│   │   DataGenerator                                                      │ │
│   │   - generate_input_tensors_from_case(input_shapes, dtypes,          │ │
│   │     value_ranges, seed)                                              │ │
│   │   - generate_tensor(shape, dtype, value_range, seed)                │ │
│   │   *- Deterministic seeds: hashlib SHA256 ensures reproducibility across processes │ │*
│   │   *- Supports generation of FP64 / CPU │ │*
│   └─────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│   package_manager.py:                                                       │
│   ┌─────────────────────────────────────────────────────────────────────┐ │
│   │   PackageManager                                                     │ │
│   │   *- scan_source () → Scan source code directory │ │*
│   │   *- check_compile () → Check compilation status │ │*
│   │   *- build_whl /run() → Compile whl packages and run packages │ │*
│   │   *- install() → Install into the environment │ │*
│   │   *- scan_interfaces () → Scan operator APIs │ │*
│   │   *- match_operators () → Match tasks operator definitions │ │*
│   │   *- prepare_from_source () → APIGuard.snapshot() + Complete process │ │*
│   │   *- prepare_skip_build () → Skip compilation and directly evaluate │ │*
│   │                                                                      │ │
│   │   *PackageInfo: Source code package information │ │*
│   │   *InterfaceInfo: Operator API information │ │*
│   │                                                                      │ │
│   │   *Supported: │ │*
│   │   *- Iterative isolation compilation (failed operators isolated in _quarantine/) │ │*
│   │   *- Multi-hardware baseline parsing │ │*
│   │   *- Integration of APIGuard snapshots │ │*
│   └─────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 7. Tool support layer (utils/) │

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           *Module architecture of utils/ │*
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌───────────────────┐              ┌───────────────────┐                │
│   │   DeviceManager   │              │   ParamBuilder    │                │
│   │  (device_manager) │              │  (param_builder)  │                │
│   │                   │              │                   │                │
│   │  *Functions: │ │ Functions: │ │*
│   │  *- Detect NPU / CPU │ │ - Parse function signatures │ │*
│   │  *- Device switching │ │ - Construct call parameters │ │*
│   │  *- Tensor migration │ │ - Process null bits │ │*
│   │  - health_check   │              │                   │                │
│   │  *- Progressive recovery: │ │ │ │*
│   │    recover_light  │              │                   │                │
│   │    recover_full   │              │                   │                │
│   │                   │              │                   │                │
│   │  API:             │              │  API:             │                │
│   │  get_device()     │              │  build_call_params│                │
│   │  to_device()      │              │                   │                │
│   └───────────────────┘              └───────────────────┘                │
│                                                                             │
│   ┌───────────────────┐              ┌───────────────────┐                │
│   │   PathResolver    │              │ BaselineResolver  │                │
│   │  (path_resolver)  │              │(baseline_resolver)│                │
│   │                   │              │                   │                │
│   │  *Functions: │ │ Functions: │ │*
│   │  *- Parse task-dir │ │ - Parse baseline │ │*
│   │  *- Detect operator directory │ │ - Multi-hardware dict │ │*
│   │  *- Handle relative paths │ │ - Platform alias mapping │ │*
│   │                   │              │   (Ascend910B2→910b2)              │
│   │                   │              │                   │                │
│   │  API:             │              │  API:             │                │
│   │  resolve_task_dir │              │  resolve_baseline │                │
│   └───────────────────┘              └───────────────────┘                │
│                                                                             │
│   ┌───────────────────┐              ┌───────────────────┐                │
│   │  BaselineStore    │              │     Compare       │                │
│   │ (baseline_store)  │              │    (compare)      │                │
│   │                   │              │                   │                │
│   │  *Functions: │ │ Functions: │ │*
│   │  *- Centralized storage │ │ - compare_tensors │ │*
│   │  *- metadata/json │ │ - MERE / MARE calculations │ │*
│   │  *- Multi-platform fallback │ │ - Small value range fallback │ │*
│   │  *- Look up upwards │ │ - Complementary processing │ │*
│   │  *- Three-level nested JSON │ │ - Integer exact matching │ │*
│   │                   │              │  *- Multi-output support │ │*
│   │  API:             │              │                   │                │
│   │  get_perf()       │              │  API:             │                │
│   │  get_t_hw()       │              │  compare_tensors() │                │
│   │  has_baseline()   │              │                   │                │
│   └───────────────────┘              └───────────────────┘                │
│                                                                             │
│   ┌───────────────────┐              ┌───────────────────┐                │
│   │   DTypeMapper     │              │    Thresholds     │                │
│   │  (dtype_mapper)   │              │   (thresholds)    │                │
│   │                   │              │                   │                │
│   │  *Functions: │ │ Functions: │ │*
│   │  - str → dtype    │              │  - PRECISION_     │                │
│   │  - dtype → str    │              │    THRESHOLDS     │                │
│   │                   │              │  *- Single fact source │ │*
│   │  *API: │ │ - Config is copyable │ │*
│   │  *str_to_dtype () │ │ Cover single dtype │ │*
│   │  dtype_to_str()   │              │                   │                │
│   └───────────────────┘              └───────────────────┘                │
│                                                                             │
│   ┌───────────────────┐              ┌───────────────────┐                │
│   │   TensorUtils     │              │     Naming        │                │
│   │  (tensor_utils)   │              │    (naming)       │                │
│   │                   │              │                   │                │
│   │  *Functions: │ │ Functions: │ │*
│   │  *- FP64 conversion │ │ - Pascal→snake │ │*
│   │  *- CPU migration │ │ - Multiple candidate generation │ │*
│   │  *- Batch processing │ │ - Process 3D/ROI, etc. │ │*
│   │                   │              │                   │                │
│   │  API:             │              │  API:             │                │
│   │  tensors_to_fp64  │              │  camel_to_snake   │                │
│   │  tensors_to_cpu   │              │  snake_case_      │                │
│   │                   │              │  candidates       │                │
│   └───────────────────┘              └───────────────────┘                │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 8. Report generation layer (report/) │

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           *report/ Module architecture │*
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐ │
│   │                     ReportGenerator                                 │ │
│   │                      *Report generator │ │*
│   │                                                                     │ │
│   │  *Input: EvalSessionResult + setup_info │ │*
│   │  *Output: │ │*
│   │  ┌─────────────────────────────────────────────────────────────┐   │ │
│   │  │  *JSON format: Detailed result data + Statistics + Timestamp │ │ │*
│   │  └─────────────────────────────────────────────────────────────┘   │ │
│   │  ┌─────────────────────────────────────────────────────────────┐   │ │
│   │  │  *Markdown format: Table + Detailed example results │ │ │*
│   │  └─────────────────────────────────────────────────────────────┘   │ │
│   │  ┌─────────────────────────────────────────────────────────────┐   │ │
│   │  │  *Summary format: Pass rate + Geometric average acceleration ratio │ │ │*
│   │  └─────────────────────────────────────────────────────────────┘   │ │
│   │  ┌─────────────────────────────────────────────────────────────┐   │ │
│   │  │  *HTML Format: 4Section + KPI + Bar Chart + Certification Seal │ │ │ │*
│   │  │  *Dynamic Field Replacement: Pass Rate/Score/Agent/Skill/BaseModel │ │ │ │*
│   │  └─────────────────────────────────────────────────────────────┘   │ │
│   │                                                                     │ │
│   │  *Semantic Prefixes: cann_eval_ / stanford_eval_ / cpu_sim_cann_ │ │ │*
│   └─────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │                   HTML Generator                                  │    │
│   │                   (html_generator.py)                             │    │
│   │                                                                   │    │
│   │   *Structure: │ │ │*
│   │   Section 1: Abstract (description.html)                          │    │
│   │   Section 2: Experiment Setup (setup_info)                        │    │
│   │   Section 3: Results Analysis                                    │    │
│   │     *3.1 KPI Metric Cards (Pass Rate/Number of Operators/Score/Cascade Failure) │ │ │*
│   │     *3.2 Level Analysis Table │ │ │*
│   │     *3.3 Bar Chart (Score/Pass Rate/Acceleration Ratio) │ │ │*
│   │     *3.4 Top Operator Analysis Table │ │ │*
│   │   *Section 4: Operator Details (Grouped by Level) │ │ │*
│   │   Certification Seal                                             │    │
│   └──────────────────────────────────────────────────────────────────┘    │
│                                                                             │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │                   Scoring                                        │    │
│   │                   (scoring.py)                                    │    │
│   │                                                                   │    │
│   │   - per_case_sol_score (Eq.3): hardware-anchored                 │    │
│   │     score_i = (T_baseline - T_HW) / ((T_cand - T_HW) +          │    │
│   │              (T_baseline - T_HW))                                 │    │
│   │   *- aggregate_eq4 (Eq. 4): Comprehensive Operator Score │ │ │*
│   │   - _fallback_baseline_from_hw: max(t_hw*10, 10)                  │    │
│   └──────────────────────────────────────────────────────────────────┘    │
│                                                                             │
│   ┌──────────────────┐    ┌──────────────────────────────────────────┐    │
│   │SummaryGenerator  │    │           SetupInfo                     │    │
│   │(summary_generator)│    │          (setup_info.py)                │    │
│   │                  │    │                                          │    │
│   │  *Geometric Average Acceleration Ratio │ │ Collecting: │ │*
│   │  *Pass Rate Statistics │ │ Metadata: Framework/Date/agent_skill/ │ │ │*
│   │  *Comprehensive Score Summary │ │ base_model/Benchmark/License │ │ │*
│   │                  │    │  environment: npu/cpu/cann/pytorch/     │    │
│   │                  │    │    python/os/docker                     │    │
│   └──────────────────┘    └──────────────────────────────────────────┘    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 9. Security Layer (Security/) │ │ │

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           *Security/Module Architecture │ │ │*
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   api_guard.py:                                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐  │
│   │   APIGuard                                                          │  │
│   │   *- snapshot() → Key Timing of Snapshot API Identity │ │ │*
│   │     (torch.npu.Event.elapsed_time/record, synchronize,              │  │
│   │      torch_npu.profiler.profile/schedule)                           │  │
│   │   *- verify() → Verification of Tampering, Restore Original API in Case of Tampering │ │ │*
│   │   *- Integration: PackageManager.prepare_from_source() (Snapshot) │ │ │*
│   │            Evaluator.evaluate_from_source() (verify)                │  │
│   └─────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
│   torch_op_guard.py:                                                        │
│   ┌─────────────────────────────────────────────────────────────────────┐  │
│   │   TorchOpGuard                                                       │  │
│   │   *- TorchFunctionMode Context Manager (PyTorch ≥ 1.11) │ │ │*
│   │   *- Detection of AI Operator Calls PyTorch Built-in Calculation API │ │ │*
│   │   - BUILTIN_COMPUTE_OPS: matmul/mm/conv/softmax/attention/...      │  │
│   │   *- _LEAF_TO_CANONICAL: Multipath Scheduling │ │ │*
│   │     (torch.matmul / torch.ops.aten.mm / @ / F.linear →             │  │
│   │      *Same canonical name, to prevent bypassing) │ │*
│   │   *- Mode: off / warn / block │ │*
│   │   *- pause() mechanism: Excludes the warm-up calls of the harness itself │ │*
│   │   *- Integration: OpRunner. run_ai_op () (with TorchOpGuard) │ │*
│   └─────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
│   type_checker.py:                                                           │
│   ┌─────────────────────────────────────────────────────────────────────┐  │
│   │   type_checker                                                       │  │
│   │   *- Type(output) is strictly checked to be torch.Tensor │ │*
│   │   *- Rejects FakeTensor / Lazy evaluation wrapper │ │*
│   └─────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Data flow diagram │

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           *Evaluation data flow │*
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   *Input: │*
│   ┌─────────────────────────────────────────────────────────────────────┐ │
│   │  tasks/                                                              │ │
│   │  ├── level1/exp/                                                    │ │
│   │  │   ├── proto.yaml       # Operator definitions │ │
│   │  │   ├── cases.yaml       # Test cases (including baseline/t_hw) │ │
│   │  │   └── golden.py        # Golden function │ │
│   │  └── ...                                                             │ │
│   │  └── metadata/910b2.json  # Baseline stored centrally │ │
│   └─────────────────────────────────────────────────────────────────────┘ │
│                                      │                                      │
│                                      ▼                                      │
│   ┌─────────────────────────────────────────────────────────────────────┐ │
│   │                      CLI (cli.py)                                   │ │
│   │  python -m kernel_eval eval --bench-name cann                      │ │
│   │                                     --operator Exp                  │ │
│   │                                     --eval-seed 0                   │ │
│   │                                     --torch-op-guard-mode block     │ │
│   └─────────────────────────────────────────────────────────────────────┘ │
│                                      │                                      │
│                                      ▼                                      │
│   ┌─────────────────────────────────────────────────────────────────────┐ │
│   │                  Evaluator (evaluator.py)                           │ │
│   │                                                                     │ │
│   │  for each case:                                                     │ │
│   │  ┌─────────────────────────────────────────────────────────────┐   │ │
│   │  │                                                             │   │ │
│   │  │  ① BenchRegistry.get('cann') → BenchConfig                 │   │ │
│   │  │     (golden_precision=fp64_cpu, checker=relative_error,    │   │ │
│   │  │      perf_metric_strategy=kernel_details)                   │   │ │
│   │  │                                                             │   │ │
│   │  │  ② LoaderRegistry.get_case_loader('cann') → CannCaseLoader │   │ │
│   │  │     → CannCaseSpec(input_shapes, dtypes, attrs,            │   │ │
│   │  │       baseline_perf_us, t_hw_us, golden_reference)         │   │ │
│   │  │                                                             │   │ │
│   │  │  ③ GoldenLoaderRegistry.get('cann') → GoldenLoader          │   │ │
│   │  │     → golden_func (Callable)                                │   │ │
│   │  │                                                             │   │ │
│   │  │  *④ Deterministic seeds (SHA256 + eval_seed) → case_seed │ │ │*
│   │  │                                                             │   │ │
│   │  │  ⑤ DataGenerator.generate_input_tensors(case, seed)        │   │ │
│   │  │     → input_tensors (List[Tensor])                          │   │ │
│   │  │                                                             │   │ │
│   │  │  ⑥ _apply_golden_precision(inputs) → fp64_cpu inputs       │   │ │
│   │  │                                                             │   │ │
│   │  │  ⑦ OpRunner.run(golden_func, params, to_device=False)      │   │ │
│   │  │     → golden_output (Tensor, CPU fp64)                      │   │ │
│   │  │                                                             │   │ │
│   │  │  ⑧ OperatorMatcher.load_ai_operator("exp")                 │   │ │
│   │  │     → op_func (torch.ops.cann_bench.exp)                    │   │ │
│   │  │                                                             │   │ │
│   │  │  ⑨ OpRunner.run_ai_op(op_func, params, TorchOpGuard=block) │   │ │
│   │  │     → ai_output (Tensor, NPU) + perf_result                │   │ │
│   │  │                                                             │   │ │
│   │  │  *⑩ Reference with same accuracy (native_cpu Golden executed separately for fp64_cpu) │ │ │*
│   │  │     → native_output (Tensor, CPU fp32)                      │   │ │
│   │  │                                                             │   │ │
│   │  │  ⑪ CheckerRegistry.get('relative_error') → checker         │   │ │
│   │  │     .check(ai_output, golden_output, native_output)         │   │ │
│   │  │     → AccuracyResult(passed, output_results, threshold)     │   │ │
│   │  │                                                             │   │ │
│   │  │  *⑫ [Optional] Secondary verification (_retry_with_fresh_inputs) │ │ │*
│   │  │     *Offset seeds + 0.01 perturbation → Only passes if both pass │ │ │*
│   │  │                                                             │   │ │
│   │  │  ⑬ PerfMetricStrategy.parse(prof_files, perf_result)       │   │ │
│   │  │     → PerfResult(elapsed_us, op_times, metadata)            │   │ │
│   │  │                                                             │   │ │
│   │  │  ⑭ EvalCaseResult(success, accuracy, perf, failure_type)   │   │ │
│   │  │                                                             │   │ │
│   │  └─────────────────────────────────────────────────────────────┘   │ │
│   │                                                                     │ │
│   │  *run_cases progressive device recovery: │ │*
│   │  *healthy → (Continuous failure ≥ 3 + NPU unhealthy) → recovering → unrecoverable │ │*
│   │  *After each test case completed → Incremental write of incremental_output_path │ │*
│   │                                                                     │ │
│   └─────────────────────────────────────────────────────────────────────┘ │
│                                      │                                      │
│                                      ▼                                      │
│   *Output: │*
│   ┌─────────────────────────────────────────────────────────────────────┐ │
│   │  reports/                                                            │ │
│   │  ├── cann_eval_20260616_143000.json    # Results of JSON │ │
│   │  ├── cann_eval_20260616_143000.md      # Markdown report │ │
│   │  ├── cann_eval_20260616_143000.html    # Visual report of HTML │ │
│   │  └ prof_data/              # Profiling data archived │ │
│   │      └ level1/exp/1/                                                │ │
│   │        └ kernel_details.csv                                        │ │
│   └─────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Multi-card parallel architecture │

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                      ProcessPoolCoordinator                                 │
│                         *Process pool coordinator │*
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   *Main process (Coordinator): │*
│   ┌─────────────────────────────────────────────────────────────────────┐ │
│   │                                                                     │ │
│   │  *① Detect NPU card: torch.npu.device_count () │ │*
│   │  *② Build TaskUnit: (operators × test cases) distributed to each card │ │*
│   │  *③ Dynamic scheduling of ThreadPoolExecutor + as_completed │ │*
│   │  *④ Each TaskUnit starts an eval-child subprocess │ │*
│   │  *⑤ Monitor process status, handle timeouts/OOM │ │*
│   │  *⑥ Collect results, aggregate from aggregate_by_operator │ │*
│   │                                                                     │ │
│   │  *Protection for OOM: │ │*
│   │  *- Subprocess oom_score_adj = 1000 (prioritarily killed to protect the main process) │ │*
│   │  *- Recovery of partially written results when OOM is killed │ │*
│   │  *- Failed to synthesize remaining test cases into oom_killed │ │*
│   │                                                                     │ │
│   │  *Timeout handling: │ │*
│   │  *- SIGTERM → 10s grace period → SIGKILL │ │*
│   │  *- Partial results recovered or synthesis failed due to timeout │ │*
│   │                                                                     │ │
│   └─────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│   *Subprocess distribution (when profiler is enabled, number of 1 processes per card): │*
│   ┌─────────────────────────────────────────────────────────────────────┐ │
│   │                                                                     │ │
│   │  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐           │ │
│   │  │   Card 0    │    │   Card 1    │    │   Card 2    │           │ │
│   │  │  NPU:0      │    │  NPU:1      │    │  NPU:2      │           │ │
│   │  └─────────────┘    └─────────────┘    └─────────────┘           │ │
│   │       │                  │                  │                      │ │
│   │       ▼                  ▼                  ▼                      │ │
│   │  ┌─────────┐        ┌─────────┐        ┌─────────┐              │ │
│   │  │eval-child│        │eval-child│        │eval-child│              │ │
│   │  │ *Operator A │ │ Operator C │ │ Operator E │ │ │*
│   │  │ *Incremental output │ │ Incremental output │ │ Incremental output │ │ │*
│   │  └─────────┘        └─────────┘        └─────────┘              │ │
│   │                                                                     │ │
│   └─────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│   *eval-child subcommand: │*
│   ┌─────────────────────────────────────────────────────────────────────┐ │
│   │                                                                     │ │
│   │  python -m kernel_eval.cli eval-child                                │ │
│   │      --bench-name cann                                              │ │
│   │      --device-id 0                                                  │ │
│   │      *--cases-file /tmp/ cases_0.json (list of CaseSpec, JSON) │ │*
│   │      *--output /tmp/ cannbench_0.json (result output path) │ │*
│   │      --warmup 3 --repeat 5                                          │ │
│   │      [--no-perf] [--profiler-level Level1]                          │ │
│   │      [--torch-op-guard-mode block] [--eval-seed 0]                  │ │
│   │                                                                     │ │
│   │  ① torch.npu.set_device(device_id)                                 │ │
│   │  ② Evaluator(incremental_output_path=output)                        │ │
│   │  ③ Evaluator.run_cases(cases)                                       │ │
│   │  *④ Incremental writing to output file after each test case │ │*
│   │  *⑤ Writing complete results after all test cases are completed │ │*
│   │                                                                     │ │
│   └─────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Module dependency relationships

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           *Module dependency graph │*
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   cli.py                                                                   │
│       │                                                                    │
│       ├── config.py                                                        │
│       ├── _version.py                                                      │
│       ├── simulation.py                                                    │
│       ├── registry/bench_registry.py                                       │
│       ├── registry/loader_registry.py                                      │
│       ├── eval/evaluator.py                                                │
│       ├── eval/process_pool.py                                             │
│       ├── eval/results.py                                                  │
│       ├── eval/failure_synthesizer.py                                      │
│       ├── report/report_generator.py                                       │
│       ├── report/html_generator.py                                         │
│       ├── report/scoring.py                                                │
│       ├── report/setup_info.py                                             │
│       └── utils/path_resolver.py                                           │
│                                                                             │
│   simulation.py                                                             │
│       │                                                                    │
│       ├── config.py                                                        │
│       ├── eval/evaluator.py                                                │
│       ├── report/report_generator.py                                       │
│       ├── security/api_guard.py                                            │
│       └── registry/loader_registry.py                                      │
│                                                                             │
│   benches/cann.py                                                          │
│       │                                                                    │
│       ├── benches/cann_loader.py                                           │
│       ├── benches/cann_spec.py                                             │
│       ├── checkers/relative_error_checker.py                               │
│       ├── benches/cann_matcher.py                                          │
│       ├── benches/cann_scoring.py                                          │
│       ├── benches/cann_solution.py                                         │
│       ├── registry/loader_registry.py                                      │
│       ├── registry/golden_registry.py                                      │
│       ├── registry/matcher_registry.py                                     │
│       ├── registry/checker_registry.py                                     │
│       ├── registry/scoring_registry.py                                     │
│       ├── registry/case_spec_registry.py                                   │
│       ├── registry/perf_strategy_registry.py                               │
│       └── registry/bench_registry.py                                       │
│                                                                             │
│   benches/stanford.py                                                      │
│       │                                                                    │
│       ├── benches/stanford_loader.py                                       │
│       ├── benches/stanford_matcher.py                                      │
│       ├── benches/stanford_scoring.py                                      │
│       └── *registry/* (same as above) │*
│                                                                             │
│   eval/evaluator.py                                                        │
│       │                                                                    │
│       ├── config.py                                                        │
│       ├── *_version.py (imported via benches) │*
│       ├── *registry/* (retrieving all component instances) │*
│       ├── data/data_generator.py                                           │
│       ├── data/package_manager.py                                          │
│       ├── eval/op_runner.py                                                │
│       ├── eval/accuracy_eval.py                                            │
│       ├── eval/perf_eval.py                                                │
│       ├── eval/results.py                                                  │
│       ├── eval/failure_synthesizer.py                                      │
│       ├── utils/device_manager.py                                          │
│       ├── utils/param_builder.py                                           │
│       ├── utils/tensor_utils.py                                            │
│       ├── utils/baseline_resolver.py                                       │
│       ├── utils/baseline_store.py                                          │
│       ├── security/api_guard.py                                            │
│       ├── security/torch_op_guard.py                                       │
│       ├── base/models.py                                                   │
│       └── *benches (triggering registration) │*
│                                                                             │
│   eval/op_runner.py                                                        │
│       │                                                                    │
│       ├── utils/device_manager.py                                          │
│       ├── eval/perf_eval.py                                                │
│       ├── eval/input_pool.py                                               │
│       ├── utils/tensor_utils.py                                            │
│       ├── security/torch_op_guard.py                                       │
│       └── security/type_checker.py                                         │
│                                                                             │
│   eval/accuracy_eval.py                                                    │
│       │                                                                    │
│       ├── base/checker.py                                                  │
│       ├── base/result.py                                                   │
│       ├── registry/checker_registry.py                                     │
│       └── eval/input_pool.py                                               │
│                                                                             │
│   eval/perf_eval.py                                                        │
│       │                                                                    │
│       ├── config.py                                                        │
│       ├── base/perf_strategy.py                                            │
│       ├── utils/device_manager.py                                          │
│       ├── eval/input_pool.py                                               │
│       ├── security/torch_op_guard.py                                       │
│       └── registry/perf_strategy_registry.py                               │
│                                                                             │
│   eval/process_pool.py                                                     │
│       │                                                                    │
│       ├── config.py                                                        │
│       ├── base/models.py                                                   │
│       ├── eval/results.py                                                  │
│       ├── eval/subprocess_utils.py                                         │
│       └── registry/loader_registry.py                                      │
│                                                                             │
│   checkers/relative_error_checker.py                                       │
│       │                                                                    │
│       ├── base/checker.py                                                  │
│       ├── base/result.py                                                   │
│       ├── utils/compare.py                                                 │
│       └── utils/thresholds.py                                              │
│                                                                             │
│   checkers/allclose_checker.py                                             │
│       │                                                                    │
│       ├── base/checker.py                                                  │
│       ├── base/result.py                                                   │
│       └── utils/compare.py                                                │
│                                                                             │
│   utils/compare.py                                                          │
│       │                                                                    │
│       ├── utils/thresholds.py                                              │
│                                                                             │
│   benches/cann_scoring.py                                                  │
│       │                                                                    │
│       ├── base/scoring.py                                                  │
│       ├── base/result.py                                                   │
│       ├── eval/results.py                                                  │
│       └── utils/baseline_resolver.py                                       │
│                                                                             │
│   report/report_generator.py                                               │
│       │                                                                    │
│       ├── eval/results.py                                                  │
│       ├── report/scoring.py                                                │
│       ├── report/summary_generator.py                                      │
│       ├── report/html_generator.py                                         │
│       ├── report/setup_info.py                                             │
│       ├── registry/scoring_registry.py                                     │
│       └── config.py                                                        │
│                                                                             │
│   security/torch_op_guard.py                                               │
│       │ *(Independent module, no external dependencies) │*
│                                                                             │
│   utils/baseline_store.py                                                 │
│       │                                                                    │
│       ├── utils/baseline_resolver.py                                       │
│                                                                             │
│   utils/device_manager.py                                                 │
│       │                                                                    │
│       ├── config.py (DeviceConfig)                                         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Summary of File Responsibilities

| Modules | File | Core Responsibilities |
|------|------|----------|
| **root** | __init__.py | Package entry, export Config + version number |
| **root** | cli.py | Command line interface, parameter parsing, sub-command routing (eval/list/info/config/eval-child/simulate) |
| **root** | config.py | Config data classes (including eval_seed / torch_op_guard_mode / perf_metric_strategy_override / checker_name, etc.) |
| **root** | simulation.py | CPU simulation evaluation module (independent entry point / eval --device cpu equivalent) |
| **root** | _version.py | Version management (dynamically loaded from VERSION + tasks/metadata/ VERSION) |
| **base** | enums.py | General enumeration (DifficultyLevel, BackendType, SourceType, GoldenReference, EvaluationMode) │ |
| **base** | models.py | Base data model classes (AttrSpec / InputSpec / OutputSpec / TaskSpec / CaseSpec / SolutionSpec + to_dict / from_dict) |
| **base** | result.py | Result base class + OutputResult registry (AccuracyResult / PerfResult / OutputResult ABC + register/ get_output_result_cls) |
| **base** | loaders.py | Loader Base Classes (TaskLoader / CaseLoader / GoldenLoaderBase / OperatorDirMixin) |
| **base** | checker.py | CorrectnessChecker ABC (three-input mode + _normalize_outputs / _ensure_cpu / _check_output_count) |
| **base** | matcher.py | OperatorMatcherBase ABC (load_ai_operator/find_operator_info/clear_cache/find_operator_info_by_snake) |
| **base** | scoring.py | ScoringScheme ABC + CaseScoreInfo (prepare_baseline/calculate_case_score/aggregate) |
| **base** | perf_strategy.py | PerfMetricStrategy ABC + three-strategy implementation + ProfFileLocations + warmup/ CSV /trace/msprof parsing functions |
| **benches** | cann.py | CANN component export + BenchConfig ("cann") registration |
| **benches** | cann_loader.py | CANN loader (CannTaskLoader / CannCaseLoader / GoldenLoader) |
| **benches** | cann_spec.py | CANN specialized data models (CannTaskSpec / CannCaseSpec, etc.) |
| **benches** | cann_matcher.py | CANN Matcher (torch.ops.cann_bench / cann_bench module) |
| **benches** | cann_scoring.py | CANN Rating (CannScoringScheme / SimpleComparisonScheme / RecordingOnlyScheme + Eq. 3 / 4 / 5) |
| **benches** | cann_solution.py | CANN Solution Specifications |
| **benches** | stanford.py | Stanford Component Export + Registered as BenchConfig ("stanford") |
| **benches** | stanford_loader.py | Stanford Loader |
| **benches** | stanford_matcher.py | Stanford Matcher |
| **benches** | stanford_scoring.py | Stanford Rating |
| **checkers** | relative_error_checker.py | RelativeErrorChecker + RelativeErrorOutputResult (Registered Name: relative_error + Compatible Name cann_default) |
| **checkers** | allclose_checker.py | AllCloseChecker + AllCloseOutputResult (Registered Name: allclose) |
| **registry** | base.py | BaseRegistry Generic Base Class |
| **registry** | loader_registry.py | TaskLoader / CaseLoader Registered + Convenient Functions |
| **registry** | golden_registry.py | GoldenLoader Registered + Convenient Functions |
| **registry** | matcher_registry.py | OperatorMatcher Registered + Convenient Functions |
| **registry** | checker_registry.py | Checker Registered + register_correctness_checker Decorator |
| **registry** | scoring_registry.py | ScoringScheme Registered + Convenient Functions |
| **registry** | case_spec_registry.py | CaseSpec Subclass Registration (For Deserialization) |
| **registry** | perf_strategy_registry.py | PerfMetricStrategy Registered + Convenient Functions |
| **registry** | bench_registry.py | BenchConfig Aggregation Configuration + BenchRegistry + get_bench_config / get_bench_components |
| **data** | data_generator.py | Deterministic Seed Input Tensor Generation |
| **data** | package_manager.py | Iterative Isolation for Compilation, Installation, API Scanning, APIGuard Snapshot Integration |
| **eval** | evaluator.py | Comprehensive Scheduling (BenchConfig Dependency Injection + Golden Accuracy Strategy + Progressive Device Recovery + Incremental Output + Secondary Verification) |
| **eval** | op_runner.py | Operator Execution (TorchOpGuard + Return Value Check + Profiler Synchronous Collection) |
| **eval** | accuracy_eval.py | Accuracy Evaluation (Checker Three-Input Mode: AI / Golden/Similar Accuracy Reference) |
| **eval** | perf_eval.py | Performance Evaluation (Profiler Execution + PerfMetricStrategy Delegated Parsing) |
| **eval** | results.py | Result Data Structure (failure_type + Incremental Output JSON Format + from_dict Deserialization) |
| **eval** | input_pool.py | Input Pool (Clone Pool + Memory Limit) |
| **eval** | process_pool.py | Multi-GPU Parallelism (TaskUnit Scheduling + eval-child Subcommand + OOM Protection) |
| **eval** | failure_synthesizer.py | Failure Result Synthesis (Four Types: Compilation/Safety/Subprocess/OOM) |
| **eval** | subprocess_utils.py | OOM Protection + CANN Environment Variables + Partial Result Recovery |
| **report** | report_generator.py | Report Generation (JSON + Markdown + Summary + HTML four formats + semantic prefix naming) |
| **report** | html_generator.py | HTML Rendering (4 Sections + KPI + Bar Chart + Certification Seal + Dynamic Field Replacement) |
| **report** | scoring.py | Scoring Calculation (Hardware-Anchored Eq. 3 / 4 / 5 + Fallback Baseline) |
| **report** | summary_generator.py | Summary Generation (Geometric Mean Acceleration Ratio) |
| **report** | setup_info.py | Evaluation Configuration Collection (Metadata + Environment) |
| **utils** | device_manager.py | Device Management (Progressive Recovery: Light→Full→Unrecoverable + health_check) |
| **utils** | param_builder.py | Parameter Construction (Signature Parsing + null Bit Processing) |
| **utils** | path_resolver.py | Path parsing |
| **utils** | baseline_resolver.py | Baseline Analysis (Multi-Hardware Dict + Platform Alias Mapping) |
| **utils** | baseline_store.py | BaselineStore (`metadata/<hw>.json` Centralized Storage + Upward Searching + Multi-Platform Fallback) |
| **utils** | compare.py | Tensor Comparison Engine (compare_tensors + MERE / MARE + Small Value Range + Complementation + Integer Matching + Multiple Outputs) |
| **utils** | thresholds.py | PRECISION_THRESHOLDS Accuracy Threshold Table (Single Fact Source, Configurable) |
| **utils** | dtype_mapper.py | dtype String Mapping |
| **utils** | tensor_utils.py | tensors_to_cpu / tensors_to_fp64_cpu |
| **utils** | naming.py | camel_to_snake + snake_case_candidates (Multiple Candidates Fuzzy Matching) |
| **security** | api_guard.py | APIGuard (Timing API Snapshot+Verification+Recovery) |
| **security** | torch_op_guard.py | TorchOpGuard (TorchFunctionMode + Multi-Path Rounding + Pause Mechanism) |
| **security** | type_checker.py | Return Value Type Inspection |

## Import Path Example

```python
# Version
from kernel_eval._version import FRAMEWORK_VERSION, TASKS_VERSION

# Base Classes
from kernel_eval.base import TaskSpec, CaseSpec, TaskLoader, CaseLoader
from kernel_eval.base import AccuracyResult, PerfResult, OutputResult
from kernel_eval.base import CorrectnessChecker, OperatorMatcherBase, ScoringScheme
from kernel_eval.base import DifficultyLevel, BackendType, GoldenReference

# CANN Specialized Components
from kernel_eval.benches.cann import CannTaskLoader, CannCaseLoader, RelativeErrorChecker
from kernel_eval.benches.cann import OperatorMatcher, CannScoringScheme

# Or Directly Imported from Benches (Re-exported)
from kernel_eval.benches import CannTaskLoader, RelativeErrorChecker
from kernel_eval.benches import StanfordTaskLoader, StanfordMatcher

# Checker (General, Not Bound to Evaluation Sets)
from kernel_eval.checkers import RelativeErrorChecker, AllCloseChecker
from kernel_eval.checkers import RelativeErrorOutputResult, AllCloseOutputResult

# Registry
from kernel_eval.registry import LoaderRegistry, BenchRegistry, BenchConfig
from kernel_eval.registry import get_bench_config, get_bench_components

# Performance Strategies
from kernel_eval.base.perf_strategy import KernelDetailsStrategy, MsProfSummaryStrategy

# Evaluation Components
from kernel_eval.eval import Evaluator, OpRunner, AccuracyEvaluator, PerfEvaluator
from kernel_eval.eval import EvalCaseResult, EvalOperatorResult, EvalSessionResult
from kernel_eval.eval.process_pool import ProcessPoolCoordinator
from kernel_eval.eval import FailureSynthesizer

# Security
from kernel_eval.security import APIGuard
from kernel_eval.security.torch_op_guard import TorchOpGuard

# Data Tools
from kernel_eval.data import DataGenerator, PackageManager

# Tools
from kernel_eval.utils import DeviceManager, compare_tensors
from kernel_eval.utils.baseline_store import BaselineStore
from kernel_eval.utils import tensors_to_fp64_cpu, camel_to_snake

# Reports
from kernel_eval.report import ReportGenerator
from kernel_eval.report.html_generator import render_html_report
from kernel_eval.report.setup_info import collect_setup_info

# Configuration
from kernel_eval.config import Config, get_config, set_config
```
