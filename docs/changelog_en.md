# Version Change Record

## Season2 task suite revised to tasks- v2. 1.0

- Updated some public example configurations, reference implementations, and related API descriptions. Maintain 60 tasks and 20 examples per task.
- Updated performance reference records for affected examples, with a minimum time limit for platform applications and retention of device re-testing markers.
- Marked DynamicMxQuant as not supported in 910B2, updated platform exclusion list.
- Clarified the optional return value of Unique and the reasoning mode and projection dimensions of LSTM.
- The supported range table in SparseFlashAttention only specifies operator constraints. Public example configurations can be found in the same directory. `cases.yaml` and `cases.csv`.
- Task suite version upgraded to `2.1.0`The synchronization of public file verification lists should be maintained; the framework version and scoring formula remain unchanged.
- There are differences between the example and performance reference records before and after revision. Evaluation results should be distinguished by task suite version, and re-evaluation should be performed using the same version.

## Season2 task suite switched to tasks- v2. 0.0 pending performance acceptance.

- Mainline `tasks/` Switched to a public task package with 60 operators, 20 examples per task, covering L1 to L5.
- The original 53 tasks and original metadata are fully archived in `archives/season1/tasks/`.
- Public 910B2, 910C, and user-provided 950PR/950DT Season2 metadata. Cross-platform rollback is prohibited. 950 has 1200 public records on both platforms. The submission file-based scoring baseline is used, and the original layer is not synchronized externally.
- The missing baselines in the existing supported platform records for 404 are `3 × t_hw_us` filled in, representing one-third of the theoretical performance. Each is marked as an estimated source. Existing positive baselines, theoretical values, or scoring formulas are not modified.
- Filled in MoE `value_topk` and TopK `distinct` Index contract, unified public entry and level description; KV Cache uses a public contract for explicit output return.
- This change does not affect the framework version or scoring formula. Hidden examples are not included. Platform support and performance acceptance status are as follows: `docs/guide/season2_migration.md`.

## V1.0.0 (2026-07-18) · git tag: v1.0.0 / tasks-v1.0.0

**Milestone: First official version — Anti-cheat V3 reinforcement + oracle/bench golden split + re-inspection of accuracy during performance phase + comprehensive alignment of documentation**

### Framework changes

- **Anti-cheat V3 reinforcement**: Added `cann_bench_utils` C++ extension package (customized) `cache_clean` / `warmup` AscendC operator + V3 script (disabled the entire built-in kernel tree and replaced it with a custom warmup operator to prevent cheating through cache hits/hardcoded results)`disable_builtin_kernels_v3.sh` / `restore_builtin_kernels_v3.sh`), disabling the entire built-in kernel tree and replacing it with a custom warmup operator, to prevent cache hit/hardcoded result cheating;`run_evaluation.sh` Integrated V3 enablement process`perf_strategy` Added warmup phase configuration (replaces old V1/V2 scripts)
- **oracle/bench golden split**: Added optional loader hook `get_oracle_function` / `get_bench_function`(Backward compatible, reverts to the golden version if missing)`evaluator.py` Retained dual track for fp64 mathematical truth (oracle) and reference accuracy (bench), fixed issues caused by degradation leading to small value range/neglect `|bench−oracle|=0` Re-inspection of accuracy during performance phase
- **Re-evaluation of performance stage accuracy**:`staged_eval.py` Misclassification of accuracy errors during performance phase (marked as accuracy errors)`failure_type=precision_mismatch`), no accuracy deduction, no performance score, no compilation score deduction; new addition `EvalCaseResult.perf_recheck` Added diagnostic field writing `results.json`), mark as suspected uncertain operators
- **Alignment of accuracy determination with documentation**:`compare.py` Unified handling for small value range/neglect `npu / max(cpu,1) ≤ 2` Ratio determination (aligned with) `benchmark_spec.md`), remove `cpu==0→npu==0` Special case)
- **Input certainty**:`DataGenerator` Integer branches directly passed to generator `torch.randint`; 5 operators `get_input` Fix the fixed seeds for hooks to ensure consistent input and reproducible results during accuracy/performance stage
- **Technical Report Update**:`docs/technical-report.pdf` Rewritten anti-cheat section, adopting a hierarchical defense model of "submission specification / runtime inspection / measurement integrity / NPU execution attribution"
- **Dependency alignment**:`requirements.txt` The output is in the form of residual `pyproject.toml`(torch/ torch_npu pins `==2.10.0`, complete missing dependencies, fix version conflicts)
- **Comprehensive document alignment**: Corrected evaluation documentation (remove removed CLI parameters/subcommands, align report file names); external baseline description (remove cases.yaml/csv embedded baseline fields); contribute to fill in dtype SoC red lines, proto output fields (compare/ index_gather), golden weight rules; clean up document index and invalid references; align baseline_collection_design and collect_baseline.py implementations

### Evaluation set changes (tasks- v1. 0.0)

- **Golden split**:`weight_quant_batch_matmul` Converged to plain (=bench) + `_oracle`(Anti-quantization changed to bf16 / fp16 + fp32 accumulation, remove redundancy) `_bench`);`grouped_matmul` Added dtype-agnostic `_oracle`(910B2 measured 14 / 20 → 17 / 20, correction for phase decay)
- **Baseline metadata**:`tasks/metadata/910b2.json` Updated; added metadata performance baseline verification (to prevent `t_hw_us` being higher than comparable) `baseline_perf_us`)

### bench_lab (incubation area, not included in version management)

- **New operators added**: Added to tilelang_ascend_bench `flash_attention` (20 case + 910b2 baseline)
- **Baseline completion**: Fill in `bench_lab/kernel_bench` Missing items `t_hw_us`(910b2 120 items + 950pr 180 items, total 300 items, floor 1 μs)
- **Consistency fix**: Consistency of tilelang flash_attention /gemm with cases.yaml /csv (note suffix + dtype JSON quotes); Fixing issues with tilelang and 910b2 metadata being invalid JSON /trailing comma

### Examples

- **pypto example**: Added swi_glu pypto generation example (c1 - c8, a total of 8 candidate implementations); fixed performance evaluation `trace_view` Parameter passing; pypto-generated tasks require higher precision in transmission

### Testing

- Addition `test_process_pool`(Row of +467),`test_perf_eval`(Row of +217),`test_device_visibility`,`test_get_output`,`test_retry_mechanism`,`test_weight_quant_oracle_bench`,`test_reference_func_selection`,`test_golden_loader` etc.

## V0.4.0 (2026-06-25) · git tag: v0.4.0 / tasks-v0.4.0

**Milestones: Multi-hardware and multi-card evaluation + StanfordBench integration + Anti-cheat reinforcement + Improvement of HAP performance metrics + Reconstructing the reporting system**

### Framework changes

- **Multi-hardware support**Added full-stack support for Ascend 950 / 910_93; SOC for automatic detection (fixes the issue where 910B2 is misidentified as 910_93).
- **Multi-GPU Benchmarking**Supports MC2 distributed operators and multi-card parallel evaluation; fixes issues such as visible crosstalk of eval-child device visibility, reports_dir not inheriting, and sub-process failing to generate empty reports.
- **StanfordBench integration**: Migration to `bench_lab/stanford_bench`; Inject precision tolerance according to dtype to align with native KernelBench (fp32 = 1e-4, fp16 / bf16 = 1e-2), replacing the original fixed 1e-2 without consideration of dtype
- **Anti-cheat reinforcement**: The dispatch layer guard intercepts CPU offload and bypasses the C++ built-in operators; complete the list of disabled built-in operators (fix vulnerabilities that can be bypassed such as TopK); misjudgment of TorchOpGuard for custom definitions `torch.ops` Fixes; run golden ST in warn mode to avoid killing reference implementations
- **HAP performance metrics**: The performance score is officially named HAP (hardware-anchored performance); the performance metrics are included in the custom/direct-launch kernel (based on `kernel_details.csv` (From authoritative sources); deprecated wall clock timing; added MsProfSummaryStrategy and baseline collection framework; integrated PyPTO orchestrator with multi-kernel development capabilities
- **Report system refactored.**:`description.html` + `setup_info` + Output HTML; support for JSON evaluation reports; default naming automatically adds semantic prefixes.
- **Decoupling of Checker.**: Decouple the checker from the benchmark suites
- **Evaluation process.**Compilation failed for the entire batch of 0 items (parallel evaluation is supported).`cann_scoring` Added NaN guard; failed fast when running package installation and removed it. `libopapi.so` Fallback; fixed accuracy metric display/decision logic/error logging.
- **Docker**: Added a new cann-bench reference execution image (parameterized CANN version and hardware model).`PYPI_INDEX_URL` build-arg can override the default PyPI source).
- **Dependency upgrades.**: torch / torch_npu to 2.10.0 (torchvision 0.25.0)

### Evaluation set changes (tasks- v0. 4.0)

- **Added operator evaluation sets.**: vector operator, dynamic_mx_quant, omni-ops, moe_gating_top_k_backward, cv_agent, MC2 distributed operator
- **Baseline data.**: Added 950PR baseline and `t_hw_us`(Performance lower bound anchored by hardware); The 910b2 baseline is uniformly defined as 10 × t_hw (cap measurement + filling gaps + 10 × proxy); The lower limit for submicrosecond t_hw is set to 1us
- **Operator fixes.**: LSTM supports the projection of LSTMP`weight_hr` Input parameters); moe_finalize_routing vectorized core loop + drop_pad semantic correction; apply_adam_w epsilon moved back to sqrt external alignment `torch.optim.AdamW`; quant_matmul accumulates in int64 to prevent fp32 mantissa overflow; roi_align uses ROI blockwise auto-sampling to avoid OOM; gather casts int32 indices to int64 in CPU; conv_3d_backprop_filter and other 7 cases complete t_hw_us
- **Operator prototype consistency**: Align desc.md / proto.yaml / golden.py prototypes; ensure type consistency for proto.yaml (default int for drop_pad_mode, float for dilation_2d).

## V0.3.0 (2026-05-19)

**Architecture refactoring: base class layer separation + bench files flattening + Registry improvement**

- **Base layer creation**: Added `base/` Directory, unified storage for abstract base classes
  - `models.py`: TaskSpec, CaseSpec, InputSpec, OutputSpec, SolutionSpec (merge original models/directories).
  - `result.py`: AccuracyResult, PerfResult, OutputResult (merge original models/result.py).
  - `loaders.py`: TaskLoader, CaseLoader, GoldenLoaderBase, OperatorDirMixin
  - `checker.py`CorrectnessChecker Abstract Base Class
  - `matcher.py`OperatorMatcherBase Abstract Base Class
  - `scoring.py`ScoringScheme Abstract Base Class

- **Bench files flattened**:`benches/cann/` Subdirectories deleted, files piled into one `benches/`
  - `cann_loader.py`: CannTaskLoader, CannCaseLoader, GoldenLoader
  - `cann_spec.py`: CANN Specialized Data Model
  - `cann_checker.py`RelativeErrorChecker, RelativeErrorOutputResult (CannDefaultChecker/CannOutputResult are compatible aliases)
  - `cann_matcher.py`: OperatorMatcher (renamed from operator_matcher.py)
  - `cann_scoring.py`: CannScoringScheme, ScoringCalculator, etc.
  - `cann_solution.py`: CannSolutionSpec
  - `cann.py`: Export all components + Registry registration (core entry point)

- **Registry layer improvement**: Added `registry/` Directory, unified management of registration mechanism
  - `loader_registry.py`: Register TaskLoader / CaseLoader
  - `golden_registry.py`: Register GoldenLoader
  - `matcher_registry.py`: Register OperatorMatcher
  - `checker_registry.py`: Register Checker
  - `scoring_registry.py`: Register ScoringScheme
  - `bench_registry.py`: Aggregate configuration for BenchConfig

- **BREAKING CHANGE — Rename Checker**:
  - Registered name `cann_default` → `relative_error`(Retained) `cann_default` Register alias,`get_correctness_checker("cann_default")` Still available)
  - Class name `CannDefaultChecker` → `RelativeErrorChecker`,`CannOutputResult` → `RelativeErrorOutputResult`(Retain re-export compatible alias)
  - Class name `AllcloseChecker` → `AllCloseChecker`,`AllcloseOutputResult` → `AllCloseOutputResult`
  - Module path `kernel_eval.eval.allclose_checker` → `kernel_eval.checkers.allclose_checker`
  - **Migration method**: In external configuration/scripts `checker: cann_default` to `checker: relative_error`; Old compatible aliases will be removed in subsequent versions

- **Remove backward compatible aliases**: Delete all `models/` Compatible imports under the directory
  - Users should use `from kernel_eval.base import TaskSpec` or `from kernel_eval.benches.cann import CannTaskSpec`

- **Update import path**:
  - Base class:`from kernel_eval.base import TaskSpec, CaseSpec, TaskLoader`
  - Specialization of CANN:`from kernel_eval.benches.cann import CannTaskLoader, RelativeErrorChecker`
  - Registry:`from kernel_eval.registry import LoaderRegistry, BenchRegistry`
  - General Checker:`from kernel_eval.checkers import AllCloseChecker`

- **Document update**:
  - `docs/guide/custom_benchmark_integration.md`: Update architecture diagram, import path, access example
  - `docs/design/kernel_eval_architecture.md`: Update directory structure, module responsibilities, data flow diagram

## V0.2.0 (2026-05-07)

**The scoring system is switched to hardware-anchored formula (aligned with bench.tex)**

- Revised scoring formula: Single sample performance score from original `SpeedUp = baseline / candidate` to `score_i = (T_baseline − T_HW) / ((T_cand − T_HW) + (T_baseline − T_HW))` (bench.tex Eq. 3)
- Revised comprehensive score for single operators:`EachOperatorScore = [w_c·δ_pass + Σ δ_acc,i (w_f + w_p·score_i) / N] · 100`Normalized to [0, 100] (bench.tex Eq., 4)
- Weight adjustment:`(w_c, w_f, w_p) = (0.2, 0.3, 0.5)`(Original) `(2, 3, 5)`)
- New fields added `t_hw_us`: Each use case requires a new hardware lower bound `T_HW`Written into cases.yaml and cases.csv, synchronized with loading links (case_loader/EvalCaseResult/report_generator)
- Tool updates:`scripts/utils/yaml_to_csv.py` Added new fields;`src/kernel_eval/report/scoring.py` and `summary_generator.py` Rewritten into new formulas
- Geometric average acceleration ratio retained as diagnostic field

## V0.1.1 (2026-04-29)

**Document reorganization and content improvement**

- Document directory reorganization: established hierarchical structure of spec/, design/, guide/
- Document responsibilities separated: benchmark_spec.md defines specifications, evaluator_design.md defines implementations
- Accuracy standards improved: added standards for passing at lower values (ErrorCount calculation formula)
- Performance evaluation improved: updated Trace parsing logic (`cat="dequeue"` Events), Warmup Kernel filtering mechanism, InputPool anti-cache attack
- Device synchronization optimization: target device synchronization instead of default device
- Security protection: Timing API protection, return value type checking, secondary verification mechanism
- Golden calculation: CPU fp64 Golden calculation process
- Multi-hardware support: multi-hardware baseline parsing
- Report generation: geometric average acceleration ratio calculation, JSON/Markdown/Summary multi-format output

---

## V0.1.0 (2026-04-25)

**First version released**

- Established basic evaluation framework
- Defined L1 - L4 four-level difficulty system
- Completed specification definition and example design for 55 operators
- Established three evaluation dimensions: compilation correctness, functional correctness, performance optimization
- Defined accuracy standards and threshold tables for MERE/MARE
- Basic Evaluation Architecture: Evaluation in three dimensions: compilation, functionality, and performance
- JSON + Markdown report generation
- Profiler kernel-only measurement
- Directory structure: src/kernel_eval evaluation project
