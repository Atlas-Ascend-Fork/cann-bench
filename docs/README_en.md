# CANN Operator Code Generation Evaluation Documentation

English | [简体中文](./README.md)

**Documentation version: See the [changelog](changelog_en.md)**

This directory contains the complete documentation for operator code generation evaluation, organized by topic.

## Current Implementation and Documentation Scope

- Season 2 is the official suite, with 60 tasks and 1200 public cases. Season 1 archives the original 53 tasks. For scope and platform exclusions, see the [Season 2 migration notes](guide/season2_migration_en.md).
- The framework version is in the root `VERSION`, and the actual suite version is in `<bench_root>/metadata/VERSION`. The major version of the active suite determines the weights. See the [version policy](guide/version_policy_en.md).
- The default NPU scripts evaluate in stages and support batch case profiling with per-case fallback. Use the current implementation to determine scheduling and isolation boundaries. The earlier claim that "all case-level isolation was removed" no longer applies.
- Start with `guide/` and `spec/` for procedures and contracts. Proposals, statistics, and experiments in `design/` and `refactor/` have their own historical baselines. Do not treat illustrative classes or APIs, or unimplemented proposals, as current APIs. See the implementation status at the start of each document for specific differences.
- MC2 has its own conventions for reference health, communicators, and hardware resources. See the [MC2 guide](guide/mc2_accuracy_en.md) and the optional [tensor cache](design/tensor_cache.md).

## Documentation Index

### Specifications (spec/)

Benchmark standards for operator authors and contributors.

| Document | Description |
|------|------|
| [benchmark_spec.md](spec/benchmark_spec_en.md) | Benchmark specification: operator definitions, case design, accuracy standards, and scoring rules. |
| [cases_yaml_spec_en.md](spec/cases_yaml_spec_en.md) | cases.yaml fields and ordering conventions (placeholder and empty-value rules). |
| [submission_spec_en.md](spec/submission_spec_en.md) | Evaluation inputs and API specification: unpacked sources, build outputs, API discovery, and auto-pipeline rule IDs. |

> For the proto.yaml schema, see [contributing.md §1](guide/contributing_en.md). There is no separate `api_spec.md` yet.

### Design Documents (design/)

Evaluation architecture for maintainers of the evaluator.

| Document | Description |
|------|------|
| [kernel_eval_architecture.md](design/kernel_eval_architecture_en.md) | Overall kernel_eval architecture: layers (base/benches/checkers/data/eval/registry/report/security/utils) and data flow. |
| [module_panorama.md](design/module_panorama_en.md) | Module overview: subpackage responsibilities and dependencies. |
| [evaluator_design.md](design/evaluator_design_en.md) | Evaluation design: evaluator architecture, safeguards, and report generation. |
| [precision_comparison_design.md](design/precision_comparison_design_en.md) | Accuracy comparison design: MERE/MARE, small-value and cancellation detection, and threshold tables. |
| [report_design.md](design/report_design_en.md) | Report design: score computation and summary/HTML generation. |
| [perf_collection_design.md](design/perf_collection_design_en.md) | Performance collection: NPU Profiler, trace parsing, clock boosting, and cache clearing. |
| [baseline_collection_design.md](design/baseline_collection_design_en.md) | Baseline collection: the collect_baseline script and its metadata outputs. |
| [multi_card_parallel_analysis.md](design/multi_card_parallel_analysis_en.md) | Analysis of parallel evaluation across multiple devices. |
| [micro_benchmark_selection.md](design/micro_benchmark_selection_en.md) | Microbenchmark and operator selection analysis. |
| [benchmark_orchestrator_architecture.md](design/benchmark_orchestrator_architecture_en.md) | auto_pipeline design: core/prompt/generator/converter boundaries and data flow. |
| [triton_ascend_integration_implementation.md](design/triton_ascend_integration_implementation_en.md) ([HTML report](design/triton_ascend_integration_implementation.html)) | Triton-Ascend loading, JIT, caching, execution, and core source code. |

### Guides (guide/)

Instructions for running and extending the benchmark.

| Document | Description |
|------|------|
| [contributing.md](guide/contributing_en.md) | Operator contribution guide: how to submit operator evaluation tasks, including the proto.yaml schema. |
| [quick_start_en.md](guide/quick_start_en.md) | Quick start: evaluation workflow and command-line usage. |
| [triton_ascend_quick_start.md](guide/triton_ascend_quick_start_en.md) | Triton-Ascend quick start for setting up the environment, building, and testing on hardware. |
| [submission_rules.md](guide/submission_rules_en.md) | Required reading before submitting: detection scope, submission constraints, violation handling, rule IDs, and samples. |
| [version_policy_en.md](guide/version_policy_en.md) | Framework and active benchmark versions, weight selection, and release acceptance. |
| [season2_migration_en.md](guide/season2_migration_en.md) | Current official suite scope, metadata status, and platform limits. |
| [mc2_accuracy.md](guide/mc2_accuracy_en.md) | MC2 multi-device references, accuracy, and resource conventions. |
| [custom_benchmark_integration.md](guide/custom_benchmark_integration_en.md) | Custom benchmark integration guide. |
| [auto_pipeline_usage.md](guide/auto_pipeline_usage_en.md) | auto_pipeline usage: CLI, configuration, environment variables, and output directories. |
| [auto_pipeline_agent_integration.md](guide/auto_pipeline_agent_integration_en.md) | Integrating a new agent in auto_pipeline: a general-purpose coding agent with skills, or a LangGraph workflow. |

### Release History

| Document | Description |
|------|------|
| [changelog.md](changelog_en.md) | Version history. |

## Quick Navigation

**I implement a benchmark submission** → [submission_spec_en.md](spec/submission_spec_en.md) + [submission_rules.md](guide/submission_rules_en.md) + [quick_start_en.md](guide/quick_start_en.md)

**I contribute an operator** → [contributing.md](guide/contributing_en.md) + [benchmark_spec.md](spec/benchmark_spec_en.md)

**I work on the evaluator** → [evaluator_design.md](design/evaluator_design_en.md) + [benchmark_orchestrator_architecture.md](design/benchmark_orchestrator_architecture_en.md) + [auto_pipeline_agent_integration.md](guide/auto_pipeline_agent_integration_en.md)

**I use the benchmark** → [quick_start_en.md](guide/quick_start_en.md) + [submission_rules.md](guide/submission_rules_en.md) + [auto_pipeline_usage.md](guide/auto_pipeline_usage_en.md)

## Evaluation Overview

The benchmark quantifies the quality of AI-generated Ascend C operator code in three dimensions:

- **Compilation and Runtime Correctness**: Whether the operator code compiles and links, and runs on the test cases according to its API contract.
- **Accuracy**: How far the operator output deviates numerically from the Golden result.
- **Performance Optimization**: HAP is computed from the measured device runtime of the candidate, the baseline, and the hardware runtime lower bound. It is not a speedup.

See [benchmark_spec.md](spec/benchmark_spec_en.md) and [evaluator_design.md](design/evaluator_design_en.md) for design details.
