# Current implementation description of auto_pipeline

This document describes the current code implementation `src/auto_pipeline/`. It is not a historical running record, nor does it rely on
`benchmark_runs/` experimental results.

## 1. Positioning

`auto_pipeline` is the configuration-driven end-to-end pipeline within the cann-bench warehouse. The current abstraction is:

```text
Core load case -> Prompt -> Generator -> Artifact -> Converter -> Submission -> Core eval
```

It is responsible for only four things:

1. To `core.CannBenchClient` load the case, and to `prompt` package the structured case material required by the generator.
2. Call `Generator`To obtain `Artifact`.
3. Call `Converter`, to convert `Artifact + bench_name + Case` into `Submission`, and to check the submission format.
4. Call `core.CannBenchClient.eval_submission()`, to deliver the submission to `kernel_eval`.

It does not implement the correctness verifier, does not bypass `kernel_eval` to determine accuracy or performance on its own.

For the run entry, CLI parameters, and example configurations, see
[`docs/guide/auto_pipeline_usage.md`](../guide/auto_pipeline_usage_en.md).

## 2. Actual Link

Single case run link:

```text
config.yaml
  |
  v
core.run_from_mapping()
  |
  v
CannBenchClient.load_case()
  |
  v
prompt.build_case_material()
  |
  v
Generator.generate()
  |
  v
Converter.convert()
  |
  v
[optional] Runner.run()
  |
  v
CannBenchClient.eval_submission()
  |
  v
benchmark_result.json / batch_result.json
```

Component dependency relationships. The solid lines in the diagram represent main calls/data flows, while the dashed lines represent optional runners:

```mermaid
flowchart TD
    CFG["config.yaml"] --> CR["core<br/>config runner"]
    CR --> CLIENT["CannBenchClient<br/>load/eval"]
    CR --> PROMPTREG["prompt.registry<br/>build_case_material"]
    CR --> GENREG["generator.registry<br/>create_generator"]
    CR --> CONVREG["converter.registry<br/>create_converter"]
    CR -.-> RUNREG["generator.registry<br/>create_runner"]

    CLIENT --> CASE["Case"]
    CASE --> PROMPTREG
    PROMPTREG --> MAT["Case material"]

    CASE --> GEN["Generator"]
    MAT --> GEN
    GEN -.-> RUNNER["Runner<br/>opencode"]
    GEN --> ART["Artifact"]

    CASE --> CONV["Converter<br/>pypto -> cann / pypto -> stanford / akg-agent -> cann"]
    ART --> CONV
    RUNREG -.-> RUNNER
    RUNNER -.-> CONV
    CONV --> SUB["Submission"]

    CASE --> EVAL["CannBenchClient.eval_submission"]
    SUB --> EVAL
    EVAL --> REPORT["benchmark_result.json"]
```

Key dependency directions:

- `core` Features case loading, pipeline orchestration, kernel_eval boundary, and reporting.
- `prompt` Only capable of constructing case materials.
- `Generator` Only relies on `GeneratorInput`, independent of converter `kernel_eval`.
- `Artifact` is the only generated contract between generator and converter.
- `Converter` Depends on `bench_name + Case + Artifact`, possessing a submission contract/check.
- `Runner` Only executes prompts/commands, does not understand benchmark semantics.
- `BenchmarkPipeline` Only orchestrates stages, does not understand details of PyPTO / AKG / CANN /Stanford.

Core data structures:

| Type | Purpose |
|------|------|
| `CaseMaterial` | Prompt package serves as task files prepared by the generator, op_name, REQUIRE text, and prompt context |
| `GeneratorInput` | Core structured case materials and running context passed to the generator |
| `RunnerPrompt` | Actual prompts, working directory, output directory, env, files, and metadata of the runner |
| `Artifact` | Status, workdir, file table, logs, metadata, and text output returned by the generator/runner |
| `Submission` | Organized benchmark submission directory and its metadata |

Current Protocol:

| Protocol | File | Boundaries |
|----------|------|------|
| `Generator` | `core.py` | `GeneratorInput -> Artifact` |
| `Runner` | `generator/base.py` | `RunnerPrompt -> Artifact`Only execute prompt/commands. |
| `Converter` | `converter/base.py` | `bench_name + Case + Artifact -> Submission`, Optional reuse `Runner` |

`PipelineRunResult.ok` Only valid when the pipeline state is `success` And `kernel_eval` Return code is 0
Only true when

## 3. Directory and modules

```text
src/auto_pipeline/
├── cli.py
├── core.py
├── generator/
│   ├── opencode/
│   ├── akg/
│   │   └── converter/
│   └── pypto/
│       └── converter/
├── prompt/
├── converter/
└── ...
```

Main modules:

| Modules | Responsibilities |
|------|------|
| `core.py` | Core data models, YAML configuration parsing, pipeline orchestration, kernel_eval boundary, report writing |
| `prompt/` | Case material construction, only retains prompt capabilities |
| `generator/` | Implementation of generator and runner, and registry |
| `converter/` | Check the formats of converter protocol, registry, and submission; the specific implementation of converters belongs to the generator package. |

## 4. Boundaries

Core / CannBenchClient is responsible for "where the tasks are and how to evaluate them":

- Load the task file.
- Call `kernel_eval`.

Prompt is responsible for "how to provide tasks to the generator":

- Based on `bench_name` Construct case materials with case files.
- Generate REQUIRE text and prompt context.

The generator is responsible for "how to generate tasks":

- Determine the workspace layout.
- Decide whether and how to call the runner.
- Produce `Artifact`.

The runner is only responsible for execution:

- `opencode` Call `opencode run`.
- Reuse the runner when the converter requires an external model/command.
- The OpenCode runner has command construction,`PROMPT.md`, env, timeout, log, live bridge, and
  session export; the generator does not duplicate these execution details.

The converter is responsible for "how to submit the tasks":

- Optionally generate a conversion prompt and call the runner.
- Verify/packaging the artifact as a submission that is acceptable to CANN or Stanford.
- Do not fix the kernel semantics during the generation phase.

## 5. Configuration boundaries

Configuration parsing belongs to `core.py`However, the specific implementation method is not included in the design document. The following design boundaries are retained:

- YAML describes the experimental intentions:`agent.type`Agent static strategies,`benchmark.name` And tasks.
- The runtime CLI parameters describe this run: workspace, model, output, devices, parallel.
- `agent.type + benchmark.name` Select the converter.
- workdir, convert, submission, and eval report are all handled by runtime. `output` The derivation is fixed.

For complete usage, see
[`docs/guide/auto_pipeline_usage.md`](../guide/auto_pipeline_usage_en.md).

## 6. PyPTO path

`pypto` The generator consumes directly. `GeneratorInput`Prepare in the PyPTO workspace:

```text
custom/<op>/
├── REQUIRE.md
├── proto.yaml / task_desc.py / ...
└── ...
```

Render only once later. `generator/pypto/templates/orchestrator.j2`And call:

```text
opencode run --agent pypto-op-orchestrator <prompt>
```

Internal dependencies:

```mermaid
flowchart LR
    GI["GeneratorInput<br/>Case material"] --> PYPTO["PyptoOrchestratorAgent<br/>Generator"]
    PYPTO --> WORK["PyPTO workspace<br/>custom/&lt;op&gt;"]
    PYPTO --> PROMPT["orchestrator.j2<br/>rendered prompt"]
    PROMPT --> RUNNER["OpenCodeAgent<br/>Runner"]
    WORK --> RUNNER
    RUNNER --> OC["opencode run<br/>pypto-op-orchestrator"]
    OC --> RAW["PyPTO raw artifact"]
    RAW --> ART["Artifact"]
```

Boundaries:

- `PyptoOrchestratorAgent` The generator is responsible only for transferring case materials to the PyPTO workspace,
  determining PyPTO prompts, artifacts/state.
- `OpenCodeAgent` The runner is responsible for just one thing: `opencode run` commands, env, logs,
  prompt files, live bridge, session export, and process lifecycle.
- `Converter` Later, the raw PyPTO artifact is transformed into a benchmark submission.

PyPTO artifacts usually include:

```text
SPEC.md
<op>_impl.py
<op>_golden.py
test_<op>.py
.orchestrator_state.json
```

These are not standard CANN /Stanford submissions and usually require `convert.runner`.
conversion input to be narrowed down:

- The task side skips auxiliary files such as golden, test, report, readme, and doc.
- The artifact side only collects `*_impl.py`and excludes `*_pypto_impl.py`.

## 7. Triton Ascend / AKG path

`akg-agent` The generator calls the AKG workflow and returns the generated artifact.
`akg-agent -> cann` The converter is responsible for packaging the generated code into:

```text
submission/
├── build.sh
├── setup.py
├── benchmark_submission.json
└── cann_bench/
    ├── __init__.py
    ├── <function_name>.py
    └── <function_name>_triton_ascend_impl.py
```

The converter derives function names, tensor inputs, attrs/defaults from the schema and generates CANN
benchmark calls the wrapper.
