# auto_pipeline usage guide

This article explains how to run it `auto_pipeline`. See the architecture and module boundaries in
[`docs/design/benchmark_orchestrator_architecture.md`](../design/benchmark_orchestrator_architecture_en.md);
For new agent integration, see
[`docs/guide/auto_pipeline_agent_integration.md`](auto_pipeline_agent_integration_en.md).

Before automatically generating operators for CANN Bench, please read [Evaluation input and API specifications](../spec/submission_spec_en.md) Understand the directory, build, and API requirements before reading [Operator submission behavior and prohibited rules](submission_rules_en.md). The generated results follow the same testing scope, submission constraints, and violation handling rules as manual implementations.

## Quick access

```bash
./scripts/run_auto_pipeline.sh run --config path/to/config.yaml --workspace /path/to/agent/repo
```

By default, the run will be started in the background, and the run metadata will be written to repo-relative. `.auto_pipeline/`The monitor table will be automatically opened in the current terminal.
The monitor watch will clear the screen and redraw every time it is refreshed; the run will automatically exit after reaching the final state, and completed runs will be rendered only once.`Ctrl-C` Only the monitor needs to be turned off, and the background runs will not be terminated.
If you need to execute the actual pipeline in the foreground of the current terminal, add `--foreground`; If you only want to start in the background without opening the monitor, add `--no-monitor`.

`scripts/run_auto_pipeline.sh` settings. `PYTHONPATH=src`, ensure that `cann_bench_utils` it has been built and installed, and the agent/skills have been registered in the matching PyPTO workspace, then forward to:

```bash
python -m auto_pipeline.cli
```

## Current registration item

Generators:

- `akg-agent`
- `pypto`
- `pypto-pro`

Converters:

- `pypto -> cann`
- `pypto -> stanford`
- `pypto-pro -> cann`
- `pypto-pro -> stanford`
- `akg-agent -> cann`
- `akg-agent -> stanford`

Runners:

- `opencode`

## Configuration structure

YAML only describes the experimental intentions: which agents to use, which tasks to run, and what the static policies of the agents are.
Values related to the machine and this run are passed in through CLI parameters, including the source code repository path, output directory, card number,
concurrency and model.workdir, convert, submission, kernel_eval, and report path are all retained by the pipeline
from the runtime `output` The derivation is fixed.

```yaml
agent:
  type: pypto

benchmark:
  name: cann
  tasks:
    - bench_lab/pypto_cann_bench/level1/exp
    - bench_lab/pypto_cann_bench/level1/sigmoid
```

repository. The following example configurations are included; they contain historical task paths, which must be verified according to the current task suite and target bench before use. Do not assume that the files exist without verification:

```text
src/auto_pipeline/config/akg_cann_exp_sigmoid.yaml
src/auto_pipeline/config/pypto_cann_exp_sigmoid.yaml
```

Custom benches sent to the evaluation entrance must have a valid `metadata/VERSION`, or explicitly set `CANN_BENCH_SCORE_WEIGHTS` selection level, see [Version strategy](version_policy_en.md).

old `bench`,`generation`,`submission`,`converter`,`agent_output`,`dsl`,
`generator`,`convert`,`eval`,`cases` are not currently available as configuration entries.

## Parameters of CLI

```text
--config <path>       pipeline YAML config
--workspace <path>    runtime agent source workspace
--model <name>        model for PyPTO generation and conversion
--output <path>       runtime output root
--devices <ids>       device ids, e.g. 0,1 or 1-7
--parallel <n>        maximum number of benchmark tasks to run in parallel
--foreground         run actual pipeline in current terminal instead of background mode
--no-monitor         do not open monitor after default background start
--monitor-interval   auto-monitor refresh interval seconds
```

Do not include `repo_root`, device IDs, `output`, the model, or temporary output paths in the submitted YAML.

## Run management

By default, background runs will write to the root directory of the repository. `.auto_pipeline/runs/<run_id>/run.json` and
`.auto_pipeline/runs/<run_id>/tasks/<task>.json`These files are only used for local monitoring and recovery.
They can be manually deleted when historical records are not needed. `.auto_pipeline/`.

Common commands:

```bash
# List historical runs
./scripts/run_auto_pipeline.sh list

# View the most recent run; by default, it refreshes continuously. Adding --once will render it only once.
./scripts/run_auto_pipeline.sh monitor --latest
./scripts/run_auto_pipeline.sh monitor --run-id <run_id> --once

# Stop the entire run.
./scripts/run_auto_pipeline.sh kill --run-id <run_id>

# Manually retry a single task.
./scripts/run_auto_pipeline.sh retry --run-id <run_id> --task <task_name>
```

`kill` first checks process identity against `pid_start_time` in the run state. If verification fails, it sends no signal to that
`pid` / `pgid`, so it cannot stop an unrelated process that reused the PID. Only run-level kill is supported, not task-level kill.
Each parallel task runs in a separate subprocess. Stopping one task externally does not stop the others by invalidating a shared process pool.
New runs therefore record `pid`, `pgid`, `pid_start_time`, and `cleanup_env`.
For an older run without `pid_start_time`, it may be unsafe to clean up by PID. In that case, only processes matching available environment markers
can be cleaned up.

## Example of PyPTO

```bash
export PTO_TILE_LIB_CODE_PATH=/path/to/pto-isa
export PYPTO_PERF_ROUND=0
./scripts/run_auto_pipeline.sh run \
  --config src/auto_pipeline/config/pypto_cann_exp_sigmoid.yaml \
  --workspace /path/to/pypto_src \
  --model deepseek/deepseek-v4-pro \
  --output benchmark_runs/pypto_cann_exp_sigmoid \
  --devices 0,1 \
  --parallel 2
```

Set `PTO_TILE_LIB_CODE_PATH` in the environment before running PyPTO. The pipeline checks that it is nonempty but does not configure it.
`--model` selects the OpenCode runner model for PyPTO generation and conversion.
PyPTO stage 7 runs 3 performance optimization rounds by default. Override this with `PYPTO_PERF_ROUND`.
By default, PyPTO runs in the supplied `--workspace` and creates or reuses intermediates under `custom/<op>`.
It does not create an isolated Git worktree by default. To isolate the run, explicitly configure
`worktree_root` / `isolated_worktree_root` in the PyPTO agent's static configuration.

For `agent.type: pypto` and `benchmark.name: cann`,pipeline is automatically set:

- converter runner: `opencode`
- eval perf source: `trace_view`
- eval args: `--op-timeout-sec 3600 --verbose`(And injects according to the configuration) `--no-perf` / `--no-iterative-compile`)
- Device ID: From `--devices` Scheduling, while injecting PyPTO generator and kernel_eval

## Example of AKG

Save the following configuration as the output directory in the root directory of the repository. `akg_exp.yaml`:

```yaml
agent:
  type: akg-agent
  backend: ascend
  arch: ascend910b4
  framework: torch
  codegen_target: triton_ascend
  workflow: kernelgen_only_workflow

benchmark:
  name: cann
  tasks:
    - tasks/level1/exp
```

```bash
./scripts/run_auto_pipeline.sh run \
  --config akg_exp.yaml \
  --workspace /path/to/akg_repo \
  --output benchmark_runs/akg_cann_exp_sigmoid \
  --devices 0,1 \
  --parallel 2
```

## Optional; automatically generated if not configured:

`--output` Optional; automatically generated if not configured:

```text
benchmark_runs/run_<timestamp>_<random>/
```

The directory for each task is fixed as:

```text
<output>/<task_name>/work
<output>/<task_name>/convert
<output>/<task_name>/submission
<output>/<task_name>/kernel_eval
<output>/<task_name>/benchmark_result.json
```

The batch report is fixed as follows:

```text
<output>/batch_result.json
```

The report includes case, generator prompt, generated artifact, conversion artifact, and submission information.
and `kernel_eval` Information such as commands/return codes and report files is also included.`PipelineRunResult.ok` This is only true when
the pipeline status is `success` And `kernel_eval` and the return code is 0.
