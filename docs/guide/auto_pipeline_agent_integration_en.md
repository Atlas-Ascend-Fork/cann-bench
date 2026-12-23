# auto_pipeline agent integration guide

This document explains how to integrate new generated agents `auto_pipeline`. The current pipeline boundary is fixed as follows:

```text
Core load case -> Prompt -> Generator -> Artifact -> Converter -> Submission -> Core eval
```

When integrating a new agent, first determine its category:

| Type | Representative | Applicable scenarios |
|------|------|----------|
| General code agent + skills | PyPTO | The generation logic is mainly executed by external code agents; can-bench is only responsible for preparing the workspace, prompt, env, and result collection |
| LangGraph workflow agent | AKG | The agent repository itself exposes Python workflow/API; can-bench directly calls the workflow to obtain the generated files |

Both categories must be implemented under the same `Generator` contract: Consumption `GeneratorInput`, return `Artifact`.

## Public access point

Adding a new agent usually involves these files:

```text
src/auto_pipeline/generator/<agent_name>/
src/auto_pipeline/generator/registry.py
src/auto_pipeline/converter/registry.py
src/auto_pipeline/core.py
src/auto_pipeline/config/*.yaml
tests/ut/test_<agent_name>_agent.py
tests/ut/test_<agent_name>_to_<benchmark>_converter.py
```

Core contract:

```python
from auto_pipeline.core import GeneratorInput
from auto_pipeline.core import Artifact


class MyAgent:
    type = "my-agent"

    def generate(self, task: GeneratorInput) -> Artifact:
        ...
```

`GeneratorInput` Loaded by core and processed through `prompt` Package construction, including:

| Fields | Meaning |
|------|------|
| `case` | Metadata of the current benchmark case |
| `material` | Task files, op name, REQUIRE text, prompt context |
| `workdir` | The working directory for generating this case |
| `output_dir` | Generator artifact output directory |
| `env` | Running environment injected by the pipeline |
| `metadata` | Running information such as device, task selector, etc. |

`Artifact` It is the unique generated contract between generator and converter. Common fields:

| Fields | Meaning |
|------|------|
| `status` | `success` / `failed` Status, etc. |
| `workdir` | Artifact root directory |
| `files` | Structured file table, for example `{"source_dir": path}` |
| `log_file` | Generator logs |
| `metadata` | Agent-specific metadata |
| `message` | Failure reasons or brief descriptions |

`auto_pipeline` The generator output is not required to be directly evaluable. As long as the converter can `Artifact`
convert it into the target benchmark `Submission` to use them.

## Configuration boundaries

YAML only describes the experimental intent and agent static strategies:

```yaml
agent:
  type: my-agent
  mode: some_static_strategy

benchmark:
  name: cann
  tasks:
    - tasks/level1/exp
```

Machine-related and run-specific values are recorded in CLI args:

```bash
export PTO_TILE_LIB_CODE_PATH=/path/to/pto-isa
./scripts/run_auto_pipeline.sh \
  --config src/auto_pipeline/config/my_agent_cann_exp.yaml \
  --workspace /path/to/my-agent-repo \
  --model deepseek/deepseek-v4-pro \
  --output benchmark_runs/my_agent_exp \
  --devices 0,1 \
  --parallel 2
```

Do not include `repo_root`, card number,`output`, model, write the temporary output path into the submitted YAML.
What is required in PyPTO `PTO_TILE_LIB_CODE_PATH` Should be provided by the external environment; the pipeline only checks that it is non-empty.
The default performance optimization round for PyPTO stage7 is 3, which can be overridden by environment variables. `PYPTO_PERF_ROUND` Overwrite.

## Path one: general code agent + skills

These agents are characterized by: can-bench does not directly import the internal workflow of the generation system, but instead calls a
general runner, for example `opencode run --agent <skill>`. PyPTO belongs to this category.

Recommended hierarchy:

```text
Generator:
  *Prepare workspace / prompt / env / artifact*

Runner:
  *Execute external commands, responsible for PROMPT.md, logs, timeout, and session export*

Converter:
  *Organize raw artifacts into a benchmark submission*
```

### Example of PyPTO

PyPTO link:

```text
CaseMaterial
  -> PyptoOrchestratorAgent
  -> PyPTO workspace: custom/<op>/
  -> OpenCodeAgent runner
  -> opencode run --agent pypto-op-orchestrator
  -> raw PyPTO artifact
  -> pypto -> cann converter
  -> kernel_eval
```

Corresponding implementation:

| File | Responsibilities |
|------|------|
| `generator/pypto/orchestrator.py` | Generator, prepares PyPTO workspace, renders prompt, and evaluates raw artifacts |
| `generator/opencode/runner.py` | Runner, execution `opencode run` |
| `generator/pypto/templates/orchestrator.j2` | PyPTO code agent prompt |
| `generator/pypto/converter/to_cann.py` | raw PyPTO artifact -> CANN submission |
| `generator/pypto/converter/to_stanford.py` | raw PyPTO artifact -> Stanford submission |
| `generator/registry.py` | Registration `pypto` Generator and `opencode` runner |
| `converter/registry.py` | Registration `pypto -> cann`,`pypto -> stanford` |

What the PyPTO generator does:

1. from `GeneratorInput.material` Reading `proto.yaml`,`cases.yaml`,`desc.md`,`golden.py`.
2. Prepare under the PyPTO repo `custom/<op>/` Or isolate the worktree.
3. Write `REQUIRE.md` and necessary task files.
4. Render `orchestrator.j2`, construct `RunnerPrompt`.
5. Call `OpenCodeAgent.run()`.
6. Check if the raw artifact contains the expected files, for example `<op>_impl.py`,`SPEC.md`.
7. Return `Artifact(files={"source_dir": raw_dir}, ...)`.

The focus of this approach is: the generator does not duplicate the execution details of external code agents; the runner does not understand
the semantics of PyPTO, CANN, or benchmarks.

### Use Claude Code's agent

If a new agent needs to call Claude Code, it is not recommended to directly concatenate commands in the generator. `claude` Commands.
The correct approach is to add a new runner, for example:

```text
src/auto_pipeline/generator/claude_code/
├── __init__.py
└── runner.py
```

`ClaudeCodeRunner` It should implement a general `Runner` contract:

```python
from auto_pipeline.generator.base import Runner
from auto_pipeline.core import Artifact, RunnerPrompt


class ClaudeCodeRunner:
    type = "claude-code"

    def run(self, prompt: RunnerPrompt) -> Artifact:
        ...
```

runner that handles all Claude Code execution details:

- Parsing `claude` Executable file paths.
- Write `PROMPT.md`.
- Construct Claude Code's non-interactive execution commands.
- Merge `RunnerPrompt.env`, runtime environment, and necessary isolation environments.
- Set cwd, timeout, and log files.
- Capture return code, timeout, and startup failures.
- Collect output files and return them `Artifact`.
- Export session/transcript if necessary, but this remains a runner-specific detail.

The generator still only handles agent semantics:

1. from `GeneratorInput.material` To construct Claude Code, one needs to review the task files and prompts.
2. Prepare the workspace.
3. Construct the code. `RunnerPrompt(text=..., cwd=..., output_dir=..., env=...)`.
4. Call `ClaudeCodeRunner.run(prompt)`.
5. Check whether the raw artifact meets the product conventions of the agent.
6. Return to a structured state. `Artifact` Pass it to the converter.

Registration method:

```python
from auto_pipeline.generator.claude_code import ClaudeCodeRunner


def _create_claude_code(cfg):
    return ClaudeCodeRunner(
        claude_bin=str(cfg.get("bin") or cfg.get("claude_bin") or "claude"),
        model=str(cfg.get("model") or ""),
        extra_args=_string_list(cfg.get("extra_args")),
    )


register_runner("claude-code", _create_claude_code)
```

If Claude Code is used in the generation phase, it is usually created by the factory of the agent and injected into the runner.

```python
from auto_pipeline.generator.registry import create_runner


def _create_my_agent(cfg):
    runner = create_runner("claude-code", cfg.get("runner") or {})
    return MyAgent(repo_root=cfg["repo_root"], runner=runner)
```

If it is desired to write in YAML `agent.runner` For such static runner configurations, it is necessary to simultaneously include `runner`
and ensure that it does not contain private machine paths or card numbers. `core.py` of `_allowed_agent_keys()`, and ensure it does not contain machine private paths or card numbers.

If Claude Code is used in the conversion phase, then in `core.py` of
`_conversion_runner()` According to `agent.type + benchmark.name` Selection `create_runner("claude-code", ...)`.

The test should cover at least:

- `ClaudeCodeRunner` Ability to write, construct commands, pass in env, and log records. `PROMPT.md`, constructing commands, passing env, logging.
- `claude` Return when it does not exist `AGENT_NOT_FOUND`.
- timeout and non-zero return codes can become failed `Artifact`.
- The generator does not directly call `subprocess` to execute Claude Code.
- The converter does not rely on the private output directory of Claude Code; it still only consumes `Artifact.files`.

### new code-agent integration steps

1. Addition `src/auto_pipeline/generator/<name>/agent.py`.
2. In the generator, map `CaseMaterial` to the workspace and prompts required by the agent.
3. Reuse `OpenCodeAgent`, or adding an external tool such as Claude Code that is only responsible for executing commands. `Runner`.
4. Return the raw artifact, retaining the log and metadata.
5. Add a converter to package the raw artifact into the target benchmark submission.
6. Register the generator, runner, and converter in the registry.
7. Write unit tests covering the determination of workspace, prompt, env, device_id, and artifact, as well as the converter.

## Path two: LangGraph workflow agent

The characteristics of this type of agent are as follows: The external agent repository already provides Python workflow/API, and cann-bench can directly
It can be imported or called through a subprocess. AKG falls into this category.

Recommended hierarchy:

```text
Generator:
  *Set the Python path/env of the agent repo.*
  *Set the Python path/env for the agent repo*
  *Call the workflow.*
  *Collect the workflow output files.*

Runner:
  *Usually not required.*

Converter:
  *Package the workflow output code into a benchmark submission.*
```

### Example of AKG

AKG Triton Ascend link:

```text
CaseMaterial
  -> AkgAgent
  -> AKG LangGraph workflow: kernelgen_only_workflow
  -> generated Triton Ascend code
  -> akg-agent -> cann converter
  -> kernel_eval
```

Corresponding implementation:

| File | Responsibilities |
|------|------|
| `generator/akg/agent.py` | The generator loads the AKG repo, constructs the workflow configuration, and calls the AKG workflow. |
| `generator/akg/converter/to_cann.py` | AKG generated code -> CANN submission |
| `generator/akg/converter/to_stanford.py` | AKG generated code -> Stanford submission |
| `generator/registry.py` | Registration `akg-agent` generator |
| `converter/registry.py` | Registration `akg-agent -> cann`,`akg-agent -> stanford` |

What the AKG generator does:

1. Parsing `GeneratorInput.material`This results in obtaining the op name, schema, and task files.
2. From the CLI runtime. `--workspace` Find the AKG repo.
3. Inject the AKG Python package path into the current process environment.
4. Construct the workflow configuration, for example: `backend`,`arch`,`framework`,`codegen_target`,
   `workflow`,`device_id`.
5. Call the AKG workflow, and let the workflow handle kernel generation, code check,
   verifier.
6. and collect the generated code from the workflow output directory.
7. Return `Artifact(files={"source_dir": generated_dir}, metadata={"akg_task_config": ...})`.

The focus of this approach is that cann-bench does not take over the internal nodes of LangGraph, nor does it consider the verifier results as the final benchmark score. The final score is determined by the same converter used with other agents, and the results are reported uniformly.
The new workflow-agent integration steps are as follows: `kernel_eval` Obtained
Standardize the reporting format.

### Add steps for the new workflow-agent to be integrated.

1. Addition `src/auto_pipeline/generator/<name>/agent.py`.
2. Clearly define the Python import root from the external repo; do not rely on the caller to set it manually. `PYTHONPATH`.
3. Divide `GeneratorInput.material` Convert it into workflow input configuration.
4. Divide `device_id`Pass timeout and env parameters directly to the workflow.
5. Capture workflow exceptions and return a failed result. `Artifact`Ensure that errors do not bypass the pipeline report.
6. Collect the generated source and return it in a structured format. `files`.
7. Add a new converter that is responsible for packaging submissions, instead of allowing the generator to directly assemble the evaluation directory.
8. Register the generator/converter and add unit tests.

## Registry rules:

Generators are registered in... `src/auto_pipeline/generator/registry.py`:

```python
def _create_my_agent(cfg):
    repo_root = cfg.get("repo_root")
    if not repo_root:
        raise ValueError("my-agent generator requires repo_root")
    return MyAgent(repo_root=repo_root, device_id=_optional_int(cfg.get("device_id")))


register_generator("my-agent", _create_my_agent)
```

Converters are registered in... `src/auto_pipeline/converter/registry.py`:

```python
register_converter("my-agent", "cann", lambda cfg: MyAgentToCannConverter(...))
```

`core.py` The system will automatically select the converter based on... `agent.type + benchmark.name` If an agent requires additional static configuration, add it to...
If the agent requires additional static configuration, add it to `_allowed_agent_keys()`, and in YAML's `agent`
The following declaration. The runtime path, card number, and concurrency should not be included in the YAML schema.

## Converter rules:

The converter acts as an adapter between the agent and the benchmark. It is responsible for:

- Verifying whether the generated artifact is suitable for the target benchmark.
- Creating the submission directory.
- The data flow is completely independent `cann_bench/<op>.py`,`benchmark_submission.json`,`build.sh` Preparing the files required by the target benchmark.
  Building a wheel or running the packaging command when necessary.
- Build a wheel or run the packaging command when necessary.
- Return `Submission(kind=<benchmark>, operator=<op>, source_dir=<submission_dir>)`.

The converter should not:

- Re-invoke the generator.
- Modify the definition of the benchmark task.
- Silently ignore failures in generation.
- Treat the agent's private workspace as the final submission.

## Test checklist

New agents should cover at least:

- The registry can create generators.
- Missing `--workspace` Clearly report errors when necessary runtime values are missing.
- `device_id` Can inject generators from `--devices` Return when the generator succeeds
- Return when the generator is successful. `Artifact.ok == True` And correctly `files`.
- Return "failed" when the generator fails `Artifact`The pipeline report should be readable.
- The converter can construct submissions from the smallest artifact.
- `core.py` Can string simplified YAML + runtime args into generator/converter/eval.
- Each task should use the expected device during concurrency.

It is recommended to perform unit tests using a fake repo/fake workflow first, then run a small task on real machines for smoke testing.
