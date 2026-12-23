# `cann-bench` Images

English | [简体中文](./README.md)

There are three images. `eval/` inherits from `base/`, while `dev/` is independent. Most users only need **`eval/`**.

```text
base/  (cann-toolkit-base)          *Base environment: CANN toolkit + torch/torch_npu, 0 ops, no standalone evaluation*
  └── eval/  (cann-bench-eval)      *Evaluator: includes kernel_eval + tasks/, run an evaluation with docker run*
dev/   (cann-bench:cann9.1.0-*)     *Full CANN image from AscendHub for interactive and CI debugging (independent base)*
```

**base is the common layer.** It installs the toolkit but no ops. Its only variable is the CPU architecture (`ARCH`, exposed through `ENV CANN_ARCH` for downstream images). **SoC-specific differences start with `ops.run`**. They are confined to `eval/` and controlled by three ARG values (`NPU_ARCH` / `OPS_PKG` / `OPS_MODE`). The A2 and A5 images have **the same structure** and do not require two Dockerfiles.

| Target | Build Machine | `ARCH` | `NPU_ARCH` | `OPS_MODE` |
|---|---|---|---|---|
| A2 (910B2) | aarch64 host machine | `aarch64` | `ascend910b` | `none` |
| A5 (950PR) | x86_64 host machine | `x86_64` | `ascend950` | **`refonly`** (`none` does not run on 950; see the eval README) |

Use a native build. Cross-compilation is not supported. Build base and eval on a machine with the target architecture, or the build fails.

| | Purpose | When to Use |
|---|---|---|
| [`eval/`](eval/README_en.md) | **`docker run <image> [*source_directory*] [*options*]` produces an evaluation report** | Evaluate a submission, score in CI, or track the benchmark version that produced a score. |
| [`base/`](base/README_en.md) | Toolkit-only base for `eval`, also usable as a standalone development environment for direct calls | Set up an environment, debug a kernel, or rebuild the base for `eval`. |
| [`dev/`](dev/README_en.md) | Full CANN from AscendHub (including ops/nnal), plus tmux, gh, clangd, and other tools | Interactive debugging with built-in operators, Triton-Ascend smoke tests, or legacy CI. |

## Why `eval/` Exists

Previously, running an evaluation required a live cann-bench worktree and a manually installed CANN/torch_npu environment. `scripts/run_evaluation.sh` derived `PROJECT_ROOT` from its own location and wrote reports back to `reports/` in the repository. Evaluations depended on environments and binaries copied between machines. There was no reliable way to identify the benchmark version that produced a score.

`eval/` bundles the harness (`src/kernel_eval` + `tasks/` + `cann_bench_utils`) in an image. The image tag currently includes the framework VERSION, SoC, CPU architecture, and ops mode. The task suite has a separate `metadata/VERSION`. To reproduce a score, also record the image digest, build commit, and the scoring settings from the report. Mount only the submission source (`/submission`, read-only) and the report directory (`/reports`).

```bash
bash docker/eval/build.sh
bash docker/eval/run.sh /path/to/ai_ops --operator Exp
```

For details, see [`eval/README.md`](eval/README_en.md).
