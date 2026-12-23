# `cann-bench` docker/base -- Minimum toolkit-only base image

and `docker/dev`(Complete CANN for AscendHub, including debug images for ops/nnal and CI)**Complementary**, and it is `docker/eval`
(Evaluation image) base**base**.This image only includes
CANN **toolkit**(bisheng + AscendC header + acl runtime) + torch(cpu)/torch_npu glue,**does not include ops**
(`libopapi` + kernel blob)/nnal, for **direct-launch style submissions** -- Submissions with compiled bisheng
AscendC / CCE kernels, delivered directly, without going through aclnn, so ops is deadweight. `KNAME<<<grid, nullptr, stream>>>` direct delivery, without going through aclnn, so ops is a dead weight.

| | `docker/dev`(Full AscendHub) | `docker/base`(This image) |
|------|------|------|
| base | Complete CANN for AscendHub (`cann:<ver>-<device>-...`,per-device) | `debian:12-slim`, from `.run` Self-built toolkit |
| ops / nnal | Yes | **None (0 ops)** |
| chip | per-`DEVICE` tag | **chip-agnostic**(Chip only includes mounted driver + bisheng) `--soc`) |
| CPU architecture | per-tag | `ARCH` build-arg (aarch64 / x86_64), native build; write `ENV CANN_ARCH` For downstream inheritance |
| py / env | ubuntu22.04 + py3.12 | py3 managed by uv. 13 standalone (`uv.lock` Locked) |
| Applicable | Full evaluation (including aclnn baseline + perf unpacked) | Direct submission: accuracy runs independently; perf see below |

## Why (direct submission / anti-cheat)

The direct submission kernel has its own implementation, not leveraging built-in optimization operators — this is exactly the form desired by anti-cheat. This image does not contain
Built-in kernel tree, submission cannot leverage it; compared to removing the 4.2G kernel tree when running on a complete image (see
`scripts/anti_cheat/`), this is naturally the case, and the mirror is smaller, chip-agnostic, and self-contained (does not depend on large and limited components).
AscendHub per-device images).

## Build

```bash
cd docker/base/
docker build --build-arg ARCH=$(uname -m) -t cann-toolkit-base:9.1.0-py3.13 .
```

The image architecture is determined by **`ARCH` build-arg** (Default)`aarch64` / `x86_64`, default `aarch64`**Must be built natively on the target architecture's
machine** — no cross-compilation, no `--platform`Both architectures have been successfully tested and run (aarch64 /910B2 and
x86_64 /950PR: installing toolkit, same lock, `uv sync --frozen`stub libhccl, compiling `cann_bench_utils`,
cards). The build result will write the architecture into `ENV CANN_ARCH`,`docker/eval` **Inheritance**It selects the ops package for the corresponding architecture —
Therefore, downstream should not, nor need to, declare their own `ARCH`.

Python dependencies
`pyproject.toml` + `uv.lock` Lock (hash verification),`uv sync --frozen` Load `/opt/venv`.

### Image source (default to official/global sources; for restricted networks use `--build-arg` Alternative image in the area)

| build-arg | Default (official) | Example of image replacement (CN) |
|------|------|------|
| `BASE_OS` | `debian:12-slim`(docker.io) | `docker.m.daocloud.io/library/debian:12-slim` |
| `UV_IMAGE` | `ghcr.io/astral-sh/uv:0.11.29` | `ghcr.m.daocloud.io/astral-sh/uv:0.11.29` |
| `APT_MIRROR` | (Empty = `deb.debian.org`) | `mirrors.huaweicloud.com` |
| `UV_PYTHON_INSTALL_MIRROR` | (Empty = github releases) | `https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone` |
| `PYPI_MIRROR` | (Empty = `files.pythonhosted.org`) | `https://mirrors.huaweicloud.com/repository/pypi` |
| `TORCH_MIRROR` | (Empty = `download.pytorch.org`) | `https://mirror.nju.edu.cn/pytorch/whl/cpu` |
| `CANN_VERSION` |  `9.1.0` | toolkit `.run` Version (pulled from OBS); landed on `ENV CANN_VERSION` Supply `docker/eval` Inheritance |
| `CANN_TOOLKIT_URL` | Empty (by `CANN_VERSION` + `ARCH` Derivation) | Set only when this version is not named conventionally/does not belong to a conventional bucket, see below |
| `ARCH` | `aarch64` | `aarch64` / `x86_64`; Determine the toolkit `.run`,`<arch>-linux/` path, and land on `ENV CANN_ARCH` |

### Replace with CANN version

Normally just `*--build-arg CANN_VERSION =<Version>*` —— Both toolkit and ops packages have
`ascend-repo.obs.cn-east-2` consistent naming across versions,`docker/eval` will inherit `ENV CANN_VERSION`
to derive ops of the same version:

```bash
# base
# Set CANN_VERSION to the desired toolkit version before running these commands.
docker build --build-arg CANN_VERSION="${CANN_VERSION:?Set CANN_VERSION}" --build-arg ARCH="$(uname -m)" \
             -t "cann-toolkit-base:${CANN_VERSION}-py3.13" .
# eval (build.sh uses CANN_VERSION just to match the tag of BASE_IMAGE)
CANN_VERSION="$CANN_VERSION" NPU_ARCH=ascend950 bash ../eval/build.sh
```

**When replacing versions `torch_npu` follow the [official supporting table](https://gitcode.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)
Re-select**: Change to `docker/base/pyproject.toml` and `docker/eval/pyproject.toml` of `torch-npu` changed to
The new CANN version corresponds to the serial number in the table, again. `uv lock`If there is no corresponding row in the table for the CANN version, do not use the "——" symbol to mark it out.
The combination of "——" has not been verified by the official team; see the next section for reasons.

`CANN_TOOLKIT_URL` This is prepared for exceptions: some versions are released on `ascend-cann-open.obs.cn-north-4` Above,
Or in a combined package `*Ascend-cann_ <Version>_linux-<arch>.run*` is released in this form (not `Ascend-cann-toolkit_...`).

### Why is it 9.1.0 + torch_npu, 2.10.0, post4?

[official supporting table](https://gitcode.com/Ascend/pytorch/blob/master/COMPATIBILITY.md) In torch_npu
The line for 2.10**is only suitable for CANN and 9.1.0.**(`2.10.0.post4` ↔ torch `2.10.0` ↔ CANN `9.1.0`), there is no
The line 9.0.1,`2.10.0.post2` and it is not included in the table. Therefore, this image has previously `9.0.1 + 2.10.0.post2` been a combination not included in the table;
This version is the first time it has been included in the table. Python 3.13 is supported within this range.

The toolkit/ops packages of 9.1.0, aarch64, and x86_64 have all been verified to exist. Test results (q7 / 910B2 / aarch64):
base + eval(`OPS_MODE=refonly`The ops package of 9.1.0 has also been verified, and everything is complete.`--self-test` All pass,
The built-in operators are still blocked. In a real three-stage evaluation, 4 / 4 passed, with a score of 74.10 (9.0.1 has the same operator for the same submission, which is 73.00).
The installation layout has not changed (`cann-9.1.0/` + `latest` Symbolic links + `ascend-toolkit/set_env.sh`).

`PYPI_MIRROR`/`TORCH_MIRROR` In-place rewriting `uv.lock` The canonical wheel for URL (**Same as hash**,`--frozen` is still being verified),
Changing the source does not affect reproducibility. Full examples of CN:

```bash
docker build -t cann-toolkit-base:9.1.0-py3.13 \
  --build-arg BASE_OS=docker.m.daocloud.io/library/debian:12-slim \
  --build-arg APT_MIRROR=mirrors.huaweicloud.com \
  --build-arg UV_IMAGE=ghcr.m.daocloud.io/astral-sh/uv:0.11.29 \
  --build-arg UV_PYTHON_INSTALL_MIRROR=https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone \
  --build-arg PYPI_MIRROR=https://mirrors.huaweicloud.com/repository/pypi \
  --build-arg TORCH_MIRROR=https://mirror.nju.edu.cn/pytorch/whl/cpu .
```

## Run(NPU host)

`run.sh` Responsible for device mounting + placing the host driver runtime libs `LD_LIBRARY_PATH`(Dev image inherits from
AscendHub base; this image requires explicit setting):

```bash
bash run.sh smoke     # torch_npu device_count / name
bash run.sh shell     # Interactive shell, NPU already bound
bash run.sh dev       # Background sleep indefinitely, for debugging with docker exec
```

## Evaluation directly submitted

Mount this repository(`src/` + `tasks/`)+ Submit the source code into the container to run `scripts/run_evaluation.sh`:

- **Accuracy**(`--no-perf`):**0 ops are sufficient, can run independently**.Golden version uses CPU, kernel submission uses NPU, CPU for comparison
- **Performance**: Additionally two items are required (both on the lean-side, not ops)——
  - Framework warmup operator `cann_bench_utils`: No ops are built into the image `torch.matmul` / `torch.max`
    (Upgrading frequency / Clearing cache) is unavailable, requires customization `LazyInitAclops` Not available, needs to be customized**Direct submission** Warmup replaces (see PR # 207)
  - `libsqlite3`:**Already included in this image** -- msprof export `kernel_details.csv`(Triggered by perf stage)
    `torch_npu.profiler` Trigger)`import sqlite3` Required`debian-slim` Not included by default

## Not applicable

- **aclnn baseline** Or any evaluation that requires built-in operators: Built-in torch_npu operator in this image `LazyInitAclops` Failure ->
  Go `docker/dev` Mirror (required for ops), or `docker/eval --build-arg OPS_MODE=full`. This image is exclusively for direct control of kernels.
