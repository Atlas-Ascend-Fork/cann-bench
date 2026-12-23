# `cann-bench` docker/dev — Cross-platform interaction/CI debugging mirror

> Use for evaluation testing [`docker/eval`](../eval/README_en.md)(`docker run` That is, evaluation, with the harness frozen in the mirror.
> This image is based on the complete CANN with AscendHub (including ops/nnal), and its purpose is**for interactive debugging with built-in operators**,
> Triton-Ascend smoke, as well as historical CI. It does not come with a harness, so a cann-bench working tree must be added.

CANN - Reference execution mirror for BENCH. torch 2.10.0 + torch\_npu 2.10.0. post4 + related scientific computing stack.
Through `--build-arg` Parametrized CANN version and hardware model, the same Dockerfile adapts to different devices.

| Parameter | Default | Description |
|------|--------|------|
| `CANN_VERSION` | `9.1.0` | CANN toolkit version |
| `DEVICE` | `910b` | Hardware model (910 / 910b / 950 / a3 / 310p, corresponding to the hardware segment of the AscendHub mirror tag) |
| `TRITON_ASCEND_VERSION` | Empty | Optional Triton-Ascend version; the current verification version is `3.2.1` |
| `VARIANT` | `devel` | the last segment of the AscendHub tag;`devel` Only comes with a compilation toolchain, evaluation requires compilation submission |
| `TORCH_VERSION` | `2.10.0` | and `CANN_VERSION` Accompanying materials, see below |
| `TORCH_NPU_VERSION` | `2.10.0.post4` | Same as above |

torch stack**No**Take the serial number from the base mirror, which is explicitly installed and fixed by the Dockerfile. When changing `CANN_VERSION` these two
must be pressed together [official supporting table](https://gitcode.com/Ascend/pytorch/blob/master/COMPATIBILITY.md) Change
(The line for 9.1.0 is torch `2.10.0` <-> torch_npu `2.10.0.post4`Two values will be assigned to the image.
`CANN_BENCH_TORCH_VERSION` / `CANN_BENCH_TORCH_NPU_VERSION`,`test_env.py` of [1] will be read back
The actual version installed is compared —— either incorrect or overwritten by the upstream version.`run.sh smoke` It will be marked as red.

Default tag `cann-bench:cann9.1.0-910b-latest`The basic image is
`ascendhub/cann:9.1.0-910b-ubuntu22.04-py3.12-devel`(arm64 + amd64 dual architecture).

> The upstream tag will be removed:`9.0.0-910b-ubuntu22.04-py3.12`(The previous default in this document) from 2026 - 08 - 17
> It no longer exists upon verification, meaning that the default value can no longer generate images. Please confirm that the tag is still available before changing the version. `docker manifest inspect`
> Confirm that the tag is still present.

- `Dockerfile` — Image definition (parameterized with ARG)
- `entrypoint.sh` — Container entry point (source CANN env, transferred to CMD)
- `run.sh` — Smoke verification script (version / torch)
- `test_env.py` — Smoke verification script (version / torch)\_npu device / npu-smi / CANN)

## 1. Build image

Build the image on NPU and HOST.**The build context must be in this directory. `docker/dev/`** — In the Dockerfile
`COPY test_env.py` / `COPY entrypoint.sh` The file is taken from the same directory, which will not be found during the lower-level build. `docker/` Will not be found during construction.
Each of the following items `docker build ... .` assumes that the directory is already present first: `cd` 910B (default)

```bash
cd /path/to/repo/docker/dev/
```

### 910B (default)

```bash
docker build --network=host -t cann-bench:cann9.1.0-910b-latest .
```

### 950PR

```bash
docker build --network=host \
    --build-arg CANN_VERSION=9.1.0 --build-arg DEVICE=950 \
    -t cann-bench:cann9.1.0-950-latest .
```

### Triton-Ascend (910B / 950PR)

```bash
docker build --network=host \
    --build-arg CANN_VERSION=9.1.0 \
    --build-arg DEVICE=950 \
    --build-arg TRITON_ASCEND_VERSION=3.2.1 \
    -t cann-bench:cann9.1.0-950-triton3.2.1 .
```

With this parameter set, the image smoke test uses JIT to compile and run Triton vector addition instead of only checking imports.

You can also configure a proxy:

```bash
docker build --network=host \
    --build-arg HTTP_PROXY --build-arg HTTPS_PROXY \
    -t cann-bench:cann9.1.0-910b-latest .
```

You can also configure the pypi image source: `--build-arg PYPI_INDEX_URL`.

## 2. Smoke

Verify python / torch / torch\_npu / npu-smi / CANN are all in OK:

```bash
bash run.sh smoke
# Or specify the 950PR image:
IMAGE=cann-bench:cann9.1.0-950-latest bash run.sh smoke
# Triton-Ascend image:
IMAGE=cann-bench:cann9.1.0-950-triton3.2.1 bash run.sh smoke
```

Expectations `ALL CHECKS PASSED`.

## 3. Start a temporary container

Delete upon exit:

```bash
bash run.sh shell
```

## 4. Start a permanent container

In the background `sleep infinity`, multiple times `docker exec` Enter; `docker/dev/workspace/` Bind to the container `/workspace`:

```bash
bash run.sh dev                          # Start 'cann-bench'
docker exec -it cann-bench bash
docker rm -f cann-bench                  # Finalize
```

Override: `CONTAINER=<name> WORKSPACE=<host-path> bash run.sh dev`.

## Env

| Variable        | default                              |
|-------------|-----------------------------------|
| `IMAGE`     | `cann-bench:cann9.1.0-910b-latest` |
| `CONTAINER` | `cann-bench` (Only for dev)             |
| `WORKSPACE` | `$(pwd)/workspace` (Only for dev)       |
