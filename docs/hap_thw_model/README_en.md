# HAP `t_hw` Computation (Public Version)

This directory documents how cann-bench computes **`t_hw` (the theoretical runtime lower bound for Hardware-Anchored Performance)**. It contains the shared resource model library `hap_lib.py`, a hardware constants template, and scripts that count operator resource usage and recompute the lower bound.

## Model

```text
t_hw = max(t_cube, t_vector, t_hbm_read, t_write)   [*microseconds*]
```

`t_hw` is a theoretical roofline **lower bound**. It assumes every engine operates at peak throughput, all engines overlap perfectly, and there is no launch overhead. It serves as an unattainable runtime floor.

- **Reads**: `input_bytes / HBM_BW` (L2 is empty at kernel launch, so all inputs come from HBM. Count only unique bytes, with no reload factor).
- **Writes**: Use an L2-fill-first model (fill L2 at bus bandwidth, then send the overflow to HBM. Only output bytes count toward capacity).
- **Cube**: `FLOPs / cube_peak_for_dtype` (count `2*M*N*K` for matmul).
- **Vector**: `*element operation count* / vector_rate(op_kind, dtype)`; **count reductions as flat work** (`N/peak`, **no log2** because log2 describes tree depth or latency, not throughput cost). **Only scan/prefix operations include log2** (`N*ceil(log2(N_scan))`).
- A cast consumes Vector resources. The FixP write-back path (dtype conversion, scale, and bias) adds no cost.
- Cube and Vector run in parallel (take the maximum). Components on the same engine run sequentially (add their runtimes).
- The scripts below apply their own final adjustments, such as a 1µs clip and `baseline_cap_us = max(10*t_hw_us, 10.0)`. Do not interpret all script outputs as baselines for the current official benchmark suite. For Season 2 estimates and revisions, see `_metadata`, `imputed_baseline_cases`, and `task_revision_cases` in each platform's metadata. `t_hw` alone cannot reproduce measured baselines, and the historical cap does not apply to all published records.

## Representative Operators

| Operator | Level | Mechanisms |
|---|---|---|
| swi_glu | level1 | Element-wise computation, SFU (sigmoid), and fp16/bf16 cast rules; read both input halves and write half as many elements. |
| apply_adam_w | level2 | Multiple tensor reads (4 inputs), fp32 computation and 5 casts; read-bound. |
| arg_max | level2 | Flat reduction (no log2) and a small int64 index output. |
| softmax | level2 | fp32 computation chain (max-reduce/sub/exp/sum-reduce/div) and two casts; Vector-bound. |
| strided_slice | level3 | Data movement only: fetched-bytes rules, L2-fill-first writes, and bottleneck labeling for operators with no computation. |
| conv_2d | level3 | Cube FLOP counting, HF32/TF32 path (`cube_hf32`) for fp32 convolution, and no extra cost for FixP bias. |
| mha | level4 | Two Cube matmuls, fp32 Vector softmax, and exact counting for the causal triangle. |
| mla | level4 | Two matmuls with split QK head dimensions, unique-byte reads for GQA/shared latent KV, and explicit casts. |

The docstring of each `compute_<op>.py` provides a complete resource breakdown: bytes read and written, Cube FLOPs, and the per-operation Vector counts and their rationale.

## Breakdown and Validation

Each representative script above includes **recomputation for the public cases**. It computes `t_hw` for public cases 1–20 and compares against the published values in `tasks/metadata/910b2.json`. Each case must be within ≤2% relative error or ≤0.05µs absolute error. Run the script directly to reproduce the comparison. Other scripts document their own validation targets and thresholds.

The scripts distinguish two types of counts. Public-case recomputation independently checks counts **derived directly from operator semantics**. Most counts fall in this category, including bytes, FLOPs, and per-operation Vector counts. The **few empirical conventions calibrated against the public cases** are marked "empirical convention validated on the open cases". For example, mha excludes softmax casts but mla includes them. Recomputation checks those conventions for consistency without independently validating them.

## Hardware Constants and Public Scope

`hap_platform_constants.public.json` contains the runtime's public constants, a subset of peak Cube, HBM, and interconnect values from white papers. See the respective model notes for sources and applicability. Scripts read the shared constants using `hap_lib.py`; they do not keep separate values for a platform of the same name.

`hap_platform_constants.template.json` is only for creating an external full configuration. The runtime does not read it as data. The full model still requires constants for L2, Vector, cast, and other platforms in an external `hap_platform_constants.json`. Unknown template values remain `null` and do not inherit values from other chips. The loader checks completeness and raises an error when external values conflict with the public configuration for the same product family. For hardware specifications, see the official documentation:

> https://www.hiascend.com/en-sg/document

## Running the Scripts (Three Configurations)

1. **Without a full constants file** (default): Computations and recomputations that only need public constants can run. Those that need unknown constants, such as L2 or Vector, fail with an explicit error. Each specialized model should document what it omits and where it applies. A partial model does not predict complete performance.
2. **With a full constants file**: Populate the existing `910b2`, `950pr`, and `910c` blocks (`vec_basic` must have the fallback key `float32`). `950dt` is optional: omit it if complete data is unavailable, and add it when that data is available. `compute_both()` computes the original three platforms by default and adds DT if its full configuration exists. You can also pass `platforms=("950dt",)` explicitly. The DT L2-resident write bottleneck is marked `Unconfirmed`. See each representative script for the historical values it verifies.
3. **Non-public cases**: Cases 21–100 under `inner/tasks/` are not public. If the representative scripts detect that the cases are absent after public-case recomputation, they print a message and exit normally.

See each script for its recomputation and validation scope. These checks **do not recompute all of `tasks/metadata` or invent baselines for operators outside their scope**. Updating a full model requires the corresponding constants, resource counts, and supporting measurements.

## Directory

One flat directory with no subdirectories:

```text
hap_thw_model/
├── README.md
├── hap_lib.py                             # Shared resource formulas, aggregation, and final adjustments.
├── hap_platform_constants.public.json     # Runtime constants with public sources.
├── hap_platform_constants.template.json   # Template for an external full configuration.
├── compute_mc2_a5.py                      # MC2 resource counts and recomputation.
├── mc2_a5.md                              # MC2 model notes.
└── compute_<op>.py                        # Resource breakdowns for representative operators (see the table above).
```
