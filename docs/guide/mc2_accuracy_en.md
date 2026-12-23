# MC2 A5 test cases and third-party accuracy verification

## Scope of evaluation

Tasks located at `bench_lab/kernel_bench/level4`, total **15 subsets of A5, 12 task directories, and 300 test cases**:
Non-quantified 7 subsets, 140 test cases, and quantified 8 subsets, 160 test cases. Each of the three tasks includes both non-quantified and quantified subsets,
Therefore, the registered log shows 12 operator APIs, not an omission in registration.

| Task directories | A5 non-quantified cases ID | A5 quantified cases ID | Retained historical cases ID | A5 platform |
| --- | --- | --- | --- | --- |
| matmul_all_reduce | 41–60 | 21–40, INT8 | 1–20 | 950PR / 950DT |
| all_gather_matmul | 21–40 | — | 1–20 | 950PR / 950DT |
| all_gather_matmul_v2 | — | 21–40, FP8 per-tensor | 1–20 | 950PR / 950DT |
| allto_all_matmul | 1–20 | 21–40, MX FP8 | — | 950PR / 950DT |
| matmul_allto_all | 1–20 | 21–40, MX FP8 | — | 950PR / 950DT |
| matmul_reduce_scatter_v2 | 21–40 | — | 1–20 | 950PR / 950DT |
| grouped_mat_mul_allto_allv | 21–40 | — | 1–20 | 950DT |
| allto_allv_grouped_mat_mul | 1–20 | — | — | 950DT |
| quant_all_reduce | — | 1–20, INT8 / group-128 scale | — | 950DT |
| quant_reduce_scatter | — | 1–20, INT8 / group-128 scale | — | 950DT |
| quant_grouped_mat_mul_allto_allv | — | 1–20, MX FP8 | — | 950DT |
| allto_allv_quant_grouped_mat_mul | — | 1–20, MX FP8 | — | 950DT |

These directories retain a total of 100 historical use cases, amounting to 400 in total. The historical specifications and A5 use cases should not be considered as covering the same scope.
The historical MatmulAllReduce, AllGatherMatmul, 1 – 20 remain in the original input generation method and the 910b2 baseline.
The non-quantized cases and performance values of A5 are transferred to 41 – 60, 21 – 40 respectively.

All cases in this batch of A5 are two cards, covering APIs, numerical accuracy, and performance under this topology. They do not represent performance in multi-card scenarios.
The A5 subsets of GroupedMatMulAlltoAllv and QuantGroupedMatMulAlltoAllv are identified as small-scale functions and accuracy coverage.
its `T_HW` All fall within the lower limit of 1 μs. Therefore, it is not possible to evaluate the computing power utilization rate or communication overlap capability based on this.
Performance cases for larger scales and more cards require the use of newly added ID and independent measurement baselines.

## Third-party data flows

All A5 cases are explicitly enabled. `attrs.mc2_accuracy_mode: three_way`Historical cases that are not enabled remain in their original process.

1. Before candidate execution, each rank input is copied to CPU.`mc2_cpu_golden` A separate reference is calculated using FP32,
   and actual rank data is summarized using Gloo. The matrix multiplication of INT8 is first accumulated using INT32, and then dequantized using FP32.
2. The cascading of small operators in NPU generates device references through Matmul / QuantMatmul and HCCL, with output rounding retained.
3. The candidate and device references are compared with CPU references, and then the errors between the two sets are compared. All outputs of all ranks must pass this comparison.

QuantAllReduce / QuantReduceScatter do not have matrix multiplication: Each rank is first calculated based on the scale of H elements per 128
Perform inverse quantization of FP32, then sum up and convert the output type. Scales of different ranks can be different; it cannot be changed to merging INT8 first.
Multiply by another scale. The output of ReduceScatter is flattened into two dimensions.

The MX FP8 path decodes one E8M0 scale per 32 elements along K, including actual scale padding and optional outputs;
AlltoAllQuantMatmul and QuantMatmulAlltoAll share a non-quantized task directory, with the call path determined by the quantization attributes of the examples.

The CPU hook is missing, Gloo is unavailable, or the reference is invalid, which will not degrade to a two-sided comparison.
The input snapshot, reference calculation, and accuracy comparison of CPU are not counted towards the candidate performance time.

### Quantization reduction communication resources

QuantAllReduce and QuantReduceScatter use a dedicated candidate HCCL domain, which does not perform ordinary set communication.
Synchronize with the timing barrier or profiler. By default, the HCCL domain is used for cascading and synchronization, while the Gloo domain is used for reference in CPU.
The candidate should use the passed-in `hcomm_info` Establish the corresponding context, and pass the actual communication buffer size to the kernel.
Do not ignore this parameter in the wrapper, and do not use the default communication group instead.

The current API can be referenced from `ops-transformer/mc2/common/torch_extension/comm_context.py` of
`CommContextManager(hcomm_info, world_size, backend={"Ascend950": "channel"}, opName=...,
customCclBufferSize =...). The conservative buffer capacity is
`2 * (world_size * (align32(x_bytes) + align32(scales_bytes)) + 1048576)` bytes.
where `x_bytes=T*H`,`scales_bytes=T*(H/128)*4`The context and window remain valid during repeated calls.
Synchronize before any changes or releases in capacity.

## Accuracy standards

Let C be the error of the candidate pair with CPU, and B be the error of the cascaded pair with CPU. The original scaling rule is retained:

| Metrics | Pass condition |
| --- | --- |
| diff_big_max | C ≤ 10 × B |
| diff_big_avg / diff_big_sum / diff_rmse | C ≤ 2 × B |
| err_small_num | When the total number of smaller values is ≥ 100000, C ≤ 2 × B |

To prevent B= 0 from degenerating to a requirement of identical bits, a limited element tolerance branch is added:
`abs(candidate - golden) <= atol + rtol * abs(golden)`.
For FP16 / BF16 / FP32, `rtol` respectively. `2^-10`,`2^-7`,`2^-23`,
`atol` respectively. `1e-5`,`1e-5`,`1e-9`The original scaling rule or a satisfied limit on all elements is sufficient.
However, the gates for structure, non-limit values, and the number of minor errors remain valid, and the error count is not relaxed with epsilon.

The effective comparison dtype determines the tolerance: AlltoAllMatmul / MatmulAlltoAll is explicitly compared according to FP32.
FP8 gathered auxiliary outputs which were also compared with FP32. The tolerance difference of FP8 cannot be applied here.
The lower value boundaries remain as FP16 / BF16. `1e-3` and FP32. `1e-6`Large values are counted as ≥, and small values as <.
For incorrect lower value masks, the behavior of including the boundary is retained.

In cascade references, independent quality checks are first performed regardless of the candidate. When no task-level CPU phased rounding reference is provided,
the fixed precision standards of the repository are used according to the actual output dtype for comparison with CPU and FP32 references; FP8 auxiliary outputs are checked according to FP32.
When two low-precision MC2 and GEMM provide an independent CPU phased rounding reference H, the reference health check uses
the same MC2 indicators as third-party comparisons, requiring that the error between NPU cascade B and the mathematical FP32 reference G
does not exceed the corresponding multiple of H relative to G; at the same time, it requires that the normalized RMSE for H relative to G and B relative to H
does not exceed the relative tolerance of the output dtype, to prevent systematic errors in CPU phased implementation or NPU cascade.
Do not use the mean constraint of point-to-point relative errors for H: signed reductions near zero will result in normal cancellation.
This constraint may reintroduce reference misjudgments. The semantics of phased hooks still need to be confirmed through independent unit tests and real-machine regression;
Global RMSE checks cannot alone prove the correctness of the reference values at each position.
Structures and shapes that are inconsistent, as well as non-finite values in mathematical CPU and FP32 references G, are always rejected.
The positions and signs of outliers in CPU phased reference H and NPU cascade B must respectively meet the range contract of the output dtype:
Allows for expected low-precision overflows of Inf, but still rejects NaN, unexpected or missing Inf, and position or symbol errors.
When there is expected overflow, only the joint finite position of G/H/B is used to calculate the health check error, to avoid dilution of finite errors by Inf−Inf and overflow values;
The health check does not read candidate outputs, does not accept custom thresholds, and does not change the scoring ratio for B/G.
This phased strategy prevents misjudgments of small values or absolute counts at the million level with signed GEMM due to general point-by-point small value/absolute count issues.
Normal rounding differences; report the errors, upper limits of ratio, and failed indicators for H/B respectively.
When the H output of FP32 has the same digits as G, B within the normal element tolerance will not be rejected solely because of the same direction of error.
If the tolerance is exceeded and additional FP32 reference accuracy is required, continue checking the bias ratio; normalize RMSE, maximum error,
The original gatekeeping for non-finite values and small value error counts remains valid. This limit is only used for reference health checks, without expanding candidate comparisons.
Reference failure is recorded as `reference_invalid`This score is not available and returns a non-zero value, not considered a candidate compilation/run failure.
Normal FP16 / BF16 output rounding should not be misjudged as a reference failure.

Two non-quantified MatmulAllReduce, AlltoAllMatmul, MatmulAlltoAll, MatmulReduceScatterV2
Pass within the task `mc2_cpu_references` Return the mathematical FP32 G and independent CPU phased rounding H.
H is rounded according to the actual matmul, bias, reduction, or communication boundaries of each operator; the pure transfer of AlltoAll
does not introduce numerical rounding. H does not read candidate or device cascaded outputs, nor participates in the calculation of candidate error ratios.
Only reference health checks use H, with the report marking `reference_check.reference=cpu_staged_cascade`.
The third-party error, ratio, and scoring for candidate and device cascaded outputs still based on the original mathematical FP32 golden, without replacing it with the rounded result.
This hook does not participate in performance timing; tasks without H and other card numbers retain the original fixed precision reference self-checking method.

For two quantified MatmulAllReduce, the INT8 → FP16 / BF16 path also provides H: INT32 GEMM and bias
After that, perform inverse quantization according to channel and token in FP32, and convert to the output dtype. Optionally, convert again after addition in x3.
After converting two cards using SUM, further conversion is required. The calculation order of the original token→channel, FP32, x3, and FP32, SUM is retained.
This fixes the issue where the missing quantization branch H leads to incorrect rounding during the normal phase, without expanding the candidate accuracy range.
The dual-card model cannot be directly extended to multi-card reduction trees; the number of unmodeled cards or dtype continue to be checked as before.

The number of outputs, shape, dtype, None contract, and NaN /±Inf mask must match; non-finite error indicators are rejected.
Reports should retain candidate_metrics, cascade_metrics by rank, original scaling limits, failure indicators, and basis for passing tolerances.

## Selection and execution

Filtering according to actual hardware before execution `supported_devices` Mismatched cases are not included in the total number of cases and the denominator for scoring;
Defensive checks are still performed during runtime. Offline directory browsing does not filter according to assumed hardware.`platform` This is explanatory text and cannot replace
`supported_devices`The shared directory should still select the ID interval as shown in the table above to distinguish between historical, non-quantized, and quantized evaluations.

Execute in the root directory of cann-bench on Linux, for example, A5 non-quantized MatmulAllReduce:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
export NPU_ARCH=ascend950
OPS_TRANSFORMER="$(cd ../ops-transformer && pwd)"

./scripts/run_evaluation.sh \
  --source-dir "$OPS_TRANSFORMER" \
  --source-build-args "--pkg --soc=ascend950 --vendor_name=custom_mainline_matmul_all_reduce --ops=matmul_all_reduce -j16" \
  --task-dir bench_lab/kernel_bench/level4/matmul_all_reduce \
  --operator MatmulAllReduce --case-id-range 41-60 \
  --processes-per-card 1 --timeout-per-process 3600 --build-timeout 7200 \
  --reports-dir reports/a5/mainline/matmul_all_reduce
```

The source directory must support the cann-bench build and loading workflow. The script builds and installs the artifacts and loads the custom vendor
environment. Expose the candidate implementation as `cann_bench.<function>` or `torch.ops.cann_bench.<function>`.
Do not select a single card with `--device-id`. MC2 needs exclusive access to the entire set of cards visible to the parent process. Use a separate report directory for each operator and subset.

The default runtime timeout is 300 seconds, and the default build timeout is 600 seconds. The shell and Python entry points support build timeouts.
Precedence is `--build-timeout` > `CANN_BENCH_BUILD_TIMEOUT_SEC` > the default; only positive integers are accepted.
When specified, `--source-build-args` forwards arguments to `build.sh` in the submission directory.

To isolate parallel tasks in an external scheduler, set `MC2_OPP_INSTALL_ROOT` to the absolute installation directory for this task.
It changes only the installation target of the candidate `.run` package; it does not replace the system `ASCEND_OPP_PATH` used for compilation.
Also isolate the source build directory, Python environment, and report directory. The framework includes no built-in list of model candidates or branches.
`BENCH_DEVICE_VISIBILITY` records the original set of physical cards assigned to the task. The set is restored before the MC2 subprocess starts,
preventing tasks from sharing a group of cards by mistake after initialization maps physical card numbers to logical ones.
The number of visible cards must be at least the case's `world_size`. Extra visible cards do not increase the case's rank count.

During phased evaluation,`--no-perf` only accuracy is verified. When performance is enabled, if accuracy is passed but performance is not completed, the accuracy result will be retained and a non-zero value will be returned;
The reason for incomplete performance must be clearly indicated in the report. The exit code indicates whether the requested process is completed, not only whether accuracy is passed.

## Performance baseline and verification

The fixed baseline for this batch of MC2 and A5 is distinguished by platform:

| Platform | Fixed baseline for A5 | Source and purpose |
| --- | ---: | --- |
| 950DT | 300 items | Measured values of the ops-transformer main line in the Ascend950DT_9582 and two-card environment |
| 950PR | 180 items | Measured value of 950PR; all measured values are retained |

Values of 950DT `_metadata.baseline_source` Record reports, equipment, and known collection information. For historical reports that are missing,
Source code submission numbers, warmup, repeat, and aggregation are kept, `null`and are not filled in with the current default values;
The original report was not released with the code, and the existing information is not sufficient to accurately reproduce historical collections.
Values of 950PR `_metadata.mc2_baseline_source.kind=measured` Record the measured sources separately,
the scope of test cases for each subset of 9, and the numerical fingerprints; existing non-MC2 measured entries in the same file are retained from their original sources.
No original report for PR that can be checked item by item is provided this time; device submodels, historical number of cards, implementation, and CANN version,
Unknown information such as dates and sampling parameters is retained. `null`Non-MC2 data or the default configuration of the current runner is not adopted.
There are no read-only check declarations, case coverage, or data integrity statements for NPU. Therefore, no re-collection or authentication is performed to verify the authenticity of the measurements.

The time consumption of the current MC2 runner is calculated as repeat batch wall time / repeat, and the maximum value for each rank is taken, including scheduling and synchronization.
This is not the median Task Duration of a single kernel by the profiler. This explanation does not fill in the missing sampling configurations from historical reports.
`T_HW` It is maintained separately from the fixed performance baseline. For the theoretical model and actual measurement source fields, see
[Model descriptions for MC2 and A5.](../hap_thw_model/mc2_a5_en.md).

Each case reported in the new report has passed `baseline_source` It is recorded separately `baseline_perf_us` and `t_hw_us`
The request platform, actual source platform, metadata file, and `fallback_used`The source of these two values may be different.
Follow the default platform rollback and scoring rules of the framework. Cross-platform values will be marked as "Cross-platform reuse" in Markdown/HTML, and will not restore individual case-specific terminal prompts. The source file does not equal the measured statement, and the measured statement remains as described.
"Cross-platform reuse" means that terminal prompts for each case will not be restored. The source document does not equal the actual measurement statement, and the actual measurement statement still remains
the corresponding metadata. When MC2 is used in the absence of a fixed baseline, the reference path timing is marked as
`source=runtime_reference`The sampling criteria can be found in the same case `accuracy.metadata.measurement`.
When the source is not recorded in the old report, a statement is created; missing values are still retained with the original framework's scoring mechanism.

```bash
python -m pytest tests/ut -q
# Self-check theory T_HW and source fingerprint, without modifying metadata.
python docs/hap_thw_model/compute_mc2_a5.py
# Read-only self-check 180 with 950PR actual measurement statements, case coverage, and numerical fingerprints.
python docs/hap_thw_model/compute_mc2_pr_baselines.py
```

`compute_mc2_pr_baselines.py` No longer supported `--write`PR actual values will not be generated from DT or the theoretical model.
`compute_mc2_a5.py --write` Only theoretical `t_hw_us` and model information are updated, while the actual measurement baseline remains unchanged.
Static checks and CPU UT do not replace compilation, HCCL, accuracy, and performance regression in the A5 environment.
