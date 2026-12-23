# MC2 A5 T_HW and Performance Scoring

`compute_mc2_a5.py` generates positive `t_hw_us` values for all level4 MC2 cases explicitly marked for A5. It preserves other operators in the original metadata. Counting non-quantized and quantized subsets separately, it covers 15 evaluation subsets, 12 directories, and 300 A5 cases (180 for 950PR and 300 for 950DT):

| Operator | A5 Case IDs | Count | Accuracy Mode |
| --- | --- | --- | --- |
| matmul_all_reduce | 21–60 | 40 | 21–40 INT8; 41–60 non-quantized three-way comparison. |
| all_gather_matmul | 21–40 | 20 | Non-quantized three-way comparison. |
| all_gather_matmul_v2 | 21–40 | 20 | FP8 three-way comparison. |
| allto_all_matmul | 1–40 | 40 | 1–20 non-quantized; 21–40 MX FP8 three-way comparison. |
| matmul_allto_all | 1–40 | 40 | 1–20 non-quantized; 21–40 MX FP8 three-way comparison. |
| matmul_reduce_scatter_v2 | 21–40 | 20 | FP16/BF16 three-way comparison. |
| grouped_mat_mul_allto_allv | 21–40 | 20 | 950DT, FP16/BF16 three-way comparison. |
| allto_allv_grouped_mat_mul | 1–20 | 20 | 950DT, FP16/BF16 three-way comparison. |
| quant_all_reduce | 1–20 | 20 | 950DT, INT8/FP32 scale three-way comparison. |
| quant_reduce_scatter | 1–20 | 20 | 950DT, INT8/FP32 scale three-way comparison. |
| quant_grouped_mat_mul_allto_allv | 1–20 | 20 | 950DT, MX FP8 three-way comparison. |
| allto_allv_quant_grouped_mat_mul | 1–20 | 20 | 950DT, MX FP8 three-way comparison. |

## Hardware Data Sources and Applicability

Source: Huawei Technologies Co., Ltd., *Ascend 950 NPU Architecture White Paper* (2026),
Chapter 3, Table 3-1 (PDF pages 13–14), and interconnect description (PDF pages 11–13).
See the [Ascend documentation center](https://www.hiascend.com/en-sg/document).
Use the standalone Cube peaks from the white paper, not the combined Cube and Vector throughput, as the GEMM peaks.

The public A5 subset in `hap_platform_constants.public.json` is the only source of values in the code.
`hap_lib.py` loads it and computes the Cube, HBM read, and communication components. The MC2 script counts operator resources.
If a full external configuration for the same family conflicts with the public constants, the loader reports an error instead of silently switching specifications.
Other constants needed by the full L2/Vector model must come from an external source. They cannot be inferred from this table.

| Metadata Platform | FP16/BF16 Cube TFLOPS | INT8/FP8 Cube TOPS/TFLOPS | HBM TB/s | Peak Interconnect TB/s |
| --- | ---: | ---: | ---: | ---: |
| 950pr | 432 | 865 | 1.6 | 2 |
| 950dt | 486 | 973 | 4 | 2 |

The generic 950PR/950DT configurations use each family's highest public specifications. Their theoretical lower bounds are therefore optimistic for reduced-capability SKUs.
All 950DT submodels use `950dt.json` and compute T_HW and HAP using the generic family specification.
The project no longer maintains submodel-specific theoretical values. This does not imply identical specifications or measured performance across submodels.
The generic peak yields a more optimistic lower bound for lower-throughput SKUs.
PR and DT do not share HBM constants, and neither maps to A2.

The 2 TB/s figure is the chip's aggregate interconnect peak, not actual unidirectional link bandwidth between two devices.
The model uses it as an optimistic bandwidth upper bound for bytes sent to remote ranks. It does not account for protocol overhead, topology bottlenecks, retransmissions, startup latency, or contention between sends and receives. It yields an auditable theoretical resource lower bound, **not a measured performance baseline**.

## Formulas and Counting

Use the HAP conventions of perfect resource overlap, unique input bytes, and a 1-microsecond floor:

```text
T_HW = max(1 us, Cube_ops / Cube_peak,
           local_input_bytes / HBM_peak,
           remote_send_bytes / link_peak)
Cube_ops = 2 * GEMM_M * GEMM_N * GEMM_K
```

Convert each quotient to microseconds. Truncate the result to 6 decimal places so rounding does not raise the lower bound.
Only Cube, HBM read, and communication components supported by public specifications are included. The model does not invent missing L2 write bandwidth or Vector/cast constants.
Omitting those components makes the lower bound less tight. It does not mean those operations take no time.
HBM follows the existing HAP cold-input convention. Interpret warm-cache measurements below that modeled component in the context of how they were measured.

M is the product of the leading dimensions of x1, and K is the last dimension of x1. Determine N from the x2 transpose flag.
All resource counts are per rank. Do not multiply the single-device throughput denominator by world_size.

| Operator | GEMM Shape per Rank (M,N,K) | Bytes Sent to Remote Ranks per Rank with Two Devices |
| --- | --- | --- |
| MatmulAllReduce | M,N,K | M\*N\*output_element_bytes |
| AllGatherMatmul | 2M,N,K | local_x1_bytes |
| AllGatherMatmulV2 | 2M,N,K | local_x1_bytes |
| AlltoAllMatmul | M/2,N,2K | local_x1_bytes/2 |
| AlltoAllQuantMatmul (MX FP8) | M/2,N,2K | (local_x1_bytes + local_x1_scale_bytes)/2 |
| MatmulAlltoAll | M,N,K | M\*N\*output_element_bytes/2 |
| QuantMatmulAlltoAll (MX FP8) | M,N,K | M\*N\*output_element_bytes/2 |
| MatmulReduceScatterV2 | M,N,K | M\*N\*output_element_bytes/2 |
| AlltoAllvGroupedMatMul | Rows received per expert,N,K; optional shared GEMM | Remote token rows\*K\*element_bytes |
| GroupedMatMulAlltoAllv | Local rows per expert,N,K; optional shared GEMM | Remote token rows\*N\*element_bytes |
| QuantAllReduce | No Cube matmul | local_x_bytes + local_scale_bytes |
| QuantReduceScatter | No Cube matmul | (local_x_bytes + local_scale_bytes)/2 |
| QuantGroupedMatMulAlltoAllv | Local rows per expert,N,K; optional shared GEMM, FP8 Cube | Remote token rows\*N\*output_element_bytes |
| AlltoAllvQuantGroupedMatMul | Rows received per expert,N,K; optional shared GEMM, FP8 Cube | Remote token rows\*(K+2\*ceil(K/64)) |

Include quantization scales, bias, x3, and other non-empty inputs in this rank's unique bytes read.
GMM cases specify the row count for every communication edge as C[source][destination][expert].
Remote byte counts exclude data that a rank sends to itself. Model the maximum resource demand across ranks
instead of assuming a nonuniform distribution always sends half the tokens. Keep the total row count across all ranks consistent for each case.
For GMM, count gmm_x, weights of experts that have tokens, and non-empty shared matrices.
Do not count host machine counts lists as device input bytes, or weights of empty experts as required reads.
Add the FLOPs of shared matmuls to the FLOPs of grouped expert matmuls. As with other unknown Vector components, the model omits permutation and scheduling overhead.
QuantAllReduce / QuantReduceScatter transmit INT8 x and FP32 group scales,
not the FP32 tensors already dequantized in the cascaded reference. With two devices, QAR sends one complete local input,
and QRS sends the remote half. Their Cube component is zero. The public model omits unknown Vector components such as dequantization, reduction, and output conversion. These operations still take time.
For MX GMM, count FP8 inputs and weights as 1 byte each and E8M0 scales as 1 byte each. Exclude weights and weight scales of empty experts from required reads.
QuantGroupedMatMulAlltoAllv sends FP16/BF16 outputs at 2 bytes each.
AlltoAllvQuantGroupedMatMul sends FP8 inputs and E8M0 scales. For the K tail, use the actual padded scale shape.
Shared matmuls also use the FP8 Cube peak.

The current model strictly requires world_size=2. To change a case's device count or add an operator, extend the resource model and regenerate the values.

The current A5 cases for GroupedMatMulAlltoAllv and QuantGroupedMatMulAlltoAllv cover small-scale functionality and accuracy.
All their theoretical runtimes reach the 1μs floor, so they cannot distinguish resource utilization at deployment scale. Two-device results do not represent scaling performance on more devices.

## Relationship to Measurements and Scoring

The MC2 runner uses the same wall-clock measurement for fused candidates and cascaded NPU baselines.
It takes the maximum runtime across ranks separately for each. These values represent distributed end-to-end runtime (including Python dispatch and synchronization),
not a profiler's single-kernel Task Duration. The project archives rank0 profiler data separately.

Recomputation creates entries only for the platforms declared in a case's `supported_devices`. It does not infer applicability for other chips.

The MC2 runner prefers a positive `baseline_perf_us` in the metadata. If it is missing, the runner uses the cascaded NPU runtime measured in that run.
The final report retains that value alongside `t_hw_us`. The theoretical lower bound and the reference runtime are maintained separately.

The fixed `baseline_perf_us` values in this batch are measurements from the corresponding platform. They are maintained separately from theoretical `t_hw_us`:

- **950DT: 300 measurements.** They come from historical ops-transformer mainline reports for a two-device Ascend950DT_9582 environment.
  260 come from JSON `operators[].cases[].elapsed_us`, and 40 come from a Markdown runtime column. The import does not use the reports' `baseline_perf_us` as new measurements.
  The report provider confirmed the device submodel and count for the Markdown report. Runtimes retain the original two decimal places.
- **950PR: 180 measurements.** They cover 9 A5 subsets that support both 950PR and 950DT.
  The six DT-only subsets have no PR values. This revision corrects earlier mislabeling as a derived proxy while preserving all existing `baseline_perf_us` and `t_hw_us` values.
  950PR baselines do not come from DT runtimes, bandwidth ratios, or resource-model fitting.

For 950DT, `_metadata.baseline_source` records the device, report date, extraction method, and relative paths to the external reports.
The JSON report records CANN 9.2.0. The Markdown report does not record a CANN version.
Fields absent from the historical reports (`source_revision`, `warmup`, `repeat`, and `aggregation`) stay `null`.
Do not populate them from the current runner configuration. The report date does not establish when sampling started or ended.
The original reports do not ship with the code. Their provenance identifies the source of the delivered values, but it is insufficient for exact replay.

For 950PR, `_metadata.mc2_baseline_source.kind=measured` records the measurement claim separately.
`provenance_evidence` documents that claim, while `case_ids`, `case_sha256`, and
`baseline_sha256` record the applicable cases and integrity of the delivered values. No original report was provided for checking individual values.
The device submodel, historical device count, implementation and CANN versions, sampling date, method, warmup, repeat,
aggregation, and report path remain `null`. A case setting of `world_size=2` does not establish historical sampling conditions.
In the same file, `_metadata.baseline_source` and `generated_at` describe only existing non-MC2 measurements.
Their warmup, trials, and aggregation conventions do not apply to these 180 MC2 measurements.
Checking the provenance claim and data fingerprints does not verify the original reports, remeasure runtime, or reproduce the run exactly.

On both platforms, `_metadata.mc2_hap` records the theoretical model, public hardware constants, case fingerprints, and counts.
`T_HW` remains a theoretical resource lower bound. Do not use it as a measured runtime or to generate, overwrite, or adjust fixed baselines through rounding.
Run the following commands from the repository root to check theoretical model and measurement data integrity separately without an NPU:

```bash
# Recompute theoretical T_HW and its model fingerprint without changing metadata.
python docs/hap_thw_model/compute_mc2_a5.py
# Check 950PR measurement claims, coverage, and fingerprints without modifying values, recomputing them, or authenticating their source.
python docs/hap_thw_model/compute_mc2_pr_baselines.py
```

`compute_mc2_pr_baselines.py` keeps its historical name for existing check commands. It no longer fits proxies, generates baselines, or accepts `--write`, and it does not read 950DT measurements.
For baseline changes, update provenance, values, and fingerprints based on actual 950PR measurement records.
Do not use the resource model to repair a failed check automatically. When an update to the theoretical model is confirmed, explicitly regenerate the theoretical data:

```bash
python docs/hap_thw_model/compute_mc2_a5.py --write
```

This command updates only A5 theoretical `t_hw_us` and `mc2_hap`. It does not rewrite measured `baseline_perf_us` for either platform.

A passing accuracy check does not imply that performance collection completed. The final Markdown report marks affected cases as
"accuracy / performance incomplete", and `perf_recheck` in JSON retains the failure reason.
The corrected per-case timeout covers both execution and exit cleanup, with an additional cleanup budget in the outer layer.
At rank initialization, A5 defaults to `HCCL_NPU_SOCKET_PORT_RANGE=auto` unless you set it explicitly. A2 does not set it automatically.
For this value and its applicability to Ascend 950PR/950DT, see the [official HCCL environment variable documentation](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910beta3/API/hcclug/docs/zh/user_guide/hccl_env/HCCL_NPU_SOCKET_PORT_RANGE.md).
