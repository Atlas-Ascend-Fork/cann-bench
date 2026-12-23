# cv_agent_matmul_bench

Benchmarking for matrix operation operators, covering variants such as matrix multiplication, grouped matrix multiplication, quantized matrix multiplication, and fused matrix multiplication. All operator cases comply with the standards. `docs/guide/contributing.md` Contribution guidelines.

Each operator sub-directory contains standard 5 files:

- `proto.yaml` — Operator prototype definition (schema, input/output, attributes)
- `golden.py` — Reference implementation of PyTorch (only dependent on torch)
- `desc.md` — Operator API documentation (including standard Golden code)
- `cases.yaml` — Test case definition (machine-readable)
- `cases.csv` — Test case definition (consistent with cases.yaml content for manual review)

| Operator | Case Count | Key Files |
|---|---:|---|
| `flat_quant_pertoken_int4` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `fused_quant_mat_mul_gelu` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `grouped_matmul_a8w8o16_pertoken_cv` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `grouped_matmul_finalize_routing_a8w8_pertoken_v1.2` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `grouped_matmul_swiglu_quant_a8w8_tiling0` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `quant_batch_matmul_inplace_add_mx_dynamic` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `quant_batch_matmul_v3_basic_epilogue` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `quant_batch_matmul_v4_gb_dynamic_pergroup` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `quant_grouped_matmul_dequant_dynamic_pertoken` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `quant_grouped_matmul_inplace_add_tc_perchannel` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `quant_matmul_reduce_sum_weight_nz` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `rotate_quant` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `sparse4to2quant_matmul_dequant_weight_nz` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `transpose_quant_batch_mat_mul_kc_debug` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
| `weight_quant_batch_matmul_v2_antiquant` | 20 | `proto.yaml`, `desc.md`, `golden.py`, `cases.yaml`, `cases.csv` |
