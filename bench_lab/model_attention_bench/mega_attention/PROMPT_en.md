# MegaAttentionDsl development task

Basis [task/desc.md](task/desc_en.md) and [task/proto.yaml](task/proto.yaml) Implement from scratch `mega_attention_dsl`Receives all input and computation attributes by name, returning seven tensors. The entire computation and Window operations must be completed within a single device kernel. Request boundaries, indices, page tables, and write slots are read from the input during this runtime.

Public use cases include 15 requests with 95 rows, 17 requests with 97 or 95 rows, as well as zero history scenarios with single request rows and 3 requests with 37 rows. `cu_seqlens_q` Determine the request boundaries, and retrieve the historical length of each request, page table width, and number of cache pages from the actual input. Both Window and CMP use FP8, with each line containing 544 bytes.

The task package uses four types of files: `tasks/level5` Four types of files:

- `desc.md`: Calculation definitions, APIs, valid input domains, and acceptance constraints.
- `proto.yaml`Input, output, attributes, and schema.
- `cases.yaml` / `cases.csv`:Fourteen public use cases, with consistent content.
- `golden.py`: CPU refers to the generation of input based on reference and coupling.

`history` and `variant` Used only to generate use cases, not as candidate API attributes. Public Golden can be used for understanding and self-checking. For correctness checking of independent devices, see [evaluator/README.md](evaluator/README.md).The topic package is in `bench_lab`The registration of the formal test set and the scoring of hardware performance have not been integrated yet.

Deliver reconstructable source code, build and run commands, as well as evidence of correctness, single kernel, dynamic input, and performance verification. Record device and software versions, comparison baseline, and timing methods; unverified items are clearly marked, and CPU self-checking does not replace NPU acceptance.
