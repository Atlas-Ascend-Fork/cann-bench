# StanfordBench Example

StanfordBench (KernelBench) format AI operator example set, demonstrating how to write operators using Triton-Ascend and integrate them into the CANN Bench evaluation.

## Directory Structure

```text
stanfordbench_example/
├── ReLU/                # ReLU operator example (Triton implementation)
│   ├── ai_op.py         # AI operator implementation (defining ModelNew)
│   └── README.md        # Operator-level description (API requirements, detailed evaluation process)
└── README.md            # This document
```

Each operator has a sub-directory, with the sub-directory name being the operator name; new operators should be added using the same structure `*<Operator Name>/ai_op.py*` to use them.

## Prerequisites

1. Install the necessary cann-bench dependencies:

```bash
pip install -r requirements.txt
```

2. Install Triton-Ascend (the example operator is written using Triton, and the wheel is provided by a dedicated source):

```bash
pip install -r requirements-triton.txt
```

3. Download the StanfordBench task dataset (the evaluation golden source):

```bash
bash bench_lab/stanford_bench/download.sh
```

4. The Ascend NPU environment has been configured (torch_npu is available,`source` CANN environment variables).

## Run the evaluation

`--source-dir` Refer to**Operator sub-directory**(Contains) `ai_op.py` Directory), not the root directory of this example:

```bash
# Single-card evaluation for ReLU operator
./scripts/run_evaluation.sh \
  --bench-name stanford \
  --task-dir bench_lab/stanford_bench/KernelBench/KernelBench \
  --operator ReLU \
  --source-dir examples/stanfordbench_example/ReLU \
  --device-id 0

# Multi-card parallel evaluation
./scripts/run_evaluation.sh \
  --bench-name stanford \
  --task-dir bench_lab/stanford_bench/KernelBench/KernelBench \
  --operator ReLU \
  --source-dir examples/stanfordbench_example/ReLU
```

## Requirements for the ai_op.py API

- Definitions `ModelNew` Classes (inheritance) `torch.nn.Module`), which `__init__` and `forward` Signatures must match those of the corresponding StanfordBench tasks `Model` Consistency;
- Operators execute on NPU (Triton-Ascend or torch_npu);
- The file name must be fixed as `ai_op.py`, otherwise the evaluation framework cannot detect it.

See details in `ReLU/README.md`.

## Expected output

When the evaluation is successful, the following is output:

```text
[Process 0] [1/1] level1/19_ReLU_1: ✅ (3.08μs) MARE=0.000000, max_diff=0.000000

============================================================
*Summary of evaluation results*
============================================================
*Number of evaluation operators: 1*
*Total number of test cases: 1*
*Number of successful cases: 1*
*Number of failed cases: 0*
*Pass rate: 100.00%*
*Average acceleration ratio: 2.50x*
============================================================
```

Generate `reports/eval_*.json`,`reports/eval_*.md` Report and `reports/prof_data/` Profiler data simultaneously.
