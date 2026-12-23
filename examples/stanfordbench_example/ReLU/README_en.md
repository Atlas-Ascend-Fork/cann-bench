# Examples of StanfordBench AI operator testing

This directory contains AI operator examples in StanfordBench format, demonstrating how to write operators using Triton and perform evaluations.

## Directory Structure

```text
examples/stanfordbench_example/
├── ReLU/
│   ├── ai_op.py        # Implementation of AI operator (Triton)
│   └── README.md       # This document
└── ...                  # Other operator examples
```

## Testing Methods

```bash
# Single Card Testing
./scripts/run_evaluation.sh --bench-name stanford --task-dir bench_lab/stanford_bench/KernelBench/KernelBench --operator ReLU --device-id 0 --source-dir examples/stanfordbench_example/ReLU

# Multi-GPU Parallel Testing
./scripts/run_evaluation.sh --bench-name stanford --task-dir bench_lab/stanford_bench/KernelBench/KernelBench --operator ReLU --source-dir examples/stanfordbench_example/ReLU
```

## Requirements for AI Operator File

AI Operator File (`ai_op.py`) The following requirements must be met:

1. **Include `ModelNew` Classes**: Inherit `torch.nn.Module`, Implement `forward` Method
2. **Must Match StanfordBench API**: The input and output of forward must match the signature of StanfordBench golden
3. **Support NPU**: Implement using Triton or torch_npu, ensuring it can be executed on NPU

## Evaluation process.

```text
┌─────────────────────────────────────────────────────────────┐
│  *1. Load StanfordBench Golden (bench_lab / stanford_bench / KernelBench) │*
│     *- get_inputs(): Generate test inputs │*
│     *- Model.forward(): Reference implementation for PyTorch │*
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  *2. Execute Golden (NPU) │*
│     *- Input tensors → NPU │*
│     - Golden.forward() → golden_output                       │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  *3. Execute AI operator (NPU) │*
│     *- Load ai_op.py │*
│     - AI Model.forward() → ai_output                         │
│     *- Profiler collects performance data │*
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  *4. Accuracy Comparison │*
│     - ai_output vs golden_output                            │
│     *- atol/rtol= 0.01 (default for StanfordBench) │*
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  *5. Performance Comparison │*
│     *- AI operator execution time │*
│     *- Golden execution time │*
│     *- Acceleration ratio = Golden time / AI time │*
└─────────────────────────────────────────────────────────────┘
```

## Output Results

After evaluation, the following will be generated:

- `reports/eval_*.json`: Detailed report in JSON format
- `reports/eval_*.md`: Markdown Format Report
- `reports/prof_data/`: Profiler performance data

## Example output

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
