# StanfordBench

StanfordBench (original KernelBench) is an operator evaluation benchmark dataset published by Scaling Intelligence.

## Download

```bash
bash bench_lab/stanford_bench/download.sh
```

Data will be downloaded to `bench_lab/stanford_bench/KernelBench/` Table of Contents.

> Table of Contents Name `KernelBench` Original name for the GitHub repository, used in evaluation `--bench-name stanford`.

## Data Source

- Repository: https://github.com/ScalingIntelligence/KernelBench
- Locked Commit: `21fbe5a642898cd60b8f60c7aefb43d475e11f33`

## Used in Evaluation

```bash
# Automatically downloaded and evaluated using run_evaluation.sh
bash scripts/run_evaluation.sh --bench-name stanford

# Or manually downloaded to specified path
bash scripts/run_evaluation.sh --bench-name stanford --task-dir bench_lab/stanford_bench/KernelBench/KernelBench
```
