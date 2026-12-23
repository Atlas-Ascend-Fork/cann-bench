# Description of Sigmoid PyPTO Selected-Case API

## 1. Task scope

This task is a dedicated Sigmoid selected-case benchmark for PyPTO, with the path being `bench_lab/pypto_cann_bench/level1/sigmoid`It only requires covering the current directory. `cases.yaml` / `cases.csv` The test set listed in the middle.

Coverage range:

- `case_id`: 8, 15
- Input dtype: float32
- Input rank: 2D
- Output shape: same as input `x` same
- Output dtype: float32

## 2. Operator Definition

API:

```python
cann_bench.sigmoid(Tensor x) -> Tensor y
```

Mathematical semantics:

```text
y = 1 / (1 + e^(-x))
```

Parameters:

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | float32 2D input tensor |

## 3. Selected Cases

| case_id | shape | dtype | attrs | value_range |
|---------|-------|-------|-------|-------------|
| 8 | [1537, 769] | float32 | `{}` | [-5, 10] |
| 15 | [512, 2049] | float32 | `{}` | [-0.5, 0.5] |

## 4. Accuracy Requirements

Uses the default accuracy criteria from cann-bench/kernel_eval for float32 selected cases. Implementation should return the exponential results element by element according to `golden.py` The computational semantics return Sigmoid results for each element.

## 5. Golden code

```python
import torch

def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)
```
