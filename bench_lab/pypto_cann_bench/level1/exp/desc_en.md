# Description of Exp PyPTO Selected-Case API

## 1. Task scope

This task is a dedicated Exp selected-case benchmark for PyPTO, with the path being `bench_lab/pypto_cann_bench/level1/exp`It only requires covering the current directory. `cases.yaml` / `cases.csv` The test set listed in the middle.

Coverage range:

- `case_id`: 2, 8, 15
- Input dtype: float32
- Input rank: 2D
- Output shape: same as input `x` same
- Output dtype: float32

## 2. Operator Definition

API:

```python
cann_bench.exp(Tensor x, float base, float scale, float shift) -> Tensor y
```

Mathematical semantics:

```text
base <= 0: y = exp(scale * x + shift)
base > 0:  y = exp((scale * x + shift) * ln(base))
```

Parameters:

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | float32 2D input tensor |
| base | float | -1.0 | Base of the exponent;`base <= 0` Represents natural base `e` |
| scale | float | 1.0 | Input scale factor |
| shift | float | 0.0 | Input offset |

## 3. Selected Cases

| case_id | shape | dtype | attrs | value_range |
|---------|-------|-------|-------|-------------|
| 2 | [2048, 2048] | float32 | `{base: -1.0, scale: 1.5, shift: 0.0}` | [-2, 2] |
| 8 | [1537, 769] | float32 | `{base: 10.0, scale: 1.0, shift: 0.0}` | [-5, 10] |
| 15 | [512, 2049] | float32 | `{base: -1.0, scale: 1.0, shift: 0.5}` | [-0.5, 0.5] |

## 4. Accuracy Requirements

Uses the default accuracy criteria from cann-bench/kernel_eval for float32 selected cases. Implementation should return the exponential results element by element according to `golden.py` computational semantics.

## 5. Golden code

```python
import torch

def exp(
    x: torch.Tensor, base: float = -1.0, scale: float = 1.0, shift: float = 0.0
) -> torch.Tensor:
    temp = scale * x + shift
    if base > 0:
        temp = temp * torch.log(torch.tensor(base, dtype=x.dtype, device=x.device))
    return torch.exp(temp)
```
