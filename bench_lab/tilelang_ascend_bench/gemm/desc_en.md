# Evaluation of TileLang Gemm Basic Edition

## 1. Task scope

This task is a performance evaluation benchmark for the TileLang Gemm Basic Edition operator

Coverage range:

- `case_id`: 1-20
- Input dtype: float16, bfloat16
- Input rank: 2D
- Output shape: [M, N]

## 2. Operator Definition

API:

```python
cann_bench.gemm(Tensor A, Tensor B) -> Tensor C
```

Mathematical semantics:

```text
C[i, j] = Σ_k A[i, k] * B[k, j]
```

Parameters:

| Parameter | Type | Description |
|------|------|------|
| A | Tensor | Left matrix [M, K], float16, or bfloat16 |
| B | Tensor | Right matrix [K, N], float16, or bfloat16 |

## 3. Implementation instructions

Based on TileLang Expert&Developr hybrid mode:
- Block parameters: block_M = 128, block_N = 256, K_L1 = 64
- Calculation instructions:`T.gemm_v0`
- Synchronization method:`pass_configs` Enable auto_sync

## 4. Accuracy Requirements

and `torch.matmul` Reference implementation comparison, rtol= 1e-2, atol= 1e-2.

## 5. Golden code

```python
import torch

def gemm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return torch.matmul(A, B)
```
