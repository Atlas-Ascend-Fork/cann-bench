# FusedRMSNormPosQKVQKNorm operator

## Operator Overview

It fuses RMSNorm, position encoding addition, QKV linear projection, and Q/K normalization into a single operator, reducing the memory overhead of intermediate tensors

## Operator Definition

### Calculation process

```text
h = rmsnorm(x, gamma, eps) + pos_emb
qkv = h @ Wqkv
q, k, v = split(qkv, 3, dim=-1)
q = rmsnorm(q, gamma_q, eps)
k = rmsnorm(k, gamma_k, eps)
output = (q, k, v)
```

where `rmsnorm(x, g, eps) = x / sqrt(mean(x^2) + eps) * g`

## API Specification

```python
def fused_rmsnorm_pos_qkv_qknorm(x, gamma, pos_emb, Wqkv, gamma_q, gamma_k,
                                   num_heads=None, eps=1e-6):
    """
    Args:
        x: Tensor[B, S, D] - Enter hidden status
        gamma: Tensor[D] - First RMSNorm weight
        pos_emb: Tensor[1, S, D] - Location Encoding
        Wqkv: Tensor[D, 3*H] - QKV Projectile
        gamma_q: Tensor[H] - Q Merge weight
        gamma_k: Tensor[H] - K Unified Weight
        num_heads: Int - Head count
        eps: float - RMSNorm epsilon

    Returns:
        q: Tensor[B, S, H] - Normalized Q
        k: Tensor[B, S, H] - Normalized K
        v: Tensor[B, S, H] - V Projection
    """
```

### Supported data types

| Input/Output | dtype |
|-----------|-------|
| float16 | Supported |
| bfloat16 | Supported |

### Supported parameter ranges

- B: 1~8
- S: 64~2048
- D: 128~1024
- H = D (head_dim * num_heads)
- num_heads: 2~16

## Accuracy Requirements

| dtype | Threshold | Pass condition |
|-------|-----------|---------|
| float16 | 2^-10 ≈ 0.00098 | MERE < T and MARE < 10T |
| bfloat16 | 2^-7 ≈ 0.0078 | Same as above |

## Examples

```python
import cann_bench

x = torch.randn(1, 128, 256, dtype=torch.float16, device='npu')
gamma = torch.ones(256, dtype=torch.float16, device='npu')
pos_emb = torch.randn(1, 128, 256, dtype=torch.float16, device='npu') * 0.1
Wqkv = torch.randn(256, 768, dtype=torch.float16, device='npu') * 0.05
gamma_q = torch.ones(256, dtype=torch.float16, device='npu')
gamma_k = torch.ones(256, dtype=torch.float16, device='npu')
q, k, v = cann_bench.fused_rmsnorm_pos_qkv_qknorm(
    x, gamma, pos_emb, Wqkv, gamma_q, gamma_k, num_heads=4, eps=1e-6
)
```

## Standard Golden code

fp32 is calculated throughout the process, only returning to the original dtype at the final step

```python
import torch
from typing import Tuple

def rmsnorm(x, gamma, eps=1e-6):
    """RMS Normalization (keeps fp32, no intermediate dtype drop)."""
    rms = torch.sqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + eps)
    return x.float() / rms * gamma.float()

def fused_rmsnorm_pos_qkv_qknorm(
    x: torch.Tensor, gamma: torch.Tensor, pos_emb: torch.Tensor,
    Wqkv: torch.Tensor, gamma_q: torch.Tensor, gamma_k: torch.Tensor,
    num_heads: int = 4, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    original_dtype = x.dtype
    B, S, D = x.shape
    H = Wqkv.shape[1] // 3

    h = rmsnorm(x, gamma, eps) + pos_emb.float()
    qkv = torch.matmul(h, Wqkv.float())
    q, k, v = qkv.split(H, dim=-1)
    q = rmsnorm(q, gamma_q, eps)
    k = rmsnorm(k, gamma_k, eps)
    return q.to(original_dtype), k.to(original_dtype), v.to(original_dtype)
```
