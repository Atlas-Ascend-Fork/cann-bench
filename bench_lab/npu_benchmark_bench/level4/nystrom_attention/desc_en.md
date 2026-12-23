# NystromAttention Operator API

## 1. Operator Overview

Nyström approximate attention operator. When the sequence is long and the feature dimension is high, use the complete attention matrix `[S, S]` Too costly; choose Nyström method `m` Landmarks, approximate the complete softmax attention matrix with a low-rank matrix

**Main Use Cases**:
- Efficient attention for long-sequence Transformer
- Inference/training acceleration for low-rank approximation of the attention matrix

**Operator Characteristics**:
- Difficulty level: L4 (Attention)
- Input `q` / `k` / `v`:`[B, H, S, D]`
- Output:`[B, S, H*D]`
- `landmarks = min(S, num_landmarks)`; when `landmarks >= S` Eventually degenerates to the complete softmax attention

## 2. Operator Definition

### Formula

$$
\begin{aligned}
m &= \min(S, num\_landmarks),\quad scale = 1/\sqrt{D} \\
q_l &= \mathrm{AvgPool}_m(q),\quad k_l = \mathrm{AvgPool}_m(k) \\
K_1 &= \mathrm{softmax}(q k_l^\top \cdot scale) \\
K_2 &= \mathrm{softmax}(q_l k_l^\top \cdot scale) \\
K_3 &= \mathrm{softmax}(q_l k^\top \cdot scale) \\
y &= \begin{cases}
\mathrm{softmax}(q k^\top \cdot scale)\, v, & m \ge S \\
K_1 K_2^{+} K_3 v, & m < S
\end{cases}
\end{aligned}
$$

where `K_2^{+}` is `K_2` Pseudoinverse, approximated by 6 iterations of Newton–Schulz method (normalization by absolute sum per row/column at initialization)


## 3. API Specification

### Prototype

```python
cann_bench.nystrom_attention(Tensor q, Tensor k, Tensor v, int num_landmarks) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| q | Tensor | Required | Query tensor `[B, H, S, D]` |
| k | Tensor | Required | Key tensor `[B, H, S, D]` |
| v | Tensor | Required | Value tensor `[B, H, S, D]` |
| num_landmarks | int | Required | Number of landmarks, actual usage `min(S, num_landmarks)` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[B, S, H*D]` | Same as input | Attention output |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

> Must be consistent with `proto.yaml` The dtype list of inputs/outputs

### Constraints

- `q`,`k`,`v` Same shape, all are `[B, H, S, D]`
- `num_landmarks >= 1`
- When `min(S, num_landmarks) >= S` Follow the complete softmax attention branch
- Output at `H` Dimension and `D` Dimension merged into `[B, S, H*D]`
- Golden uses fp32 for calculation, output dtype consistent with input

## 4. Standard Golden Code

```python
#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import math

import torch
import torch.nn.functional as F

"""
PyTorch golden reference implementation of NystromAttention.

Nyström Approximate Attention: A Landsmarks borderline complete Attention Matrix.
    landmarks = min(sequence, num_landmarks)
    K1 = softmax(q @ k_landmarks^T * scale)
    K2 = softmax(q_landmarks @ k_landmarks^T * scale)
    K3 = softmax(q_landmarks @ k^T * scale)
    y  = K1 @ pinv(K2) @ K3 @ v
Of which pinv (K2) is approximated by 6 times Newton-Schulz; degradation to complete softmax attention when landmarks > = security.
Formula:
    y = softmax(q @ k^T * scale) @ v                              (landmarks >= sequence)
    y = K1 @ K2^+ @ K3 @ v                                        (landmarks <  sequence)
"""


def nystrom_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_landmarks: int,
) -> torch.Tensor:
    """
    Nyström Approximate Attention

    Formula:
        y = softmax(q @ k^T * scale) @ v                              (landmarks >= sequence)
        y = K1 @ K2^+ @ K3 @ v                                        (landmarks <  sequence)

    Args:
        q: query [B, H, S, D]
        k: Key [B, H, S, D]
        v: value Scale [B, H, S, D]
        num_landmarks: Landmark number, actually using min (S, num_landmarks)

    Returns:
        Output tensor [B, S, H * D]
    """
    batch, n_heads, sequence, head_dim = q.shape
    q = q.float()
    k = k.float()
    v_float = v.float()
    landmarks = min(sequence, int(num_landmarks))
    scale = 1.0 / math.sqrt(head_dim)
    if landmarks >= sequence:
        output = torch.matmul(
            torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1),
            v_float,
        )
    else:
        q_landmarks = F.adaptive_avg_pool1d(
            q.permute(0, 1, 3, 2).reshape(batch * n_heads, head_dim, sequence),
            landmarks,
        ).reshape(batch, n_heads, head_dim, landmarks).transpose(-2, -1)
        k_landmarks = F.adaptive_avg_pool1d(
            k.permute(0, 1, 3, 2).reshape(batch * n_heads, head_dim, sequence),
            landmarks,
        ).reshape(batch, n_heads, head_dim, landmarks).transpose(-2, -1)
        kernel_1 = torch.softmax(
            torch.matmul(q, k_landmarks.transpose(-2, -1)) * scale, dim=-1
        )
        kernel_2 = torch.softmax(
            torch.matmul(q_landmarks, k_landmarks.transpose(-2, -1)) * scale, dim=-1
        )
        kernel_3 = torch.softmax(
            torch.matmul(q_landmarks, k.transpose(-2, -1)) * scale, dim=-1
        )

        absolute = kernel_2.abs()
        max_row = absolute.sum(dim=-1).amax(dim=-1)
        max_column = absolute.sum(dim=-2).amax(dim=-1)
        denominator = (max_row * max_column).clamp_min(1e-6)
        inverse = kernel_2.transpose(-2, -1)
        inverse = inverse / denominator.unsqueeze(-1).unsqueeze(-1)
        identity = torch.eye(landmarks, dtype=q.dtype).view(1, 1, landmarks, landmarks)
        for _ in range(6):
            product = torch.matmul(kernel_2, inverse)
            inverse = 0.25 * torch.matmul(
                inverse,
                13.0 * identity
                - torch.matmul(
                    product,
                    15.0 * identity - torch.matmul(product, 7.0 * identity - product),
                ),
            )
        output = torch.matmul(
            kernel_1, torch.matmul(inverse, torch.matmul(kernel_3, v_float))
        )

    output = output.to(dtype=v.dtype).transpose(1, 2).contiguous()
    return output.view(batch, sequence, n_heads * head_dim)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, H, S, D = 2, 8, 383, 64
q = torch.rand(B, H, S, D, dtype=torch.float32, device="npu")
k = torch.rand(B, H, S, D, dtype=torch.float32, device="npu")
v = torch.rand(B, H, S, D, dtype=torch.float32, device="npu")
y = cann_bench.nystrom_attention(q, k, v, 11)
# y.shape == (2, 383, 512)
```
