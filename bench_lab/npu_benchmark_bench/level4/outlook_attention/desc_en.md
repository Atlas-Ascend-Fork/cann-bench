# OutlookAttention Operator API

## 1. Operator Overview

Outlook Attention is a local window attention mechanism: for each pixel in the feature map, `unfold` its neighborhood is used as the value, and then the attention weight of that neighborhood is directly predicted by a linear layer (softmax normalization).
$k\times k$ After weighted aggregation,
the result is restored to the original spatial size, and finally an output projection is performed. This avoids the quadratic complexity of global attention. `fold` Return to the original spatial size, and finally perform output projection. This avoids the quadratic complexity of global attention.

**Main Use Cases**:
- Local window attention in the high-resolution visual backbone network (such as the VOLO series)
- requires modeling pixel-level local relationships in image/video tasks with linear complexity.

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention)
- 7 tensors are input (input feature map + 3 sets of Linear weights/bias, all explicitly defined) + 4 attributes.
- Both input and output are NHWC. `[B, H, W, C]`
- Supports float16 / float32 / bfloat16
- **Accuracy strategy:**: The weights are given according to the input dtype. The source implementation will calculate the overall chain up to fp32 (default, available through environment variables).
  `REF_COMPUTE_DTYPE` Override, and then cast the result back to the input dtype; this golden version always uses fp32 for calculation.

## 2. Operator Definition

### Formula

Let the input be $\mathbf{x}\in\mathbb{R}^{B\times H\times W\times C}$, valid core
$k=\min(\text{kernel\_size},H,W)$(Shrinks only when kernel_size exceeds H or W),
Attention dimension, $A=(C//n_h)\cdot n_h$Head dimension $d=A/n_h$.

$$
\mathbf{V}=\mathrm{Linear}_{C\to A}(\mathbf{x})^{\top}\in\mathbb{R}^{B\times A\times H\times W}
$$

$$
\mathbf{V}_u=\mathrm{Unfold}_{k,p,s}(\mathbf{V})\in\mathbb{R}^{B\times A k^2\times L},
\qquad
\mathbf{A}_0=\mathrm{Linear}_{C\to k^4 n_h}\!\left(\mathrm{AvgPool}_{s}(\mathbf{x})\right)
$$

$$
\mathbf{A}=\mathrm{softmax}\!\left(\frac{\mathrm{reshape}(\mathbf{A}_0)}{\sqrt{d}}\right)
\in\mathbb{R}^{B\times n_h\times L\times k^2\times k^2}
$$

$$
\mathbf{O}=\mathrm{Fold}_{k,p,s}\!\left(\left(\mathbf{A}\mathbf{V}_u\right)\right)
\in\mathbb{R}^{B\times A\times H\times W}
$$

$$
\mathbf{y}=\mathrm{Linear}_{A\to C}\!\left(\mathbf{O}^{\top}\right)\in\mathbb{R}^{B\times H\times W\times C}
$$

### Implementation Recommendations

1. Parameters are first corrected according to the source implementation:`kernel_size = max(1, k)`; If `k > H` or `k > W` Then it shrinks to
   `min(k, H, W)`;`stride > H` or `> W` and reverts to 1 when it shrinks;`padding >= k` Take when `k // 2`.
2. `attn_dim = (C // num_heads) * num_heads`When it is 0, it takes `num_heads`.
3. The entire computation chain is raised to fp32:`x`All three sets of weights/bias are cast to fp32, and then unfold/fold is performed.
4. `avg_pool2d(x, kernel_size=stride, stride=stride)` If the grid size is inconsistent with the unfold,
   `h_out/w_out` use `adaptive_avg_pool2d` to align it.
5. `attn_pj` output reshapes to `[B, L, n_h, k^2, k^2]` the last dimension at the far end is softmax; multiplied with value
   to obtain `[B, n_h, L, k^2, d]`, then permute/reshape into `[B, A*k^2, L]` for folding.
6. After output projection, cast back to the input dtype.

## 3. API Specification

### Prototype

```python
cann_bench.outlook_attention(
    x, v_pj_weight, v_pj_bias, attn_pj_weight, attn_pj_bias,
    proj_weight, proj_bias,
    num_heads=1, kernel_size=3, padding=1, stride=1,
) -> Tensor y
```

### Input Parameters

| Parameter | Shape | Description |
|---|---|---|
| x | `[B, H, W, C]` | Input feature map (NHWC) |
| v_pj_weight / v_pj_bias | `[attn_dim, C]` / `[attn_dim]` | value projection |
| attn_pj_weight / attn_pj_bias | `[keff^4 * num_heads, C]` / `[keff^4 * num_heads]` | Attention weight projection |
| proj_weight / proj_bias | `[C, attn_dim]` / `[C]` | Output projection |
| num_heads | int, default is 1. | Number of heads; not provided in the source json, processed according to the default value of 1 from the source forward |
| kernel_size | int, default is 3. | Local window kernel size |
| padding | int, default is 1. | Window padding |
| stride | int, default is 1. | Window step size |

where `attn_dim = (C // num_heads) * num_heads`,`keff` Effective kernel size after H/W reduction.
Note `attn_pj_weight` shape is used **keff** instead of the original `kernel_size`(Source implementation reduces the kernel size first and then builds the layer).

### Output

| Parameter | Shape | Description |
|---|---|---|
| y | `[B, H, W, C]` | Output feature map, dtype consistent with input |

### Data Types

Input and output support `float16`,`float32`,`bfloat16`All tensors use the same dtype. Calculation is performed on fp32.
Below it, the cast is performed to the input dtype.

### Constraints

- Input must be a NHWC 4 dimensional tensor.
- `num_heads` Must be divisible evenly `C`(Source implementation defaults to 1, equivalent to a single head).
- `keff` Derived from… `x` Determined by H/W, weight shape must be consistent with it.
- `stride` Used for `avg_pool2d` with unfold/fold, must be used together under the same set of parameters.

## 4. Accuracy Requirements

Golden is used with fp32 compute dtype consistent with the source implementation, output cast back to input dtype, no randomness.
fp32 should be consistent bit by bit; fp16 / bf16 output undergoes a cast, with a relative error of approximately $10^{-3}$.

## 5. Standard Golden Code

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

import torch
import torch.nn.functional as F

"""
PyTorch golden reference implementation of Outlook Attention.

Outlook Attention expands the focus weight of each pixel to its k x k neighbourhood by unfold
Projection by linear layer, then fold back to the original space size:

    v      = v_pj(x)                     # [B, attn_dim, H, W]
    v_unf  = Unfold(k, p, s)(v)
    attn   = attn_pj(avgpool(x))         # [B, L, k^2*head, k^2*head]
    attn   = softmax(attn * head_dim^-0.5, dim=-1)
    out    = Fold((attn @ v_unf))        # [B, attn_dim, H, W]
    y      = proj(out)

Accuracy policy (consistent with source): weights are given by input dtype, and the whole of the computation chain rises to fp32 execution,
Enter dtype at the end of the resultcast. Source achieves the available environment variable REF_COMPUTE_DTYPE overwrite
Compute dtype (default float32), this golden fixed to float32.
"""


def outlook_attention(
    x: torch.Tensor,
    v_pj_weight: torch.Tensor,
    v_pj_bias: torch.Tensor,
    attn_pj_weight: torch.Tensor,
    attn_pj_bias: torch.Tensor,
    proj_weight: torch.Tensor,
    proj_bias: torch.Tensor,
    num_heads: int = 1,
    kernel_size: int = 3,
    padding: int = 1,
    stride: int = 1,
) -> torch.Tensor:
    """
    Outlook Attention Forward

    Args:
        x: Input feature map [B, H, W, C] (NHWC)
        v_pj_weight: Value Projection Weight [attn_dim, C]
        v_pj_bias: value projection bias [attn_dim]
        attn_pj_weight: Attention projection weight [kernel_size**4 * num_heads, C]
        attn_pj_bias: Attention projector bias [kernel_size**4 * num_heads]
        proj_weight: Output projection weight[C, attn_dim]
        proj_bias: Output projection bias [C]
        num_heads: attention head; attn_dim = (C/ / num_heads)*num_heads
        kernel_size: kernel size of local windows (to be clamp to min (H, W))
        padding: Window padding
        stride: Window step size

    Returns:
        Output feature [B, H, W, C], dtype corresponds to input x
    """
    B, H, W, C = x.shape
    if B == 0 or H == 0 or W == 0 or C == 0:
        return x

    # Consistent with the source implementation: Adjust parameters according to the actual input size.
    kernel_size = max(1, kernel_size)
    stride = max(1, stride)
    padding = max(0, padding)
    if kernel_size > H or kernel_size > W:
        kernel_size = min(kernel_size, H, W)
        if kernel_size < 1:
            kernel_size = 1
    if stride > H or stride > W:
        stride = 1
    if padding >= kernel_size:
        padding = kernel_size // 2

    dim = C
    attn_dim = (dim // num_heads) * num_heads
    if attn_dim == 0:
        attn_dim = num_heads

    # ===== fp32 accuracy upgrade: Weights are upgraded to fp32 without loss, and the entire computation chain uses compute dtype.
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    v_pj_w = v_pj_weight.to(torch.float32)
    v_pj_b = v_pj_bias.to(torch.float32)
    attn_pj_w = attn_pj_weight.to(torch.float32)
    attn_pj_b = attn_pj_bias.to(torch.float32)
    proj_w = proj_weight.to(torch.float32)
    proj_b = proj_bias.to(torch.float32)

    h_grid = (H + 2 * padding - kernel_size) // stride + 1
    w_grid = (W + 2 * padding - kernel_size) // stride + 1
    if h_grid <= 0 or w_grid <= 0:
        return x.to(orig_dtype)

    v = F.linear(x, v_pj_w, v_pj_b).permute(0, 3, 1, 2)  # B, attn_dim, H, W
    v_unfold = F.unfold(v, kernel_size=kernel_size, padding=padding, stride=stride)
    L = v_unfold.shape[-1]
    head_dim = attn_dim // num_heads
    # The real spatial grid generated by unfold.
    h_out = (H + 2 * padding - kernel_size) // stride + 1
    w_out = (W + 2 * padding - kernel_size) // stride + 1
    if h_out * w_out != L:
        # A fallback solution consistent with the source implementation: Derive the grid from L based on the H/W ratio.
        ratio = H / max(1, W)
        w_out = int((L / ratio) ** 0.5)
        w_out = max(1, min(L, w_out))
        h_out = L // w_out
        while h_out * w_out != L and w_out > 1:
            w_out -= 1
            h_out = L // w_out
    v = v_unfold.reshape(B, num_heads, head_dim, kernel_size * kernel_size, L).permute(0, 1, 4, 3, 2)

    attn = x.permute(0, 3, 1, 2)  # B, C, H, W
    attn = F.avg_pool2d(attn, kernel_size=stride, stride=stride, ceil_mode=False)
    if attn.shape[2] != h_out or attn.shape[3] != w_out:
        attn = F.adaptive_avg_pool2d(attn, (h_out, w_out))
    attn = attn.permute(0, 2, 3, 1)  # B, h_out, w_out, C
    attn = F.linear(attn, attn_pj_w, attn_pj_b).reshape(
        B, L, num_heads, kernel_size * kernel_size, kernel_size * kernel_size
    ).permute(0, 2, 1, 3, 4)
    scale = head_dim ** -0.5
    attn = F.softmax(attn * scale, dim=-1)

    out = (attn @ v).permute(0, 1, 4, 3, 2).reshape(B, attn_dim * kernel_size * kernel_size, L)
    # F.fold is the inverse of Unfold: Returns to the original spatial size.
    out = F.fold(out, output_size=(H, W), kernel_size=kernel_size,
                 padding=padding, stride=stride)
    out = F.linear(out.permute(0, 2, 3, 1), proj_w, proj_b)  # B, H, W, C
    return out.to(orig_dtype)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, H, W, C = 2, 8, 15, 1280
k, p, s, nh = 3, 1, 2, 1
attn_dim = (C // nh) * nh
dt = torch.float16

x = torch.randn(B, H, W, C, dtype=dt, device="npu")
v_pj_w = torch.randn(attn_dim, C, dtype=dt, device="npu") * 0.05
v_pj_b = torch.zeros(attn_dim, dtype=dt, device="npu")
attn_pj_w = torch.randn(k ** 4 * nh, C, dtype=dt, device="npu") * 0.05
attn_pj_b = torch.zeros(k ** 4 * nh, dtype=dt, device="npu")
proj_w = torch.randn(C, attn_dim, dtype=dt, device="npu") * 0.05
proj_b = torch.zeros(C, dtype=dt, device="npu")

y = cann_bench.outlook_attention(
    x, v_pj_w, v_pj_b, attn_pj_w, attn_pj_b, proj_w, proj_b,
    nh, k, p, s,
)
# y: [2, 8, 15, 1280], float16
```
