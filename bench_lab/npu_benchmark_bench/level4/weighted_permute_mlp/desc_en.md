# WeightedPermuteMLP Operator API

## 1. Operator Overview

Weighted Permute MLP (ViP). Input feature maps. `[B, H, W, C]` Linear projection along the channel, height, and width directions.
Perform linear projection, then fuse the three branches using the learned softmax weighting coefficients, and finally perform an output projection. The original implementation uses random initialization internally.
`nn.Linear` The weights have all been upgraded to explicit tensor input parameters.

**Main Use Cases**:
- Permute-MLP structure in Vision Transformer.
- Multi-directional feature mixing and reweighting.

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Inputs of 13 tensors + 4 attributes.
- `seg_dim` Adjust downward to a divisible size if not perfectly divisible. `C` and `H*W` Maximum value.
- Outputs with the same shape as the input.

## 2. Operator Definition

### Formula

Note `S = C / seg_dim`,`phi_h` / `phi_w` Reshape-permute rearrangement in the height/width direction:

$$
c=\mathrm{Linear}_c(x),\quad h=\phi_h^{-1}\big(\mathrm{Linear}_h(\phi_h(x))\big),\quad
w=\phi_w^{-1}\big(\mathrm{Linear}_w(\phi_w(x))\big)
$$

$$
z=\mathrm{mean}_{H,W}(c+h+w),\quad
a=\mathrm{softmax}\big(\mathrm{reshape}(\mathrm{Linear}_{fc2}(\mathrm{GELU}(\mathrm{Linear}_{fc1}(z))),C,3),0\big)
$$

$$
y=\mathrm{Linear}_p\big(c\cdot a_0+w\cdot a_1+h\cdot a_2\big)
$$

### Implementation Recommendations

1. First, `C`,`H*W`,`seg_dim` Derive the actual grouping. `seg_dim` and `S`;
2. Projections in the three directions are reshaped/permuted into corresponding two-dimensional planes before being processed by linear layers.
3. The reweighted branch is `C -> C//4 -> 3C` two-layer MLP (with intermediate GELU);
4. Three weights are fused channel by channel after dim= 0 softmax;
5. Inference path `proj_drop` is considered identity.

## 3. API Specification

### Prototype

```python
weighted_permute_mlp(Tensor x, Tensor mlp_c_weight, Tensor mlp_c_bias, Tensor mlp_h_weight,
                     Tensor mlp_h_bias, Tensor mlp_w_weight, Tensor mlp_w_bias,
                     Tensor mlp_fc1_weight, Tensor mlp_fc1_bias, Tensor mlp_fc2_weight,
                     Tensor mlp_fc2_bias, Tensor proj_weight, Tensor proj_bias,
                     int dim, int seg_dim, bool qkv_bias=False, float proj_drop=0.0) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input feature map, [B, H, W, C] |
| mlp_c_weight | Tensor | Required | Channel direction projection weights, [C, C] |
| mlp_c_bias | Tensor | Required | Channel direction bias, [C], used when qkv_bias becomes True |
| mlp_h_weight | Tensor | Required | Height direction projection weights, [H*S, H*S] |
| mlp_h_bias | Tensor | Required | Height direction bias, [H*S], used when qkv_bias becomes True |
| mlp_w_weight | Tensor | Required | Width direction projection weights, [W*S, W*S] |
| mlp_w_bias | Tensor | Required | Width direction bias, [W*S], used when qkv_bias becomes True |
| mlp_fc1_weight | Tensor | Required | Reweighted MLP first-layer weights, [C//4, C] |
| mlp_fc1_bias | Tensor | Required | Reweighted MLP first-layer bias, [C//4] |
| mlp_fc2_weight | Tensor | Required | Reweighted MLP second-layer weights, [3C, C//4] |
| mlp_fc2_bias | Tensor | Required | Reweighted MLP second-layer bias, [3C] |
| proj_weight | Tensor | Required | Output projection weights, [C, C] |
| proj_bias | Tensor | Required | Output projection bias, [C] |
| dim | int | Required | Feature dimension (implementation based on actual channel) |
| seg_dim | int | Required | Group size |
| qkv_bias | bool | false | Whether bias is used for projection in all three directions |
| proj_drop | float | 0.0 | Output dropout probability (identity for inference path) |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | [B, H, W, C] | float32 | Output feature map |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float32 | float32 |

### Constraints

- `S = C / seg_dim`;`seg_dim` Non-integer division `C` or `H*W` Adjust to the maximum feasible value (minimum 1) when necessary
- `mlp_h_weight` / `mlp_w_weight` Size varies according to actual conditions `seg_dim` and `H/W` Derivation
- `qkv_bias == False` When projection in all three directions does not use bias (corresponding bias input is ignored)
- Inference path `proj_drop` Considered identity
- Outputs with the same shape as the input.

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

import torch
import torch.nn.functional as F

"""
PyTorch golden reference implementation of WeightedPermuteMLP.

Weighted Permute MLP (ViP): A linear projection along the three directions of Channel / High / Width,
Then you can use the learn-based softmax weight factor to merge, and then you can do the output projection. The original is randomly initialized internally.
The weight of nn.Linear has been raised to visible tensor.

Formula:
    c_embed = x @ Wc^T + bc
    h_embed = permute (mlp_h (permute(x)), # Reverts after a projection of H*S dimensions
    w_embed = permute (mlp_w (permute(x)), # Revert after projection of W*S
    z = (c_embed + h_embed + w_embed).mean(H, W)
    a = softmax(reshape(fc2(GELU(fc1(z))), C, 3), dim=0)
    y = (c_embed * a[0] + w_embed * a[1] + h_embed * a[2]) @ Wp^T + bp
"""


def weighted_permute_mlp(
    x: torch.Tensor,
    mlp_c_weight: torch.Tensor,
    mlp_c_bias: torch.Tensor,
    mlp_h_weight: torch.Tensor,
    mlp_h_bias: torch.Tensor,
    mlp_w_weight: torch.Tensor,
    mlp_w_bias: torch.Tensor,
    mlp_fc1_weight: torch.Tensor,
    mlp_fc1_bias: torch.Tensor,
    mlp_fc2_weight: torch.Tensor,
    mlp_fc2_bias: torch.Tensor,
    proj_weight: torch.Tensor,
    proj_bias: torch.Tensor,
    dim: int,
    seg_dim: int,
    qkv_bias: bool = False,
    proj_drop: float = 0.0,
) -> torch.Tensor:
    """
    Weighted Permute MLP

    Args:
        x: Enter [B, H, W, C]
        mlp_c_weight: Channel projector weight [C, C]
        mlp_c_bias: channel projector bias [C] (used when qkv_bias is True)
        mlp_h_weight: Height Projection weight [H*S, H*S]
        mlp_h_bias: Height direction projector bias [H*S] (used when qkv_bias is True)
        mlp_w_weight: width-direction projection weight [W*S, W*S]
        mlp_w_bias: Width direction projector bias [W*S] (used when qkv_bias is True)
        mlp_fc1_weight: Weighted MLP First Layer Weights [C//4, C]
        mlp_fc1_bias: Weighted MLP 1st floor bias [C//4]
        mlp_fc2_weight: Weighted MLP Second Layer Weight[3*C, C//4]
        mlp_fc2_bias: Weighted MLP Second Layer Differed [3*C]
        proj_weight: Output projection weight[C, C]
        proj_bias: Output projection bias [C]
        dim: Characteristic dimensions (achievement is based on actual input channel)
        seg_dim: Group size
        qkv_bias: Whether bias is used for projection in all three directions
        proj_drop: Output dropout probabilities (debate path is constant)

    Returns:
        Output[B, H, W, C]
    """
    b, h, w, c = x.shape
    if b == 0 or h == 0 or w == 0 or c == 0:
        return x
    dim = c
    seg_dim = min(seg_dim, c, h * w)
    seg_dim = max(1, seg_dim)
    while c % seg_dim != 0 or (h * w) % seg_dim != 0:
        seg_dim -= 1
        if seg_dim <= 1:
            seg_dim = 1
            break
    s = c // seg_dim

    bias_c = mlp_c_bias if qkv_bias else None
    bias_h = mlp_h_bias if qkv_bias else None
    bias_w = mlp_w_bias if qkv_bias else None

    # ---------- c_embed ----------
    c_embed = F.linear(x, mlp_c_weight, bias_c)                  # [B, H, W, C]

    # ---------- h_embed ----------
    h_embed = x.reshape(b, h, w, seg_dim, s).permute(0, 3, 2, 1, 4).contiguous()
    h_embed = h_embed.reshape(b, seg_dim, w, h * s)
    h_embed = F.linear(h_embed, mlp_h_weight, bias_h)
    h_embed = h_embed.reshape(b, seg_dim, w, h, s).permute(0, 3, 2, 1, 4).contiguous()
    h_embed = h_embed.reshape(b, h, w, c)

    # ---------- w_embed ----------
    w_embed = x.reshape(b, h, w, seg_dim, s).permute(0, 3, 1, 2, 4).contiguous()
    w_embed = w_embed.reshape(b, seg_dim, h, w * s)
    w_embed = F.linear(w_embed, mlp_w_weight, bias_w)
    w_embed = w_embed.reshape(b, seg_dim, h, w, s).permute(0, 2, 3, 1, 4).contiguous()
    w_embed = w_embed.reshape(b, h, w, c)

    # ---------- Reweighting ----------
    weight = (c_embed + h_embed + w_embed).permute(0, 3, 1, 2).contiguous()
    weight = weight.flatten(2).mean(dim=2)                       # [B, C]
    weight = F.linear(weight, mlp_fc1_weight, mlp_fc1_bias)
    weight = F.gelu(weight)
    weight = F.linear(weight, mlp_fc2_weight, mlp_fc2_bias)      # [B, 3C]
    weight = weight.reshape(b, c, 3).permute(2, 0, 1)            # [3, B, C]
    weight = weight.softmax(dim=0)
    weight = weight.unsqueeze(2).unsqueeze(2)                    # [3, B, C, 1, 1]

    x_out = c_embed * weight[0] + w_embed * weight[1] + h_embed * weight[2]
    return F.linear(x_out, proj_weight, proj_bias)
```

## 5. Additional Information

### Examples

```python
import torch
import cann_bench

B, H, W, C = 4, 9, 9, 256
seg_dim = 2
S = C // seg_dim
x = torch.randn(B, H, W, C)
args = [
    x,
    torch.randn(C, C) * 0.05, torch.zeros(C),
    torch.randn(H * S, H * S) * 0.05, torch.zeros(H * S),
    torch.randn(W * S, W * S) * 0.05, torch.zeros(W * S),
    torch.randn(C // 4, C) * 0.05, torch.zeros(C // 4),
    torch.randn(3 * C, C // 4) * 0.05, torch.zeros(3 * C),
    torch.randn(C, C) * 0.05, torch.zeros(C),
]
y = cann_bench.weighted_permute_mlp(*args, dim=C, seg_dim=seg_dim,
                                    qkv_bias=False, proj_drop=0.0)
```

### Test case coverage

- dtype: float32 (Unique dtype for source cases)
- C ∈ { 64, 128, 256, 512 }; seg_dim ∈ { 2, 4, 8 } (Scenarios where non-integer division automatically falls to 1)
- H/W alignment and non-alignment (4 ~ 11), non-square shapes (5x7, 7x11, etc.)
- B ∈ {1, 2, 4}
- qkv_bias: Two paths - False / True
