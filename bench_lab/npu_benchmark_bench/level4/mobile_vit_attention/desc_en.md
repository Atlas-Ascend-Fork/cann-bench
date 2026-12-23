# MobileViTAttention Operator API

## 1. Operator Overview

MobileViTAttention is a global representation module in the MobileViT network: first, two layers of convolution are used to obtain local representations, then
`patch_size` Unfold the feature map into a token sequence, and perform several layers of Transformer (PreNorm multi-head self-attention +
PreNorm FFN / SiLU) before being folded back into the feature map. Finally, it is concatenated with the original input and fused through convolution. It combines the local inductive bias of CNN
with the global modeling ability of the Transformer within the same operator.

**Main Use Cases**:
- Lightweight global attention in mobile/edge vision backbone networks (image classification, detection, segmentation) requires self-attention on the feature map at the patch level, while also maintaining the convolutional fusion path for vision tasks.
- It is necessary to perform self-attention on the feature map at the patch level, while maintaining the visual tasks of the convolutional fusion path.

**Operator Characteristics**:
- Difficulty level: L4 (VisionAttention / FusedComposite)
- 20 mandatory tensor inputs (input feature map + local convolution, all weights/bias of 3 layer Transformer, fusion convolution) + 3 attributes
- Among them, 11 inputs are `List[Tensor]`: The layer isomorphic weights of 3 are passed layer by layer (DEPTH = 3 is a hardcoded structural constant in the source implementation)
- Single output, shape matching the input `x` The output dtype must be consistent with...
- Supports float16 / float32 / bfloat16

## 2. Operator Definition

### Formula

Let the input be $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$Patch side length $p_s$,
$p=p_s^2$,$n=\frac{H}{p_s}\cdot\frac{W}{p_s}$Hidden layer dimension $d=\text{dim}$Convolutional kernel $k$.

Local representation (no intermediate activation):

$$
\mathbf{y}_0 = \mathrm{Conv}_{1\times1}\!\left(\mathrm{Conv}_{k}\!\left(\mathbf{x}\right)\right)\in\mathbb{R}^{B\times d\times H\times W}
$$

Unfold (using each pixel within the patch as a token, and the patch position as the sequence):

$$
\mathbf{t} = \mathrm{unfold}(\mathbf{y}_0)\in\mathbb{R}^{B\times p\times n\times d}
$$

Apply a $l$ Layer ($l=0,\dots,2$Total of 3 layers; denoted as $\mathrm{MHA}$ 8 heads, with each head having 64 dimensions of self-attention:

$$
\mathbf{t} \leftarrow \mathbf{t} + W^{o}_{l}\,\mathrm{MHA}\!\left(\mathrm{LN}^{att}_{l}(\mathbf{t});\,W^{qkv}_{l}\right)
$$

$$
\mathbf{t} \leftarrow \mathbf{t} + W^{ff2}_{l}\,\mathrm{SiLU}\!\left(W^{ff1}_{l}\,\mathrm{LN}^{ffn}_{l}(\mathbf{t}) + b^{ff1}_{l}\right) + b^{ff2}_{l}
$$

where $W^{qkv}_l\in\mathbb{R}^{3\cdot 512\times d}$(No bias),$W^{o}_l\in\mathbb{R}^{d\times 512}$,
$W^{ff1}_l\in\mathbb{R}^{1024\times d}$,$W^{ff2}_l\in\mathbb{R}^{d\times 1024}$.

Folded back into the feature map for fusion:

$$
\mathbf{y} = \mathrm{Conv}_{k}\!\left(\mathrm{cat}\!\left[\mathbf{x},\ \mathrm{Conv}_{1\times1}(\mathbf{t})\right]\right)\in\mathbb{R}^{B\times C\times H\times W}
$$

### Implementation Recommendations

1. `conv1` is `C -> C`, kernel `k`, same padding (`k // 2`);`conv2` is `C -> dim` 1x1 convolution, with no activation between them.
2. unfold is used. `reshape(B, dim, nh, ph, nw, pw).permute(0, 3, 5, 2, 4, 1)` Implementation, equivalent to reordering by patch; fold is its inverse transformation. `reshape(B, ph, pw, nh, nw, dim).permute(0, 5, 3, 1, 4, 2)`.
3. Attention:`qkv = Linear(dim, 3*512)` The last dimension at the rear is divided equally into 3 parts, each reshaped as... `[B, p, n, 8, 64]` And permuted into... `[B, p, 8, n, 64]`; scores multiplied by... `64**-0.5` Then perform softmax.
4. The intermediate dimension of FFN is fixed to 1024, and the activation is SiLU.
5. The three structural constants come from the source implementation:`DEPTH = 3`,`HEADS = 8`,`HEAD_DIM = 64`, that is `INNER_DIM = 512`,`MLP_DIM = 1024`.

## 3. API Specification

### Prototype

```python
cann_bench.mobile_vit_attention(
    x, conv1_w, conv1_b, conv2_w, conv2_b,
    ln_att_w, ln_att_b, qkv_w, out_w, out_b,
    ln_ffn_w, ln_ffn_b, ff1_w, ff1_b, ff2_w, ff2_b,
    conv3_w, conv3_b, conv4_w, conv4_b,
    patch_size, kernel_size, dim
) -> Tensor y
```

### Input Parameters

| Parameter | Shape | Description |
|---|---|---|
| `x` | `[B, C, H, W]` | Input feature map, H/W can be... `patch_size` Spatial dimensions |
| `conv1_w` / `conv1_b` | `[C, C, k, k]` / `[C]` | Local representation for the first layer of convolution weights/bias |
| `conv2_w` / `conv2_b` | `[dim, C, 1, 1]` / `[dim]` | Local representation for 1x1 convolution weights/bias |
| `ln_att_w` / `ln_att_b` | `List`(3 pieces) `[dim]`) | Affine transformation of attention for each layer, PreNorm, to LayerNorm |
| `qkv_w` | `List`(3 pieces) `[3*512, dim]`) | Linear weights for qkv fusion at each layer (without bias) |
| `out_w` / `out_b` | `List`(3 pieces) `[dim, 512]` / `[dim]`) | Projection weights/bias for attention output at each layer |
| `ln_ffn_w` / `ln_ffn_b` | `List`(3 pieces) `[dim]`) | Affine transformation of FFN and PreNorm to LayerNorm |
| `ff1_w` / `ff1_b` | `List`(3 pieces) `[1024, dim]` / `[1024]`) | Linear weights/bias for the first layer of FFN |
| `ff2_w` / `ff2_b` | `List`(3 pieces) `[dim, 1024]` / `[dim]`) | Linear weights/bias for the second layer of FFN |
| `conv3_w` / `conv3_b` | `[C, dim, 1, 1]` / `[C]` | Pre-fusion 1x1 Convolution Weight/Bias |
| `conv4_w` / `conv4_b` | `[C, 2*C, k, k]` / `[C]` | Fusion convolution weights/bias |

### Attributes

| Parameter | Type | Description |
|---|---|---|
| `patch_size` | int | Patch size for unfold/fold, H and W must be divisible by it |
| `kernel_size` | int | Convolution kernel size k for conv1/conv4 (same padding = k // 2) |
| `dim` | int | Transformer hidden layer dimension, equal to... `conv2_w.shape[0]` |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `y` | `[B, C, H, W]`(Same as x) | Same as input | Fusion output feature map, all tensors input and output use the same dtype. |

### Data Types

`float16` / `float32` / `bfloat16`All tensor inputs and outputs use the same dtype.

### Constraints

- `H % patch_size == 0` And `W % patch_size == 0`.
- Each `List[Tensor]` The input length is fixed at DEPTH = 3, consistent with the structural constants of the source implementation.
- `x.shape[1]` Should equal `conv1_w.shape[0]` and `conv4_w.shape[0] / 2`.
- The dropout value in the source implementation is always 0; the golden value is non-random.

## 4. Accuracy Requirements

- Golden uses the input dtype for calculations throughout, with the output dtype being the same as the input. It does not contain random numbers and relies solely on explicit weight inputs.
- This operator is a composite block consisting of ~ 30 operators, including nonlinear chains such as LayerNorm / softmax / SiLU; evaluation is based on
  The bench test is used for comparing the precision thresholds of fp16 / bf16 / fp32 uniformly. It is recommended to use fp32 internally to control the error.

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
from typing import List

"""
PyTorch golden reference implementation of MobileViTAttention.

MobileViT Attention block (original syntax):
    y0 = Conv2d (C->C, k) - Conv2d (C->dim, 1x1) # Non-activated local representation
    unfold: (b, dim, nh*ph, nw*pw) -> (b, ph*pw, nh*nw, dim)
    DEPTH = 3 x [Wond] (PreNorm (LN -> 8 Head Attaction - > proj))
                Residual (PreNorm (LN->Linear (dim-> 1024) ->SiLU->Linear (1024->dim)))]
    Fold back (b, dim, h, w)
    y = Conv2d(dim->C, 1x1) -> cat([x, y]) -> Conv2d(2C->C, k)

Notes:
- The source code carries the same weight of the DEPTH = 3 layer by depth D stacking; this Golden uses List[Tensor]
  Expressed as a single screen size per layer (list length 3), expanded and then calculated by layer, with full mathematical equivalence.
- Original dropout is all 0.0 (eval constant etc.), not included.
- Use input dtype to calculate, output dtype to match the input (source forward forecuracy export)
  The target is a case-named dtype, which is the same as the entry dtype for this task case).
"""

DEPTH = 3
HEADS = 8
HEAD_DIM = 64
MLP_DIM = 1024
INNER_DIM = HEADS * HEAD_DIM  # 512


def mobile_vit_attention(
    x: torch.Tensor,
    conv1_w: torch.Tensor,
    conv1_b: torch.Tensor,
    conv2_w: torch.Tensor,
    conv2_b: torch.Tensor,
    ln_att_w: List[torch.Tensor],
    ln_att_b: List[torch.Tensor],
    qkv_w: List[torch.Tensor],
    out_w: List[torch.Tensor],
    out_b: List[torch.Tensor],
    ln_ffn_w: List[torch.Tensor],
    ln_ffn_b: List[torch.Tensor],
    ff1_w: List[torch.Tensor],
    ff1_b: List[torch.Tensor],
    ff2_w: List[torch.Tensor],
    ff2_b: List[torch.Tensor],
    conv3_w: torch.Tensor,
    conv3_b: torch.Tensor,
    conv4_w: torch.Tensor,
    conv4_b: torch.Tensor,
    patch_size: int,
    kernel_size: int,
    dim: int,
) -> torch.Tensor:
    """
    MobileViT Attention block

    Args:
        x: Enter feature [B, C, H, W], H/W may be divided by patch_size
        conv1_w / conv1_b: Local display of kxk volume weight [C, C, k, k] / bias [C]
        conv2_w / conv2_b: Local representation 1x1 volume weight [dim, C, 1, 1] / bias [dim]
        ln_att_w / ln_att_b: 3 Attention. PreNorm It's... LayerNorm Affine, each [dim]
        qkv_w: 3 Layer qkv Integration Linear weight (no beas), each [3*512, dim]
        out_w / out_b: 3 Attention Output Projection weight [dim, 512] / Offset [dim]
        ln_ffn_w / ln_ffn_b: 3 Layer FFN PreNorm It's... LayerNorm Affine, each [dim]
        ff1_w / ff1_b: 3 Layer FFN First Level Liner weight [1024, dim] / Offset [1024]
        ff2_w / ff2_b: 3 Layer FFN Second Layer Linear weight [dim, 1024] / Offset [dim]
        conv3_w / conv3_b: 1x1 volume weight [C, dim, 1, 1] / bias [C]
        conv4_w / conv4_b: Fusion merges kxk volume weight [C, 2C, k, k]/ bias [C]
        patch_size: unfold/fold's watch long
        kernel_size: Volume size for conv1 / conv4 k
        dim: Transformer's hidden dimensions

    Returns:
        Output feature [B, C, H, W], dtype is the same as x
    """
    b, c, h, w = x.shape
    dim = conv2_w.shape[0]
    k = conv1_w.shape[-1]
    ph = pw = patch_size
    nh, nw = h // ph, w // pw
    p, n = ph * pw, nh * nw

    # Local Representation (original version without intermediate activation)
    y = F.conv2d(x, conv1_w, conv1_b, padding=k // 2)
    y = F.conv2d(y, conv2_w, conv2_b)

    # unfold
    y = y.reshape(b, dim, nh, ph, nw, pw).permute(0, 3, 5, 2, 4, 1).reshape(b, p, n, dim)

    # Global Representation: depth = 3 x (PreNorm -Attn + PreNorm - FFN), residual
    for l in range(DEPTH):
        a = F.layer_norm(y, (dim,), ln_att_w[l], ln_att_b[l])
        qkv = F.linear(a, qkv_w[l]).chunk(3, dim=-1)
        q, kk, v = [t.reshape(b, p, n, HEADS, HEAD_DIM).permute(0, 1, 3, 2, 4) for t in qkv]
        attn = torch.softmax(torch.matmul(q, kk.transpose(-1, -2)) * (HEAD_DIM ** -0.5), dim=-1)
        o = torch.matmul(attn, v).permute(0, 1, 3, 2, 4).reshape(b, p, n, INNER_DIM)
        y = y + F.linear(o, out_w[l], out_b[l])

        f = F.layer_norm(y, (dim,), ln_ffn_w[l], ln_ffn_b[l])
        f = F.silu(F.linear(f, ff1_w[l], ff1_b[l]))
        y = y + F.linear(f, ff2_w[l], ff2_b[l])

    # fold
    y = y.reshape(b, ph, pw, nh, nw, dim).permute(0, 5, 3, 1, 4, 2).reshape(b, dim, h, w)

    # Fusion
    y = F.conv2d(y, conv3_w, conv3_b)
    y = torch.cat([x, y], 1)
    out = F.conv2d(y, conv4_w, conv4_b, padding=k // 2)
    return out
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

B, C, H, W = 2, 32, 33, 9
patch_size, kernel_size, dim = 3, 3, 384
DEPTH = 3

x = torch.randn(B, C, H, W, dtype=torch.float16, device="npu")
conv1_w = torch.randn(C, C, kernel_size, kernel_size, dtype=torch.float16, device="npu") * 0.05
conv1_b = torch.zeros(C, dtype=torch.float16, device="npu")
conv2_w = torch.randn(dim, C, 1, 1, dtype=torch.float16, device="npu") * 0.05
conv2_b = torch.zeros(dim, dtype=torch.float16, device="npu")

ln_att_w = [torch.ones(dim, dtype=torch.float16, device="npu") for _ in range(DEPTH)]
ln_att_b = [torch.zeros(dim, dtype=torch.float16, device="npu") for _ in range(DEPTH)]
qkv_w = [torch.randn(3 * 512, dim, dtype=torch.float16, device="npu") * 0.05 for _ in range(DEPTH)]
out_w = [torch.randn(dim, 512, dtype=torch.float16, device="npu") * 0.05 for _ in range(DEPTH)]
out_b = [torch.zeros(dim, dtype=torch.float16, device="npu") for _ in range(DEPTH)]
ln_ffn_w = [torch.ones(dim, dtype=torch.float16, device="npu") for _ in range(DEPTH)]
ln_ffn_b = [torch.zeros(dim, dtype=torch.float16, device="npu") for _ in range(DEPTH)]
ff1_w = [torch.randn(1024, dim, dtype=torch.float16, device="npu") * 0.05 for _ in range(DEPTH)]
ff1_b = [torch.zeros(1024, dtype=torch.float16, device="npu") for _ in range(DEPTH)]
ff2_w = [torch.randn(dim, 1024, dtype=torch.float16, device="npu") * 0.05 for _ in range(DEPTH)]
ff2_b = [torch.zeros(dim, dtype=torch.float16, device="npu") for _ in range(DEPTH)]
conv3_w = torch.randn(C, dim, 1, 1, dtype=torch.float16, device="npu") * 0.05
conv3_b = torch.zeros(C, dtype=torch.float16, device="npu")
conv4_w = torch.randn(C, 2 * C, kernel_size, kernel_size, dtype=torch.float16, device="npu") * 0.05
conv4_b = torch.zeros(C, dtype=torch.float16, device="npu")

y = cann_bench.mobile_vit_attention(
    x, conv1_w, conv1_b, conv2_w, conv2_b,
    ln_att_w, ln_att_b, qkv_w, out_w, out_b,
    ln_ffn_w, ln_ffn_b, ff1_w, ff1_b, ff2_w, ff2_b,
    conv3_w, conv3_b, conv4_w, conv4_b,
    patch_size, kernel_size, dim,
)
# y: [2, 32, 33, 9], float16
```
