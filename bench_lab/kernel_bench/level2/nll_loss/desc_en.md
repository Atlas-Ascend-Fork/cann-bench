# NLLLoss Operator API

## 1. Operator Overview

Computes Negative Log Likelihood Loss, used for classification tasks. Unlike CrossEntropyLoss, NLLLoss inputs are already... `log_softmax` log-probabilities.

**Main Use Cases**:
- Loss function for multi-class classification tasks (used in conjunction with CrossEntropyLoss).
- Token-level loss in sequence modeling.
- Pixel-level classification tasks such as image segmentation.

**Operator Characteristics**:
- Difficulty level: L2 (Loss).
- Three-input (input, target, weight), two-output (out, total_weight).
- Supported `reduction` and `ignore_index` Attributes
- The input is log-probabilities, and the target is a hard label index.
- Supported hardware: Ascend 950PR/950DT

## 2. Operator Definition

### Formula

Let the input be `x` It is a tensor of log-probabilities.`y` The target is a category index.`weight` The weights for each category are provided.`N` is `target` The total number of elements is given.

#### 1: Valid category weights.

For each category, `c`first determine whether it is `ignore_index` ignored, then multiply it by `weight[c]`:

```text
*valid[c] = 1 if c!= ignore_index*
*valid[c] = 0 if c == ignore_index*
w[c] = weight[c] * valid[c]
```

#### 2: Element-wise loss (reduction='none')

Yes `target` At position `n` At each position, extract its category index. `y[n]` and corresponding weight `w[y[n]]`:

```text
loss[n] = - w[y[n]] * x[n, y[n]]
```

- `x[n, y[n]]` Represents the log-probability at position `n` in category `y[n]` The log-probability on it.
- If `y[n] == ignore_index`, then `w[y[n]] = 0`Therefore `loss[n] = 0`.

The output at this time is `out` all tensors arranged in the following shape: `loss[n]` By `target` Tensor with shaped arrangements:

```text
out = [loss[0], loss[1], ..., loss[N-1]]
```

`out` The shape of `target` The same.

#### 3: Loss aggregation with reduction ('mean' or 'sum')

First calculate the sum of valid weights:

```text
total_weight = sum( w[y[n]] for n in range(N) )
```

Then output the scalar according to the reduction mode:

| reduction | Output out |
|-----------|---------|
| 'none' | The shape is the same as `target`, each element is `loss[n]` |
| 'mean' | `sum(loss[n]) / total_weight` |
| 'sum'  | `sum(loss[n])` |

`total_weight` Only effective when `reduction != 'none'` Valid for the current time.

### Input-output relationship

- `input` shape: `(C,)` or `(N, C)` or `(N, C, d1, d2, ...)`
- `target` shape: `()` or `(N,)` or `(N, d1, d2, ...)`
- `weight` shape: `(C,)`
- `out` shape:
  - `reduction='none'` When shape is the same as `target`
  - Otherwise, it is a scalar `(1,)` or `()`
- `total_weight` shape:
  - `reduction='none'` Meaningless when there is no input (no need for comparison)
  - Otherwise, it is a scalar

## 3. API Specification

### Prototype

```python
cann_bench.nll_loss(Tensor input, Tensor target, Tensor weight, str reduction="mean", int ignore_index=-100) -> (Tensor out, Tensor total_weight)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| input | Tensor | Required | Input log-probabilities tensor |
| target | Tensor | Required | Target category index (hard labels) |
| weight | Tensor | Required | Scaling weights for each category |
| reduction | string | "mean" | Loss aggregation method ('none') \| 'mean' \| 'sum') |
| ignore_index | int | -100 | Ignored target label indices |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| out | When reduction='none', it is the same as target; otherwise, it is a scalar | The same as the input. | Loss value |
| total_weight | Scalar | The same as the input. | Sum of valid weights |

### Data Types

| input dtype | target dtype | weight dtype | Output dtype |
|---------|-------------|-------------|-----------|
| float32 | int64 / int32 | float32 | float32 |
| float16 | int64 / int32 | float16 | float16 |
| bfloat16 | int64 / int32 | bfloat16 | bfloat16 |

### Constraints

- `input` Should be log-probabilities (values after log_softmax), usually negative or 0
- `target` Value range of elements is `[0, C)` Or equal to `ignore_index`
- `weight` Shape must be `(C,)`, and the dtype and `input` The output dtype must be consistent with...
- `reduction` Only supports `"none"`,`"mean"`,`"sum"`
- `ignore_index` The specified target values do not participate in loss calculation

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `N`(Batch size, 0th dimension of input) | 1 ~ 2097152 | cases.csv measured results for 1 ~ 1, 000, 003 |
| `C`(Number of categories, 1th dimension of input) | 2 ~ 16384 | cases.csv measured for 2 to 16384 |
| Additional spatial dimensions `d_i`(2th dimension and above of input) | 1 ~ 1024 | cases.csv measured for 3 to 1024 |
| `rank(input)`(Number of dimensions of input) | 2 ~ 5 | cases.csv has been tested on dimensions ranging from 2 to 5. |
| `rank(target)` | rank(input)-1 | Missing C dimension |
| `reduction` | "none" / "mean" / "sum" | Covers all three types of cases.csv |
| `ignore_index` | Any value of int64 | cases.csv measured against -100 / -1 / 0 / 10 / 50 / 100 |

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**:

1. Mean relative error (MERE): The mean relative error across the sampling points.

```text
MERE = avg(abs(actual - golden) / (abs(golden) + 1e-7))
```

2. Maximum relative error (MARE): The maximum relative error across the sampling points.

```text
MARE = max(abs(actual - golden) / (abs(golden) + 1e-7))
```

**Pass Criteria**:

| Data Types | FLOAT16 | BFLOAT16 | FLOAT32 |
|----------|---------|----------|---------|
| **Pass Threshold** | 2^-10 | 2^-7 | 2^-13 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

## 5. Standard Golden Code

```python
#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import torch
import torch.nn.functional as F


def nll_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    reduction: str = "mean",
    ignore_index: int = -100,
):
    """NLLLoss's reference implementation for PyTorch.

    Calculate loss using torch.nn.functional.nll_loss (supports 1D/2D/high-dimensional inputs),
    and additionally return total_weight in a structure that aligns with NPU's output.

    Args:
        input: Log-probabilities tensor.
        target: Category index tensor.
        weight: Category weight tensor, shape (C,).
        reduction: "none" | "mean" | "sum"
        ignore_index: Ignored target values.

    Returns:
        Tuple (out, total_weight).
    """
    # PyTorch NLLLoss requires int64 indices; the operator also accepts int32.
    target = target.to(torch.long)
    out = F.nll_loss(
        input,
        target,
        weight=weight,
        reduction=reduction,
        ignore_index=ignore_index,
    )

    # total_weight: Sum of weights corresponding to valid targets
    # Meaningless when reduction='none', but to ensure the output structure is consistent with NPU, a scalar 0 is returned
    if reduction == "none":
        total_weight = torch.zeros((), dtype=input.dtype, device=input.device)
    else:
        valid_mask = target != ignore_index
        if valid_mask.any():
            valid_targets = target[valid_mask].flatten()
            total_weight = weight.index_select(0, valid_targets).sum().to(input.dtype)
        else:
            total_weight = torch.zeros((), dtype=input.dtype, device=input.device)

    return out, total_weight
```

## Call method of 6. NPU

Based on `pta.py` The call template in, NPU side uses ATen API:

```python
import torch
import torch_npu

input_npu = input_tensor.npu()
target_npu = target_tensor.to(torch.int64).npu()
weight_npu = weight_tensor.npu()

reduction_map = {"none": 0, "mean": 1, "sum": 2}
reduction_int = reduction_map[reduction]

out_npu, total_weight_npu = torch.ops.aten.nll_loss_forward(
    input_npu, target_npu, weight_npu, reduction_int, ignore_index
)

out = out_npu.cpu()
total_weight = total_weight_npu.cpu()
```

Note:
- `target` required. `int64` Type
- `reduction` Need to be converted to integers (0 / 1 / 2)
- `torch.ops.aten.nll_loss_forward` Return `(out, total_weight)` Tuple

## 7. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1024, 2048, dtype=torch.float32, device="npu").log_softmax(dim=1)
target = torch.randint(0, 2048, (1024,), dtype=torch.int64, device="npu")
weight = torch.ones(2048, dtype=torch.float32, device="npu")

loss = cann_bench.nll_loss(x, target, weight, reduction="mean", ignore_index=-100)
loss = cann_bench.nll_loss(x, target, weight, reduction="sum", ignore_index=-100)
loss = cann_bench.nll_loss(x, target, weight, reduction="none", ignore_index=-100)
```

### What is the relationship with CrossEntropyLoss?

```text
CrossEntropyLoss(input, target) = NLLLoss(log_softmax(input, dim=1), target)
```

Therefore, the input for NLLLoss should be log-probabilities, not the original logits.
