# AttentionUpdate Operator API

## 1. Operator Overview

Update the intermediate results lse and localOut two local variables from the PA (Prompt Attention)/IFA (Incremental Flash Attention) operator outputs on each SP (Sequence Parallel) domain to the global result. Combine multiple SP partitions' local softmax normalization factors and local attention outputs through Log-Sum-Exp reduction, to obtain the global attention output.

**Main Use Cases**:
- Combine attention results in the Sequence Parallel (SP) scenario
- Combine softmax reductions and attention outputs across SP domains during large model inference/training
- Post-processing of MLA (Multi-head Latent Attention) in DeepSeek and other MoE models

**Operator Characteristics**:
- Difficulty level: L2 (Attention)
- Dynamic input (tensorList), supports 2 output, 2 attribute parameters
- Supports input in ND format
- Attributes: update_type (Controls whether lseOut is output), sp (Sequence Parallelness)
- Input localOut supports FLOAT16 and BFLOAT16, with lse fixed as FLOAT32

## 2. Operator Definition

### Formula

Input $lse_i$(Local log-sum-exp for each SP domain) and $O_i$(Local attention output for each SP domain), combined to obtain the global result $O$ and $lse_m$:

$$
lse_{max} = \max_i lse_i
$$

$$
lse = \sum_i \exp(lse_i - lse_{max})
$$

$$
lse_m = lse_{max} + \log(lse)
$$

$$
O = \sum_i O_i \cdot \exp(lse_i - lse_m)
$$

where $i \in [0, sp-1]$ Represents the index of different SP domains

### Description

- When `update_type = 0` When: Only output the global attention output `out`, no output `lseOut`(lseOut is an empty tensor)
- When `update_type = 1` When: Output both the global attention output and the global lse `out` And the global lse `lseOut`
- Supports input of empty tensors (in scenarios where bsh = 0).

## 3. API Specification

### Prototype

```python
cann_bench.attention_update(Tensor lse, Tensor local_out, int update_type=0) -> (Tensor out, Tensor lse_out)
```

### Input Parameters

| Parameter | Input/Output | Description | Data Types | Data format | Dimension (shape) |
|--------|----------|------|---------|---------|------------|
| lse | Input | The local lse of each SP domain, where each SP domain provides a FLOAT32 tensor of shape [bsh], a total of sp such tensors. After stacking, there is [sp, bsh]. | FLOAT32 | ND | 2D |
| local_out | Input | Local attention output for each SP domain (stacked), each SP domain provides a tensor with shape [bsh, headDim], a total of sp tensors, stacked to form [sp, bsh, headDim] | FLOAT16 / BFLOAT16 | ND | 3D |
| update_type | Attributes | Controls whether to output lseOut, 0 indicates no output for lseOut, 1 indicates output of lseOut | INT64 | - | - |

### Output

| Parameter | Input/Output | Description | Data Types | Data format | Dimension (shape) |
|--------|----------|------|---------|---------|------------|
| out | Output | Updated global attention output | Consistent with local_out (FLOAT16 / BFLOAT16) | ND | [bsh, headDim] |
| lse_out | Output | Updated global lse (empty tensor when update_type = 0) | FLOAT32 | ND | [bsh] |

### Data Types

| lse dtype | local_out dtype | out dtype | lse_out dtype |
|-----------|----------------|-----------|--------------|
| float32 | float16 | float16 | float32 |
| float32 | bfloat16 | bfloat16 | float32 |

### Constraints

- lse only supports float32 type, local_out / out supports float16 and bfloat16 types
- The value range of headDim of local_out (last dimension) is [8, 512] and must be a multiple of 8
- The sp (the first dimension after the stack) represents the sequence parallelism. Atlas A2 / A3 products support [1, 128], while Ascend 950 series supports [1, 16].
- The bsh (batch × seqLen × headNum) dimension of all tensors must be consistent.
- Non-discontinuous tensors are not supported.
- Empty tensors are supported (bsh = 0).

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| sp (sequence parallelism). | 1 ~ 16 (950)/ 1 ~ 128 (A2/A3) | The 0 dimension of lse and local_out. |
| bsh (batch×seqLen×headNum) | 1 ~ 512000 | The 1 dimension of lse, and the 1 dimension of local_out. |
| headDim | 8 ~ 512, and divisible by 8. | The 2 dimension of local_out. |
| lse dtype | float32 | Only float32 is supported. |
| local_out dtype | float16, bfloat16 | Only float16 and bfloat16 are supported. |
| update_type | 0 or 1 | 0 = does not output lseOut, 1 = outputs lseOut. |

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**:

1. Mean relative error (MERE): The mean relative error across the sampling points.

   $$
   \text{MERE} = \text{avg}(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

2. Maximum relative error (MARE): The maximum relative error across the sampling points.

   $$
   \text{MARE} = \max(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

**Pass Criteria**:

| Data Types | FLOAT16 | BFLOAT16 | FLOAT32 | HiFLOAT32 | FLOAT8 E4M3 | FLOAT8 E5M2 |
|----------|---------|----------|---------|-----------|-------------|-------------|
| **Pass Threshold** | 2^-10 | 2^-7 | 2^-13 | 2^-11 | 2^-3 | 2^-2 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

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

from typing import List

import torch


def attention_update(
    lse: List[torch.Tensor], local_out: List[torch.Tensor], update_type: int = 0
):
    """
    Update the local lse for each SP domain to the global result for localOut.

    Formula:
        lse_max = max_i(lse_i)
        lse = sum_i(exp(lse_i - lse_max))
        lse_m = lse_max + log(lse)
        O = sum_i(O_i * exp(lse_i - lse_m))

    Args:
        lse: TensorList, each tensor has shape [bsh], dtype float32.
        local_out: TensorList, each tensor has shape [bsh, head_dim],
                   Data type either float16 or bfloat16.
        update_type: 0 indicates no output of lse_out (returning an empty tensor),
                     1 indicates output of lse_out.

    Returns:
        Tuple of (out, lse_out):
        - out: [bsh, head_dim], global entry output, data type consistent with local_out
        - lse_out: [bsh] float32,global lse update_type = 0 Time is empty
    """
    dtype = local_out[0].dtype

    # Stack tensor list → [sp, bsh] / [sp, bsh, head_dim]
    lse_stacked = torch.stack(lse, dim=0)  # [sp, bsh]
    local_out_stacked = torch.stack(local_out, dim=0).float()  # [sp, bsh, head_dim]

    # Step 1: lse_max = max_i(lse_i)
    lse_max, _ = torch.max(lse_stacked, dim=0)  # [bsh]

    # Step 2: lse = sum_i(exp(lse_i - lse_max))
    lse_sub = lse_stacked - lse_max.unsqueeze(0)  # [sp, bsh]
    lse_sub_exp = torch.exp(lse_sub)  # [sp, bsh]
    lse_sum = torch.sum(lse_sub_exp, dim=0)  # [bsh]

    # Step 3: lse_m = lse_max + log(lse)
    lse_out = lse_max + torch.log(lse_sum)  # [bsh]

    # Step 4: O = sum_i(O_i * exp(lse_i - lse_m))
    # Normalize shifted exponentials directly to avoid cancellation in lse_i - lse_out.
    lse_weight = (lse_sub_exp / lse_sum.unsqueeze(0)).unsqueeze(2)  # [sp, bsh, 1]
    out = torch.sum(local_out_stacked * lse_weight, dim=0)  # [bsh, head_dim]

    if update_type == 0:
        lse_out = torch.zeros(0)

    return out.to(dtype), lse_out
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

sp = 2
bsh = 256
head_dim = 128

lse = [torch.randn(bsh, dtype=torch.float32, device="npu") for _ in range(sp)]
local_out = [torch.randn(bsh, head_dim, dtype=torch.float16, device="npu") for _ in range(sp)]

out, lse_out = cann_bench.attention_update(lse, local_out, update_type=0)
# out shape: [256, 128]
# lse_out shape: torch.Size ([0]) (update_type = empty tensor when 0).
```
