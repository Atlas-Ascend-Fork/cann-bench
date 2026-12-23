# FusedCausalConv1d Operator API

## 1. Operator Overview

FusedCausalConv1d operator performs operations on sequences**Causal one-dimensional convolution**Combines features such as APC (Automatic Prefix Caching), MTP (Speculative Decoding), residual connection, in-place update, and optional silu activation. Compared to standard causal_conv1d, this operator adds APC cache reuse, PD parallel processing, and optional residual connection features.

**Main Use Cases**:
- Causal one-dimensional convolution in large model inference (e.g., Mamba/State Space Model)
- Fusion convolution calculation under variable-length sequences, speculative decoding, and APC cache scenarios
- Fusion Convolution Module in Transformer Inference Acceleration

**Operator Characteristics**:
- Difficulty level: L4 (Convolution)
- 10 input tensors (including optional inputs), 2 outputs, 8 attribute parameters
- Supports input in ND format
- Support in-place updates `x` (`inplace=True`)

## 2. Operator Definition

### Formula

Set $K$ For convolution kernel width,$L$ For the sequence length of the current batch,$dim$ For feature dimension,$batchId$ For the index of the variable-length sequence being processed,$C$ is `conv_states` For the cache space length (`conv_states.size(1)`),$B$ For the block size of APC (`block_size`). Perform the following operations on each input batch: $x$ For each batch, the following operations are performed:

**1 cache read**

Cache line index:

$$
readCacheLine = \begin{cases}
cache\_indices[batchId, \; initial\_state\_idx[batchId]], & \text{APC mode} \\
cache\_indices[batchId], & \text{non-APC mode with cache\_indices present} \\
batchId, & \text{otherwise}
\end{cases}
$$

- First calculation (`num_computed_tokens[batchId] == 0`):
  $$
  cachedState[i, dim] = 0, \quad 0 \leq i < K-1
  $$
  $$
  offset = 0
  $$

- Speculative decoding mode (`num_accepted_tokens` Present):
  $$
  offset = numAcceptedTokens[batchId] - 1
  $$
  $$
  cachedState[i, dim] = convStates[readCacheLine][i, dim], \quad 0 \leq i < offset + K - 1
  $$

- Default mode:
  $$
  offset = C - (K - 1)
  $$
  $$
  cachedState[i, dim] = convStates[readCacheLine][i, dim], \quad 0 \leq i < offset + K - 1
  $$

**2) Cache concatenation**

$$
paddedInput[i, dim] =
\begin{cases}
cachedState[i, dim], & 0 \leq i < offset + K - 1 \\
x[i - (offset + K - 1), dim], & offset + K - 1 \leq i < offset + K - 1 + L
\end{cases}
$$

**3) Cache update**

$$
Len = offset + K - 1 + L
$$
$$
M = \min(C, \; Len)
$$

$$
writeCacheLine = \begin{cases}
cache\_indices[batchId, \; idxLast], & \text{APC mode} \\
cache\_indices[batchId], & \text{non-APC mode with cache\_indices present} \\
batchId, & \text{otherwise}
\end{cases}
$$

$$
convStates[writeCacheLine][C - M + i, dim] = paddedInput[Len - M + i, dim], \quad i = 0, 1, \dots, M-1
$$

**4) Offset cropping**

$$
x'[i, dim] = paddedInput[i + offset, dim], \quad 0 \leq i < K - 1 + L
$$

**5) APC cache filling (in APC mode)**

$$
seqCompletedOffsetToken = numComputedTokens[batchId] \mod B
$$
$$
seqCompletedOffset = B - seqCompletedOffsetToken
$$
$$
seqEndOffset = (L - seqCompletedOffset) \mod B
$$

$$
lastFullBlockTokenIndex = \begin{cases}
L - seqEndOffset - B, & seqEndOffset = 0 \\
L - seqEndOffset, & \text{otherwise}
\end{cases}
$$

$$
nBlockToFill = idxLast - idxFirst
$$

For each $chunk = 0, 1, \dots, nBlockToFill - 1$:

$$
boundaryIdx = lastFullBlockTokenIndex - (nBlockToFill - chunk - 1) \times B
$$

$$
convStates[cacheIndices[batchId, \; idxFirst + chunk]][C-(K-1)+j, \; dim] = x'[boundaryIdx + j, \; dim], \quad j = 0, \dots, K-2
$$

**6) Causal 1-dimensional convolution**

$$
y[i, dim] = \sum_{k=0}^{K-1} w[k, dim] \cdot x'[i + k, dim], \quad i = 0, 1, \dots, L-1
$$

**7) Zero padding reset (`conv_mode == 1` And `num_computed_tokens` Not empty)**

$$
resetIdx = \min\!\Big(\max\!\big(K - 1 - numComputedTokens[batchId], \; 0\big), \; L\Big)
$$

$$
y[i, dim] = 0, \quad 0 \leq i < resetIdx
$$

**8) Residual connection (optional)**

$$
y[i, dim] = x[i, dim] + y[i, dim]
$$

**9) Activation function (only supports silu, optional)**

$$
y[i, dim] = silu(y[i, dim])
$$

## 3. API Specification

### Prototype

```python
cann_bench.fused_causal_conv1d(
    Tensor x,
    Tensor weight,
    Tensor conv_states,
    Tensor query_start_loc,
    Tensor cache_indices,
    Tensor num_accepted_tokens,
    Tensor num_computed_tokens,
    Tensor block_idx_first_scheduled_token,
    Tensor block_idx_last_scheduled_token,
    Tensor initial_state_idx,
    int64 pad_slot_id=-1,
    int64 max_query_len=-1,
    int64 residual_connection=1,
    int64 block_size=128,
    int64 conv_mode=1,
    bool inplace=False,
    string activation="none",
    int64 run_mode=0
) -> (Tensor y, Tensor conv_states)
```

### Input Parameters

| Parameter | Input/Output | Description | Usage Instructions | Data Types | Data format | Dimension (shape) | Discontinuous Tensor |
|--------|----------|------|---------|---------|---------|------------|-------------|
| x | Input/Output | Input sequence;`inplace=True` In-place update | 2D `[cuSeqLen, dim]` Or 3D `[batch, seqLen, dim]`;`dim` Multiple of 16 | BFLOAT16/FLOAT16 | ND | 2D/3D | Supported (dimensionality, stride = 1) |
| weight | Input | Causal 1D convolution kernel | `K ∈ {3,4,5,6}`, does not support empty Tensors | Same as x | ND | `[K, dim]` | Supported |
| conv_states | Input/Output | Historical token cache, updated in-place | Does not support empty Tensors;`stateLen = K-1+m` | Same as x | ND | `[..., stateLen, dim]` | Supported (dimensionality, stride = 1) |
| query_start_loc | Optional inputs | Starting offset for each sequence in 2D scenarios | Cannot be omitted in 2D;`query_start_loc[0]=0`, with the last term being `cuSeqLen`; supports empty last batch | INT32 | ND | `[batch+1]`, batch ∈ [1, 4096] | Supported |
| cache_indices | Optional inputs | Cache slot index | 1D indicates non-APC; 2D indicates APC enabled; cannot be omitted when APC is enabled | INT32 | ND | `[batch]` or `[batch, maxNumBlocks]` | Supported |
| initial_state_mode | Optional inputs | Padding strategy for each sequence | **Currently not supported** | INT32 | ND | `[batch]` | Supported |
| bias | Optional inputs | Convolutional bias | **Currently not supported** | Same as x | ND | `[dim]` | Supported |
| num_accepted_tokens | Optional inputs | Number of tokens accepted per batch for speculative decoding | Value range `[1, seqlen]`; indicates non-speculative mode | INT32 | ND | `[batch]` | Supported |
| num_computed_tokens | Optional inputs | Total number of tokens processed in the current batch | Cannot be empty when the first token of Pangu V2 is processed | INT32 | ND | `[batch]` | Supported |
| block_idx_first_scheduled_token | Optional inputs | First scheduling block index of APC | Cannot be empty when APC is enabled | INT32 | ND | `[batch]` | Supported |
| block_idx_last_scheduled_token | Optional inputs | Last scheduling block index of APC | Cannot be empty when APC is enabled | INT32 | ND | `[batch]` | Supported |
| initial_state_idx | Optional inputs | Index for reading the initial state of APC | Cannot be empty when APC is enabled | INT32 | ND | `[batch]` | Supported |
| activation | Input | Type of activation function | Supported `"none"` / `"silu"` / `"swish"` | STR | - | - | - |
| pad_slot_id | Input | Invalid slot ID, skip the corresponding batch | Only sequences that do not participate in the calculation are supported `x` Beginning or ending of the line | INT64 | - | - | - |
| run_mode | Input | 0=prefill, 1=decode | Historical legacy fields, not currently supported | INT64 | - | - | - |
| max_query_len | Input | Maximum sequence length | -1 indicates automatic derivation; ≥ 9 is considered prefill, [1,8] is considered decode | INT64 | - | - | - |
| residual_connection | Input | Whether there is a residual connection | 0 = No, 1 = Output y is added to input x | INT64 | - | - | - |
| block_size | Input | Block size of APC | Typical values for 128 / 256 | INT64 | - | - | - |
| conv_mode | Input | Convolution implementation mode | 0 = Qwen3 - Next community version; 1 = Pangu V2 | INT64 | - | - | - |
| inplace | Input | Whether to update x in place | `True` Write the result back to x at that time;`False` Output through y at that time | BOOL | - | - | - |

### Output

| Parameter | Input/Output | Description | Usage Instructions | Data Types | Data format | Dimension (shape) | Discontinuous Tensor |
|--------|----------|------|---------|---------|---------|------------|-------------|
| y | Output | Convolution calculation result | Same as the input `x` Shape is consistent | Same as x | ND | Same as input | Supported |
| conv_states | Output | Updated cache status | Same as the input `conv_states` Shape is consistent | Same as x | ND | Same as input | Supported |

### Data Types

| x / weight / conv_states dtype | index tensors dtype | y / conv_states dtype |
|-------------------------------|---------------------|-----------------------|
| bfloat16 | int32 | bfloat16 |
| float16 | int32 | float16 |

### Constraints

- **Deterministic computation**
  - This operator is defaulted to a deterministic implementation. Non-deterministic implementations are not supported for now.

- **Input value range**
  - The range of input values for operator parameters is `inf`/`-inf`/`nan`If the input range/intermediate calculation results exceed the data type range of float16/bfloat16, the validity of the output result cannot be determined.

- **Input shape restrictions**
  - `x`,`weight`,`conv_states` Empty tensors are not supported.
  - `dim` It must be an integer multiple of 16, within the range of `[64, 16384]`.
  - `weight` The 0th dimension (convolution kernel width) $K$is only supported in `{3, 4, 5, 6}`.
  - `conv_states` of `stateLen == K - 1 + m`:
    - prefill scenarios `m = 0`;
    - decode / PD parallel processing scenarios `m ∈ [0, 7]`Correspondingly, `num_accepted_tokens` The value.
  - `cache_indices` The value in the element does not guarantee to be in ascending order, and the values are not unique (unless they are equal `pad_slot_id`Non-pad elements must meet the following requirements. `0 <= index < conv_states.shape[0]`The non-pad indices in a two-dimensional table are distinct across the entire table; it is not sufficient to ensure distinctness within each row. The input constructor uses a globally random arrangement, and the capacity of the state slots must be at least equal to the total number of elements in the table.
  - `query_start_loc` The values of the elements are in ascending order, and the value range is `0 ~ cuSeqLen`The first term must be 0, and the last term must be equal to it. `cuSeqLen`.
  - `num_accepted_tokens` The value range of the element is `1 ~ seqlen`.
  - `x` and `conv_states` In the discontinuous case, the stride of the last dimension (dim dimension) must be 1.

- **Other input parameter restrictions**
  - `block_size` Must be greater than or equal to 2.
  - When APC is enabled (`cache_indices` For 2D, it is necessary to provide `block_idx_first_scheduled_token`,`block_idx_last_scheduled_token` And `initial_state_idx`and for each batch $i$:
    - `initial_state_idx[i] <= block_idx_first_scheduled_token[i] + 1`
    - `initial_state_idx[i] <= block_idx_last_scheduled_token[i]`
    - `block_idx_first_scheduled_token[i] <= block_idx_last_scheduled_token[i]`
  - `num_accepted_tokens` that is not None, the value must meet the following requirements:`num_accepted_tokens[i] >= 1`.
  - In the Pangu V2 mode (`conv_mode = 1`) Below, first run `num_computed_tokens` cannot be None.

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `cuSeqLen`(Total number of 2D tokens) | 1 ~ 2097152 | Document constraints |
| `batch`(Number of batches) | 1 ~ 4096 | Document constraints |
| `seqLen`(Length of a single 3D batch) | 1 ~ 2097152 | Cases: Actual measurement range |
| `dim`(Feature dimensions) | 64 ~ 16384 | Must be a multiple of 16 |
| `K`(Convolutional kernel width) | 3 / 4 / 5 / 6 | - |
| `stateLen` | K-1 ~ K-1+7 | prefill takes K - 1, decode/ PD takes K - 1 +m |
| `block_size` | 128 / 256 | Typical values |
| `conv_mode` | 0 / 1 | 0=Qwen3-Next, 1=Pangu V2 |
| `residual_connection` | 0 / 1 | - |
| `inplace` | False / True | - |
| `activation` | "none" / "silu" / "swish" | Only silu is effective in practice |
| `max_query_len` | -1 or 1 ~ 1048576 | -1 indicates automatic derivation |
| `pad_slot_id` | Values other than -1 or valid slots | Used to skip invalid batches |

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**:

1. Mean relative error (MERE): The mean relative error across the sampling points.

   $$
   \text{MERE} = \text{avg}\left(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}}\right)
   $$

2. Maximum relative error (MARE): The maximum relative error across the sampling points.

   $$
   \text{MARE} = \max\left(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}}\right)
   $$

**Pass Criteria**:

| Data Types | FLOAT16 | BFLOAT16 | FLOAT32 | HiFLOAT32 | FLOAT8 E4M3 | FLOAT8 E5M2 |
|----------|---------|----------|---------|-----------|-------------|-------------|
| **Pass Threshold** | 2^-10 | 2^-7 | 2^-13 | 2^-11 | 2^-3 | 2^-2 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

## 5. Standard Golden Code

```python

# Portions of causal_conv1d_golden were adapted from Ascend/op-plugin.
# Reference source (comparison revision):
# https://github.com/Ascend/op-plugin/blob/3d6726621b6fc15cb1972522d9e3ec0b770bf03f/test/test_custom_ops/test_npu_fused_causal_conv1d.py
# The original adaptation revision was not recorded.
# This project adapts the wrapper, input preparation and reference integration.
# The upstream file has no separate license header; its repository LICENSE follows.
# Upstream license: https://github.com/Ascend/op-plugin/blob/3d6726621b6fc15cb1972522d9e3ec0b770bf03f/LICENSE
#
# rom PyTorch:
#
# Copyright (c) 2020, Huawei Technologies Co., Ltd
# Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
# Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
# Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
# Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
# Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
# Copyright (c) 2011-2013 NYU                      (Clement Farabet)
# Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
# Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
# Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#
# 3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
#    and IDIAP Research Institute nor the names of its contributors may be
#    used to endorse or promote products derived from this software without
#    specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

import random
import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================
# Cann-bench Golden entry
# ============================================================


def fused_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    num_computed_tokens: Optional[torch.Tensor] = None,
    block_idx_first_scheduled_token: Optional[torch.Tensor] = None,
    block_idx_last_scheduled_token: Optional[torch.Tensor] = None,
    initial_state_idx: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
    pad_slot_id: int = -1,
    run_mode: int = 0,
    max_query_len: int = -1,
    residual_connection: int = 1,
    block_size: int = 128,
    conv_mode: int = 1,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FusedCausalConv1d for Torch Golden

    Args:
        x, weight, conv_states: Main input size
        query_start_loc, cache_indices: Longer/ APC Assisted Panage
        num_accepted_tokens:              Speculation decode accept token numbers
        num_computed_tokens:              Token counts calculated
        block_idx_first_scheduled_token:  APC Start block index
        block_idx_last_scheduled_token:   APC End block index
        initial_state_idx:                APC Initial state index
        activation:                       Activate function name (None / "none"/ "silu"/ "swish")
        pad_slot_id:                      Invalid slot ID
        run_mode:                         0 = continuous prefill, 1 = longer prefill (not used in golden)
        max_query_len:                    Maximum sequence length
        residual_connection:              Whether or not to connect with the gap (0/ 1)
        block_size:                       Block size of APC
        conv_mode:                        0 = standard, 1 =Pangu v2
        inplace:                          Whether to update x in place

    Returns:
        (out, conv_states): Output grid and updated conv_states
    """
    act = None
    if activation is not None and activation.lower() not in ("none", ""):
        if activation.lower() in ("silu", "swish"):
            act = "silu"
        else:
            raise NotImplementedError(f"activation {activation} not supported")

    return causal_conv1d_golden(
        x=x,
        weight=weight,
        conv_states=conv_states,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        max_query_len=max_query_len,
        pad_slot_id=pad_slot_id,
        num_accepted_tokens=num_accepted_tokens,
        num_computed_tokens=num_computed_tokens,
        block_idx_first_scheduled_token=block_idx_first_scheduled_token,
        block_idx_last_scheduled_token=block_idx_last_scheduled_token,
        initial_state_idx=initial_state_idx,
        B_size=block_size,
        conv_mode=conv_mode,
        inplace=inplace,
        residual=bool(residual_connection),
        activation=act,
    )


# ============================================================
# Pre-processing assistance: Set the random seed
# ============================================================


def set_seed(seed: int):
    """
    Set the global random seed to ensure cross-machine determinism.

    Args:
        seed: Integer seeds (usually used example id)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # torch_npu, npu.manual_seed_all, and seed_all are called only in the NPU environment.
    # The API is retained here; it can be enabled as needed during actual use.


# ============================================================
# Pre-processing assistance: Generate query_start_loc
# ============================================================


def generate_query_start_loc(
    batch_size: int,
    total_tokens: int,
    max_query_len: int,
    contain_zero_seqlen_batch_num: int = 0,
) -> torch.Tensor:
    """
    Generates query_start_loc, Shape= (batch_size + 1,) dtype=int32.

    Constraints:
    - End of contain_zero_seqlen_batch_num for a watch seqLen fixed to 0
    - At least one of the other bats seqLen = max_query_len
    - All the bats. seqLen == sync, corrected by elderman == total_tokens

    Args:
        batch_size:                    Watch Total
        total_tokens:                  Total token
        max_query_len:                 Each watch upper limit of sequence length
        contain_zero_seqlen_batch_num: seqLen = 0 set the number of watches

    Returns:
        query_start_loc: torch.Tensor, shape=(batch_size+1,), dtype=int32
    """
    assert batch_size >= 1
    assert max_query_len <= total_tokens
    assert 0 <= contain_zero_seqlen_batch_num < batch_size

    nonzero_slots = batch_size - contain_zero_seqlen_batch_num
    assert nonzero_slots >= 1
    assert total_tokens <= nonzero_slots * max_query_len

    lengths = torch.zeros(batch_size, dtype=torch.int32)
    available_indices = torch.arange(nonzero_slots)

    # Zero-length batches must sit at the tail (assertion below). Choose
    # the max-length batch from the non-tail slots only, and recompute the
    # factual zero count: tokens left after Step 1 may be fewer than the
    # remaining nonzero slots, and those slots stay zero (e.g. total_tokens
    # == max_query_len with contain_zero estimated as 0).
    head_slots = max(nonzero_slots - contain_zero_seqlen_batch_num, 1)
    idx = int(torch.randint(0, head_slots, (1,)).item())
    lengths[idx] = max_query_len
    remaining = total_tokens - max_query_len
    contain_zero_seqlen_batch_num = batch_size - (1 + min(remaining, nonzero_slots - 1))
    # The recomputed zero count may exceed the caller estimate; if the
    # chosen idx now falls inside the (larger) tail-zero region, swap it
    # with the first non-tail slot so zero batches stay at the tail.
    if (
        contain_zero_seqlen_batch_num > 0
        and idx >= batch_size - contain_zero_seqlen_batch_num
    ):
        swap = available_indices[0].item()
        if swap == idx and len(available_indices) > 1:
            swap = available_indices[1].item()
        lengths[swap] = lengths[idx]
        lengths[idx] = 0
        idx = swap

    # Step 2: Place the remaining non-zero batches in 1 first
    for i in available_indices.tolist():
        if i == idx:
            continue
        if remaining > 0:
            lengths[i] = 1
            remaining -= 1

    # Step 3: Randomly supplement the remaining tokens
    while remaining > 0:
        candidates = torch.where(
            (lengths[:nonzero_slots] < max_query_len)
            & (torch.arange(nonzero_slots) != idx)
        )[0]
        i = candidates[torch.randint(0, len(candidates), (1,))].item()
        max_add = min(max_query_len - lengths[i].item(), remaining)
        add = torch.randint(1, max_add + 1, (1,)).item()
        lengths[i] += add
        remaining -= add

    assert (lengths == 0).sum().item() == contain_zero_seqlen_batch_num
    assert (lengths == max_query_len).sum().item() >= 1
    assert lengths.sum().item() == total_tokens

    if contain_zero_seqlen_batch_num > 0:
        assert torch.all(lengths[-contain_zero_seqlen_batch_num:] == 0)

    query_start_loc = torch.zeros(batch_size + 1, dtype=torch.int32)
    query_start_loc[1:] = torch.cumsum(lengths, dim=0)
    return query_start_loc


# ============================================================
# Main pre-processing function (corresponding to the original executor L477 - 488 + L542 - 726)
# ============================================================


def prepare_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    query_start_loc: Optional[torch.Tensor],
    cache_indices: Optional[torch.Tensor],
    num_accepted_tokens: Optional[torch.Tensor],
    num_computed_tokens: Optional[torch.Tensor],
    block_idx_first_scheduled_token: Optional[torch.Tensor],
    block_idx_last_scheduled_token: Optional[torch.Tensor],
    initial_state_idx: Optional[torch.Tensor],
    pad_slot_id: int,
    run_mode: int,
    max_query_len: int,
    block_size: int,
    case_id: int,
    device: str = "cpu",
) -> dict:
    """
    Preprocesses: extrapolate meta-information, randomly bind input sheets, move to target.

    Corresponds to executor init_by_input_data():
    - L477 - 488: extrapolate xdim / batch_size / m
    - L542 - 726: set_seed + Construct query_start_loc / cache_indices/
                num_accepted_tokens / num_computed_tokens / APC Index /
                pad_slot_id Injecting + Move

    Args:
        x, weight, conv_states: Main input grid (read from kwargs)
        query_start_loc:             Original query_start_loc (for None)
        cache_indices:               slot Index (1D or 2D)
        num_accepted_tokens:         Speculation decode accept token numbers
        num_computed_tokens:         Calculated number of tokens (APC/ Pangu v2)
        block_idx_first / last_...: APC block range index
        initial_state_idx:           Index for reading the initial state of APC
        pad_slot_id:                 Invalid watch slot ID
        run_mode:                    0 = continuous prefill; 1 = longer prefill
        max_query_len:               Maximum sequence length (-1 for automatic extrapolation)
        block_size:                  Block size of APC
        case_id:                     Example id (for set_seed)
        device:                      Destination string (e. g. "cpu" or "npu: 0 ")

    Returns:
        dict, which contains all input sheets and properties that are bound and moved to device:
        {
          "x", "weight", "conv_states", "query_start_loc",
          "cache_indices", "num_accepted_tokens", "num_computed_tokens",
          "block_idx_first_scheduled_token", "block_idx_last_scheduled_token",
          "initial_state_idx", "pad_slot_id",
          "batch_size", "xdim", "m",
        }
    """
    # ── L477 - 488: Derive meta-information ──────────────────────────────────────────────
    xdim = x.ndim
    if xdim == 3:
        batch_size = x.shape[0]
    elif query_start_loc is not None:
        batch_size = query_start_loc.shape[0] - 1
    else:
        # When query_start_loc is None, derive batch_size based on total_tokens and max_query_len
        total_tokens = x.shape[0]
        if max_query_len is not None and max_query_len > 0:
            batch_size = max(1, (total_tokens + max_query_len - 1) // max_query_len)
        else:
            batch_size = 1
    width = weight.shape[0]
    m = max(0, conv_states.shape[1] - width + 1)

    # ── L542: Set the random seed ────────────────────────────────────────────────
    set_seed(case_id)

    # ── L544 - 546: Ensure pad_slot_id is valid (negative numbers or exceeding the range of conv_states)────
    if 0 <= pad_slot_id < conv_states.shape[0]:
        pad_slot_id = conv_states.shape[0] + 10

    # ── L551 - 603: Construct query_start_loc and seq_lens ───────────────────────
    total_tokens = x.shape[0] if xdim == 2 else x.shape[0] * x.shape[1]

    if xdim == 2:
        if max_query_len is None or max_query_len == -1:
            max_query_len_act = (x.shape[0] + batch_size - 1) // batch_size
        else:
            max_query_len_act = max(
                max_query_len, (total_tokens + batch_size - 1) // batch_size
            )

        if run_mode == 0:
            # Continuous prefill: Fixed total_tokens, irregular distribution of batch seqLen
            # Zero-length tail batches are only possible when the remaining
            # batches can still hold every token: keep the capacity
            # invariant total_tokens <= nonzero_slots * max_query_len.
            zero_num = 0
            if batch_size > 5 and (batch_size - 2) * max_query_len_act >= total_tokens:
                zero_num = 2
            query_start_loc = generate_query_start_loc(
                batch_size=batch_size,
                total_tokens=total_tokens,
                max_query_len=max_query_len_act,
                contain_zero_seqlen_batch_num=zero_num,
            ).to(torch.int32)
            seq_lens = torch.diff(query_start_loc)
        else:
            # Variable length prefill: Random seqLen, allows for batch 0 ~ 2 to seqLen = 0
            if batch_size == 1:
                seq_lens = torch.tensor([max_query_len_act], dtype=torch.int32)
            else:
                seq_lens = torch.randint(
                    low=1,
                    high=max_query_len_act + 1,
                    size=(batch_size,),
                    dtype=torch.int32,
                )
            num_zero_tail = torch.randint(0, min(3, batch_size), ()).item()
            if num_zero_tail > 0:
                seq_lens[-num_zero_tail:] = 0
            query_start_loc = torch.zeros(batch_size + 1, dtype=torch.int32)
            query_start_loc[1:] = torch.cumsum(seq_lens, dim=0)
            cu_seq_len = query_start_loc[-1].item()
            # Regen x (shape varies with seqLen)
            x = torch.empty((cu_seq_len, x.shape[1]), dtype=x.dtype).uniform_(-5.0, 5.0)
    else:
        # 3D input: Fixed for each batch seqLen
        seq_lens = torch.full((batch_size,), fill_value=x.shape[1], dtype=torch.int32)

    enAPC = cache_indices is not None and cache_indices.ndim == 2

    # Non-pad cache slots must be distinct across the complete block table.
    # Sharing across sequences would introduce order-dependent state writes.
    if cache_indices is not None:
        num_slots = conv_states.shape[0]
        required_slots = batch_size
        if cache_indices.ndim == 2:
            required_slots *= cache_indices.shape[1]
        elif cache_indices.ndim != 1:
            raise ValueError("cache_indices must have one or two dimensions")
        if num_slots < required_slots:
            raise ValueError(
                f"conv_states has {num_slots} slots but cache_indices requires "
                f"{required_slots} globally distinct slots"
            )
        cache_indices = torch.randperm(num_slots, dtype=torch.int32)[:required_slots]
        if enAPC:
            cache_indices = cache_indices.reshape(batch_size, -1)

    # ── L619 - 627: Constrained num_accepted_tokens ─────────────────────────────
    if num_accepted_tokens is not None:
        for i in range(batch_size):
            if seq_lens[i] == 0:
                num_accepted_tokens[i] = torch.tensor([1], dtype=torch.int32)
            else:
                num_accepted_tokens[i] = torch.randint(
                    1, min(seq_lens[i].item(), m + 1) + 1, (1,)
                )

    # ── L629 - 636: Constrained num_computed_tokens ─────────────────────────────
    if num_computed_tokens is not None:
        num_computed_tokens = torch.randint(
            low=0,
            high=2 * block_size + 1,
            size=(batch_size,),
            dtype=torch.int32,
        )

    # ── L637 - 658: Generation of APC indices ────────────────────────────────────────────
    if enAPC:
        seqlens_safe = torch.clamp(seq_lens, min=1)
        block_idx_first_scheduled_token = num_computed_tokens // block_size
        block_idx_last_scheduled_token = (
            num_computed_tokens + seqlens_safe - 1
        ) // block_size
        initial_state_index = []
        for batch_idx in range(batch_size):
            block_idx_first = block_idx_first_scheduled_token[batch_idx].item() + 1
            idx = torch.randint(low=0, high=max(block_idx_first, 1), size=(1,)).item()
            initial_state_index.append(idx)
        initial_state_idx_t = torch.tensor(initial_state_index, dtype=torch.int32)
        initial_state_idx = torch.minimum(
            initial_state_idx_t, block_idx_last_scheduled_token
        )

    # ── L660 - 674: pad_slot_id is ineffective for batch injection ────────────────────────────
    use_pad_slot_id = True
    if batch_size > 4 and use_pad_slot_id and cache_indices is not None:
        invalid_batch_choice = random.choice([0, 1, 2])
        batch_invalid_num = random.randint(0, batch_size // 4)
        batch_invalid_num_tail = random.randint(3 * batch_size // 4, batch_size - 1)
        if invalid_batch_choice == 0:
            cache_indices[:batch_invalid_num] = pad_slot_id
        elif invalid_batch_choice == 1:
            cache_indices[batch_invalid_num_tail:] = pad_slot_id
        else:
            cache_indices[:batch_invalid_num] = pad_slot_id
            cache_indices[batch_invalid_num_tail:] = pad_slot_id

    # ── L676 - 726: All tensors moved to target device ────────────────────────────────
    def to_dev(t):
        return t.to(device) if t is not None else None

    return {
        "x": to_dev(x),
        "weight": to_dev(weight),
        "conv_states": to_dev(conv_states),
        "query_start_loc": to_dev(query_start_loc),
        "cache_indices": to_dev(cache_indices),
        "num_accepted_tokens": to_dev(num_accepted_tokens),
        "num_computed_tokens": to_dev(num_computed_tokens),
        "block_idx_first_scheduled_token": to_dev(block_idx_first_scheduled_token),
        "block_idx_last_scheduled_token": to_dev(block_idx_last_scheduled_token),
        "initial_state_idx": to_dev(initial_state_idx),
        "pad_slot_id": pad_slot_id,
        "batch_size": batch_size,
        "xdim": xdim,
        "m": m,
    }


# ============================================================
# Input preprocessing for cann-bench (get_input)
# ============================================================


def get_input(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    num_computed_tokens: Optional[torch.Tensor] = None,
    block_idx_first_scheduled_token: Optional[torch.Tensor] = None,
    block_idx_last_scheduled_token: Optional[torch.Tensor] = None,
    initial_state_idx: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
    pad_slot_id: int = -1,
    run_mode: int = 0,
    max_query_len: int = -1,
    residual_connection: int = 1,
    block_size: int = 128,
    conv_mode: int = 1,
    inplace: bool = False,
    **kwargs,
) -> tuple:
    """Based on prepare_inputs, cann-bench creates a valid and binding input mass.

    value_range in cases.yaml cannot express the query_start_loc monomodity, Cache Index Valid Scope, etc.
    Complicated binding, and therefore re-constraint through get_input after frame generation of the grid.
    """
    case_id = kwargs.get("case_id", 1)
    device = kwargs.get("device", "cpu")
    prepared = prepare_inputs(
        x=x,
        weight=weight,
        conv_states=conv_states,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        num_accepted_tokens=num_accepted_tokens,
        num_computed_tokens=num_computed_tokens,
        block_idx_first_scheduled_token=block_idx_first_scheduled_token,
        block_idx_last_scheduled_token=block_idx_last_scheduled_token,
        initial_state_idx=initial_state_idx,
        pad_slot_id=pad_slot_id,
        run_mode=run_mode,
        max_query_len=max_query_len,
        block_size=block_size,
        case_id=case_id,
        device=device,
    )
    return (
        prepared["x"],
        prepared["weight"],
        prepared["conv_states"],
        prepared["query_start_loc"],
        prepared["cache_indices"],
        prepared["num_accepted_tokens"],
        prepared["num_computed_tokens"],
        prepared["block_idx_first_scheduled_token"],
        prepared["block_idx_last_scheduled_token"],
        prepared["initial_state_idx"],
    )


# ============================================================
# Golden implementation: Causal convolution
# ============================================================


def causal_conv1d_golden(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    max_query_len: int = -1,
    pad_slot_id: int = -1,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    num_computed_tokens: Optional[torch.Tensor] = None,
    block_idx_first_scheduled_token: Optional[torch.Tensor] = None,
    block_idx_last_scheduled_token: Optional[torch.Tensor] = None,
    initial_state_idx: Optional[torch.Tensor] = None,
    B_size: int = 128,
    conv_mode: int = 1,
    inplace: bool = False,
    residual: bool = True,
    activation: Optional[str] = None,
) -> tuple:
    """
    CPU Golden reference implementation for FusedCausalConv1d.

    Args:
        x:                               Enter the number of sheets, Shape=(cu_seq_len, dim) or (B, S, dim)
        weight:                          Volta core, Shape = (width, dim)
        conv_states:                     KV Status Cache, Shape=(num_slots, state_len, dim)
        query_start_loc:                 Each watch starts token position, Shape=(B+) 1,)
        cache_indices:                   Cache slot index, shape=(B,) or (B, max_blocks)
        max_query_len:                   Max. Serial Length (-1 indicates no limit)
        pad_slot_id:                     Invalid slot ID (jumping matching watch)
        num_accepted_tokens:             Speculation decodes every watch accepts token numbers, shape=(B,)
        num_computed_tokens:             Token numbers calculated (APC/Pangu v2), Shape=(B,)
        block_idx_first_scheduled_token: APC First Schedule Block Index, Shape=(B,)
        block_idx_last_scheduled_token:  APC Last Schedule Block Index, Shape=(B,)
        initial_state_idx:               APC Initial state read index, Shape=(B,)
        B_size:                          APC block size, default 128
        conv_mode:                       1 =Pangu v2 (first token plus zero); 0 = standard
        inplace:                         Whether to update x in place
        residual:                        Whether or not to add a disabled connection
        activation:                      Activate Functions (None or "silu")

    Returns:
        (out, conv_states): out share with x
    """
    # Processing of 3D inputs
    if x.ndim == 3:
        flattened = True
        bsz, seq_len, dim = x.shape
        x = x.view(-1, dim)
        if query_start_loc is None:
            query_start_loc = torch.arange(
                start=0,
                end=(bsz + 1) * seq_len,
                step=seq_len,
                dtype=torch.int32,
                device=x.device,
            )
    else:
        flattened = False

    cu_seq_len, dim = x.shape
    batch_size = query_start_loc.shape[0] - 1
    width = weight.size(0)
    assert conv_states.size(1) >= width - 1

    apc_enabled = block_idx_last_scheduled_token is not None
    out = torch.zeros_like(x)

    for batch_idx in range(batch_size):
        start_idx = query_start_loc[batch_idx].item()
        end_idx = query_start_loc[batch_idx + 1].item()
        seq_len = end_idx - start_idx
        seq_x = x[start_idx:end_idx]

        if seq_len == 0:
            continue

        # APC pattern: Calculation of each index
        if apc_enabled:
            seq_completed_offset_token = num_computed_tokens[batch_idx].item() % B_size
            seq_completed_offset = B_size - seq_completed_offset_token
            seq_end_offset = (seq_len - seq_completed_offset) % B_size
            last_full_block_token_index = seq_len - seq_end_offset
            if seq_end_offset == 0:
                last_full_block_token_index -= B_size
            idx_first = block_idx_first_scheduled_token[batch_idx].item()
            idx_last = block_idx_last_scheduled_token[batch_idx].item()
            n_block_to_fill = idx_last - idx_first

            assert cache_indices is not None and cache_indices.ndim == 2
            read_cache_line = cache_indices[
                batch_idx, initial_state_idx[batch_idx]
            ].item()
            write_cache_line = cache_indices[batch_idx, idx_last].item()
        else:
            if cache_indices is not None:
                read_cache_line = cache_indices[batch_idx].item()
                write_cache_line = cache_indices[batch_idx].item()
            else:
                read_cache_line = batch_idx
                write_cache_line = batch_idx

        if read_cache_line == pad_slot_id:
            continue

        # Step 1: Read historical cache
        if num_computed_tokens is not None and num_computed_tokens[batch_idx] == 0:
            cached_state = torch.zeros((width - 1, dim), device=x.device, dtype=x.dtype)
            offset = 0
        else:
            if num_accepted_tokens is not None:
                accepted_tokens = num_accepted_tokens[batch_idx].item()
                assert 1 <= accepted_tokens <= seq_len
                offset = accepted_tokens - 1
            else:
                offset = conv_states.size(1) - (width - 1)
            cached_state = conv_states[read_cache_line][: offset + width - 1]

        padded_input = torch.cat([cached_state, seq_x], dim=0)

        # Step 2: Write running cache
        cache_len = min(conv_states.size(1), padded_input.size(0))
        conv_states[write_cache_line][-cache_len:] = padded_input[-cache_len:]

        padded_input = padded_input[offset:]

        # Step 2b: Write prefix cache (APC mode)
        if apc_enabled:
            for chunk in range(n_block_to_fill):
                boundary_idx = (
                    last_full_block_token_index - (n_block_to_fill - chunk - 1) * B_size
                )
                assert boundary_idx > 0, (
                    "Sequence length, block_idx_first/last_scheduled_token mismatched. "
                )
                write_cache_line = cache_indices[batch_idx, idx_first + chunk]
                conv_states[write_cache_line][-(width - 1) :] = padded_input[
                    boundary_idx : boundary_idx + width - 1
                ]

        # Step 3: Causal Convolution
        result = F.conv1d(
            padded_input.transpose(0, 1).unsqueeze(0),  # (1, dim, width-1+seq_len)
            weight.transpose(0, 1).unsqueeze(1),  # (dim, 1, width)
            bias=None,
            stride=1,
            padding=0,
            groups=dim,
        )
        result = result.squeeze(0).transpose(0, 1)
        # Pangu v2: Set initial padding section to zero
        if conv_mode == 1:
            assert num_computed_tokens is not None
            last_reset_idx = width - 1 - num_computed_tokens[batch_idx].item()
            last_reset_idx = min(max(last_reset_idx, 0), seq_len)
            result[:last_reset_idx] = 0

        result = result + seq_x if residual else result

        if activation is not None:
            if activation not in [None, "silu"]:
                raise NotImplementedError("activation supports only None or 'silu'")
            result = F.silu(result)

        out[start_idx:end_idx] = result
        if inplace:
            seq_x = out[start_idx:end_idx]
            x[start_idx:end_idx] = seq_x

    if inplace:
        return (x if not flattened else x.view(bsz, -1, dim), conv_states)
    return (out if not flattened else out.view(bsz, -1, dim), conv_states)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

dim = 512
width = 3
batch = 4
seq_len = 16
cu_seq_len = batch * seq_len
block_size = 128

dtype = torch.bfloat16
device = "npu"

x = torch.randn(cu_seq_len, dim, dtype=dtype, device=device)
weight = torch.randn(width, dim, dtype=dtype, device=device)
state_len = width - 1
conv_states = torch.randn(100, state_len, dim, dtype=dtype, device=device)

query_start_loc = torch.arange(0, cu_seq_len + 1, seq_len, dtype=torch.int32, device=device)
cache_indices = torch.arange(batch, dtype=torch.int32, device=device)
num_computed_tokens = torch.zeros(batch, dtype=torch.int32, device=device)

y, conv_states = cann_bench.fused_causal_conv1d(
    x, weight, conv_states,
    query_start_loc=query_start_loc,
    cache_indices=cache_indices,
    num_computed_tokens=num_computed_tokens,
    activation="silu",
    pad_slot_id=-1,
    max_query_len=-1,
    residual_connection=1,
    block_size=block_size,
    conv_mode=1,
    inplace=False,
)
```
