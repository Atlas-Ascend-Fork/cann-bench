# fused_causal_conv1d Operator API

## 1. Operator Overview

fused_causal_conv1d operator performs operations on sequences**Causal one-dimensional convolution**Combines features such as APC (Automatic Prefix Caching), MTP (Speculative Decoding), residual connection, in-place update, and optional silu activation. Compared to standard causal_conv1d, this operator adds APC cache reuse, PD parallel processing, and optional residual connection features.

**Main Use Cases**:
- Causal one-dimensional convolution in large model inference (e.g., Mamba/State Space Model)
- Fusion convolution calculation under variable-length sequences, speculative decoding, and APC cache scenarios
- Fusion Convolution Module in Transformer Inference Acceleration

**Operator Characteristics**:
- Difficulty level: L3 (Convolution)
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
  - `cache_indices` The value in the element does not guarantee to be in ascending order, and the values are not unique (unless they are equal `pad_slot_id`), it is necessary to ensure that the maximum value is less than or equal to `conv_states.shape[0]`.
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
import random
import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed: int):
    """Set the global random seed to ensure cross-machine determinism."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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
    """Entry to the Torch Golden reference implementation for fused_causal_conv1d."""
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
    """CPU Golden reference implementation for FusedCausalConv1d."""
    if x.ndim == 3:
        flattened = True
        bsz, seq_len_3d, dim = x.shape
        x = x.view(-1, dim)
        if query_start_loc is None:
            query_start_loc = torch.arange(
                0, (bsz + 1) * seq_len_3d, step=seq_len_3d,
                dtype=torch.int32, device=x.device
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
            read_cache_line = cache_indices[batch_idx, initial_state_idx[batch_idx]].item()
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
            cached_state = conv_states[read_cache_line][:offset + width - 1]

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
                assert boundary_idx > 0
                wc = cache_indices[batch_idx, idx_first + chunk]
                conv_states[wc][-(width - 1):] = padded_input[boundary_idx : boundary_idx + width - 1]

        # Step 3: Causal Convolution
        result = F.conv1d(
            padded_input.transpose(0, 1).unsqueeze(0),
            weight.transpose(0, 1).unsqueeze(1),
            bias=None, stride=1, padding=0, groups=dim,
        ).squeeze(0).transpose(0, 1)

        # Pangu v2: Set initial padding section to zero
        if conv_mode == 1:
            assert num_computed_tokens is not None
            last_reset_idx = width - 1 - num_computed_tokens[batch_idx].item()
            last_reset_idx = min(max(last_reset_idx, 0), seq_len)
            result[:last_reset_idx] = 0

        result = result + seq_x if residual else result

        if activation is not None:
            if activation not in [None, "silu"]:
                raise NotImplementedError("activation only supports None or 'silu'")
            result = F.silu(result)

        out[start_idx:end_idx] = result
        if inplace:
            x[start_idx:end_idx] = out[start_idx:end_idx]

    if inplace:
        return (x if not flattened else x.view(bsz, -1, dim), conv_states)
    return (out if not flattened else out.view(bsz, -1, dim), conv_states)


def FusedCausalConv1d_Golden(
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
    """Unified entry for FusedCausalConv1d Golden."""
    return causal_conv1d_golden(
        x=x, weight=weight, conv_states=conv_states,
        query_start_loc=query_start_loc, cache_indices=cache_indices,
        max_query_len=max_query_len, pad_slot_id=pad_slot_id,
        num_accepted_tokens=num_accepted_tokens,
        num_computed_tokens=num_computed_tokens,
        block_idx_first_scheduled_token=block_idx_first_scheduled_token,
        block_idx_last_scheduled_token=block_idx_last_scheduled_token,
        initial_state_idx=initial_state_idx,
        B_size=B_size, conv_mode=conv_mode, inplace=inplace,
        residual=residual, activation=activation,
    )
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
