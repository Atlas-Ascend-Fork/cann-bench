# ScatterPaKvCache Operator API

## 1. Operator Overview

Update the key and value at the specified position in KvCache. This operator writes the key/value tokens generated during the inference process into the Paged KV Cache according to the slotMapping index. The current test set covers PA_NZ (FRACTAL_NZ) format.

**Applicable Products**:

| Product | Whether it supports |
|------|:--------:|
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 training series products / Atlas A3 inference series products | √ |
| Atlas A2 training series products / Atlas A2 inference series products | √ |
| Atlas 200I / 500 A2 inference products | × |

**Operator Characteristics**:
- Difficulty level: L2 (Attention)
- 5 inputs (key, key_cache, slot_mapping, value, value_cache), 2 outputs (key_cache, value_cache)
- Attributes parameters of 1 (cache_mode)
- In-place update of cache tensors

## 2. Operator Definition

### Description

In the PA_NZ scenario, for each token $i$key[i] and value[i] are written to the corresponding cache positions in FRACTAL_NZ format based on the slotMapping index.

```text
key:       [batch * seq_len, num_head, k_head_size]
value:     [batch * seq_len, num_head, v_head_size]
keyCache:  [num_blocks, num_head * k_head_size // last_dim_k, block_size, last_dim_k]
valueCache:[num_blocks, num_head * v_head_size // last_dim_v, block_size, last_dim_v]
slotMapping:[batch * seq_len]
cacheMode: "PA_NZ"

last_dim_k = 32 / sizeof(dtypeKey)
last_dim_v = 32 / sizeof(dtypeValue)
(k_head_size * sizeof(dtypeKey)) % 32 == 0
(v_head_size * sizeof(dtypeValue)) % 32 == 0
```

The dtype of key and value must be consistent.

### Formula

$$
\text{block\_index} = \lfloor \text{slot\_mapping}[i] / \text{block\_size} \rfloor
$$

$$
\text{block\_offset} = \text{slot\_mapping}[i] \mod \text{block\_size}
$$

Reshape key[i] into a one-dimensional array and write it using lastDim slicing:

$$
\text{key\_cache}[\text{block\_index}][k][\text{block\_offset}][:] = \text{key\_flat}[k \cdot \text{lastDim} : (k+1) \cdot \text{lastDim}]
$$

Where lastDim is the size of the last dimension in NZ format (float16/bfloat16 corresponds to 16, int8 corresponds to 32). Skip this token if slot_mapping[i] < 0.

## 3. API Specification

### Prototype

```python
cann_bench.scatter_pa_kv_cache(Tensor key, Tensor key_cache, Tensor slot_mapping, Tensor value, Tensor value_cache, string cache_mode="PA_NZ") -> (Tensor key_cache, Tensor value_cache)
```

### Input Parameters

| Parameter | Input/Output | Description | Usage Instructions | Data Types | Data format | Dimension (shape) | Discontinuous Tensor |
|--------|----------|------|---------|---------|---------|------------|-------------|
| key | Input | Key values to be updated, key values of multiple tokens in the current step | 3D Tensor [batch*seq_len, num_head, k_head_size] | FLOAT16/BFLOAT16/INT8 | ND | 3 | Not supported |
| key_cache | Input/Output | Key cache that needs to be updated | 4D Tensor [numBlocks, NH*HS/lastDim, blockSize, lastDim], FRACTAL_NZ arrangement | Consistent with the key | ND | 4 | Not supported |
| slot_mapping | Input | Storage offset of each token in the cache | 1D Tensor [batch*seq_len], value range [0, numBlocks*blockSize-1] | INT32/INT64 | ND | 1 | Not supported |
| value | Input | Value to be updated, value of multiple tokens in the current step | 3D Tensor [batch*seq_len, num_head, v_head_size] | Consistent with the key | ND | 3 | Not supported |
| value_cache | Input/Output | Value cache that needs to be updated | 4D Tensor [numBlocks, NH*VHS/lastDim, blockSize, lastDim], FRACTAL_NZ arrangement | Consistent with the key | ND | 4 | Not supported |
| cache_mode | Attributes | Memory arrangement format of keyCacheRef and valueCacheRef | Fixed as "PA_NZ" | STRING | - | - | - |

### Output

| Parameter | Input/Output | Description | Usage Instructions | Data Types | Data format | Dimension (shape) | Discontinuous Tensor |
|--------|----------|------|---------|---------|---------|------------|-------------|
| key_cache | Output | Updated key cache tensor | Shape and dtype consistent with input key_cache | Consistent with the key | ND | 4 | Not supported |
| value_cache | Output | Updated value cache tensor | Shape and dtype consistent with input value_cache | Consistent with the key | ND | 4 | Not supported |

### Data Types

Data types supported by PA_NZ scenario Atlas A2 / A3:

| key dtype | key_cache dtype | slot_mapping dtype | value dtype | value_cache dtype |
|-----------|----------------|-------------------|-------------|-------------------|
| float16 | float16 | int32/int64 | float16 | float16 |
| bfloat16 | bfloat16 | int32/int64 | bfloat16 | bfloat16 |
| int8 | int8 | int32/int64 | int8 | int8 |

### Constraints

- Data types of key, value, keyCacheRef, and valueCacheRef must be consistent
- Value range of slotMapping is [0, num_blocks * block_size - 1], and elements within slotMapping must not repeat; correctness is not guaranteed in case of duplicates
- Shape of the first two dimensions of key and value must be the same
- The second last dimension of keyCacheRef and valueCacheRef (blockSize) must be less than UINT16_MAX
- k_head_size * sizeof(dtype) and v_head_size * sizeof(dtype) must be byte-aligned with 32
- last_dim_k = 32 / sizeof(dtypeKey), last_dim_v = 32 / sizeof(dtypeValue)

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| numTokens (batch * seq_len) | 1 ~ 32708 | 0 dimension of key/value/slot_mapping |
| numHeads | 1 ~ 257 | Number of attention heads |
| k_head_size | 16 ~ 288 | Key dimension per head, must be byte-aligned with 32 |
| v_head_size | 16 ~ 288 | Value dimension per head, must be byte-aligned with 32 |
| numBlocks | 1 ~ 13271 | Number of cache blocks |
| blockSize | 2 ~ 257 | Token capacity per block, must be less than UINT16_MAX |
| key/value dtype | float16, bfloat16, int8 | Atlas A2/A3 |
| slot_mapping dtype | int32, int64 | Index type |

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

| Data Types | FLOAT16 | BFLOAT16 | INT8 |
|----------|---------|----------|------|
| **Pass Threshold** | 2^-10 | 2^-7 | Exact match |

Since ScatterPaKvCache is a pure data transfer operation (no computation), it should theoretically match exactly (zero tolerance).

## 5. Standard Golden Code

```python
import copy
import torch

def scatter_pa_kv_cache(
    key: torch.Tensor,
    key_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    value: torch.Tensor,
    value_cache: torch.Tensor,
    cache_mode: str = "PA_NZ",
) -> tuple:
    key_cache_golden = copy.deepcopy(key_cache)
    value_cache_golden = copy.deepcopy(value_cache)

    block_size = key_cache.shape[2]
    lastDim_k = key_cache.shape[3]
    lastDim_v = value_cache.shape[3]
    num_head = key.shape[1]
    k_head_size = key.shape[2]
    v_head_size = value.shape[2]

    for i, slot in enumerate(slot_mapping):
        if slot < 0:
            continue
        block_index = slot // block_size
        block_offset = slot % block_size

        token_key = key[i].reshape(num_head * k_head_size)
        for k in range(num_head * k_head_size // lastDim_k):
            key_cache_golden[block_index][k][block_offset][:] = token_key[k * lastDim_k: k * lastDim_k + lastDim_k]

        token_value = value[i].reshape(num_head * v_head_size)
        for v in range(num_head * v_head_size // lastDim_v):
            value_cache_golden[block_index][v][block_offset][:] = token_value[v * lastDim_v: v * lastDim_v + lastDim_v]

    return key_cache_golden, value_cache_golden
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

key = torch.randn(16, 8, 128, dtype=torch.bfloat16, device="npu")
key_cache = torch.randn(17, 64, 8, 16, dtype=torch.bfloat16, device="npu")
slot_mapping = torch.arange(16, dtype=torch.int32, device="npu")
value = torch.randn(16, 8, 128, dtype=torch.bfloat16, device="npu")
value_cache = torch.randn(17, 64, 8, 16, dtype=torch.bfloat16, device="npu")

key_cache_out, value_cache_out = cann_bench.scatter_pa_kv_cache(
    key, key_cache, slot_mapping, value, value_cache,
    cache_mode="PA_NZ"
)
```
