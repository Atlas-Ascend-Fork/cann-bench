# kv_rms_norm_rope_cache_v2 Operator API

## 1. Operator Overview

For the tail part of the input tensor (kv), split it into the left half for rms_norm calculation, and the right half for rope calculation. Then scatter the calculation results into two caches respectively.

**Main Use Cases**:
- Depth network normalization layer
- Stabilization of large model training
- Batch/Layer/RMS normalization

**Operator Characteristics**:
- Difficulty level: L3 (Normalization)
- 12 inputs, 4 outputs, 3 attribute parameters
- Optional attributes: epsilon, cache_mode, is_output_kv

## 2. Operator Definition

### Formula

**interleaveRope**

$$
x=kv[...,Dv:]
$$

$$
x1=x[...,::2]
$$

$$
x2=x[...,1::2]
$$

$$
x\_part1=torch.cat((x1,x2),dim=-1)
$$

$$
x\_part2=torch.cat((-x2,x1),dim=-1)
$$

$$
y=x\_part1*cos+x\_part2*sin
$$

**rmsNorm**

$$
x=kv[...,:Dv]
$$

$$
square\_x=x*x
$$

$$
mean\_square\_x=square\_x.mean(dim=-1,keepdim=True)
$$

$$
rms=torch.sqrt(mean\_square\_x+epsilon)
$$

$$
y=(x/rms)*gamma
$$

## 3. API Specification

### Prototype

```python
cann_bench.kv_rms_norm_rope_cache_v2(Tensor kv, Tensor gamma, Tensor cos, Tensor sin, Tensor index, Tensor k_cache, Tensor ckv_cache, Tensor k_rope_scale, Tensor c_kv_scale, Tensor k_rope_offset, Tensor c_kv_offset, Tensor v, float epsilon=1e-5, string cache_mode="Norm", bool is_output_kv=false) -> (Tensor k_cache, Tensor ckv_cache, Tensor k_rope, Tensor c_kv)
```

### Input Parameters

| Parameter | Input/Output | Description | Usage Instructions | Data Types | Data format | Dimension (shape) | Discontinuous Tensor |
|--------|----------|------|---------|---------|---------|------------|-------------|
| kv | Input | Input data used in the formula to separate RMSNorm data Dv and RoPE data Dk | Shape only supports 4 dimension [Bkv, N, Skv, D], D = Dk + Dk; does not support empty Tensors | FLOAT16, BFLOAT16 | ND | 4 | Supported |
| gamma | Input | Weights used in the formula for RMSNorm calculation | Consistent with the kv data type, shape is 1 dimension [Dv]; does not support empty Tensors | FLOAT16, BFLOAT16 | ND | 1 | Supported |
| cos | Input | Cosine transformation data used in the formula for RoPE calculation | Consistent with the kv data type, shape is 4 dimension [Bkv, 1, Skv, Dk] or [Bkv, 1, 1, Dk]; does not support empty Tensors | FLOAT16, BFLOAT16 | ND | 4 | Supported |
| sin | Input | Sinusine transformation data used in the formula for RoPE calculation | Consistent with the kv data type, shape is consistent with cos; does not support empty Tensors | FLOAT16, BFLOAT16 | ND | 4 | Supported |
| index | Input | Used to specify the specific index position for writing to the cache, -1 indicates skipping updates | In Norm mode, shape is 2 dimension [Bkv, Skv]; in PA_BNSD and PA_NZ, it is 1 dimension [Bkv * Skv]; in PA_BLK_BNSD and PA_BLK_NZ, it is 1 dimension [Bkv * ceil_div(Skv, BlockSize)] | INT64 | ND | 1-2 | Supported |
| k_cache | Input/Output | Pre-applied K cache, input and output reuse the same address | In non-quantization scenarios, dtype is consistent with kv; in quantization scenarios, dtype is INT8; PA series shape is [BlockNum, BlockSize, N, Dk], Norm scenario shape is [Bcache, N, Scache, Dk]; does not support empty Tensors | FLOAT16, BFLOAT16, INT8 | ND | 4 | Supported |
| ckv_cache | Input/Output | Pre-requested V cache, reuse of input and output at the same address | In non-quantization scenarios, dtype is consistent with kv; in quantization scenarios, dtype is INT8; PA series shape is [BlockNum, BlockSize, N, Dv], Norm scenario shape is [Bcache, N, Scache, Dv]; does not support empty Tensors | FLOAT16, BFLOAT16, INT8 | ND | 4 | Supported |
| k_rope_scale | Input | K quantization scaling, required when k_cache is a quantization type | shape should be 2 dimensions, [N, Dk], 1 dimensions, [Dk], or [1]; no empty Tensor supported | FLOAT32 | ND | 1-2 | Supported |
| c_kv_scale | Input | V quantization scaling, required when ckv_cache is a quantization type | shape should be 2 dimensions, [N, Dv], 1 dimensions, [Dv], or [1]; no empty Tensor supported | FLOAT32 | ND | 1-2 | Supported |
| k_rope_offset | Input | K quantization offset, required for asymmetric quantization | shape should be 2 dimensions, [N, Dk], 1 dimensions, [Dk], or [1]; no empty Tensor supported | FLOAT32 | ND | 1-2 | Supported |
| c_kv_offset | Input | V quantization offset, required for asymmetric quantization | shape should be 2 dimensions, [N, Dv], 1 dimensions, [Dv], or [1]; no empty Tensor supported | FLOAT32 | ND | 1-2 | Supported |
| v | Input | Optional V input; if None, then method_mode = 0 (kv concatenation); otherwise, method_mode = 1 (kv separation) | shape should be 4 dimensions, [Bkv, N, Skv, Dv]; no empty Tensor supported | FLOAT16, BFLOAT16 | ND | 4 | Supported |
| epsilon | Attributes | RMSNorm calculation prevents division by 0 | It is recommended to set to 1e-5 | DOUBLE | - | - | - |
| cache_mode | Attributes | Flag for choosing the cache format | Types include Norm, PA, PA_BNSD, PA_NZ, PA_BLK_BNSD, PA_BLK_NZ; it is recommended to set to Norm | CHAR* | - | - | - |
| is_output_kv | Attributes | Output control flag for k_rope and c_kv | If set to true, outputs k_rope and c_kv; it is recommended to set to false | BOOL | - | - | - |

### Output

| Parameter | Input/Output | Description | Usage Instructions | Data Types | Data format | Dimension (shape) | Discontinuous Tensor |
|--------|----------|------|---------|---------|---------|------------|-------------|
| k_cache | Input/Output | Updated K cache | Same shape and dtype as the input k_cache | FLOAT16, BFLOAT16, INT8 | ND | 4 | Supported |
| ckv_cache | Input/Output | Updated V cache | Same shape and dtype as the input ckv_cache | FLOAT16, BFLOAT16, INT8 | ND | 4 | Supported |
| k_rope | Output | Controlled by is_output_kv | When is_output_kv is true, output with shape [Bkv, N, Skv, Dk]; otherwise, output with the same shape as all 0. | FLOAT16, BFLOAT16 | ND | 4 | Supported |
| c_kv | Output | Controlled by is_output_kv | When is_output_kv is true, output with shape [Bkv, N, Skv, Dv]; otherwise, output with the same shape as all 0. | FLOAT16, BFLOAT16 | ND | 4 | Supported |


### Data Types

| kv dtype | gamma dtype | cos/sin dtype | index dtype | k_cache/ckv_cache dtype | k_rope/c_kv dtype |
|---------|------------|--------------|------------|------------------------|------------------|
| FLOAT16 | FLOAT16 | FLOAT16 | INT64 | FLOAT16 / BFLOAT16 / INT8 | FLOAT16 |
| BFLOAT16 | BFLOAT16 | BFLOAT16 | INT64 | FLOAT16 / BFLOAT16 / INT8 | BFLOAT16 |

### Constraints

- Explanation of shape format in parameter description:
    - Bkv is the batch size of the input kv, Skv is the sequence length of the input kv; the size is determined by user input and has no clear limitations.
    - N is the number of heads in the input kv. This operator is strongly related to the DeepSeekV3 network structure and only supports scenarios where N = 1. There are no scenarios where N is not 1.
    - D is the head dimension in the input kv. The data Dv required for rms_norm calculations and the data Dk required for RoPE calculations are derived from the D in the input kv. Therefore, the sizes of Dk and Dv must satisfy Dk + Dv = D. Additionally, Dk must comply with the rope rule. According to the rope rule, Dk must be even. If cache_mode is a scenario of NZ (cache_mode is PA_NZ, PA_BLK_NZ), then Dk and Dv must be aligned to 32B.
    - If cache_mode is a scenario of PA (cache_mode is PA, PA_BNSD, PA_NZ, PA_BLK_BNSD, PA_BLK_NZ), then BlockSize must be aligned to 32B.
    - Regarding the alignment to 32B, the alignment value is determined by the data type of the cache. Taking BlockSize as an example, if the data type of the cache is INT8, then BlockSize% 32 = 0; if the data type of the cache is FLOAT16 or BFLOAT16, then BlockSize% 16 = 0; if the data types of k_cache and ckv_cache are different, then BlockSize must satisfy both BlockSize% 32 = 0 and BlockSize% 16 = 0.
    - Bcache is the batch size of the input cache, and Scache is the sequence length of the input cache. The sizes are determined by the user in the scenario and have no clear limitations.
    - BlockNum is the number of memory blocks written to the cache, and the size is determined by the user in the scenario and has no clear limitations.
- Constraints related to index:
    - When cache_mode is Norm, the shape is 2 in dimensions [Bkv, Skv]. The value range for the index is [-1, Scache). Under different Bkv conditions, the value can be repeated.
    - When cache_mode is PA_BNSD or PA_NZ, the shape is 1 in dimensions [Bkv * Skv]. The value range for the index is [-1, BlockNum * BlockSize). The value cannot be repeated.
    - When cache_mode is PA_BLK_BNSD or PA_BLK_NZ, the shape is 1 in dimensions [Bkv * ceil_div(Skv, BlockSize)]. The value range for the index is [-1, BlockNum * BlockSize). The value / BlockSize cannot be repeated.
- Constraints related to the quantization scenario:
    - Conditions supported in the quantization scenario: 1. The data type of k_cache should be FLOAT16 or BFLOAT16, and the data type of ckv_cache should be INT8.
    - Conditions supported in the quantization scenario: 2. The data type of ckv_cache should be FLOAT16 or BFLOAT16, and the data type of k_cache should be INT8.
    - Conditions supported in the quantization scenario: 3. The data types of k_cache and ckv_cache are the same, which is INT8.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `Bkv`(Batch size of input kv) | 4 ~ 32 | The 0 dimension of the input kv |
| `N`(Number of heads in input kv) | 1 ~ 8 | The 1 dimension of the input kv, recommended N = 1 |
| `Skv`(Sequence length of input kv) | 1 ~ 512 | The 2 dimension of the input kv |
| `D`(Head dimension of input kv) | 192 | The 3 dimension of the input kv, D = Dk + Dv |
| `Dk`(RoPE dimension) | 64 | The RoPE calculation dimension extracted from D must be even |
| `Dv`(RMSNorm dimension) | 128 | The RMSNorm calculation dimension extracted from D, D - Dk |
| `BlockNum`(Number of cache blocks in the PA series) | 69 ~ 268 | The 0-th dimension of the cache in the PA series |
| `BlockSize`(Size of cache blocks in the PA series) | 8 ~ 32 | The 1-th dimension of the cache in the PA series, which must meet alignment constraints |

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
import torch
from einops import rearrange

def kv_rms_norm_rope_cache_v2(
    kv: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    index: torch.Tensor,
    k_cache: torch.Tensor,
    ckv_cache: torch.Tensor,
    k_rope_scale: torch.Tensor = None,
    c_kv_scale: torch.Tensor = None,
    k_rope_offset: torch.Tensor = None,
    c_kv_offset: torch.Tensor = None,
    v: torch.Tensor = None,
    epsilon: float = 1e-5,
    cache_mode: str = "Norm",
    is_output_kv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

    v_cache = ckv_cache
    k_scale = k_rope_scale
    v_scale = c_kv_scale
    k_offset = k_rope_offset
    v_offset = c_kv_offset
    tensor_v = v
    eps = epsilon

    ori_dtype = kv.dtype
    ori_k_cache_dtype = k_cache.dtype
    ori_v_cache_dtype = v_cache.dtype
    kv_dtype = kv.dtype

    tensor_v = tensor_v.to(torch.float32)

    kv = kv.to(torch.float32)
    gamma = gamma.to(torch.float32)
    cos = cos.to(torch.float32)
    sin = sin.to(torch.float32)

    kv_shape = kv.shape
    Bkv = kv_shape[0]
    Nkv = kv_shape[1]
    Skv = kv_shape[2]
    Dkv = kv_shape[3]

    v_dim = tensor_v.shape[3]
    k_dim = Dkv

    # b n s d -> b s n d
    kv = rearrange(kv, 'b n s d -> b s n d')
    cos = rearrange(cos, 'b n s d -> b s n d')
    sin = rearrange(sin, 'b n s d -> b s n d')

    if cache_mode == "Norm" and k_scale is None and v_scale is None:
        is_output_kv = False

    rms_in = kv
    v_in = tensor_v
    v_in = rearrange(v_in, 'b n s d -> b s n d')

    # RMS Norm
    v = rms_in / torch.sqrt(torch.mean(rms_in ** 2, dim=-1, keepdim=True) + eps)
    v = v * gamma

    # RoPE
    rope_dim = cos.shape[-1]
    rope_in = v[..., :rope_dim]
    k = rope_in.view(Bkv, Skv, Nkv, rope_dim // 2, 2) \
                .transpose(-1, -2) \
                .reshape(Bkv, Skv, Nkv, rope_dim)
    k1 = k[..., : k.shape[-1] // 2]
    k2 = k[..., k.shape[-1] // 2 :]
    rotate_half_k = torch.cat((-k2, k1), dim=-1)
    k_embed = (k * cos) + (rotate_half_k * sin)

    kv_out = torch.cat([k_embed, v[..., rope_dim:]], dim=-1)
    k_embed_out = rearrange(kv_out, 'b s n d -> b n s d').to(kv_dtype)

    if k_scale is not None:
        kv_out = kv_out * k_scale
    if k_offset is not None:
        kv_out = kv_out + k_offset
    if k_scale is not None:
        kv_out = torch.round(kv_out).clamp(-128, 127)
    k_embed = kv_out

    # tensor v
    v_out = rearrange(v_in, 'b s n d -> b n s d').to(kv_dtype)
    if v_scale is not None:
        v_in = v_in * v_scale
    if v_offset is not None:
        v_in = v_in + v_offset
    if v_scale is not None:
        v_in = torch.round(v_in).clamp(-128, 127)
    v = v_in

    if cache_mode == "PA_BNSD" or cache_mode == "PA":
        k_cache_shape = k_cache.shape
        v_cache_shape = v_cache.shape
        # b n s d -> (b s) n d
        k_cache = rearrange(k_cache, 'b s n d -> (b s)  n d')
        v_cache = rearrange(v_cache, 'b s n d -> (b s)  n d')
        k_embed = rearrange(k_embed, 'b s n d -> (b s)  n d')
        v = rearrange(v, 'b s n d -> (b s) n d')
        for batch in range(len(index)):
            if index[batch] == -1:
                continue
            k_cache[index[batch], :, :] = k_embed[batch, :, :].to(k_cache.dtype)
            v_cache[index[batch], :, :] = v[batch, :, :].to(v_cache.dtype)
        k_cache = rearrange(k_cache, '(b s) n d -> b s n d', b=k_cache_shape[0])
        v_cache = rearrange(v_cache, '(b s) n d -> b s n d', b=v_cache_shape[0])

    elif cache_mode == "PA_NZ":
        k_cache_shape = k_cache.shape
        v_cache_shape = v_cache.shape
        bn = k_cache_shape[0]
        block_size = k_cache_shape[1]
        dk = k_cache_shape[-1]
        dv = v_cache_shape[-1]
        dk0 = 32 if k_cache.dtype == torch.int8 else 16
        dv0 = 32 if v_cache.dtype == torch.int8 else 16
        dk1 = dk // dk0
        dv1 = dv // dv0
        num_head = k_cache_shape[2]
        k_cache = k_cache.reshape(bn, num_head, dk1, block_size, dk0)
        v_cache = v_cache.reshape(bn, num_head, dv1, block_size, dv0)
        k_embed = rearrange(k_embed, 'b s n d -> (b s)  n d')
        v = rearrange(v, 'b s n d -> (b s) n d')
        for batch in range(len(index)):
            index_value = index[batch]
            if index_value < 0:
                continue
            bn_id = index_value // block_size
            block_offset = index_value % block_size
            for i in range(dk1):
                k_cache[bn_id, :, i, block_offset, :] = \
                    k_embed[batch, :, i * dk0:(i + 1) * dk0].to(k_cache.dtype)
            for i in range(dv1):
                v_cache[bn_id, :, i, block_offset, :] = \
                    v[batch, :, i * dv0:(i + 1) * dv0].to(v_cache.dtype)
        k_cache = k_cache.reshape(k_cache_shape)
        v_cache = v_cache.reshape(v_cache_shape)

    elif cache_mode == "PA_BLK_BNSD":
        k_cache_shape = k_cache.shape
        v_cache_shape = v_cache.shape
        block_size = k_cache_shape[1]
        block_num = k_cache_shape[0]
        ceil_div_s = (Skv + block_size - 1) // block_size
        for batch in range(Bkv):
            for seq_id in range(ceil_div_s):
                seq_start = seq_id * block_size
                seq_end = Skv if seq_id == (ceil_div_s - 1) else (seq_id + 1) * block_size
                copy_len = seq_end - seq_start
                index_value = index[batch * ceil_div_s + seq_id]
                cache_b = index_value // block_size
                if index_value == -1:
                    continue
                k_cache[cache_b, :copy_len, :, :] = \
                    k_embed[batch, seq_start:seq_end, :, :].to(k_cache.dtype)
                v_cache[cache_b, :copy_len, :, :] = \
                    v[batch, seq_start:seq_end, :, :].to(v_cache.dtype)

    elif cache_mode == "PA_BLK_NZ":
        k_cache_shape = k_cache.shape
        v_cache_shape = v_cache.shape
        bn = k_cache_shape[0]
        block_size = k_cache_shape[1]
        dk = k_cache_shape[-1]
        dv = v_cache_shape[-1]
        dk0 = 32 if k_cache.dtype == torch.int8 else 16
        dv0 = 32 if v_cache.dtype == torch.int8 else 16
        dk1 = dk // dk0
        dv1 = dv // dv0
        num_head = k_cache_shape[2]
        k_cache = k_cache.reshape(bn, num_head, dk1, block_size, dk0)
        v_cache = v_cache.reshape(bn, num_head, dv1, block_size, dv0)
        ceil_div_s = (Skv + block_size - 1) // block_size
        for batch in range(Bkv):
            for seq_id in range(ceil_div_s):
                seq_start = seq_id * block_size
                seq_end = Skv if seq_id == (ceil_div_s - 1) else (seq_id + 1) * block_size
                copy_len = seq_end - seq_start
                index_value = index[batch * ceil_div_s + seq_id]
                cache_b = index_value // block_size
                if index_value == -1:
                    continue
                for n_idx in range(num_head):
                    for i in range(dk1):
                        k_cache[cache_b, n_idx, i, :copy_len, :] = \
                            k_embed[batch, seq_start:seq_end, n_idx, i * dk0:(i + 1) * dk0].to(k_cache.dtype)
                    for i in range(dv1):
                        v_cache[cache_b, n_idx, i, :copy_len, :] = \
                            v[batch, seq_start:seq_end, n_idx, i * dv0:(i + 1) * dv0].to(v_cache.dtype)
        k_cache = k_cache.reshape(k_cache_shape)
        v_cache = v_cache.reshape(v_cache_shape)

    else:
        v_cache = rearrange(v_cache, 'b n s d -> b s n d')
        k_cache = rearrange(k_cache, 'b n s d -> b s n d')
        for batch in range(index.shape[0]):
            for sdx in range(index.shape[1]):
                if index[batch][sdx] == -1:
                    continue
                v_cache[batch, index[batch][sdx], :, :] = v[batch, sdx, :, :].to(v_cache.dtype)
                k_cache[batch, index[batch][sdx], :, :] = k_embed[batch, sdx, :, :].to(k_cache.dtype)
        v_cache = rearrange(v_cache, 'b s n d -> b n s d')
        k_cache = rearrange(k_cache, 'b s n d -> b n s d')

    if is_output_kv:
        output_data = (
            k_cache.to(ori_k_cache_dtype),
            v_cache.to(ori_v_cache_dtype),
            k_embed_out.to(ori_dtype),
            v_out.to(ori_dtype),
        )
    else:
        output_data = (
            k_cache.to(ori_k_cache_dtype),
            v_cache.to(ori_v_cache_dtype),
            torch.zeros_like(k_embed_out).to(ori_dtype),
            torch.zeros_like(v_out).to(ori_dtype),
        )
    return output_data
```

## 6. Additional Information

### Examples

The following example demonstrates how to call it in `cache_mode="Norm"` and `cache_mode="PA"` two typical scenarios `cann_bench.kv_rms_norm_rope_cache_v2`.

```python
import torch
import torch_npu
import cann_bench

device = "npu:0"

Bkv, Nkv, Skv, Dkv = 8, 1, 256, 192
Dk = 64
Dv = Dkv - Dk

kv = torch.rand(Bkv, Nkv, Skv, Dkv, dtype=torch.float16, device=device)
v = torch.rand(Bkv, Nkv, Skv, Dv, dtype=torch.float16, device=device)
gamma = torch.rand(Dkv, dtype=torch.float16, device=device) * 0.5 + 0.5
cos = torch.rand(Bkv, Nkv, Skv, Dk, dtype=torch.float16, device=device) * 2 - 1
sin = torch.rand(Bkv, Nkv, Skv, Dk, dtype=torch.float16, device=device) * 2 - 1

BlockNum, BlockSize = 69, 32
index = torch.randint(-1, BlockNum * BlockSize, (Bkv * Skv,), dtype=torch.int64, device=device)

k_cache = torch.zeros(BlockNum, BlockSize, Nkv, Dkv, dtype=torch.float16, device=device)
ckv_cache = torch.zeros(BlockNum, BlockSize, Nkv, Dv, dtype=torch.float16, device=device)

k_cache, ckv_cache, k_rope, c_kv = cann_bench.kv_rms_norm_rope_cache_v2(
    kv, gamma, cos, sin, index, k_cache, ckv_cache,
    k_rope_scale=None, c_kv_scale=None,
    k_rope_offset=None, c_kv_offset=None,
    v=v,
    epsilon=1e-5,
    cache_mode="PA",
    is_output_kv=False,
)
```
