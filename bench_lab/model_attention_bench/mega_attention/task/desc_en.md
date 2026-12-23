# MegaAttentionDsl Operator API

## 1. Operator Overview

This operator is used for sparse attention decoding. It directly uses the compressed KV index selected from the upstream. Each decoding process writes the newly generated `T` KV records back to the Window. Then, for each Query, a maximum of 640 records are read from both the Window and the CMP cache pools. This completes the output projection and residual mixing. The entire process—pre-stage mHC, MXFP8 projection, RoPE, Window writing back, dual-page table sparsity MLA, output projection, and post-stage mHC—is completed within**Within one kernel** Completed internally.

| Unique performance scoring scenario | Specifications |
| --- | --- |
| Task | Dual-cache sparse attention decoding (CMP compression ratio: 2) |
| Input | Single rank`B=15`,`T=95`Each request has either 6 or 7 lines of Query, with the longest historical token length being 102397 |
| Projection | WqA, WqB, WKV, WoA, WoB are all part of MXFP8 and A8W8. The logical weights and MX scale are provided by the examples. |
| RoPE | FP32 is used throughout. `[T,32]` The compact coefficient means that each 32 pair acts on 64 rotation dimensions. |
| Sparse KV. | The Window 33 pages, CMP and 6003 pages, with each page having 128 rows. For each Query, the valid Window/CMP and TopK are each `128/512` |
| Output | 6 tensors and the updated Window. `kv_cache_out`.`mhc2_quant_mode=0`FFN receives BF16, and router/ FusedMatmul is outside the timing boundary. |

**Main Use Cases**:

- Reuse the low-latency decoding of upstream compressed KV indices.
- The inference engine carries attention and its preprocessing in a single kernel.

**Operator Characteristics**:

- Difficulty level: L5 (FusedComposite)
- Forty-four inputs (activation, residual, and coefficients, 5 group, MXFP8 weights, and scale, two quantization cache pools, two page tables and indices) and seven outputs (6 specifications and the updated Window).
- Combine two segments of mHC, 5, MXFP8 matrix projections, forward and reverse RoPE, Window quantization write-back, paging Gather and inverse quantization, and sparse softmax attention with each head sink.
- 64 attention heads share the same sparse KV group; each Query reads up to 640 records from two cache pools.
- The updated Window is derived from the 7th output. `kv_cache_out` Explicit return; the API does not specify in-place modification.

**Why L5**Large-weight handling, paging Gather, as well as the waiting time between Cube and Vector, collectively determine the overall core latency. Any changes in tiling, layout, or synchronization will have a cascading impact on the remaining stages' residency assumptions. The page table, index, TopK length, and write slots are all runtime inputs. The output must be updated accordingly after the content of the same set of buffers is changed.

## 2. Operator Definition

### Stage

| Stage | Calculations that must be completed |
| --- | --- |
| Anterior mHC | `MhcPost` Combine the previous branch and the four-way residual,`HcPre` Generate the layer-specific pre/post/comb coefficients, and mix the four-way residual with the input `previous_mix` Mix the four-way residual. Process the mixed result using RMSNorm and DynamicMxQuant in sequence |
| Attention Prologue | WqA generates 1280-dimensional Q-down, which is normalized to obtain the public output `qr_norm`Quantize this output using MX, and obtain 64 heads through WqB. WKV generates 512-dimensional KV. Quantize Q and the normalized KV to obtain RoPE, and quantize KV and write it into the specified physical slots `kv_cache_out` Middle `cache_index` Specified physical slots |
| Sparse MLA. | Parse two page tables per query. Read and inverse quantize the Window and CMP records, complete QK, softmax with each head sink, and PV. The Window lines written during the same call must be visible to the Queries that reference that line. |
| Attention Epilogue | Apply inverse RoPE and MX quantization to the MLA output. WoA projects each group of 8 heads from 4096 dimensions to 1024. Concatenate 8 groups to obtain 8192 dimensions, apply MX quantization, and project through WoB to 5120 dimensions. |
| Posterior mHC | Combine the Attention output and residual generated in the anterior stage with the post/comb output, and mix the new four-way residual with the pre-generated residual. This results in FFN and RMSNorm `y_ffn`Generate post, comb, and pre for use in subsequent layers |

### mathematical definition

Let the incoming branch be `x`, four-channel residual `R`.

**(1) for the first segment mHC**

$$
R'[j] = \mathrm{BF16}\left(post[j] \cdot x + \sum_i comb[i,j] \cdot R[i]\right)
$$

The current mixed activation is $\mathrm{BF16}\left(\sum_j previous\_mix[j] \cdot R'[j]\right)$The two sections use their respective `fn`scale, base, and gamma. Before entering MXFP8, FP32 accumulates from `post[j]·x` Start, and press `i=0,1,2,3` on FP32 and FMA. Each FMA is rounded only once, and the four-way residual is rounded to BF16 after the accumulation is complete.

Let `r=flatten(R')`The coefficient projection is:

$$
m = (fn \,\circ\, r) \,/\, \sqrt{\mathrm{mean}(r^2) + hc\_norm\_eps}
$$

The first 4 path is `sigmoid(m[:4]·scale[0]+base[:4])+hc_pre_eps`, the middle 4 path is `2·sigmoid(m[4:8]·scale[1]+base[4:8])`Finally, 16 path `m[8:]·scale[2]+base[8:]` The rear forms 4 × 4, and first perform softmax addition. `sinkhorn_eps` and column normalization, then `num_sinkhorn_iters-1` performs row normalization. The denominator of each normalization is incremented by `sinkhorn_eps`.

**(2) projection and RoPE**

All five projections are MXFP8 A8W8: the projection input activation is obtained through DynamicMxQuant `float8_e4m3fn`, with a weight of `float8_e4m3fn`The scale of MX is continuous, and that of ND is... `float8_e8m0fnu`, grouped by one set of elements along the K axis for each 32.

- WqA generates a Q-down of 1280 dimensions, which is transformed into a public output through RMSNorm `qr_norm`Quantize it with MX and obtain 64 Q heads through WqB.
- WKV generates a 512 dimension KV, which is normalized and then combined with Q for forward RoPE.

The forward RoPE operates on adjacent even and odd elements in the 64 dimension at the end of each head. For the `k` column `(cos,sin)` Divide `(u,v)` to `(u·cos−v·sin, v·cos+u·sin)`. Reverse the sine symbol within the kernel. The remaining 448 dimensions are passed directly.

**(3) Window is written back**

`kv_cache_out` to the input `kv_cache` On the basis of, replace `cache_index[t]` The specified physical row with the quantized version of `kv[t]`:

$$
kv\_cache\_out = kv\_cache,\qquad kv\_cache\_out[cache\_index[t]] = \mathrm{quantize}(kv[t])
$$

The bytes outside the write slot are the same as the input byte by byte. The Window row written in the same call must be visible to the Query that references that row.

**(4) Sparse MLA**

For the header `h` Valid KV records `vᵢ`, let `sᵢ = dot(qₕ,vᵢ)/sqrt(512)`The attention output is:

$$
o_h = \frac{\sum_i \exp(s_i) \cdot v_i}{\exp(sinks[h]) + \sum_i \exp(s_i)}
$$

A numerically stable softmax is used. PV receives the exponential term rounded to the nearest BF16, the denominator and PV are accumulated to maintain FP32, and the final Attention output is rounded to BF16. CPU Golden processes the Window first, then CMP, and the online softmax is updated once for each 128 column. The device implementation can choose the block division and reduction tree by itself. Duplicate indices contribute according to their frequency, and masked items are removed from both the numerator and denominator. If the valid items are empty, the Attention output for that header is zero.

**(5) Attention Epilogue and subsequent mHC**

Apply inverse RoPE and MX quantization to the MLA output. WoA projects each group of 8 heads from 4096 dimensions to 1024. Concatenate 8 groups to obtain 8192 dimensions, apply MX quantization, and project through WoB to 5120 dimensions. Use the earlier post/comb to merge the Attention output with the residual, then use the earlier pre to mix the four new residual streams and produce the result through FFN RMSNorm. `y_ffn`Simultaneously generate post, comb, and pre for use in subsequent layers.

### Dual-page table and cache

`B` Is the number of requests,`T` Is the total number of Query rows in this call.`W`,`C` Are the number of columns in the Window and CMP page tables respectively,`P`,`Q` Are the number of pages in the two physical cache pools (including the reserved page 0). These dimensions are all read from the actual input. The historical length of each request is `H[b] = cache_seqlens[b] - seqused_q[b]`, the `t` row is `position_ids[t] = H[b] + t - cu_seqlens_q[b]`.

For Query `t`, request number `b` Satisfy `cu_seqlens_q[b] <= t < cu_seqlens_q[b+1]`. Read the request boundary from the runtime input; do not assume that all requests are of equal length. For any candidate logical position `i`, use the page table to calculate `p=table[b,i//128]`,`r=i%128`, read `cache[p,r,0,:]`. Window and CMP use their own page tables, while TopK reads only within the valid column prefix.`cache_index[t]` Is already the physical row number, so it is taken directly when writing back. `divmod(cache_index[t],128)`.

| Cache records | Content and quantification |
| --- | --- |
| Window, 544 per row | The first 512 bytes are E4M3FN, and the last 32 bytes are 16 of BF16 scales. Every 32 values form a group, with the scale written as `2**ceil(log2(max(amax,1e-4)/448))` |
| CMP, 544 per row | The same FP8 encoding as Window, input is read-only. The compression ratio 2 refers to the sampling ratio of logical positions, and the record widths of both pools are the same |

Both cache pools retain the physical page 0. Evaluation input only considers the allocated and visible records as valid candidates. The logical position of CMP must also be less than `(position_ids[t]+1)//2`. The data generator converts invalid candidates into `-1`before the operator entry. Each Query TopK represents the length of the valid column prefix.`cache_seqlens` represents the logical length of KV for each request. The valid physical address must be parsed by the submitted operator within the call.

### Numerical example

**Reading and writing for Window.** The first Query in case 1 is located at `102397`.The first read index is `102270=798×128+126`The page table maps the logical page 798 to the physical page 1, and reads it. `[1,126,0,:]`.The current row is on the logical page 799, mapped to the physical page 2, and the write slot is `381=2×128+125`The last Window candidate reads this new record.

**CMP reading and causal boundary.** The upper bound of CMP for the same Query is `102398//2=51199`.If the candidate contains `257=2×128+1`, And `cmp_block_table[0,2]=3`, then read the CMP `[3,1,0,:]`The candidate 51199 has reached the exclusive upper bound of this row, and should be ignored.

## 3. API Specification

### Prototype

```python
mega_attention_dsl(Tensor x, Tensor residual, Tensor previous_mix, Tensor post_mix, Tensor comb_res_mix, Tensor fn, Tensor mix_scales, Tensor mix_bases, Tensor rmsnorm_weight, Tensor wqa, Tensor wqb, Tensor wkv, Tensor descale_wqa, Tensor descale_wqb, Tensor descale_wkv, Tensor norm_weight_qr, Tensor norm_weight_kv, Tensor rope_sin, Tensor rope_cos, Tensor cache_index, Tensor kv_cache, Tensor ori_sparse_indices, Tensor ori_block_table, Tensor ori_topk_length, Tensor sinks, Tensor cmp_kv, Tensor cmp_sparse_indices, Tensor cmp_block_table, Tensor cmp_topk_length, Tensor cu_seqlens_q, Tensor? metadata, Tensor woa, Tensor wob, Tensor descale_woa, Tensor descale_wob, Tensor ep_rope_sin, Tensor ep_rope_cos, Tensor mhc2_fn, Tensor mhc2_scales, Tensor mhc2_bases, Tensor mhc2_gamma, Tensor seqused_q, Tensor cache_seqlens, Tensor cmp_cache_seqlens, float hc_norm_eps=1e-20, float hc_pre_eps=1e-6, float sinkhorn_eps=1e-6, int num_sinkhorn_iters=20, float rmsnorm_eps=1e-20, float norm_eps=1e-20, float softmax_scale=0.0, int block_stride=0, int row_stride=0, int storage_bytes=0, int mhc2_quant_mode=0) -> (Tensor qr_norm, Tensor new_residual2, Tensor new_post_mix2, Tensor new_comb_res_mix2, Tensor y_ffn, Tensor new_previous_mix2, Tensor kv_cache_out)
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| `x` | Tensor | Yes | bfloat16 | [T, 5120] | Incoming branch activation |
| `residual` | Tensor | Yes | bfloat16 | [T, 4, 5120] | Four-way residual |
| `previous_mix` | Tensor | Yes | float32 | [T, 4] | Pre coefficient of the previous layer |
| `post_mix` | Tensor | Yes | float32 | [T, 4] | Post coefficient of the previous layer |
| `comb_res_mix` | Tensor | Yes | float32 | [T, 4, 4] | Combination coefficient of the previous layer |
| `fn` | Tensor | Yes | float32 | [24, 20480] | Coefficient projection weights of the previous mHC |
| `mix_scales` | Tensor | Yes | float32 | [3] | Three-stage scaling of the previous mHC |
| `mix_bases` | Tensor | Yes | float32 | [24] | Bias of the previous mHC |
| `rmsnorm_weight` | Tensor | Yes | bfloat16 | [5120] | Gamma of the previous mHC, corresponding to RMSNorm |
| `wqa` | Tensor | Yes | float8_e4m3fn | [1280, 5120] | Weight of WqA, scale of MX is E8M0, with one group of elements per 32 along K |
| `wqb` | Tensor | Yes | float8_e4m3fn | [32768, 1280] | Weight of WqB |
| `wkv` | Tensor | Yes | float8_e4m3fn | [512, 5120] | Weight of WKV |
| `descale_wqa` | Tensor | Yes | float8_e8m0fnu | [1280, 80, 2] | Scale of MX for WqA |
| `descale_wqb` | Tensor | Yes | float8_e8m0fnu | [32768, 20, 2] | Scale of MX for WqB |
| `descale_wkv` | Tensor | Yes | float8_e8m0fnu | [512, 80, 2] | Scale of MX for WKV |
| `norm_weight_qr` | Tensor | Yes | float32 | [1, 1280] | Q-down normalized weight |
| `norm_weight_kv` | Tensor | Yes | float32 | [1, 512] | Normalized weight of KV |
| `rope_sin` | Tensor | Yes | float32 | [T, 32] | Positive RoPE sine, with 32 coefficients acting on 64 rotation dimensions per line |
| `rope_cos` | Tensor | Yes | float32 | [T, 32] | Positive RoPE cosine |
| `cache_index` | Tensor | Yes | int64 | [T] | Flattened physical Window write slot |
| `kv_cache` | Tensor | Yes | uint8 | [P, 128, 1, 544] | Window cache pool, 544 bytes per line, first 512 bytes are E4M3FN, last 32 bytes are 16 divided into BF16 scales; update results returned by kv_cache_out, allows direct writing to this tensor |
| `ori_sparse_indices` | Tensor | Yes | int32 | [T, 128] | Logical position within the Window request, invalid candidate is -1 |
| `ori_block_table` | Tensor | Yes | int32 | [B, W] | Window page table, table entries are physical page numbers |
| `ori_topk_length` | Tensor | Yes | int32 | [T] | Number of valid Windows per Query |
| `sinks` | Tensor | Yes | float32 | [1, 64] | Sink of each header |
| `cmp_kv` | Tensor | Yes | uint8 | [Q, 128, 1, 544] | CMP cache pool, 544 bytes per line, first 512 bytes are E4M3FN, last 32 bytes are 16 divided into BF16 scales; read-only |
| `cmp_sparse_indices` | Tensor | Yes | int32 | [T, 512] | Logical position within the CMP request, invalid candidate is -1 |
| `cmp_block_table` | Tensor | Yes | int32 | [B, C] | CMP page table, table entries are physical page numbers |
| `cmp_topk_length` | Tensor | Yes | int32 | [T] | The number of valid CMP columns for each Query |
| `cu_seqlens_q` | Tensor | Yes | int32 | [B+1] | The Query prefix for each request |
| `metadata` | Tensor | No | - | - | Placeholder parameter, fixed as None for this task |
| `woa` | Tensor | Yes | float8_e4m3fn | [8, 4096, 1024] | Weight of WoA, 8 per group, 4096 dimension projected to 1024 dimension |
| `wob` | Tensor | Yes | float8_e4m3fn | [8192, 5120] | Weight of WoB |
| `descale_woa` | Tensor | Yes | float8_e8m0fnu | [8, 64, 1024, 2] | Scale of MX for WoA |
| `descale_wob` | Tensor | Yes | float8_e8m0fnu | [128, 5120, 2] | Scale of MX for WoB |
| `ep_rope_sin` | Tensor | Yes | float32 | [T, 32] | Inverse RoPE sine |
| `ep_rope_cos` | Tensor | Yes | float32 | [T, 32] | Inverse RoPE cosine |
| `mhc2_fn` | Tensor | Yes | float32 | [24, 20480] | Posterior mHC coefficient projection weights |
| `mhc2_scales` | Tensor | Yes | float32 | [3] | Posterior mHC three-stage scaling |
| `mhc2_bases` | Tensor | Yes | float32 | [24] | Posterior mHC bias |
| `mhc2_gamma` | Tensor | Yes | bfloat16 | [5120] | RMSNorm gamma of posterior mHC |
| `seqused_q` | Tensor | Yes | int32 | [B] | Number of Queries for each request |
| `cache_seqlens` | Tensor | Yes | int32 | [B] | Logical KV length of Window for each request |
| `cmp_cache_seqlens` | Tensor | Yes | int32 | [B] | Logical KV length of CMP for each request |

| Attributes | Type | Required | Default | Description |
|------|------|------|--------|------|
| `hc_norm_eps` | float | No | `1e-20` | RMSNorm epsilon for mHC coefficient projection |
| `hc_pre_eps` | float | No | `1e-06` | Lower limit increment for pre coefficients |
| `sinkhorn_eps` | float | No | `1e-06` | Increment of the denominator for Sinkhorn normalization each time |
| `num_sinkhorn_iters` | int | No | `20` | Number of Sinkhorn normalization iterations |
| `rmsnorm_eps` | float | No | `1e-20` | Q-down and epsilon for KV normalization |
| `norm_eps` | float | No | `1e-20` | Mixing activation for RMSNorm's epsilon |
| `softmax_scale` | float | No | `0.0` | Fixed as 0.0, attention scaling taken as 1 /sqrt(512) |
| `block_stride` | int | No | `0` | Fixed as 0, cache properties derived from input layout |
| `row_stride` | int | No | `0` | Fixed as 0, cache properties derived from input layout |
| `storage_bytes` | int | No | `0` | Fixed as 0, cache properties derived from input layout |
| `mhc2_quant_mode` | int | No | `0` | Fixed as 0, y_ffn as BF16 |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| `qr_norm` | bfloat16 | [T, 1280] | Normalized Q-down |
| `new_residual2` | bfloat16 | [T, 4, 5120] | Updated four-way residual |
| `new_post_mix2` | float32 | [T, 4] | Post coefficients for use by subsequent layers |
| `new_comb_res_mix2` | float32 | [T, 4, 4] | Comb coefficients for use by subsequent layers |
| `y_ffn` | bfloat16 | [T, 5120] | Input activation of FFN |
| `new_previous_mix2` | float32 | [T, 4] | Pre coefficients for use by subsequent layers |
| `kv_cache_out` | uint8 | [P, 128, 1, 544] | Write the Window after the specified line of cache_index; each byte outside the write slot is equal to the kv_cache before the call, allowing sharing of storage with the input kv_cache. |

### Data Types

| Input | dtype | Corresponding output dtype |
|------|------|------------------|
| `x`,`residual`,`rmsnorm_weight`,`mhc2_gamma` | bfloat16 | `qr_norm`,`new_residual2`,`y_ffn` For bfloat16 |
| `previous_mix`,`post_mix`,`comb_res_mix`,`fn`,`mix_scales`,`mix_bases`,`norm_weight_qr`,`norm_weight_kv`,`rope_sin`,`rope_cos`,`sinks`,`ep_rope_sin`,`ep_rope_cos`,`mhc2_fn`,`mhc2_scales`,`mhc2_bases` | float32 | `new_post_mix2`,`new_comb_res_mix2`,`new_previous_mix2` For float32 |
| `wqa`,`wqb`,`wkv`,`woa`,`wob` | float8_e4m3fn | - |
| `descale_wqa`,`descale_wqb`,`descale_wkv`,`descale_woa`,`descale_wob` | float8_e8m0fnu | - |
| `kv_cache`,`cmp_kv` | uint8 | `kv_cache_out` For uint8 |
| `ori_sparse_indices`,`ori_block_table`,`ori_topk_length`,`cmp_sparse_indices`,`cmp_block_table`,`cmp_topk_length`,`cu_seqlens_q`,`seqused_q`,`cache_seqlens`,`cmp_cache_seqlens` | int32 | - |
| `cache_index` | int64 | - |
| `metadata` | Fixed as None | - |

### Constraints

- A single call completes the entire computation within a device kernel and writes the Window back.
- The index, page table, mask, and write slot used in this call are all dynamic inputs. The same set of buffers is executed again after content replacement, and the output should correspond to the updated input.
- The six specifications have the specified shape, dtype, order, and range in the table.
- `kv_cache_out` The write slot follows quantization encoding, and other bytes are the same as before the call. `kv_cache` Each byte is identical; direct writing is allowed. `kv_cache` Write on it and use it as... `kv_cache_out` Return,`cmp_kv` Must not be modified
- Read index and write slot come from the input of this call, and the effective physical address is parsed by the operator during the call.
- Attention scaling is... `1/sqrt(512)`
- `softmax_scale`,`block_stride`,`row_stride`,`storage_bytes` and `mhc2_quant_mode` Fixed attribute, only supports default values; the operator is not responsible for inputs that violate the above agreement.

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B`,`T` | `B ≥ 1`,`T ≥ B` | Each request requires at least 1 lines,`cu_seqlens_q` Starting from 0, the adjacent difference is equal to... `seqused_q`, with the last term being `T` |
| Number of attention heads, head dimensions | 64, 512 | Fixed |
| Window / CMP pages | `P` / `Q` | 128 lines per page, two pools are allocated according to the actual number of pages required |
| Window / CMP for each Query, TopK | 0–128 / 0–512 | Performance test cases fill up TopK, |
| `cache_seqlens` / `cmp_cache_seqlens` | `L[b]` / `L[b] // 2` | `L[b] = H[b] + seqused_q[b]`The historical length of each request `H[b] ≥ 0` |
| dtype | See "Data Types" | Each input dtype is fixed |

## 4. Accuracy Requirements

The independent device acceptance criteria for this task are as follows, and the public evaluation entry is... [evaluator/check.py](../evaluator/check.py):

- Compare the outputs for all six configurations with the split NPU reference. For each configuration, the relative RMS must be ≤ 0.004 and the hit rate must be ≥ 0.99. A hit means `|actual - golden| <= (1 + |golden|) / 64`
- `kv_cache_out` Consistent with the reference Window byte by byte, without numerical tolerance
- Input `cmp_kv` Consistent byte by byte before and after the call

## 5. Standard Golden Code

For reference implementations, see the files in the same directory. [golden.py](golden.py), dependent only on PyTorch (must be supported) `float8_e4m3fn` and `float8_e8m0fnu`), does not depend on NPU or the external Harness.

- `mega_attention_dsl`: Compared with `proto.yaml` Refer to the CPU schema, which returns seven tensors without modifying the input.
- `get_input`: From `x`,`seqused_q` Reading the shape `T`,`B`, according to `history` and `variant` Construct the input. Neither of these generated parameters is passed to the operator.
- `make_inputs` / `vary`: Publicly input generation and use case transformation, applicable for local self-checking.

Intermediate calculations in the Golden implementation use FP64 / FP32, and are rounded at the specified boundaries of BF16, FP8, and cache encoding. The accuracy and performance of the device implementation must still be verified on the target NPU.

## 6. Test cases and acceptance

### Public cases

Public cases cover the following six sets of shapes.`S` The length of the longest historical sequence in this batch, corresponding to `attrs.history`Case 11 and Case 1 `T` and `S` Similarly, it is used to check whether the implementation can handle changes in the batch independently. The case 13 follows the pattern of the case 1. `B` and `T` Unchanged, only the historical sequence is shortened.

| case_id | B | T | S | W / C | P / Q | Variants |
|---|---:|---:|---:|---|---|---|
| 1–5 | 15 | 95 | 102397 | 801 / 401 | 33 / 6003 | Five types as shown in the table below |
| 6–10 | 17 | 97 | 8191 | 65 / 33 | 37 / 547 | Five types as shown in the table below |
| 11 | 17 | 95 | 102397 | 801 / 401 | 37 / 6802 | full |
| 12 | 1 | 1 | 1024 | 9 / 4 | 3 / 5 | full, single-row per request |
| 13 | 15 | 95 | 127 | 2 / 1 | 19 / 16 | full, short history and insufficient TopK |
| 14 | 3 | 37 | 0 | 1 / 1 | 4 / 4 | full, zero history, each request has 12 or 13 rows |

| case_id (T=95 / T=97) | variant | Input construction | Purpose |
|---|---|---|---|
| 1 / 6 | full | Uses all visible candidates (up to 128 / 512), Query reads the Window rows just written back | Both sets are verified for correctness, only case 1 is timed |
| 2 / 7 | pages | Reorders the non-zero physical pages of the two pools and moves the corresponding records, re-mapping the write slots | Decouple the logical address from the physical address |
| 3 / 8 | mask | Both indexes change the value of the 2 column to the value of the 0 column, and set the 4 column to `-1`When the line number is a multiple of 3, change TopK to 8 (subscripts start from 0) | Verify duplicate items and masks. |
| 4 / 9 | identity | `(cos,sin)=(1,0)` | Verify identity rotation. |
| 5 / 10 | quarter | `(cos,sin)=(0,1)` | Verify a quarter turn. |

### Input generation and fairness

`make_inputs` Generate activations, coefficients, RoPE, and FP8 weights using a fixed seed 20267387. Both cache pools are cycled to fill the quantization pages as needed, and the physical pages 0 are cleared separately. The following rules apply only to input generation; operators need to read the boundary, length, and page number from runtime inputs.

- Request number. `b` Starting from 0,`cu_seqlens_q[b] = (b*T + B//2) // B`, the difference between adjacent values `seqused_q[b]`.Historical length `H[b] = max(0, S - (37*b)%257)`.
- Let `pages(n) = (n+127)//128`.Page table width is `W = pages(max(L))`,`C = max(1, pages(max(L)//2))`Each pool is allocated continuously in the order of requests starting from the physical page 1. Unallocated table items are located at 0.
- The Window is only allocated for logical page intervals. `[max(0, H[b]-127)//128, pages(L[b]))`.Let `p = position_ids[t]`Read candidates. `[max(0, p-127), p]`, the writing slot is `ori_block_table[b, p//128]*128 + p%128`.
- CMP is used to allocate for each request. `pages(L[b]//2)` Page. Use the same one. `Random(20267390)` Process line by line from... `range((p+1)//2)` Non-replacement sampling `min(512, (p+1)//2)` Items, maintaining the sampling order.
- Both sides write the actual candidate numbers into the corresponding TopK lengths. The remaining columns are filled with... `-1`When there are no visible CMP records, the length of CMP in this row is 0, and it does not participate in the attention calculation.

The page table, logical read index, physical write slot, two FP8 cache pools, and MX weights are mutually coupled.`cases.yaml` of `value_range` Is all `[0, 0]`The placeholder tensor generated by the framework only provides shape and device information.`get_input` Apply it after reconstructing all inputs. `variant`.

### Replicate locally.

Run the following code in the task directory. Set... `case_id` to be the publicly reproducible test cases corresponding to 1 to 14.

```python
import csv
import json
import torch
import golden

case_id = 1
with open("cases.csv", encoding="utf-8", newline="") as stream:
    case = next(row for row in csv.DictReader(stream) if int(row["case_id"]) == case_id)
attrs = json.loads(case["attrs"])
shapes = dict(zip(golden.INPUT_NAMES, json.loads(case["input_shape"])))
x = torch.empty(shapes["x"], dtype=torch.bfloat16)
counts = torch.empty(shapes["seqused_q"], dtype=torch.int32)
inputs = golden.get_input(x, seqused_q=counts, history=attrs.pop("history"), variant=attrs.pop("variant"))
outputs = golden.mega_attention_dsl(*inputs, **attrs)
for tensor in outputs:
    print(tuple(tensor.shape), tensor.dtype)
```

### Equipment acceptance and timing boundaries

1. By [Description of the independent checker](../evaluator/README.md) Run each of the fourteen examples individually `--standard optimize_mega`Save the results of six errors, Window byte comparisons, and CMP read-only checks. For RMS with errors relative to RMS, divide the error by RMS. When the reference value is zero, it is required that each element be zero. Failures are determined if the shape or type does not match, or if non-finite values appear.
2. For examples 1 – 3 and 6 – 8, load the initial data sequentially into the same device buffer group `full`,`pages`,`mask` Use the same execution graph for each comparison with the reference. Restore the input cache before each replay to avoid using the results from the previous write-back.
3. Timing is only performed for example 1. Confirm with the device trace that only one computing kernel is started at a time, including page table parsing, full projection, attention, two mHC stages, and Window write-back. Input construction, cache restoration, and result verification occur outside the timing interval. Record the device model, software version, number of warm-ups and repetitions, synchronization method, and baseline source.

### Degradation and combination relationships

- `(cos,sin)=(1,0)` Both forward and reverse RoPE are identity mappings`(cos,sin)=(0,1)` In time, it is a quarter rotation; in reverse, the inverse sine of RoPE is used for inversion
- `variant=pages` Only the physical pages are rearranged, while the logical read index remains unchanged. Six specifications are output, all with the same B, T, S `variant=full` same
- `new_previous_mix2`,`new_post_mix2` and `new_comb_res_mix2` These are pre, post, and comb coefficients used by subsequent layers, corresponding to the next layer `previous_mix`,`post_mix` and `comb_res_mix`

### Current release conditions

This problem is still located in `bench_lab`It has not been officially registered `tasks/suite_manifest.json`The default error checking and performance scoring for the independent acceptance and general CANN -Bench are not the same entry; it is not possible to automatically exclude the performance scoring of correct examples based on the notes in `cases.yaml` Before being officially included in the task suite, corresponding checking and scoring strategies must be configured, and the actual measurement baseline and performance lower bound of the target hardware must be supplemented.
