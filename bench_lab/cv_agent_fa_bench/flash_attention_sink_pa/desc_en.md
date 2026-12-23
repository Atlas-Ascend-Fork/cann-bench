# FlashAttentionSinkPa Operator API

## 1. Operator Overview

Paged Attention combined with sink token for inference attention, first restoring paged KV based on block_table / context_lens, then concatenating the sink KV

**Main Use Cases**:

- Paged KV cache decoding with attention sink
- Long context inference
- Combining fixed sink tokens with dynamic context

**Operator Characteristics**:

- Input includes k_cache / v_cache, block_table, context_lens, sink_k / sink_v
- Each batch truncates the valid KV based on context_lens
- Output is the attention result for single-step or short sequence queries
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Reconstruct paged cache per batch, prepend sink tokens, then compute attention for the single query token.
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/flash_attention_sink_pa/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
flash_attention_sink_pa(Tensor q, Tensor k_cache, Tensor v_cache, Tensor block_table, Tensor context_lens, Tensor sink_k, Tensor sink_v) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `bfloat16, float16` | q [B, H, 1, D], paged cache [TotalBlocks, H, Block, D], sink tensors [B, H, Sink, D]. | q input tensor |
| `k_cache` | Tensor | `bfloat16, float16` | q [B, H, 1, D], paged cache [TotalBlocks, H, Block, D], sink tensors [B, H, Sink, D]. | k_cache input tensor |
| `v_cache` | Tensor | `bfloat16, float16` | q [B, H, 1, D], paged cache [TotalBlocks, H, Block, D], sink tensors [B, H, Sink, D]. | v_cache input tensor |
| `block_table` | Tensor | `int32` | q [B, H, 1, D], paged cache [TotalBlocks, H, Block, D], sink tensors [B, H, Sink, D]. | block_table input tensor |
| `context_lens` | Tensor | `int32` | q [B, H, 1, D], paged cache [TotalBlocks, H, Block, D], sink tensors [B, H, Sink, D]. | context_lens input tensor |
| `sink_k` | Tensor | `bfloat16, float16` | q [B, H, 1, D], paged cache [TotalBlocks, H, Block, D], sink tensors [B, H, Sink, D]. | sink_k input tensor |
| `sink_v` | Tensor | `bfloat16, float16` | q [B, H, 1, D], paged cache [TotalBlocks, H, Block, D], sink tensors [B, H, Sink, D]. | sink_v input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| - | - | - | No official operator attributes; shape/dtype is determined by the case input tensors. |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- q shape is [B, H, 1, D], while k_cache / v_cache shape is [TotalBlocks, H, Block, D].
- block_table and context_lens must cover the paged cache context of each batch
- The shape of sink_k / sink_v is [B, H, Sink, D]; sink_size / block_size is reflected by the input tensor shape

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 16 |
| `block_size` | 64 ~ 64 |
| `d_k` | 128 ~ 512 |
| `dtype` | {bfloat16, float16} |
| `n_heads` | 8 ~ 32 |
| `seq_len_kv` | 1 ~ 4096 |
| `sink_size` | 64 ~ 128 |
| `input dtype tuple` | bfloat16/bfloat16/bfloat16/int32/int32/bfloat16/bfloat16 ; float16/float16/float16/int32/int32/float16/float16 |

## 4. Accuracy Requirements

Verification is performed using the Accuracy Evaluation Standard for Open-Source Ecosystem Operators. Mainly used are average relative error (MERE) and maximum relative error (MARE).

```text
MERE = avg(abs(actual - golden) / (abs(golden) + 1e-7))
MARE = max(abs(actual - golden) / (abs(golden) + 1e-7))
```

It is considered passed when MERE < Threshold corresponding to dtype and MARE < 10 * Threshold. For structured inputs such as sparse/page/mask/TND, the semantics of indexes, page tables, masks, or prefix lengths must be valid before comparison.

## 5. Standard Golden Code

The complete reference implementation for PyTorch is located in the same directory. `golden.py`The official entry is the function with the same name as 'schema':

```python
def flash_attention_sink_pa(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, block_table: torch.Tensor, context_lens: torch.Tensor, sink_k: torch.Tensor, sink_v: torch.Tensor) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
