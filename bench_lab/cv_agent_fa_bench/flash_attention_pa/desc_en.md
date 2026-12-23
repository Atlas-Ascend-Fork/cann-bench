# FlashAttentionPa Operator API

## 1. Operator Overview

Paged Attention version, execute attention after restoring the paged KV cache to continuous K/V according to block_table.

**Main Use Cases**:

- LLM inference with paged KV cache.
- Decoding of long context KV is managed by blocks.
- Verify the correctness of block_table mapping.

**Operator Characteristics**:

- k_cache / v_cache use [block_num, block_size, H, D].
- block_table describes the logical block-to-physical block mapping for each batch.
- Calculate standard attention after restoring continuous K/V.
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Gather paged K/V cache by block_table, then compute scaled dot-product attention against q.
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/flash_attention_pa/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
flash_attention_pa(Tensor q, Tensor k_cache, Tensor v_cache, Tensor block_table) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `float16` | q [B, H, S, D], paged k/v cache [Blocks, Block, H, D], block_table [B, Pages]. | q input tensor |
| `k_cache` | Tensor | `float16` | q [B, H, S, D], paged k/v cache [Blocks, Block, H, D], block_table [B, Pages]. | k_cache input tensor |
| `v_cache` | Tensor | `float16` | q [B, H, S, D], paged k/v cache [Blocks, Block, H, D], block_table [B, Pages]. | v_cache input tensor |
| `block_table` | Tensor | `int32` | q [B, H, S, D], paged k/v cache [Blocks, Block, H, D], block_table [B, Pages]. | block_table input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| - | - | - | No official operator attributes; shape/dtype is determined by the case input tensors. |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- q shape is [B, H, S, D], while k_cache / v_cache shape is [Blocks, Block, H, D].
- block_table shape is [B, Pages], with indexes must fall within the cache block range.
- block_size is reflected by the cache tensor shape and is not an official schema attribute.

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 16 |
| `block_size` | 64 ~ 256 |
| `dtype` | {float16} |
| `head_dim` | 128 ~ 512 |
| `n_heads` | 4 ~ 32 |
| `seq_len` | 1 ~ 8192 |
| `input dtype tuple` | float16/float16/float16/int32 |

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
def flash_attention_pa(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, block_table: torch.Tensor) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
