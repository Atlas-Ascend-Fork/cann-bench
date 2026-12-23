# FlashAttentionTnd Operator API

## 1. Operator Overview

TND variable-length sequence attention, tokens from multiple batches are concatenated in dimension T, actual_q_len/actual_kv_len provide prefix sums and boundaries for each segment

**Main Use Cases**:

- Packed attention for variable-length batches
- Avoid TND layout with padding
- Prefill execution for multiple request concatenation

**Operator Characteristics**:

- q shape is [Tq, H, D]
- k/v shape is [Tkv, H, D]
- actual_q_len and actual_kv_len are batch prefix sums
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Split packed TND inputs by actual length prefixes and compute attention per segment.
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/flash_attention_tnd/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
flash_attention_tnd(Tensor q, Tensor k, Tensor v, Tensor actual_q_len, Tensor actual_kv_len) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `bfloat16, float16` | packed q [sum(Sq_i), H, D], k/v [sum(Skv_i), H, D], prefix length tensors [B]. | q input tensor |
| `k` | Tensor | `bfloat16, float16` | packed q [sum(Sq_i), H, D], k/v [sum(Skv_i), H, D], prefix length tensors [B]. | k input tensor |
| `v` | Tensor | `bfloat16, float16` | packed q [sum(Sq_i), H, D], k/v [sum(Skv_i), H, D], prefix length tensors [B]. | v input tensor |
| `actual_q_len` | Tensor | `int64` | packed q [sum(Sq_i), H, D], k/v [sum(Skv_i), H, D], prefix length tensors [B]. | actual_q_len input tensor |
| `actual_kv_len` | Tensor | `int64` | packed q [sum(Sq_i), H, D], k/v [sum(Skv_i), H, D], prefix length tensors [B]. | actual_kv_len input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| - | - | - | No official operator attributes; shape/dtype is determined by the case input tensors. |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- q shape is [sum(Sq_i), H, D], k/v shape is [sum(Skv_i), H, D].
- actual_q_len and actual_kv_len are tensor with monotonically increasing prefix length
- actual_q_len[-1] must be the first dimension of packed q, actual_kv_len[-1] must be the first dimension of packed k/v

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `dim` | 64 ~ 256 |
| `dtype` | {bfloat16, float16} |
| `kv_len_prefix` | [128, 256] / [64] / [512] / [64, 128, 192, 256] / [128, 256] / ... |
| `n_heads` | 4 ~ 16 |
| `q_len_prefix` | [128, 256] / [64] / [512] / [64, 128, 192, 256] / [64, 128] / ... |
| `input dtype tuple` | bfloat16/bfloat16/bfloat16/int64/int64 ; float16/float16/float16/int64/int64 |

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
def flash_attention_tnd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, actual_q_len: torch.Tensor, actual_kv_len: torch.Tensor) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
