# FlashAttentionMla Operator API

## 1. Operator Overview

MLA style attention, where nope and rope are concatenated Q/K parts before calculating attention, and V can use an independent output dimension.

**Main Use Cases**:

- Verification of DeepSeek and MLA structures
- Split scenarios where RoPE is used with non-RoPE head_dim
- Latent attention where the number of KV heads is less than the number of query heads

**Operator Characteristics**:

- q_nope / q_rope and k_nope / k_rope are input separately.
- K/V is repeated according to kv_heads up to n_heads.
- The last dimension of the output is d_v.
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Concatenate nope/rope score components, repeat KV heads as needed, then compute scaled dot-product attention.
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/flash_attention_mla/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
flash_attention_mla(Tensor q_nope, Tensor q_rope, Tensor k_nope, Tensor k_rope, Tensor v) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q_nope` | Tensor | `bfloat16, float16` | q_nope/q_rope [B, Hq, Sq, D*], k_nope/k_rope/v [B, Hkv, Skv, D*], Hq % Hkv == 0. | q_nope input tensor |
| `q_rope` | Tensor | `bfloat16, float16` | q_nope/q_rope [B, Hq, Sq, D*], k_nope/k_rope/v [B, Hkv, Skv, D*], Hq % Hkv == 0. | q_rope input tensor |
| `k_nope` | Tensor | `bfloat16, float16` | q_nope/q_rope [B, Hq, Sq, D*], k_nope/k_rope/v [B, Hkv, Skv, D*], Hq % Hkv == 0. | k_nope input tensor |
| `k_rope` | Tensor | `bfloat16, float16` | q_nope/q_rope [B, Hq, Sq, D*], k_nope/k_rope/v [B, Hkv, Skv, D*], Hq % Hkv == 0. | k_rope input tensor |
| `v` | Tensor | `bfloat16, float16` | q_nope/q_rope [B, Hq, Sq, D*], k_nope/k_rope/v [B, Hkv, Skv, D*], Hq % Hkv == 0. | v input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| - | - | - | No official operator attributes; shape/dtype is determined by the case input tensors. |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- q_nope / q_rope has a shape of [B, Hq, Sq, D*], while k_nope / k_rope /v has a shape of [B, Hkv, Skv, D*].
- Hq must be divisible by Hkv; KV heads will repeat up to the number of query heads.
- q_nope / k_nope have consistent d_nope, while q_rope / k_rope have consistent d_rope.

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 8 |
| `d_nope` | 128 ~ 256 |
| `d_rope` | 64 ~ 128 |
| `d_v` | 128 ~ 256 |
| `dtype` | {bfloat16, float16} |
| `kv_heads` | 1 ~ 8 |
| `n_heads` | 8 ~ 32 |
| `seq_len_kv` | 2 ~ 4096 |
| `seq_len_q` | 1 ~ 4096 |
| `input dtype tuple` | bfloat16/bfloat16/bfloat16/bfloat16/bfloat16 ; float16/float16/float16/float16/float16 |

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
def flash_attention_mla(q_nope: torch.Tensor, q_rope: torch.Tensor, k_nope: torch.Tensor, k_rope: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
