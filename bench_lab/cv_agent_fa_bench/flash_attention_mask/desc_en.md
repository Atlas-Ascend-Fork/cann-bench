# FlashAttentionMask Operator API

## 1. Operator Overview

Explicit mask version of attention, where the input mask controls which key positions are visible for each query position.

**Main Use Cases**:

- User-defined attention mask
- Verification of padding/causal/block mask
- Attention that requires an external input of a visibility matrix

**Operator Characteristics**:

- The mask shape is consistent with the broadcast of scores
- Filling positions with false masks with -inf
- Internally accumulating from float32 to float16
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Y = softmax((Q @ K^T / sqrt(D)) masked by the supplied boolean mask) @ V
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/flash_attention_mask/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
flash_attention_mask(Tensor q, Tensor k, Tensor v, Tensor mask) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `float16` | q [B, H, Sq, D], k/v [B, H, Skv, D], mask [B, H, Sq, Skv]. | q input tensor |
| `k` | Tensor | `float16` | q [B, H, Sq, D], k/v [B, H, Skv, D], mask [B, H, Sq, Skv]. | k input tensor |
| `v` | Tensor | `float16` | q [B, H, Sq, D], k/v [B, H, Skv, D], mask [B, H, Sq, Skv]. | v input tensor |
| `mask` | Tensor | `uint8` | q [B, H, Sq, D], k/v [B, H, Skv, D], mask [B, H, Sq, Skv]. | mask input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| - | - | - | No official operator attributes; shape/dtype is determined by the case input tensors. |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- q shape is [B, H, Sq, D], k/v shape is [B, H, Skv, D].
- Mask shape is [B, H, Sq, Skv], dtype is uint8 /bool, non-zero values indicate visibility.
- mask_type is only used for staging case construction, not part of the formal schema attr; forward only consumes the mask tensor.

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 4 |
| `d_k` | 32 ~ 128 |
| `dtype` | {float16} |
| `mask_type` | {band, block, causal, full} |
| `n_heads` | 4 ~ 32 |
| `seq_len_kv` | 32 ~ 1024 |
| `seq_len_q` | 1 ~ 1024 |
| `input dtype tuple` | float16/float16/float16/uint8 |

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
def flash_attention_mask(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
