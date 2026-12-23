# ScaledDotProductAttention Operator API

## 1. Operator Overview

Basic implementation of Scaled Dot-Product Attention, using initialization parameters d_k as the scaling dimension.

**Main Use Cases**:

- Verification of the basic formula for Transformer attention.
- Standard Q/K/V dense attention.
- Accuracy baselines for different batch/head/seq/head_dim configurations.

**Operator Characteristics**:

- The input Q/K/V shapes are consistent.
- The scaling factor is 1 / sqrt(d_k).
- The output shape is consistent with Q.
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Y = dropout(softmax(Q @ K^T / sqrt(D))) @ V
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/scaled_dot_product_attention/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
scaled_dot_product_attention(Tensor Q, Tensor K, Tensor V, float dropout=0.0) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `Q` | Tensor | `float16` | Q/K/V [B, H, S, D]. | Q input tensor |
| `K` | Tensor | `float16` | Q/K/V [B, H, S, D]. | K input tensor |
| `V` | Tensor | `float16` | Q/K/V [B, H, S, D]. | V input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| `dropout` | float | `0.0` | dropout operator attribute |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- The Q/K/V shapes must be consistent, all being [B, H, S, D].
- Dropout is the dropout probability of the reference Model; staging defaults to 0.0.
- The scaling factor is automatically calculated from the last dimension D of the input, as 1 / sqrt(D).

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 16 |
| `d_k` | 64 ~ 512 |
| `dropout` | 0.0 |
| `dtype` | {float16} |
| `n_heads` | 4 ~ 32 |
| `seq_len` | 64 ~ 1024 |
| `input dtype tuple` | float16/float16/float16 |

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
def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, dropout: float = 0.0) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
