# LongformerAttention Operator API

## 1. Operator Overview

Longformer-style attention, combining local sliding windows with a small number of global tokens

**Main Use Cases**:

- Long-text Transformer
- Local window plus global token pattern
- Verification of sparse attention masks

**Operator Characteristics**:

- Local windows are controlled by window_size
- End-to-end global tokens can be interconnected globally
- float32 is used for calculating scores/output internally
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Y = softmax((Q @ K^T / sqrt(D)) masked by local window plus global indices [0, 511]) @ V
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/longformer_attention/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
longformer_attention(Tensor Q, Tensor K, Tensor V, int window_size=32) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `Q` | Tensor | `float16` | q/k/v [B, H, S, D], S >= 512 to match reference global indices [0, 511]. | Q input tensor |
| `K` | Tensor | `float16` | q/k/v [B, H, S, D], S >= 512 to match reference global indices [0, 511]. | K input tensor |
| `V` | Tensor | `float16` | q/k/v [B, H, S, D], S >= 512 to match reference global indices [0, 511]. | V input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| `window_size` | int | `32` | window_size operator attribute |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- The q/k/v shape must be consistent, all being [B, H, S, D].
- Upstream uses a fixed global_attention_indices = [0, 511], so staging cases constrain S >= 512
- window_size controls the local window, while global tokens provide additional visibility across rows/columns

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 32 |
| `d_k` | 64 ~ 512 |
| `dtype` | {float16} |
| `n_heads` | 4 ~ 16 |
| `seq_len` | 512 ~ 2048 |
| `window_size` | 32 ~ 64 |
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
def longformer_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, window_size: int = 32) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
