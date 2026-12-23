# AftFull Operator API

## 1. Operator Overview

Full variant of Attention Free Transformer, using position bias, key exponential weights, and query sigmoid gating for token mixing.

**Main Use Cases**:

- AFT structure verification.
- Token mixing does not explicitly construct the QK attention matrix.
- Sequence aggregation involving position bias.

**Operator Characteristics**:

- Input q/k/v shape is [B,N,D].
- position_bias shape is [N,N].
- Output shape is [B,N,D].
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Y = sigmoid(Q) * sum(exp(K + position_bias) * V) / sum(exp(K + position_bias))
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/aft_full/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
aft_full(Tensor q, Tensor k, Tensor v) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `float32` | q/k/v [B, S, D]. | q input tensor |
| `k` | Tensor | `float32` | q/k/v [B, S, D]. | k input tensor |
| `v` | Tensor | `float32` | q/k/v [B, S, D]. | v input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| - | - | - | No official operator attributes; shape/dtype is determined by the case input tensors. |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- The q/k/v shape must be consistent, all being [B, S, D].
- The size of position_bias is initialized by the length of the input sequence S; the staging golden version maintains the upstream nn.Parameter (torch.ones) semantics.
- The output dtype follows the PyTorch reference implementation; staging cases use float32.

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 32 |
| `d_model` | 128 ~ 512 |
| `seq_len` | 16 ~ 256 |
| `input dtype tuple` | float32/float32/float32 |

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
def aft_full(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
