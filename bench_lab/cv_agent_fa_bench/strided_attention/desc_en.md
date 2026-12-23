# StridedAttention Operator API

## 1. Operator Overview

Step-size sparse attention, constructing sparse visible positions based on stride, reducing the number of KV tokens involved in each query calculation.

**Main Use Cases**:

- Long-sequence downsampling attention.
- Verification of fixed-step-size sparse patterns.
- Sparse mask attention.

**Operator Characteristics**:

- Constructing visibility masks based on stride.
- Filling invisible positions with -inf.
- Output shape is consistent with q
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Y = softmax((Q @ K^T / sqrt(D)) masked by strided positions) @ V
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/strided_attention/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
strided_attention(Tensor q, Tensor k, Tensor v, int stride=4) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `float16` | q/k/v [B, H, S, D] with stride mask. | q input tensor |
| `k` | Tensor | `float16` | q/k/v [B, H, S, D] with stride mask. | k input tensor |
| `v` | Tensor | `float16` | q/k/v [B, H, S, D] with stride mask. | v input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| `stride` | int | `4` | stride operator attribute |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- The q/k/v shape must be consistent, all being [B, H, S, D].
- The stride must be a positive integer; each query can see itself and positions sampled by the stride.
- The stride mask is broadcast over the scores [B, H, S, S].

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 16 |
| `d_k` | 64 ~ 512 |
| `dtype` | {float16} |
| `n_heads` | 4 ~ 32 |
| `seq_len` | 64 ~ 1024 |
| `stride` | 2 ~ 8 |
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
def strided_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, stride: int = 4) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- The current golden implementation retains the upstream Python loop, posing a performance risk for large shapes; this is a performance risk, not a semantic error
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
