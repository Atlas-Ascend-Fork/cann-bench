# BlockSparseAttention Operator API

## 1. Operator Overview

Intra-block attention, splits the sequence according to block_size, and calculates scaled dot-product attention only within each block.

**Main Use Cases**:

- Sparse attention within local blocks
- Computing for long sequences in blocks
- Verification of block-level attention kernel

**Operator Characteristics**:

- seq_len will be aligned with block_size
- Independent softmax for each block
- Output is reshaped back to the original sequence layout
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Y blocks are computed as softmax(Q_block @ K_block^T / sqrt(D)) @ V_block for each block.
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/block_sparse_attention/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
block_sparse_attention(Tensor q, Tensor k, Tensor v, int block_size=32) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `float16` | q/k/v [B, H, S, D], S must be divisible by block_size. | q input tensor |
| `k` | Tensor | `float16` | q/k/v [B, H, S, D], S must be divisible by block_size. | k input tensor |
| `v` | Tensor | `float16` | q/k/v [B, H, S, D], S must be divisible by block_size. | v input tensor |

### Attributes

| Parameter | Type | Default | Description |
|---|---|---|---|
| `block_size` | int | `32` | block_size operator attribute |

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| `output` | Determined by the reference forward and input shape. | Follows the reference implementation output. | Golden output tensor. |

### Constraints

- The q/k/v shape must be consistent, all being [B, H, S, D].
- S must be divisible by block_size; forward will reshape to block attention using block_size
- Scaled dot-product attention is performed independently within each block; blocks are not visible to each other

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 16 |
| `block_size` | 32 ~ 128 |
| `d_k` | 64 ~ 512 |
| `dtype` | {float16} |
| `n_heads` | 4 ~ 16 |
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
def block_sparse_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_size: int = 32) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
