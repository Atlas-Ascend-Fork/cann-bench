# FlashAttentionSink Operator API

## 1. Operator Overview

Sink token attention: sink_k / sink_v is concatenated before the ordinary K/V to participate in softmax, ensuring that the query can always focus on a fixed sink token.

**Main Use Cases**:

- Attention sink inference optimization
- Retaining global tokens in long context
- Decoder attention with sink token

**Operator Characteristics**:

- Additional input sink_k and sink_v
- The sequence length of KV becomes sink_size + seq_len_kv
- Output shape is consistent with q
- Difficulty level: L4 (FusedComposite)

## 2. Operator Definition

### Formula

```text
Concatenate sink K/V with ordinary K/V, then compute scaled dot-product attention.
```

### Golden semantic source.

- Reference implementation:`/root/asc/cv_agent_all/cv_agent/tile2asc/flash_attention_sink/model.py`
- Staging golden only retains functions with the same name as the schema. `Model.forward` Required helper functions; does not retain the case-based API of tile2asc.


## 3. API Specification

### Prototype

```python
flash_attention_sink(Tensor q, Tensor k, Tensor v, Tensor sink_k, Tensor sink_v) -> Tensor output
```

### Input Parameters

| Parameter | Type | Supports dtype. | Shape | Description |
|---|---|---|---|---|
| `q` | Tensor | `bfloat16, float16` | q [B, H, Sq, D], k/v [B, H, Skv, D], sink_k/sink_v [B, H, Sink, D]. | q input tensor |
| `k` | Tensor | `bfloat16, float16` | q [B, H, Sq, D], k/v [B, H, Skv, D], sink_k/sink_v [B, H, Sink, D]. | k input tensor |
| `v` | Tensor | `bfloat16, float16` | q [B, H, Sq, D], k/v [B, H, Skv, D], sink_k/sink_v [B, H, Sink, D]. | v input tensor |
| `sink_k` | Tensor | `bfloat16, float16` | q [B, H, Sq, D], k/v [B, H, Skv, D], sink_k/sink_v [B, H, Sink, D]. | sink_k input tensor |
| `sink_v` | Tensor | `bfloat16, float16` | q [B, H, Sq, D], k/v [B, H, Skv, D], sink_k/sink_v [B, H, Sink, D]. | sink_v input tensor |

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
- The shape of sink_k / sink_v is [B, H, Sink, D]; batch, head, head_dim must be consistent with q/k/v
- sink_size is reflected in the shape of the sink tensor, not as a formal schema attribute

### Supported Scope

| Dimension / Parameter | Staging cases are covered. |
|---|---|
| `batch_size` | 1 ~ 8 |
| `d_k` | 128 ~ 512 |
| `dtype` | {bfloat16, float16} |
| `n_heads` | 4 ~ 32 |
| `seq_len_kv` | 64 ~ 4096 |
| `seq_len_q` | 1 ~ 200 |
| `sink_size` | 16 ~ 128 |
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
def flash_attention_sink(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sink_k: torch.Tensor, sink_v: torch.Tensor) -> torch.Tensor:
```

This function initializes the reference only based on the input tensor shape and official attrs, `Model`and then calls the upstream. `Model.forward`.

## 6. Additional Information

- `cases.yaml` / `cases.csv`: There are 20 staging cases, and the attrs use the YAML native type.
- `baseline_perf_us` and `t_hw_us` Currently maintained. `null`Further hardware testing is required.
- This task is still in the staging directory; it will be officially incorporated into… `bench_lab/cv_agent_bench` Staging directory, officially incorporated `tasks/level4` It is necessary to perform performance and parser compatibility checks again.
