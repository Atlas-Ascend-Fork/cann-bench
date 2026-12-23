# CtcGreedyDecode Operator API

## 1. Operator Overview

`CtcGreedyDecode` Post-processing for OCR / ASR based on CTC: perform argmax on temporal logits, remove blanks, and merge consecutive duplicate tokens. Output padded token sequences and effective lengths.

**Main Use Cases**:
- Post-processing for OCR text recognition
- CTC ASR greedy decode
- Collapse tokens for variable-length batches

**Operator Characteristics**:
- Difficulty level: L2 (Reduction)
- Input logits are `[B, T, V]`
- Output tokens are int32 padded matrix
- Output lengths are the number of valid tokens for each batch

## 2. Operator Definition

### Formula

```text
ids = argmax(logits, dim=-1)
tokens = remove_blank_and_optional_merge_repeated(ids, input_lengths)
```

For each batch, only process `input_lengths[b]` Time steps within the range.

## 3. API Specification

### Prototype

```python
cann_bench.ctc_greedy_decode(
    Tensor logits,
    Tensor input_lengths,
    int blank_id=0,
    bool merge_repeated=True,
    int pad_id=-1,
) -> (Tensor tokens, Tensor lengths)
```

### Input Parameters

| Parameter | Type | Shape | dtype | Description |
|------|------|-------|-------|------|
| `logits` | Tensor | `[B, T, V]` | float16 / bfloat16 / float32 | CTC logits |
| `input_lengths` | Tensor | `[B]` | int32 / int64 | Effective time steps for each batch |
| `blank_id` | int | - | - | blank token id |
| `merge_repeated` | bool | - | - | Whether to merge consecutive duplicate tokens |
| `pad_id` | int | - | - | Output token padding value |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| `tokens` | `[B, max_decoded_len]` | int32 | padded decode token |
| `lengths` | `[B]` | int32 | Effective output length for each batch |

### Constraints

- `logits` Must be 3D.
- `input_lengths.shape == [B]`.
- `blank_id` Must be within the `[0, V)`.
- `input_lengths` Will be cropped to `[0, T]` Range.
- If a batch has no valid tokens, then the corresponding `lengths[b]=0`,`tokens[b]` All will be `pad_id`.

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` | 1 ~ 16 | Variable-length batch |
| `T` | 8 ~ 256 | Temporal length |
| `V` | 8 ~ 512 | Size of vocab |
| `blank_id` | Other values within the range of 0 or V | Coverage of first public case |
| `merge_repeated` | {False, True} | Both are covered |

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**:

1. Mean relative error (MERE): The mean relative error across the sampling points.

   $$
   \text{MERE} = \text{avg}(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

2. Maximum relative error (MARE): The maximum relative error across the sampling points.

   $$
   \text{MARE} = \max(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

**Pass Criteria**:

| Data Types | FLOAT16 | BFLOAT16 | FLOAT32 | HiFLOAT32 | FLOAT8 E4M3 | FLOAT8 E5M2 |
|----------|---------|----------|---------|-----------|-------------|-------------|
| **Pass Threshold** | 2^-10 | 2^-7 | 2^-13 | 2^-11 | 2^-3 | 2^-2 |

It is considered passed when the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold. Integer output `tokens` and `lengths` Requires perfect consistency with the golden value.

## 5. Standard Golden Code

```python
#!/usr/bin/python3
# coding=utf-8

import torch


def ctc_greedy_decode(
    logits: torch.Tensor,
    input_lengths: torch.Tensor,
    blank_id: int = 0,
    merge_repeated: bool = True,
    pad_id: int = -1,
):
    if logits.dim() != 3:
        raise ValueError("logits must be [B, T, V]")
    if input_lengths.dim() != 1 or input_lengths.shape[0] != logits.shape[0]:
        raise ValueError("input_lengths must be [B]")
    batch, steps, vocab = logits.shape
    if blank_id < 0 or blank_id >= vocab:
        raise ValueError("blank_id must be in [0, V)")

    pred = torch.argmax(logits.float(), dim=-1).cpu()
    lengths_in = torch.clamp(input_lengths.to(torch.long).cpu(), min=0, max=steps)
    sequences = []
    max_out = 0
    for b in range(batch):
        seq = []
        prev = None
        for token in pred[b, :int(lengths_in[b].item())].tolist():
            if token == blank_id:
                prev = token
                continue
            if merge_repeated and prev == token:
                prev = token
                continue
            seq.append(int(token))
            prev = token
        sequences.append(seq)
        max_out = max(max_out, len(seq))

    max_out = max(max_out, 1)
    tokens = torch.full((batch, max_out), int(pad_id), dtype=torch.int32, device=logits.device)
    lengths = torch.empty((batch,), dtype=torch.int32, device=logits.device)
    for b, seq in enumerate(sequences):
        lengths[b] = len(seq)
        if seq:
            tokens[b, :len(seq)] = torch.tensor(seq, dtype=torch.int32, device=logits.device)
    return tokens, lengths
```
