# aggregate_hidden Operator API

## 1. Operator Overview

Perform one-dimensional grouped causal convolution operations on tokens in the hidden layer, with the convolution window size fixed at 3. This operator is mainly used in Mamba/state space models in large language model inference, performing sliding window aggregation on hidden states.

**Main Use Cases**:
- LLM: Mamba/state space model in inference
- One-dimensional grouped causal convolution between hidden layer tokens
- Supports optional masking operations

**Operator Characteristics**:
- Difficulty level: L2 (Convolution)
- 3: Input (mask is optional), 1: Output, no attribute parameters
- Supports input in ND format
- Deterministic computation

## 2. Operator Definition

### Formula

Assuming the shape of the input and output is [S, B, H], and the shape of the convolution weights is [W, H], with i and j representing the indices of the S and B axes respectively, then the output will be represented as:

$$
output[i,j] = mask[j,i] \times \sum_{k=0}^{W-1} input[i-k,j] \times weight[W-1-k]
$$

Where, padding for invalid positions is 0; currently, W only supports 3.

When the mask is None, mask[j,i] is considered 1 (i.e., no masking operation is performed).

## 3. API Specification

### Prototype

```python
cann_bench.aggregate_hidden(Tensor input, Tensor weight, Tensor? mask=None) -> Tensor output
```

### Input Parameters

<table style="undefined;table-layout: fixed; width: 1565px">
  <colgroup>
    <col style="width: 146px">
    <col style="width: 135px">
    <col style="width: 326px">
    <col style="width: 246px">
    <col style="width: 275px">
    <col style="width: 101px">
    <col style="width: 190px">
    <col style="width: 146px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Usage Instructions</th>
      <th>Data Types</th>
      <th>Data format</th>
      <th>Dimension (shape)</th>
      <th>Discontinuous Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>input</td>
      <td>Input</td>
      <td>Device-side aclTensor represents the data to be calculated, corresponding to input in the formula.</td>
      <td><ul><li>Empty Tensors are not supported.<li>Shape is [S, B, H].</ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>Input</td>
      <td>Device-side aclTensor represents the convolution weights, corresponding to weight in the formula.</td>
      <td><ul><li>Empty Tensors are not supported.<li>Shape is [W, H].<li>W currently only supports 3.<li>The data type must be consistent with input.</ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>maskOptional</td>
      <td>Input</td>
      <td>Device-side aclTensor represents the output mask of the convolution operation, corresponding to mask in the formula.</td>
      <td><ul><li>Shape is [B, S].<li>Optional input, default value is None.</ul></td>
      <td>BOOL</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
  </tbody>
</table>


### Output Description

<table style="undefined;table-layout: fixed; width: 1565px">
  <colgroup>
    <col style="width: 146px">
    <col style="width: 135px">
    <col style="width: 326px">
    <col style="width: 246px">
    <col style="width: 275px">
    <col style="width: 101px">
    <col style="width: 190px">
    <col style="width: 146px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Usage Instructions</th>
      <th>Data Types</th>
      <th>Data format</th>
      <th>Dimension (shape)</th>
      <th>Discontinuous Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the workspace size that needs to be requested on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

### Data Types

| input dtype | weight dtype | mask dtype | output dtype |
|------------|-------------|-----------|-------------|
| bfloat16 | bfloat16 | bool | bfloat16 |
| float16 | float16 | bool | float16 |

### Constraints

- The data types of input, weight, and output must be consistent.
- B (BatchSize): Value range is 1 to 8
- S (SeqLength): Value range is 1 to 32K
- H (HiddenSize): Value range is 384 (192 × 2) to 24576 (192 × 128)
- W: Currently only supports 3
- Deterministic computation

### Support range table

| Parameter | Minimum value | Maximum value | Description |
|------|-------|-------|------|
| S | 1 | 32768 | Sequence length |
| B | 1 | 8 | Batch size |
| H | 384 | 24576 | Hidden dimension (multiple of 192) |
| W | 3 | 3 | Convolution window (fixed) |

## 4. Accuracy Requirements

| Input type | MERE threshold | MARE threshold |
|---------|----------|----------|
| bfloat16 | ≤ 2.0 | ≤ 1.2 |
| float16 | ≤ 2.0 | ≤ 1.2 |

Accuracy comparison method: cv_fused_double_benchmark (based on float64 accuracy).

## 5. Standard Golden Code

```python
import torch
import torch.nn.functional as F

def aggregate_hidden(input: torch.Tensor, weight: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    """
    One-dimensional group causal convolution performed on tokens in the hidden layer.

    output[i,j] = mask[j,i] * sum(k=0..W-1) input[i-k,j] * weight[W-1-k]

    Args:
        input: Data to be calculated in [S, B, H], bfloat16 / float16.
        weight: Convolutional weights in [W, H], W=3, data type consistent with input.
        mask: Optional mask in [B, S], bool type, default is None.

    Returns:
        output: Convolutional output in [S, B, H], data type consistent with input.
    """
    S, B, H = input.shape
    W = weight.shape[0]

    input_fp64 = input.double()
    weight_fp64 = weight.double()

    # weight [W, H] -> [H, 1, W] for grouped Conv1d
    conv_weight = weight_fp64.t().unsqueeze(1)  # [H, 1, W]

    # input [S, B, H] -> [B, H, S]
    conv_input = input_fp64.permute(1, 2, 0)

    # causal padding: prepend W-1 zeros
    conv_input = torch.cat([
        torch.zeros((B, H, W - 1), device=input.device, dtype=torch.float64),
        conv_input
    ], dim=-1)  # [B, H, S + W - 1]

    # grouped 1D convolution
    conv_output = F.conv1d(conv_input, conv_weight, groups=H)  # [B, H, S]

    # [B, H, S] -> [S, B, H]
    output = conv_output.permute(2, 0, 1)

    # apply mask
    if mask is not None:
        # mask [B, S] -> [S, B]
        mask_sb = mask.t()
        output[~mask_sb] = 0

    return output.to(input.dtype)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench
S, B, H, W = 4096, 4, 768, 3
input = torch.randn(S, B, H, dtype=torch.bfloat16, device='npu')
weight = torch.randn(W, H, dtype=torch.bfloat16, device='npu')
mask = torch.ones(B, S, dtype=torch.bool, device='npu')

output = cann_bench.aggregate_hidden(input, weight, mask=mask)
# output shape: [S, B, H] = [4096, 4, 768]
```
