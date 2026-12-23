# GRU Operator API

## 1. Operator Overview

Gated Recurrent Unit: An operator for recurrent neural networks that implements a gating mechanism. It controls the flow of information by updating and resetting gates, supporting multi-layer stacking, bidirectional processing, and optional bias settings.

**Main Use Cases**:
- Sequence modeling in natural language processing (machine translation, text classification)
- Temporal feature extraction in speech recognition
- Time series prediction and anomaly detection
- A lightweight alternative to LSTM (fewer parameters, no cell states)

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Multi-input (x, weight_ih, weight_hh, optional bias_ih, bias_hh, h0) dual-output (y, hn)
- Supports multi-layer stacking, bidirectional processing, batch_first format, and inter-layer Dropout

## 2. Operator Definition

### Formula

For each time step $t$:

$$
z_t = \sigma(W_z x_t + U_z h_{t-1} + b_z)
$$

$$
r_t = \sigma(W_r x_t + U_r h_{t-1} + b_r)
$$

$$
n_t = \tanh(W_n x_t + r_t \odot (U_n h_{t-1} + b_n))
$$

$$
h_t = (1 - z_t) \odot n_t + z_t \odot h_{t-1}
$$

where:
- $z_t$ Updates the gate to control the retention ratio of the hidden state from the previous time step
- $r_t$ Resets the gate to control the influence of the hidden state from the previous time step on the candidate states
- $n_t$ For the candidate hidden states
- $h_t$ For the hidden state at the current time step
- $\sigma$ For the sigmoid function$\odot$ For element-wise multiplication

## 3. API Specification

### Prototype

```python
cann_bench.gru(Tensor x, TensorList weight_ih, TensorList weight_hh, int inputSize, int hiddenSize, int numLayers, bool bias=True, bool batchFirst=False, float dropout=0.0, bool bidirectional=False, TensorList? bias_ih=None, TensorList? bias_hh=None, Tensor? h0=None) -> (Tensor y, Tensor hn)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input sequence tensor, shape (S, B, input_size) or (B, S, input_size) |
| weight_ih | TensorList | Required | Inputs to the hidden layer weight list, each layer/direction as a separate tensor. See the weight list format for details |
| weight_hh | TensorList | Required | Hidden layer to hidden layer weight list, each tensor shape (3 * hiddenSize, hiddenSize) |
| inputSize | int | Required | Input feature dimension |
| hiddenSize | int | Required | Hidden state feature dimension |
| numLayers | int | 1 | Number of recurrent layers |
| bias | bool | true | Whether to use bias |
| batchFirst | bool | false | Whether the input is in (B, S, input_size) format |
| dropout | float | 0.0 | Dropout probability |
| bidirectional | bool | false | Whether it's a bidirectional GRU |
| bias_ih | TensorList | None | Input to the hidden layer bias list (optional), each tensor shape (3 * hiddenSize) |
| bias_hh | TensorList | None | Hidden layer to hidden layer bias list (optional), each tensor shape (3 * hiddenSize) |
| h0 | Tensor | None | Initial hidden state (optional, default is all 0), shape is (num_layers * num_directions, B, hiddenSize) |

### Weight list format

GRU has 3 gates (z, r, n), each gate requires a separate weight matrix. Weights are input in the form of TensorList, with each layer and direction being a separate tensor.

**Calculation of TensorList length:**

- `len(weight_ih) = numLayers * num_directions`
- `len(weight_hh) = numLayers * num_directions`
- `len(bias_ih) = numLayers * num_directions`(With bias if applicable)
- `len(bias_hh) = numLayers * num_directions`(With bias if applicable)

**Arrangement order:**

```text
[weight_ih_l0, weight_ih_l0_reverse, weight_ih_l1, weight_ih_l1_reverse, ...]  (bidirectional=true)
[weight_ih_l0, weight_ih_l1, ...]  (bidirectional=false)
```

**Shape of each tensor:**

| Parameter | Layer 0 | Layer k (k>0) |
|------|---------|---------------|
| weight_ih (unidirectional) | (3*hiddenSize, inputSize) | (3*hiddenSize, hiddenSize) |
| weight_ih (bidirectional) | (3*hiddenSize, inputSize) | (3*hiddenSize, 2*hiddenSize) |
| weight_hh | (3*hiddenSize, hiddenSize) | (3*hiddenSize, hiddenSize) |
| bias_ih/bias_hh | (3*hiddenSize) | (3*hiddenSize) |

**Examples:**

- Single-layer unidirectional: `weight_ih = [tensor(3*H, inputSize)]`, `weight_hh = [tensor(3*H, H)]`
- Single-layer bidirectional: `weight_ih = [tensor(3*H, inputSize), tensor(3*H, inputSize)]` (forward + reverse)
- Two-layer bidirectional: `weight_ih = [tensor(3*H, inputSize), tensor(3*H, inputSize), tensor(3*H, 2*H), tensor(3*H, 2*H)]`

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | (S, B, num_directions * hiddenSize) or (B, S, num_directions * hiddenSize) | Same as input x | Output sequence |
| hn | (num_layers * num_directions, B, hiddenSize) | Same as input x | Final hidden state |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float32 | float32 |
| float16 | float16 |
| bfloat16 | bfloat16 |

### Constraints

- The dtype of all input tensors must be consistent
- GRU has 3 gates (z, r, n), so the number of rows in the weight matrix is 3 * hiddenSize
- For multi-layer GRU, the input of Layer k comes from the output of the previous layer, so the column dimension of weight_ih needs to be adjusted
- When `bias=true` When,`bias_ih` and `bias_hh` Must be provided
- When `bidirectional=true` When num_directions = 2, otherwise it is 1
- `dropout` Only effective when `numLayers > 1` Applied between layers (not at the last layer)
- `batchFirst=true` When the shape of input x is (B, S, input_size), the shape of output y is (B, S, num_directions * hiddenSize)
- PyTorch and GRU use float32 for calculations internally. float16/bfloat16 will be converted to float32 before calculation, and the result will be converted back to the original dtype

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `S`(Sequence length) | 1 ~ 1024 | cases.csv measured for 5 to 200 |
| `B` (batch) | 1 ~ 256 | cases.csv measured for 2 to 32 |
| `inputSize` | 1 ~ 1024 | cases.csv was measured against 32 ~ 512, including non-aligned values 63 / 127 |
| `hiddenSize` | 1 ~ 1024 | cases.csv was measured against 16 ~ 256, including non-aligned values 31 / 127 |
| `numLayers` | 1 ~ 8 | cases.csv measured against 1/2/3 |
| `bias` | {true, false} | cases.csv was measured to cover both values; when true, both values must be provided `bias_ih` and `bias_hh`Each tensor shape = (3 * hiddenSize) |
| `batchFirst` | {true, false} | cases.csv was measured to cover both values; when true, the x shape is (B, S, inputSize), otherwise (S, B, inputSize) |
| `dropout` | 0.0 ~ 1.0 | cases.csv was measured against 0.0 / 0.1, only effective when `numLayers > 1` True |
| `bidirectional` | {true, false} | cases.csv was measured to cover both values; when true, num_directions = 2, the length of the weight/bias list must be × 2 |
| Input dtype | {float32, float16, bfloat16} | cases.csv covered all three dtype; all input tensors must have the same dtype |

Constraints:

- `len(weight_ih) = len(weight_hh) = numLayers * num_directions`;`bias=true` when `len(bias_ih) = len(bias_hh) = numLayers * num_directions`
- `weight_ih[0]` shape = `(3*hiddenSize, inputSize)`;`weight_ih[k]` (k≥ 1, one-way) shape = `(3*hiddenSize, hiddenSize)`For two-way, = `(3*hiddenSize, 2*hiddenSize)`
- `weight_hh[*]` shape = `(3*hiddenSize, hiddenSize)`
- `h0` Optional, shape must be `(numLayers * num_directions, B, hiddenSize)`dtype must match x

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

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.


## 5. Standard Golden Code

```python
import torch
from typing import List, Optional, Tuple

def gru(
    x: torch.Tensor,
    weight_ih: List[torch.Tensor],
    weight_hh: List[torch.Tensor],
    inputSize: int,
    hiddenSize: int,
    numLayers: int = 1,
    bias: bool = True,
    batchFirst: bool = False,
    dropout: float = 0.0,
    bidirectional: bool = False,
    bias_ih: Optional[List[torch.Tensor]] = None,
    bias_hh: Optional[List[torch.Tensor]] = None,
    h0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_directions = 2 if bidirectional else 1
    gru_layer = torch.nn.GRU(
        input_size=inputSize, hidden_size=hiddenSize, num_layers=numLayers,
        bias=bias, batch_first=batchFirst,
        dropout=dropout if numLayers > 1 else 0.0, bidirectional=bidirectional
    )
    input_dtype = x.dtype
    gru_layer = gru_layer.float()

    with torch.no_grad():
        for layer in range(numLayers):
            getattr(gru_layer, f'weight_ih_l{layer}').copy_(weight_ih[layer * num_directions].float())
            getattr(gru_layer, f'weight_hh_l{layer}').copy_(weight_hh[layer * num_directions].float())
            if bias and bias_ih is not None:
                getattr(gru_layer, f'bias_ih_l{layer}').copy_(bias_ih[layer * num_directions].float())
            if bias and bias_hh is not None:
                getattr(gru_layer, f'bias_hh_l{layer}').copy_(bias_hh[layer * num_directions].float())
            if bidirectional:
                getattr(gru_layer, f'weight_ih_l{layer}_reverse').copy_(weight_ih[layer * num_directions + 1].float())
                getattr(gru_layer, f'weight_hh_l{layer}_reverse').copy_(weight_hh[layer * num_directions + 1].float())
                if bias and bias_ih is not None:
                    getattr(gru_layer, f'bias_ih_l{layer}_reverse').copy_(bias_ih[layer * num_directions + 1].float())
                if bias and bias_hh is not None:
                    getattr(gru_layer, f'bias_hh_l{layer}_reverse').copy_(bias_hh[layer * num_directions + 1].float())

    x_float = x.float()
    if h0 is None:
        batch_size = x.shape[1] if not batchFirst else x.shape[0]
        h0 = torch.zeros(numLayers * num_directions, batch_size, hiddenSize, dtype=torch.float32)
    else:
        h0 = h0.float()
    y, hn = gru_layer(x_float, h0)
    return y.to(input_dtype), hn.to(input_dtype)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# Single-layer one-way GRU (TensorList format)
seq_len, batch, input_size, hidden_size = 20, 8, 128, 256
x = torch.randn(seq_len, batch, input_size, dtype=torch.float32, device="npu")
weight_ih = [torch.randn(3 * hidden_size, input_size, dtype=torch.float32, device="npu")]
weight_hh = [torch.randn(3 * hidden_size, hidden_size, dtype=torch.float32, device="npu")]
bias_ih = [torch.randn(3 * hidden_size, dtype=torch.float32, device="npu")]
bias_hh = [torch.randn(3 * hidden_size, dtype=torch.float32, device="npu")]
y, hn = cann_bench.gru(x, weight_ih, weight_hh,
                          inputSize=input_size, hiddenSize=hidden_size, numLayers=1,
                          bias=True, batchFirst=False, dropout=0.0, bidirectional=False,
                          bias_ih=bias_ih, bias_hh=bias_hh)

# Two-way GRU
weight_ih_bi = [torch.randn(3 * hidden_size, input_size, dtype=torch.float32, device="npu"),
                torch.randn(3 * hidden_size, input_size, dtype=torch.float32, device="npu")]
weight_hh_bi = [torch.randn(3 * hidden_size, hidden_size, dtype=torch.float32, device="npu"),
                torch.randn(3 * hidden_size, hidden_size, dtype=torch.float32, device="npu")]
y_bi, hn_bi = cann_bench.gru(x, weight_ih_bi, weight_hh_bi,
                                inputSize=input_size, hiddenSize=hidden_size, numLayers=1,
                                bias=False, batchFirst=False, dropout=0.0, bidirectional=True)
```
