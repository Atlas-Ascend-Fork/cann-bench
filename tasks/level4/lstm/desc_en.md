# LSTM Operator API

## 1. Operator Overview

Long Short-Term Memory Recurrent Neural Network operator, achieves long-range dependency modeling through input gate, forget gate, output gate, and cell state gating mechanisms, supports multi-layer stacking, two-way processing, projection dimensionality reduction, and optional bias.

**Main Use Cases**:
- Sequence-to-sequence modeling in natural language processing (machine translation, text generation)
- Temporal feature modeling in speech recognition and synthesis
- Time series prediction and long-range dependency modeling
- Large-scale hidden state scenarios requiring projection dimensionality reduction (proj_size)

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Multi-input (x, weight_ih, weight_hh, optional bias_ih, bias_hh, h0, c0) three-output (y, hn, cn)
- Supports multi-layer stacking, bidirectional processing, batch_first format, and projection dimensionality reduction; this benchmark is in inference mode, no inter-layer Dropout is performed

## 2. Operator Definition

### Formula

For each time step $t$:

$$
i_t = \sigma(W_i x_t + U_i h_{t-1} + b_i) \quad \text{(input gate)}
$$

$$
f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f) \quad \text{(forget gate)}
$$

$$
g_t = \tanh(W_g x_t + U_g h_{t-1} + b_g) \quad \text{(candidate cell state)}
$$

$$
o_t = \sigma(W_o x_t + U_o h_{t-1} + b_o) \quad \text{(output gate)}
$$

$$
c_t = f_t \odot c_{t-1} + i_t \odot g_t \quad \text{(cell state)}
$$

$$
h_t' = o_t \odot \tanh(c_t) \quad \text{(hidden state)}
$$

When `projSize > 0`When (LSTM with Projection / LSTMP), the hidden state is then projected through a projection matrix. $W_{hr}$ The hidden state is reduced to projSize dimensions.`projSize = 0` when $h_t = h_t'$:

$$
h_t = W_{hr}\, h_t' = W_{hr}\,(o_t \odot \tanh(c_t)) \quad \text{(projected hidden state, dimension projSize)}
$$

where:
- $i_t, f_t, o_t$ These can be identified as the input gate, forget gate, and output gate, respectively.
- $g_t$ These represent the candidate cell states.
- $c_t$ These represent the cell states.$h_t$ These represent the hidden state.$h_t'$ These represent the hidden state before projection, with a distinction only made when projSize > 0.
- $W_{hr}$ The projection matrix has a specific shape. $(\text{projSize}, \text{hiddenSize})$This occurs only when projSize > 0 / LSTMP.
- $\sigma$ For the sigmoid function$\odot$ For element-wise multiplication

## 3. API Specification

### Prototype

```python
cann_bench.lstm(Tensor x, TensorList weight_ih, TensorList weight_hh, int inputSize, int hiddenSize, int numLayers, bool bias=True, bool batchFirst=False, float dropout=0.0, bool bidirectional=False, int projSize=0, TensorList? bias_ih=None, TensorList? bias_hh=None, TensorList? weight_hr=None, Tensor? h0=None, Tensor? c0=None) -> (Tensor y, Tensor hn, Tensor cn)
```

### Input Parameters

The following text is recorded `num_directions = 2 if bidirectional else 1`,
`H_out = projSize if projSize > 0 else hiddenSize`.Hidden state usage `H_out`The cell state is always used `hiddenSize`.

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input sequence tensor, shape (S, B, input_size) or (B, S, input_size) |
| weight_ih | TensorList | Required | Inputs to the hidden layer weight list, each layer/direction as a separate tensor. See the weight list format for details |
| weight_hh | TensorList | Required | Hidden layer to hidden layer weight list, each tensor shape (4 * hiddenSize, H_out) |
| inputSize | int | Required | Input feature dimension |
| hiddenSize | int | Required | Features of cell states and hidden states before projection |
| numLayers | int | 1 | Number of recurrent layers |
| bias | bool | true | Whether to use bias |
| batchFirst | bool | false | Whether the input is in (B, S, input_size) format |
| dropout | float | 0.0 | Inter-layer Dropout probability parameters are retained; not effective in inference mode |
| bidirectional | bool | false | Whether it's a bidirectional LSTM |
| projSize | int | 0 | Projection dimension (enabled with LSTM with Projection when > 0). |
| bias_ih | TensorList | None | Input to the hidden layer bias list (optional), each tensor shape (4 * hiddenSize) |
| bias_hh | TensorList | None | Hidden layer to hidden layer bias list (optional), each tensor shape (4 * hiddenSize) |
| weight_hr | TensorList | None | List of projection matrices (optional, required only when projSize > 0 / LSTMP), one tensor per layer/per direction, with a shape of (projSize, hiddenSize). |
| h0 | Tensor | None | Initial hidden state (optional, default is all 0), shape is (numLayers * num_directions, B, H_out) |
| c0 | Tensor | None | Initial cell states (optional, default is all 0), with a shape of (numLayers * num_directions, B, hiddenSize). |

### Weight list format

LSTM has 4 gates (i, f, g, o), and each gate requires a separate weight matrix. The weights are input in the form of TensorList, with each layer and direction being a separate tensor.

**Calculation of TensorList length:**

- `len(weight_ih) = numLayers * num_directions`
- `len(weight_hh) = numLayers * num_directions`
- `len(weight_hr) = numLayers * num_directions` (`projSize > 0` At that time)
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
| weight_ih (unidirectional) | (4*hiddenSize, inputSize) | (4*hiddenSize, H_out) |
| weight_ih (bidirectional) | (4*hiddenSize, inputSize) | (4*hiddenSize, 2*H_out) |
| weight_hh | (4*hiddenSize, H_out) | (4*hiddenSize, H_out) |
| weight_hr (only when projSize > 0) | (projSize, hiddenSize) | (projSize, hiddenSize) |
| bias_ih/bias_hh | (4*hiddenSize) | (4*hiddenSize) |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | (S, B, num_directions * H_out) or (B, S, num_directions * H_out) | Same as input x | Output sequence |
| hn | (numLayers * num_directions, B, H_out) | Same as input x | Final hidden state |
| cn | (numLayers * num_directions, B, hiddenSize) | Same as input x | Final cell state. |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float32 | float32 |
| float16 | float16 |
| bfloat16 | bfloat16 |

### Constraints

- The dtype of all input tensors must be consistent
- LSTM has 4 gates (i, f, g, o), so the number of rows in the weight matrix is 4 * hiddenSize.
- For multi-layer LSTM, the input of Layer k comes from the output of the previous layer, so the column dimension of weight_ih needs to be adjusted
- When `bias=true` When,`bias_ih` and `bias_hh` Must be provided
- When `bidirectional=true` When num_directions = 2, otherwise it is 1
- This operator performs inference forward, with Dropout disabled in all layers. Even `numLayers > 1` And `dropout > 0`Neither a random mask is generated or applied.
- `projSize > 0` Must satisfy `projSize < hiddenSize`, and provide `weight_hr`The effective dimension of the hidden state is `H_out=projSize`The dimension of cell state remains the same `hiddenSize`.
- `batchFirst=true` When the shape of input x is (B, S, input_size), the shape of output y is (B, S, num_directions * H_out)

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `S`(Sequence length) | 1 ~ 2048 | cases.csv measured for 5 to 200 |
| `B` (batch) | 1 ~ 256 | cases.csv measured for 2 to 32 |
| `inputSize` | 1 ~ 2048 | cases.csv measured for 32 to 512 |
| `hiddenSize` | 1 ~ 2048 | cases.csv is measured against 16 ~ 256; the number of weight rows = 4 * hiddenSize |
| `numLayers` | 1 ~ 8 | cases.csv measured for 1 to 3 |
| `bias` | {true, false} | cases.csv covers two cases; when true, bias_ih / bias_hh must be provided |
| `batchFirst` | {true, false} | cases.csv covers two cases; when true, x is (B, S, inputSize) |
| `dropout` | 0.0 ~ 1.0 | cases.csv, 0.0 ~ 0.1 have been measured; parameters are retained, but they do not take effect in inference mode |
| `bidirectional` | {true, false} | cases.csv covers two cases; when true, num_directions = 2 |
| `projSize` | 0, or 0 < projSize < hiddenSize | cases.csv is measured against 0 / 16; projection dimensionality reduction is enabled when > 0 |
| `h0`, `c0` Dimension: 0 | = numLayers * num_directions | Optional; default is all 0 |

Constraints:`weight_ih[k]` Shape: (4 * hiddenSize, inputSize) (for layer 0) or (4 * hiddenSize, num_directions * H_out) (for other layers);`weight_hh[k]` The shape is (4 * hiddenSize, H_out);`bias_ih[k]`,`bias_hh[k]` Shape: (4 * hiddenSize); length of TensorList = numLayers * num_directions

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

def lstm(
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
    projSize: int = 0,
    bias_ih: Optional[List[torch.Tensor]] = None,
    bias_hh: Optional[List[torch.Tensor]] = None,
    weight_hr: Optional[List[torch.Tensor]] = None,
    h0: Optional[torch.Tensor] = None,
    c0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Forward calculation of LSTM (compared to PyTorch and torch.nn.LSTM)

    Args:
        x: Input sequence (S, B, inputSize) or (B, S, inputSize) if batch_first
        weight_ih: TensorList, one [4*hiddenSize, input_dim] tensor per layer and direction
        weight_hh: TensorList, one [4*hiddenSize, hiddenSize or projSize] tensor per layer and direction
        inputSize: Input feature dimension
        hiddenSize: Hidden state dimension
        numLayers: Number of layers
        bias: Whether to use bias
        batchFirst: Is the input format (batch, seq, feature)
        dropout: between retention layers dropout parameters; not effective under reasoning mode
        bidirectional: Bidirectional processing
        projSize: Projection dimension (> 0, use LSTM with Projection / LSTMP)
        bias_ih: TensorList?, one [4*hiddenSize] tensor per layer and direction
        bias_hh: TensorList?, one [4*hiddenSize] tensor per layer and direction
        weight_hr: TensorList?, projection matrix, one [projSize, hiddenSize] per layer and direction
            Tensor; required only for projSize > 0 (LSTMP required)
        h0: Initial hidden state: [numLayers*num_directions, B, hiddenSize or projSize]
        c0: Initial cell state: [numLayers*num_directions, B, hiddenSize]

    Returns:
        y: Output sequence
        hn: Final hidden state
        cn: Final cell state
    """
    num_directions = 2 if bidirectional else 1
    gate_size = 4 * hiddenSize  # LSTM: i, f, g, o
    effective_hidden = projSize if projSize > 0 else hiddenSize

    if projSize > 0 and weight_hr is None:
        raise ValueError("projSize>0 (LSTMP) requires weight_hr (projection matrix list)")

    lstm_layer = torch.nn.LSTM(
        input_size=inputSize,
        hidden_size=hiddenSize,
        num_layers=numLayers,
        bias=bias,
        batch_first=batchFirst,
        dropout=dropout if numLayers > 1 else 0.0,
        bidirectional=bidirectional,
        proj_size=projSize if projSize > 0 else 0,
    )

    input_dtype = x.dtype
    lstm_layer = lstm_layer.float().to(x.device)
    # Inference golden: disable inter-layer dropout so the reference is deterministic
    # (nn.Module defaults to train mode; for numLayers>1 + dropout>0 the forward would
    # apply a random mask each call -> nondeterministic hn/cn that no kernel can match).
    lstm_layer.eval()

    # Calculate the input dimensions for each layer
    layer_inputs = [inputSize]
    for layer in range(1, numLayers):
        layer_inputs.append(effective_hidden * num_directions)

    # Set the weight parameter in TensorList format. When projSize > 0, the upper projection weight weight_hr must be set.
    # Otherwise, nn.LSTM uses a randomly initialized projection matrix -> the reference output is nondeterministic.
    with torch.no_grad():
        for layer in range(numLayers):
            layer_input = layer_inputs[layer]
            for d in range(num_directions):
                idx = layer * num_directions + d
                suffix = f"l{layer}" if d == 0 else f"l{layer}_reverse"

                # Extract the corresponding tensor from TensorList
                wi = weight_ih[idx][:gate_size, :layer_input]
                wh = weight_hh[idx][:gate_size, :effective_hidden]

                getattr(lstm_layer, f'weight_ih_{suffix}').copy_(wi.float())
                getattr(lstm_layer, f'weight_hh_{suffix}').copy_(wh.float())

                if projSize > 0:
                    wr = weight_hr[idx][:projSize, :hiddenSize]
                    getattr(lstm_layer, f'weight_hr_{suffix}').copy_(wr.float())

                if bias and bias_ih is not None and bias_hh is not None:
                    bi = bias_ih[idx][:gate_size]
                    bh = bias_hh[idx][:gate_size]
                    getattr(lstm_layer, f'bias_ih_{suffix}').copy_(bi.float())
                    getattr(lstm_layer, f'bias_hh_{suffix}').copy_(bh.float())

    x_float = x.float()
    if h0 is None:
        batch_size = x.shape[1] if not batchFirst else x.shape[0]
        h0 = torch.zeros(numLayers * num_directions, batch_size, effective_hidden,
                         dtype=torch.float32, device=x.device)
    else:
        h0 = h0.float()

    if c0 is None:
        batch_size = x.shape[1] if not batchFirst else x.shape[0]
        c0 = torch.zeros(numLayers * num_directions, batch_size, hiddenSize,
                         dtype=torch.float32, device=x.device)
    else:
        c0 = c0.float()

    y, (hn, cn) = lstm_layer(x_float, (h0, c0))
    y = y.to(input_dtype)
    hn = hn.to(input_dtype)
    cn = cn.to(input_dtype)

    return y, hn, cn
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# Single-layer one-way LSTM (TensorList format)
seq_len, batch, input_size, hidden_size = 20, 8, 128, 256
x = torch.randn(seq_len, batch, input_size, dtype=torch.float32, device="npu")
weight_ih = [torch.randn(4 * hidden_size, input_size, dtype=torch.float32, device="npu")]
weight_hh = [torch.randn(4 * hidden_size, hidden_size, dtype=torch.float32, device="npu")]
bias_ih = [torch.randn(4 * hidden_size, dtype=torch.float32, device="npu")]
bias_hh = [torch.randn(4 * hidden_size, dtype=torch.float32, device="npu")]
y, hn, cn = cann_bench.lstm(x, weight_ih, weight_hh,
                               inputSize=input_size, hiddenSize=hidden_size, numLayers=1,
                               bias=True, batchFirst=False, bidirectional=False,
                               bias_ih=bias_ih, bias_hh=bias_hh)

# Two-way LSTM
weight_ih_bi = [torch.randn(4 * hidden_size, input_size), torch.randn(4 * hidden_size, input_size)]
weight_hh_bi = [torch.randn(4 * hidden_size, hidden_size), torch.randn(4 * hidden_size, hidden_size)]
y_bi, hn_bi, cn_bi = cann_bench.lstm(x, weight_ih_bi, weight_hh_bi,
                                        inputSize=input_size, hiddenSize=hidden_size, numLayers=1,
                                        bias=False, bidirectional=True)
```
