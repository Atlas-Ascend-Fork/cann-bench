# moe_init_routing_v3 Operator API

## 1. Operator Overview

moe_init_routing_v3 operator

**Main Use Cases**:
- Initialization of MoE model gating routing
- Forward routing for large-scale sparse expert models
- Token distribution for Top-K expert selection strategy

**Operator Characteristics**:
- Difficulty level: L3 (MoE)
- 4 inputs, 4 outputs, 9 attribute parameters
- Optional attributes: active_num, expert_capacity, expert_num, drop_pad_mode, expert_tokens_num_type, expert_tokens_num_flag, quant_mode, active_expert_range, row_idx_type

## 2. Operator Definition

### Formula

- 1\. Sort the input expertIdx to obtain the sorted result sortedExpertIdx and the corresponding index sortedRowIdx:

    $$
    sortedExpertIdx, sortedRowIdx=keyValueSort(expertIdx,rowIdx)
    $$

  2\. Use sortedRowIdx as the position mapping to obtain expandedRowIdxOut:
    - When rowIdxType equals 1, output the scatter index

      $$
      expandedRowIdxOut[i]=sortedRowIdx[i]
      $$

    - When rowIdxType equals 0, output the gather index

      $$
      expandedRowIdxOut[sortedRowIdx[i]]=i
      $$

  3\. Count the histogram results for each expert in sortedExpertIdx to obtain expertTokensCountOrCumsumOutOptional:

    $$
    expertTokensCountOrCumsumOutOptional[i]=Histogram(sortedExpertIdx)
    $$

  4\. If quantMode is not equal to -1, calculate the quant result:
     - Static quant

     $$
     quantResult=round((x∗scaleOptional)+offsetOptional)
     $$

    - Dynamic quant:
        - If scale is not input:

            $$
            dynamicQuantScaleOutOptional = row\_max(abs(x)) / 127
            $$

            $$
            quantResult = round(x / dynamicQuantScaleOutOptional)
            $$

        - If scale is input:

            $$
            dynamicQuantScaleOutOptional = row\_max(abs(x * scaleOptional)) / 127
            $$

            $$
            quantResult = round(x / dynamicQuantScaleOutOptional)
            $$

  5\. If the active experts cover the entire expert range, transfer tokens according to the scatter index; otherwise, transfer tokens according to the gather index. When dropPadMode is 1, align the number of Tokens each expert needs to process to expertCapacity. Tokens exceeding expertCapacity will be dropped, and the shortage will be filled with 0. Obtain expandedXOut:
    - Non-quantization scenario
      - Transfer according to the scatter index

      $$
      expandedXOut[i]=x[scatterRowIdx[i] // K]
      $$

      - Transfer according to the gather index

      $$
      expandedXOut[gatherRowIdx[i]]=x[i // K]
      $$

    - Quantization scenario
      - Transfer according to the scatter index

      $$
      expandedXOut[i]=quantResult[scatterRowIdx[i] // K]
      $$

      - Transfer according to the gather index

      $$
      expandedXOut[gatherRowIdx[i]]=quantResult[i // K]
      $$

  6\. The number of valid elements in expandedRowIdxOut is availableIdxNum. The calculation method is to count the number of elements within the range of activeExpertRangeOptional in expertIdx.

    $$
    availableIdxNum = |\{x\in expertIdx| expert\_start \le x<expert\_end \ \}|
    $$

### Special Cases

| Input | Output |
|------|------|
| Each dimension is the degenerate shape of 1. | In normal calculations, the output shape is the same as the input. |
| Empty tensors (with a dimension of 0) | undefined behavior, should be avoided |

## 3. API Specification

### Prototype

```python
cann_bench.moe_init_routing_v3(Tensor x, Tensor expert_idx, Tensor? scale=None, Tensor? offset=None, int64 active_num=-1, int64 expert_capacity=-1, int64 expert_num=-1, int64 drop_pad_mode=0, int64 expert_tokens_num_type=0, bool expert_tokens_num_flag=false, int64 quant_mode=-1, list[int] active_expert_range=[0, 256], int64 row_idx_type=0) -> (Tensor expanded_x, Tensor expanded_row_idx, Tensor expert_tokens_count_or_cumsum, Tensor expanded_scale)
```

### Input and output parameter description

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 158px">
  <col style="width: 120px">
  <col style="width: 333px">
  <col style="width: 400px">
  <col style="width: 212px">
  <col style="width: 100px">
  <col style="width: 107px">
  <col style="width: 145px">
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
      <td>x (aclTensor)</td>
      <td>Input</td>
      <td>The input of MOE, which is the token feature input</td>
      <td>When the shape is (NUM_ROWS, H), the input type can be HIFLOAT8 if quantMode = 6.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32, INT8, HIFLOAT8</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertIdx (aclTensor)</td>
      <td>Input</td>
      <td>There are K processing experts corresponding to each row of features. The number of expert IDs cannot exceed the total number of experts.</td>
      <td>The shape is (NUM_ROWS, K).</td>
      <td>INT32</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleOptional (aclTensor)</td>
      <td>Input</td>
      <td>Represents the parameters used to calculate the quantized result.</td>
      <td><ul>
        <li>If not input, scale will not be used in the calculation.</li>
        <li>Optional input in non-quantized scenarios. If input, it must be a 1D Tensor with a shape of (NUM_ROWS,).</li>
        <li>Must be input in static quantization scenarios. The input must be a 1D Tensor with a shape of [1,].</li>
        <li>Optional input in dynamic quantization scenarios. If input, it must be a 2D Tensor with a shape of (expertEnd - expertStart, H).</li>
        <li>Not required in MXFP8 quantization scenarios where quantMode is 2 or 3.</li>
        <li>Not required in HIF8 direct conversion and HIF8 PERTOKEN quantization scenarios where quantMode is 6 or 8.</li>
        <li>In HIF8 PERTENSOR quantization scenarios where quantMode is 7, the input must be a 1D Tensor with a shape of [1,].</li>
        </ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1-2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>offsetOptional (aclTensor)</td>
      <td>Input</td>
      <td>Represents the offset value used to calculate the quant result.</td>
      <td><ul>
        <li>Not required in non-quantized scenarios.</li><li>Must be input in static quantization scenarios. The input must be a 1D Tensor with a shape of [1,].</li>
        <li>Not required in dynamic quantization, MXFP8 quantization, and HIF8 quantization scenarios.</li>
      </ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activeNum (int64_t)</td>
      <td>Input</td>
      <td>Represents the total maximum number of processing rows. Only a certain number of rows are valid when outputting expandedXOut.</td>
      <td>The input parameter must be greater than or equal to 0. 0 represents the Dropless scenario. When it is greater than 0, it represents the Active scenario. It is required that all experts process the total number of tokens together.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertCapacity (int64_t)</td>
      <td>Input</td>
      <td>Represents the number of tokens that each expert can process.</td>
      <td>The input parameter must be greater than 0 and less than NUM_ROWS.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertNum (int64_t)</td>
      <td>Input</td>
      <td>Represents the number of experts.</td>
      <td>When expertTokensNumType is in the mode of key_value, the value range is [0, 5120]; for other modes, the value range is [0, 10240].</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dropPadMode (int64_t)</td>
      <td>Input</td>
      <td>Indicates whether it is a DropPad scenario.</td>
      <td>Values are 0 and 1.
        <br>0: Indicates a dropless scenario, where expertCapacity is not verified in this scenario.
        <br>1: Indicates the DropPad scenario.
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertTokensNumType (int64_t)</td>
      <td>Input</td>
      <td>Indicates different histogram modes.</td>
      <td>Values are 0, 1, and 2.
        <br>0: Indicates the consume mode.
        <br>1: Indicates the count mode.
        <br>2: Indicates the key_value mode.
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertTokensNumFlag (bool)</td>
      <td>Input</td>
      <td>Indicates whether to output expertTokensCountOrCumsumOut. </td>
      <td>Values are false and true.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode (int64_t)</td>
      <td>Input</td>
      <td>Indicates different quantization scenarios.</td>
      <td>Values are 0, 1, -1, 2, 3, 6, 7, 8 (support varies by product, see description below).
        <br>0: Indicates a static quant scenario.
        <br>1: Indicates a dynamic quant scenario.
        <br>-1: Indicates a non-quantization scenario.
        <br>2: Indicates a MXFP8 quantization scenario, with quantization up to FLOAT8_E5M2 for expandedXOut.
        <br>3: Indicates a MXFP8 quantization scenario, with quantization up to FLOAT8_E4M3FN for expandedXOut.
        <br>6: Indicates a HIF8 direct conversion quantization scenario, with quantization up to HIFLOAT8 for expandedXOut.
        <br>7: Indicates a HIF8 PERTENSOR quantization scenario, with quantization up to HIFLOAT8 according to the pertensor mode for expandedXOut.
        <br>8: Indicates a HIF8 PERTOKEN quantization scenario, with quantization up to HIFLOAT8 according to the pertoken mode for expandedXOut.
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activeExpertRangeOptional (aclIntArray)</td>
      <td>Input</td>
      <td>Represents the range of active experts</td>
      <td>Length: 2, values within the array: [expertStart, expertEnd]. The left boundary is closed, and the right boundary is open. The value must be greater than or equal to 0, and expertEnd must not exceed expertNum. In Drop/Pad scenarios, expertStart equals 0, and expertEnd equals expertNum </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>rowIdxType (int64_t)</td>
      <td>Input</td>
      <td>Represents the index type used by expandedRowIdxOut</td>
      <td>Values: 0, 1
        <br>0: Represents gather-type indices
        <br>1: Represents scatter-type indices</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expandedXOut (aclTensor)</td>
      <td>Output</td>
      <td>Features extended based on expertIdx</td>
      <td><ul>
        <li>In Dropless scenarios, the shape is [NUM_ROWS * K, H].</li>
        <li>In Active scenarios, the shape is [min(activeNum, NUM_ROWS * K), H].</li>
        <li>In Drop/Pad scenarios, it is required to be a 3D Tensor with a shape of [expertNum, expertCapacity, H].</li>
        <li>In non-quantized scenarios, the data type is the same as x. In quantized scenarios, when quantMode is replaced by 0, 1, the data type supports INT8. When quantMode is replaced by 2, 3, the data type supports FLOAT8_E5M2 and FLOAT8_E4M3FN respectively. When quantMode is replaced by 6, 7, 8, the data type supports HIFLOAT8.</li>
      </ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32, INT8, FLOAT8_E5M2, FLOAT8_E4M3FN, HIFLOAT8</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
  </tbody></table>


### Output
  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 158px">
  <col style="width: 120px">
  <col style="width: 333px">
  <col style="width: 400px">
  <col style="width: 212px">
  <col style="width: 100px">
  <col style="width: 107px">
  <col style="width: 145px">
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
      <td>expandedRowIdxOut (aclTensor)</td>
      <td>Output</td>
      <td>Index mapping relationship between expandedXOut and x</td>
      <td>Output shape: (NUM_ROWS *K). The first availableIdxNum elements are valid data, and the remaining invalid data is determined by rowIdxType:
        <ul><li>When rowIdxType is 0, the invalid data is filled by -1.</li>
        <li>When rowIdxType is 1, the invalid data is not initialized.</li></ul>
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertTokensCountOrCumsumOut (aclTensor)</td>
      <td>Output</td>
      <td>Statistical results or cumulative values of the number of tokens processed by each expert.</td>
      <td><ul>
        <li>When expertTokensNumType is replaced by 0, it indicates that for experts within the range of activeExpertRangeOptional, the prefix sum of the total number of tokens after sorting is required.</li>
        <li>When expertTokensNumType is replaced by 1, it indicates the total number of tokens processed by experts within the range of activeExpertRangeOptional.</li>
        <li>When expertTokensNumType is 2, it indicates that within the range of activeExpertRangeOptional, the total number of tokens is non-0 for experts, as well as the total number of tokens processed by the corresponding experts.</li>
      </ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1-2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expandedScaleOut (aclTensor)</td>
      <td>Output</td>
      <td>Output the intermediate values of scaleOptional during different quantization processes.</td>
      <td> Output the product of all dimensions of the shape of expandedXOut, excluding the last dimension.
        <ul style="list-style-type: circle;">
        <li>In non-quantization scenarios, when scaleOptional is input, the first availableIdxNum elements are considered valid data.</li>
        <li>In dynamic quantization scenarios, when scaleOptional is input, the first availableIdxNum elements are considered valid data.</li>
        <li>Not output in static quantization scenarios.</li>
        <li>In MXFP8 quantization scenarios, output a type of FLOAT8_E8M0 with a shape of [NUM_ROWS*K, M], where M = CeilAlign (CeilDiv(H, 32), 2), and the first availableIdxNum elements of NUM_ROWS * K are valid data.</li>
        <li>In HIF direct-to-8 quantization scenarios, output a type of FLOAT32 with a shape of [NUM_ROWS*K,]. When scaleOptional is input, the first availableIdxNum elements are considered valid data.</li>
        <li>In HIF8 PERTENSOR quantization scenarios, expandedScaleOut is not output.</li>
        <li>In HIF8 PERTOKEN quantization scenarios, output a type of FLOAT32 with a shape of [NUM_ROWS*K, 1].</li></ul>
      </td>
      <td>FLOAT32, FLOAT8_E8M0</td>
      <td>ND</td>
      <td>1-2</td>
      <td>-</td>
    </tr>
  </tbody></table>

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| int8/float16/bfloat16/float32 | int8/float16/bfloat16/float32 |
| int8/float16/bfloat16/float32 | int32 |
| int8/float16/bfloat16/float32 | int64 |
| int8/float16/bfloat16/float32 | float32 |
| int32 | int8/float16/bfloat16/float32 |
| int32 | int32 |
| int32 | int64 |
| int32 | float32 |
| float32 | int8/float16/bfloat16/float32 |
| float32 | int32 |
| float32 | int64 |
| float32 | float32 |

### Constraints

- No additional constraints.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `ndim`(Number of input dimensions) | 1 ~ 2 | Cases: Actual measurement range |
| `dim_0`(Size of the 0 dimension) | 0 ~ 1048576 | Cases: Actual measurement range |
| `dim_1`(Size of the 1 dimension) | 1 ~ 5974 | Cases: Actual measurement range |
| `dtype` | bfloat16, float16, float32, int32, int8 | Cases: Actual coverage |
| `active_num` | -1 ~ 8388608 | Cases: Actual measurement range |
| `expert_capacity` | 0 ~ 32 | Cases: Actual measurement range |
| `expert_num` | 132 ~ 498 | Cases: Actual measurement range |
| `drop_pad_mode` | 0 ~ 1 | Cases: Actual measurement range |
| `expert_tokens_num_type` | 0 ~ 2 | Cases: Actual measurement range |
| `expert_tokens_num_flag` | False ~ True | Cases: Actual measurement range |
| `quant_mode` | -1 ~ 1 | Cases: Actual measurement range |
| `row_idx_type` | 0 ~ 1 | Cases: Actual measurement range |
| `active_expert_range` | [0, 124], [0, 150], [0, 251], [0, 256], [0, 266], [0, 27], [0, 498], [100, 103] | Cases measured values. |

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

| Data Types | FLOAT16 | BFLOAT16 | FLOAT32 |
|----------|---------|----------|---------|
| **Pass Threshold** | 2^-10 | 2^-7 | 2^-13 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

## 5. Standard Golden Code

```python
import torch
from typing import Optional, Tuple, List

def moe_init_routing_v3(
    x: torch.Tensor,
    expert_idx: torch.Tensor,
    scale: [torch.Tensor] = None,
    offset: Optional[torch.Tensor] = None,
    active_num: int = -1,
    expert_capacity: int = -1,
    expert_num: int = -1,
    drop_pad_mode: int = 0,
    expert_tokens_num_type: int = 0,
    expert_tokens_num_flag: bool = False,
    quant_mode: int = -1,
    active_expert_range: Optional[List[int]] = None,
    row_idx_type: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_dtype = x.dtype
    if x_dtype != torch.int8:
        x = x.to(torch.float64)
    else:
        x = x
    expert_idx = expert_idx
    if scale is not None:
        scale = scale
    if offset is not None:
        offset = offset
    expert_start = active_expert_range[0]
    expert_end = active_expert_range[1]
    num_rows = x.shape[0]
    h = x.shape[1]
    k = expert_idx.shape[1]

    expert_idx_in = expert_idx.clone().reshape(-1)
    actual_expert_total_num = int(torch.sum(
        (expert_idx >= expert_start) & (expert_idx < expert_end)).item())

    # print("cpu:",actual_expert_total_num)
    max_int32 = torch.iinfo(torch.int32).max
    expert_idx_in[expert_idx_in < expert_start] = max_int32
    sorted_expert_indices = torch.argsort(expert_idx_in, dim=-1, stable=True)
    sorted_expert_idx = expert_idx_in[sorted_expert_indices]

    if row_idx_type == 1:
        expanded_row_idx = sorted_expert_indices.clone()
    else:
        # gather
        expanded_row_idx = torch.ones(num_rows * k, dtype=torch.int32, device=x.device) * -1
        tmp_indices = torch.arange(actual_expert_total_num, dtype=torch.int32, device=x.device)
        expanded_row_idx[sorted_expert_indices[:actual_expert_total_num]] = tmp_indices

    # Calculate histograms.
    if not expert_tokens_num_flag:
        expert_tokens_count = None
    else:
        if drop_pad_mode == 0:
            if expert_tokens_num_type == 1:
                expert_tokens_count = torch.bincount(
                    sorted_expert_idx[:actual_expert_total_num] - expert_start,
                    minlength=(expert_end - expert_start))
            elif expert_tokens_num_type == 0:
                expert_tokens_count = torch.bincount(
                    sorted_expert_idx[:actual_expert_total_num] - expert_start,
                    minlength=(expert_end - expert_start))
                expert_tokens_count = torch.cumsum(expert_tokens_count, dim=0)
            elif expert_tokens_num_type == 2:
                # key-value
                unique_experts, counts = torch.unique(
                    sorted_expert_idx[:actual_expert_total_num], return_counts=True)
                expert_tokens_count = torch.stack([unique_experts.to(torch.int64), counts.to(torch.int64)], dim=1)
                pad_len = expert_num - expert_tokens_count.shape[0]
                if pad_len > 0:
                    pad_tensor = torch.zeros((pad_len, 2), dtype=torch.int64, device=x.device)
                    expert_tokens_count = torch.cat([expert_tokens_count, pad_tensor], dim=0)
        else:
            expert_tokens_count = torch.bincount(
                sorted_expert_idx[:actual_expert_total_num] - expert_start,
                minlength=(expert_end - expert_start))
        expert_tokens_count = expert_tokens_count.to(torch.int64)

    vaild_num = 0
    if drop_pad_mode == 0:
        if active_num <= 0:
            vaild_num = actual_expert_total_num
        else:
            vaild_num = min(active_num, actual_expert_total_num)
        expanded_scale = None
        expanded_x = x[sorted_expert_indices[:vaild_num] // k, :]
        if scale is not None and quant_mode == -1:
            expanded_scale = scale[sorted_expert_indices[:vaild_num] // k]
    else:
        # Calculation logic when droppad = 1.
        adapter_capacity(sorted_expert_indices, sorted_expert_idx, expert_capacity)

        sort_row_tmp = torch.full((expert_num * expert_capacity,), -1, dtype=torch.int64, device=x.device)
        offset_tmp = 0
        lastExpertId = 0
        for i in range(sorted_expert_indices.shape[0]):
            val = sorted_expert_indices[i].item()
            if val != -1:
                cur_expert = sorted_expert_idx[i].item()
                if lastExpertId != cur_expert:
                    offset_tmp = 0
                    lastExpertId = cur_expert
                sort_row_tmp[cur_expert * expert_capacity + offset_tmp] = val
                offset_tmp = offset_tmp + 1

        # expand_row_idx
        expanded_row_idx = torch.full(sorted_expert_indices.shape, -1, dtype=torch.int32, device=x.device)
        for i in range(sort_row_tmp.shape[0]):
            val = sort_row_tmp[i].item()
            if val != -1:
                expanded_row_idx[val] = i

        # expanded_x
        expanded_x_mask = torch.ones((expert_num * expert_capacity, h), dtype=torch.bool, device=x.device)
        expanded_x = torch.zeros((expert_num * expert_capacity, h), dtype=x.dtype, device=x.device)
        for i in range(sort_row_tmp.shape[0]):
            val = sort_row_tmp[i].item()
            if val != -1:
                expanded_x[i] = x[val // k]
                expanded_x_mask[i] = False

    # Non-quantization.
    if quant_mode == -1:
        expanded_x = expanded_x
        expanded_row_idx = expanded_row_idx
        if scale is None or drop_pad_mode == 1:
            expanded_scale = None

    # Static quantization.
    if quant_mode == 0:
        expanded_scale = None
        expanded_x_fp32 = expanded_x.to(torch.float32)
        scale_val = scale.to(torch.float32)
        offset_val = offset.to(torch.float32)
        scale_rst = expanded_x_fp32 * scale_val[0]
        add_offset = scale_rst + offset_val[0]
        round_data = torch.round(add_offset)
        round_data = torch.clamp(round_data, -128, 127)
        expanded_x = round_data.to(torch.int8)

    # Dynamic quantization
    if quant_mode == 1:
        x_final = expanded_x.to(torch.float32)
        if scale is None:
            x_abs = torch.abs(x_final)
            x_max = torch.max(x_abs, dim=-1, keepdim=True)[0]
            expanded_scale = x_max / 127.0
            expanded_x = torch.round(x_final / expanded_scale).to(torch.int8)
        else:
            scale = scale.to(torch.float32)
            if scale.shape[0] == 1:
                x_final = x_final * scale
            else:
                if drop_pad_mode == 0:
                    x_final = x_final * scale[sorted_expert_idx[:vaild_num] - expert_start]
                else:
                    for i in range(sort_row_tmp.shape[0]):
                        val = sort_row_tmp[i].item()
                        if val != -1:
                            x_final[i] = x_final[i] * scale[i // expert_capacity]

            x_abs = torch.abs(x_final)
            x_max = torch.max(x_abs, dim=-1, keepdim=True)[0]
            expanded_scale = x_max / 127.0
            expanded_x = torch.round(x_final / expanded_scale).to(torch.int8)

    if drop_pad_mode == 1:
        expanded_x = expanded_x.masked_fill(expanded_x_mask, 0)
        expanded_x = expanded_x.reshape(expert_num, expert_capacity, h)

    if row_idx_type == 1:
        expanded_row_idx = expanded_row_idx[:vaild_num]

    if drop_pad_mode == 0:
        if expanded_scale is not None:
            expanded_scale = expanded_scale.flatten()[:vaild_num]
        if active_num <= 0:
            active_num = num_rows * k
        else:
            active_num = min(active_num, num_rows * k)
        expanded_x = expanded_x[:vaild_num]
        # Transfer the tensor to CPU for padding, to avoid affecting NPU and OOM.
        original_device = expanded_x.device
        expanded_x, expanded_row_idx, expanded_scale = post_process_golden_output(
            expanded_x.cpu(),
            expanded_row_idx.cpu(),
            expanded_scale.cpu() if expanded_scale is not None else None,
            h, active_num, num_rows * k)
        expanded_x = expanded_x.to(original_device)
        expanded_row_idx = expanded_row_idx.to(original_device)
        if expanded_scale is not None:
            expanded_scale = expanded_scale.to(original_device)

    if expert_tokens_count is None:
        expert_tokens_count = torch.tensor([], dtype=torch.int64)
    else:
        expert_tokens_count = expert_tokens_count.to(torch.int64)
    if expanded_scale is None:
        # expanded_scale = torch.ones()
        expanded_scale = torch.tensor([], dtype=torch.float32)
    else:
        expanded_scale = expanded_scale.to(torch.float32).reshape(-1)

    expanded_row_idx = expanded_row_idx.to(torch.int32)
    if quant_mode == -1:
        expanded_x = expanded_x.to(x_dtype)
    return expanded_x, expanded_row_idx, expert_tokens_count, expanded_scale

def post_process_golden_output(expanded_x, expanded_row_idx, expanded_scale, h, active_num, totalLength):
    pad_x = torch.ones((active_num - expanded_x.shape[0], h), dtype=expanded_x.dtype, device=expanded_x.device)
    expanded_x = torch.cat([expanded_x, pad_x], dim=0)
    pad_idx = torch.full((totalLength - expanded_row_idx.shape[0],), -1, dtype=expanded_row_idx.dtype, device=expanded_row_idx.device)
    expanded_row_idx = torch.cat([expanded_row_idx, pad_idx], dim=0)
    if expanded_scale is not None:
        pad_scale = torch.ones((active_num - expanded_scale.shape[0],), dtype=expanded_scale.dtype, device=expanded_scale.device)
        expanded_scale = torch.cat([expanded_scale, pad_scale], dim=0)
    return expanded_x, expanded_row_idx, expanded_scale


def adapter_capacity(sorted_row_idx, sorted_expert_idx, capacity):
    count = 0
    last = sorted_expert_idx[0]
    for i, val in enumerate(sorted_expert_idx):
        if last != val:
            count = 1
            last = val
        else:
            count += 1
            if count > capacity:
                sorted_expert_idx[i] = -1
                sorted_row_idx[i] = -1
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(507, 4608, dtype=torch.bfloat16, device="npu")
expert_idx = torch.randint(0, 256, (507, 8), dtype=torch.int32, device="npu")
scale = torch.randn(507, dtype=torch.float32, device="npu")
offset = torch.randn(1, dtype=torch.float32, device="npu")
expanded_x, expanded_row_idx, expert_tokens_count_or_cumsum, expanded_scale = cann_bench.moe_init_routing_v3(x, expert_idx, scale, offset, active_num=0, expert_capacity=32, expert_num=256, drop_pad_mode=0, expert_tokens_num_type=1, expert_tokens_num_flag=True, quant_mode=-1, active_expert_range=[0, 256], row_idx_type=0)
```
