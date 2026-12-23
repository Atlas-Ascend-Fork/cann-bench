# Guidelines for tasks operator contributions

**Create an operator directory**

  The official evaluation set is placed in `tasks/levelN/<op_name>/` (`N` Take 1 / 2 / 3 / 4 / 5, corresponding to difficulty levels. This directory is actually used for actual loading. `python -m kernel_eval.cli` This is where the operators to be tested in cann-bench are temporarily stored. After local testing is completed, they are transferred to the corresponding

  `bench_lab/` Yes**Experiment/Incubation Area**: Operators that need to be tested and placed in cann-bench can be stored here for temporary use. After successful local testing, they can be transferred to the corresponding location via PR. `tasks/levelN/` Main test set.

  Example: Adding a L2 operator `MyOp` → Create `tasks/level2/my_op/`Please place it according to the specifications described in sections 1 to 6 below. `proto.yaml`,`golden.py`,`desc.md`,`cases.yaml`,`cases.csv`And pass the consistency check list of § 6.

## Constraints for the official task suite release

Currently, `tasks/` it is fixed at Season2 60 tasks, with 20 public cases per task. It is not a set that can be automatically expanded by adding directories. New tasks should be tested first in `bench_lab/` the incubation phase; the scope of official release is confirmed by the maintainer, along with:

- `suite_manifest.json` topic entries, platform support scope, and public document summaries. The summary strategy is `utf8_text_crlf_to_lf`, only convert CRLF to LF, without ignoring other text changes.
- `cases.yaml` / `cases.csv` Consistency, case ID, and platform differentiation `metadata/<hardware>.json`Differentiate between measured values, estimated values, and values not supported for recording.
- Actual task suite `metadata/VERSION`Release records and fixed problem set testing; framework version and problem set version are maintained separately.
- Verify the hardware, minimum resources, software version, and actual compilation/accuracy/performance results; static/CPU inspections do not replace the release acceptance of NPU.

See the scope for details. [Migration instructions for Season2](season2_migration_en.md) See version and weight. [Version strategy](version_policy_en.md). Related automatic checks include `tests/ut/test_season2_public_suite.py`,`tests/ut/test_cases_yaml_csv_consistency.py`Do not bypass the topic release constraints by deleting the check.

## Contribution guidelines

- **Prototype**: It must comply with the Ascend C operator development specifications and support features such as dynamic shape and data type compatibility.
- **Reference implementation**: It needs to be implemented through the official API of PyTorch. Ensure that it can run correctly in the environments of CPU / NPU.
- **Test cases**: It is necessary to cover typical scenarios.
- **Documentation description**It is necessary to clearly explain the function of the operator, applicable scenarios, and differences from similar operators.

| File | Purpose |
|------|------|
| `proto.yaml` | Operator prototype definition (schema, input/output, attributes) |
| `golden.py` | Reference implementation for PyTorch (for accuracy comparison) |
| `desc.md` | Operator API documentation (complete instructions for users) |
| `cases.yaml` | Test case definition (machine-readable) |
| `cases.csv` | Test case definition (consistent with cases.yaml content for ease of manual review) |

---

## 1. proto.yaml

Operator prototype definition file, in YAML format. All field names, indentation, and enumeration values must strictly follow this specification.

### Overall structure of 1.1

```yaml
operator:
  name: Conv2D                          # Operator name: PascalCase, semantically corresponding to the directory name
  category: Contraction                 # Operator category (see 1.2)
  difficulty: L3                        # Difficulty level: L1 to L5
  formula: y = CONV(x, filter) + bias   # Mathematical formulas (single line)
  # formula: | # Multiple-line formulas use YAML multi-line strings
  #   m_t = beta1 * m_{t-1} + (1 - beta1) * grad
  #   v_t = beta2 * v_{t-1} + (1 - beta2) * grad^2
  description: Compute a 2D convolution               # One-sentence description
  shape_support: 'x: [N, C_in, H, W]'   # Input shape constraint explanation
  attrs:                                # Attribute list (see 1.3)
    - name: strides
      type: ListInt
      description: Stride
      required: true
  inputs:                               # List of input tensors (see 1.4)
    - name: x
      description: Input feature map
      dtype:
        - float16
        - float32
  outputs:                              # List of output tensors (see 1.5)
    - name: y
      description: Output feature map
      dtype:
        - float16
        - float32
  schema: conv_2d(Tensor x, ...) -> Tensor y   # Signature of API (see 1.6)
```

### Top-level fields of 1.2

| Fields | Type | Required | Description |
|------|------|------|------|
| `name` | string | Yes | Operator name, using PascalCase (e.g.) `Conv2D`,`ApplyAdamW`) |
| `category` | string | Yes | Operator category |
| `difficulty` | string | Yes | Difficulty level, value `L1` / `L2` / `L3` / `L4` / `L5`It must be associated with the location. `levelN/` directory |
| `formula` | string | Yes | Mathematical formulas, write strings on a single line; use YAML for multi-line formulas `\|` Block scalar |
| `description` | string | Yes | One-sentence description |
| `shape_support` | string | Yes | Format constraints for input/output shape |
| `attrs` | list | No | Non-scalar attribute list (kernelSize, stride, epsilon, etc.) |
| `inputs` | list | Yes | List of input tensors |
| `outputs` | list | Yes | List of output tensors |
| `schema` | string | Yes | Function signature of API |
| `note` | string | No | Additional Notes |

### Common enumerations for 1.3 category

| Value range. | Meaning | Representative operators |
|------|------|----------|
| `Elementwise` | Element-wise operations | Exp, Sigmoid |
| `FusedComposite` | Fusion operator | ApplyAdamW, SwiGLU |
| `Reduction` | Reduction operations | ArgMax, AdaptiveAvgPool3D |
| `Contraction` | Contractive/convolutional/matrix operations | Conv2D, GroupedMatmul |
| `Transform` | Tensor transformations | Transpose, StridedSlice |
| `Sort` | Sorting/duplication | TopK, Unique |
| `Index` | Indexing/hashing | Gather, Scatter |
| `Vision` | Vision/detection | ROIAlign, NMSWithMask |

### Definition of 1.4 attrs

Each attribute item contains the following fields:

| Fields | Type | Required | Description |
|------|------|------|------|
| `name` | string | Yes | Attribute name, using camelCase (e.g.) `kernelSize`,`weight_decay`) |
| `type` | string | Yes | Data type, values see the following type enumeration |
| `description` | string | Yes | Chinese description |
| `default` | any | No | Default value`bool` Type must be a string `"true"` / `"false"` |
| `required` | bool | Yes | Whether required, using a string `"true"` / `"false"` Or YAML bool |

> Note:`required` Currently a declarative field, CANN loader has not yet enforced validation on input parameters (for documentation/review only).

#### Type enumeration

| Value range. | Meaning | Examples |
|------|------|------|
| `float` | Floating-point scalar | `lr: 0.001` |
| `int` | Integer scalar | `groups: 1` |
| `bool` | Boolean scalar | `maximize: false` |
| `ListInt` | Integer list | `stride: [1, 1]` |
| `ListFloat` | Floating-point list | `scale: [1.0, 2.0]` |

> **Note**: The list type is uniformly used `ListInt` / `ListFloat`, not used `IntArray` / `Int`(Case sensitivity not consistent).
> Used for scalar integers `Int`, scalar floating point used `float`, Boolean used `bool`.

### 1.5 inputs/output tensor definition

Each tensor item contains the following fields:

| Fields | Type | Required | Description |
|------|------|------|------|
| `name` | string | Yes | Tensor name, e.g. `x`,`weight`,`y` |
| `description` | string | Yes | Chinese description |
| `dtype` | list[string] | Yes | List of supported data types, values see the following dtype enumeration |

> **Specialized output fields**(Only available for `outputs` items):
> - `compare`(bool, default) `true`): Whether this output participates in the accuracy comparison. For uncertain outputs (such as the indices of TopK / ArgSort), set `false` Value-by-value comparison can be skipped.
> - `index_gather`(dict): For index-based outputs, a tie-order-independent verification is performed. The fields are as follows: `*{input: <source tensor name>, dim_attr: <dimension attribute name>, value_output: <corresponding value output name>}*`. The framework performs the verification accordingly `*Source tensor.gather(dim, this index output) == Value output*`, thereby verifying the correctness of the index without relying on the order of parallel elements (see example) `tasks/level3/top_k/proto.yaml`).

#### dtype enumeration

| Value range. | Meaning |
|------|------|
| `float16` | Half-precision floating point |
| `float32` | Single-precision floating point |
| `bfloat16` | Brain floating point |
| `int32` | 32: Signed integer |
| `int64` | 64: Signed integer |
| `int16` | 16: Signed integer |
| `int8` | 8: Signed integer |
| `uint32` | 32: Unsigned integer |
| `uint64` | 64: Unsigned integer |
| `uint16` | 16: Unsigned integer |
| `uint8` | 8: Unsigned integer |
| `bool` | Boolean type |
| `float8_e4m3fn` | FP8 E4M3 (Low precision,**Only for Ascend 950**, see the red line of SoC below) |
| `float8_e5m2` | FP8 E5M2 (Low precision,**Only for Ascend 950**) |
| `hifloat32` | HiFLOAT32 (Precision threshold see benchmark_spec § 4.4) |

> **SoC dtype red line**: Ascend 910B / 910C (including A3)**Not supported** fp8 (e4m3 / e5m2), hifloat8, mxfp8 / mxfp4, e8m0 (mx scale), fp4, and other low-precision types—these types**Only for Ascend 950** Supported. Do not use the above dtype when designing cases for 910B/910C. Otherwise, they will be deemed invalid during the review phase. Exception: Quantization operators should use integers. `dst_type` If the attribute represents the output and the input is only fp16 / bf16, then this red line will not be triggered.

### 1.6 schema signature

Format:

```python
op_name(Tensor input1, Tensor input2, attr1 type1, attr2 type2, ...) -> Tensor output
```

Rules:
- The function name uses snake_case, corresponding to `name` the PascalCase
- Tensor parameters should only include `Tensor <name>`without specifying the dtype (dtype is omitted) `inputs` Defined in the middle)
- Write attribute parameters after `<name>` followed by type abbreviations:`int[]`(list),`float`,`int`,`bool`
- Write attributes with default values `name=defaultValue`
- Write return values uniformly `-> Tensor <name>`

Examples:

```python
conv_2d(Tensor x, Tensor filter, Tensor bias, int[] strides, int[] pads, int[] dilations=[1,1], int groups=1) -> Tensor y
```

---

## 2. golden.py

PyTorch reference implementation, used for accuracy comparison.

### 2.1 File Structure

```python
import torch

"""
PyTorch golden reference implementation of <OpName>

<Operator description>
Formula: <mathematical formula>
"""
def <op_name>(
    input1: torch.Tensor,
    input2: torch.Tensor,
    attr1: list,
    attr2: int,
    ...
) -> torch.Tensor:
    """
    <Operator description>

    Formula: <mathematical formula>

    Args:
        input1: Description.
        attr1: Description.

    Returns:
        Description.
    """
    # Parameter conversion (list → tuple, etc.)
    # Call torch API
    return result
```

### Requirements for writing 2.2

| Requirements | Description |
|------|------|
| **Prefer using PyTorch's built-in API** | If `torch.nn.functional.conv2d`,`torch.nn.functional.interpolate`,`torch.unique` etc. |
| **Parameter names are consistent with proto.yaml** | Parameter names in the golden function signature must correspond to `schema` Parameter names in |
| **No additional dependencies** | Only import allowed `torch`Do not allow importing third-party libraries |
| **Pure CPU / do not reference torch_npu** | Golden is executed by default with fp64 -on- CPU (the framework internally elevates the input to float64 and places it in CPU for calculation);**Do not import or call `torch_npu`**Otherwise, the reference execution path will crash |
| **Output order is consistent with the proto** | The order of return values (single output or tuple) must correspond to `proto.yaml` of `outputs` Declaration order one by one — the framework compares the**Location**golden output with the candidate output |
| **Parameter conversion is clearly defined** | `list` → `tuple` Conversions must be explicitly written within the function body. |
| **No redundant code.** | Do not write fixed code, unused imports, or unnecessary type conversions. |
| **Keep the dtype unchanged.** | The output dtype must be the same as the input dtype (unless the operator changes the dtype). |
| **Formulas must be consistent with the proto.** | Formulas in the docstring must be consistent with the fields. `proto.yaml` of `formula` Fields are consistent |

### 2.3 common pattern

```python
# List → tuple (PyTorch, API require a tuple)
stride_val = (stride[0], stride[1])

# Call the PyTorch function to generate API.
y = torch.nn.functional.conv2d(x, weight, bias,
                                stride=stride_val,
                                padding=padding_val,
                                dilation=dilation_val,
                                groups=groups)

# Directly call the torch function.
y = torch.topk(x, k, dim=-1, largest=True, sorted=True)
```

### Split the oracle/bench function of 2.4 (optional, to eliminate small value ranges/phase decay).

Golden values for reduction operator functions (such as matmul, attention, etc.).**Floating-point or quantized operands.**Hardcoding. `.float()`/`.double()`The reference for accuracy evaluation used in fp64 will also be converted into fp32, resulting in the same accuracy reference and true value in small value range/phase decay determination. `|bench − oracle| ≡ 0`, CPU on the side, ErrorCount is always 0 (for details on the determination, see [benchmark_spec.md](../spec/benchmark_spec_en.md) § 4.4). At this time, two functions with the same signature but with a suffix can be provided in addition to the golden one. The evaluator will automatically prioritize the use of these functions (by default, it will revert to the plain golden one, and operators that have not been split will remain unaffected):

| Function | Role | Accuracy | Purpose |
|------|------|------|------|
| `<op_name>` (plain) | **bench (b)**, default | Same accuracy: Operands are based on case dtype, and accumulation follows hardware conventions (such as fp32 accumulators). | Comparison of CPU for small value ranges/phase decay with golden-npu-mock ST candidates. |
| `<op_name>_oracle` | **oracle (g)** | Mathematical true value of fp64: dtype-agnostic, not hard-coded. `.float()`/`.double()` | Reference for MERE / MARE + `golden_truncated` Benchmarking |
| `<op_name>_bench` | **bench (b)** Overlapping | Same accuracy, but with different accuracy conventions compared to plain. | Only written when the plain golden value is not a faithful copy of the bench. |

**Core conventions:**

1. **plain golden also serves as a bench by default.** The bench path for evaluator is `get_bench_function() or <plain golden>`Missing `_bench` to revert to plain golden. Therefore, plain golden should be written as**a loyal reference for the same accuracy**(Operands are rounded according to case dtype, fp32 accumulator), and it is also a candidate for golden-npu-mock ST.

2. **`_oracle` Used to eliminate degradation.** Remove the hard parts from plain golden `.float()`/`.double()` Keep the input accuracy throughout (during `golden_precision=fp64_cpu` calculation in fp64), making oracle the true fp64 value,`|b − oracle|` no longer always 0.

3. **`_bench` Only written when the accuracy differs from plain golden.** The criterion is what `.float()` falls on the operands:
   - **Floating-point operands**(fp16 / bf16) of `.float()` = **lossless precision enhancement**(Value unchanged) → Operand accuracy remains equal to hardware semantics → **plain is just a bench**, only supplementation `_oracle`(e.g., grouped_matmul: A16W16 weights are not quantized).
   - **Integer operands**(int8 / int4 quantized weights) of `.float()` = **inverse quantization to fp32**, while the hardware inverse quantization to bf16 / fp16 → accuracy mismatch → plain should be directly written as the inverse quantization of hardware accuracy (= bench),`_oracle` retaining the inverse quantization true value of fp64 (e.g., weight_quant_batch_matmul: A16W8).

**Examples:**

- `tasks/level3/grouped_matmul/`: plain (fp16/bf16 operand rises to fp32 accumulation, that is, A16W16 bench) + `_oracle`(fp64), none `_bench`.
- `tasks/level3/weight_quant_batch_matmul/`: plain (int8 inverse quantization to output accuracy T + fp32 accumulation, that is, A16W8 bench)+ `_oracle`(Value of fp64 inverse quantization), none `_bench`.

### 2.5 optional hook function

In golden.py, in addition to the main function, two more hook functions can be defined**Optional**Hook functions, which will be automatically detected and called by the framework.

#### get_input — Pre-input Processing

When the randomly generated input by the framework does not meet the operator constraints (e.g., NMS requires organization). `x1≤x2, y1≤y2`, ROIAlign requires a valid ROI frame to be defined `get_input` a method to normalize the input. Its return value will**simultaneously replace** the inputs of golden and AI operators, ensuring fair comparison.

```python
def get_input(
    boxes: torch.Tensor,       # Pass in according to the declared name of proto.yaml inputs
    scores: torch.Tensor,
    iou_threshold: float = 0.5,  # with attrs passed in by name
    **kwargs,
) -> list:
    """Setup test input to define the algorithm and recreate it by a real one"""
    # ... normalization logic...
    return [boxes_normalized, scores_normalized]
```

#### get_output — Post-processing of outputs

When the operator's output needs to be processed before comparison (such as truncating extreme values, eliminating uncertain sorting, removing padding), this is defined. `get_output` Transform the output. The framework performs this transformation before accuracy comparison. **Golden / AI / Same accuracy reference** The same function is called for the three-way output to ensure consistent transformation and fair comparison.

```python
def get_output(
    y: torch.Tensor,           # Pass in according to the declared name of proto.yaml outputs.
    idx: torch.Tensor,         # When there are multiple outputs, each output is passed in by name.
    dim: int = -1,             # with attrs passed in by name
    **kwargs,
) -> list:
    """Post-process the algorithm output and return to the changed output list"""
    # ... Transformation logic (such as truncation, sorting, removing padding)...
    return [y_transformed, idx_transformed]
```

| Comparison items | `get_input` | `get_output` |
|--------|-------------|--------------|
| Timing | Operator execution**Before** | Operator execution**After**, accuracy comparison**Before** |
| Object of Application | Inputs for golden and AI | Outputs with the same accuracy reference for golden / AI / |
| Parameter | proto inputs name + attrs | proto outputs name +attrs |
| Return Value | List of replaced inputs | List of transformed outputs |
| Default behavior | No preprocessing if not defined | No post-processing if not defined |

> **Note**:`get_output` The transformation result is only used for accuracy comparison and does not affect other aspects `index_gather` Index consistency verification (the latter still applies to the original output)

---

## 3. desc.md

Documentation for operator API, for users. Markdown format used

### Chapter structure of 3.1

````markdown
# <OpName> Operator API

## 1. Operator Overview

<Operator description>

**Main Use Cases**:
- <Use case 1>
- <Use case 2>

**Operator Characteristics**:
- Difficulty: L<N> (<category>)
- <Input and output description>
- <Shape description>

## 2. Operator Definition

### Formula

$$
<LaTeX formula>
$$

<Explanation of the formula>

## 3. API Specification

### Prototype

```python
cann_bench.<op_name>(<parameter list>) -> Tensor <output>
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| <name> | Tensor | Required | <description> |
| <attr> | <type> | Required / <default value> | <description> |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | <shape description> | Same as input | <description> |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

> The data types must exactly match the input and output dtype lists in `proto.yaml`.

### Constraints

- <Constraint 1>
- <Constraint 2>

## 4. Standard Golden Code

```python
<Full contents of golden.py>
```

## 5. Additional Information

### Example

```python
import torch
import cann_bench

<Example code>
y = cann_bench.<op_name>(x, weight, bias, stride, padding, dilation, groups)
```
````

### Requirements for consistency between 3.2 and proto.yaml

| Content of desc.md | Fields corresponding to proto.yaml |
|-------------|---------------------|
| Operator name | `operator.name` |
| Difficulty level | `operator.difficulty` |
| Formula | `operator.formula` |
| Input parameter table | `operator.inputs` + `operator.attrs` |
| Output table | `operator.outputs` |
| Data type table | `operator.inputs[].dtype` + `operator.outputs[].dtype` |
| schema | `operator.schema` |
| Golden code | `golden.py` Full text |
---

## 4. cases.yaml

Test case definition file, machine-readable format

### Overall structure of 4.1

```yaml
cases:
- operator: <OpName>
  case_id: 1
  input_shape: [[<shape1>], [<shape2>], ...]
  dtype: [dtype1, dtype2, ...]
  attrs: {<attr_name>: <value>, ...}
  value_range: [[min1, max1], [min2, max2], ...]
  note: <brief description>
- operator: <OpName>
  case_id: 2
  ...
```

### Field definitions for 4.2

| Fields | Type | Required | Description |
|------|------|------|------|
| `operator` | string | Yes | Operator name, and `proto.yaml` Middle `name` The output dtype must be consistent with... |
| `case_id` | int | Yes | Test case number, starting from 1 |
| `input_shape` | list[list[int] \| null] | Yes | The shape of each input tensor, in sequence `proto.yaml` Middle `inputs` The sequence is consistent; optional parameters are denoted by `null` indicating no use |
| `dtype` | list[string] \| [string] | Yes | The data type of each input tensor; single-value shorthand is supported `[dtype]` Indicates all tensors use the same type |
| `attrs` | dict | Yes | Key-value pairs of attributes, with key names and `proto.yaml` Middle `attrs[].name` The output dtype must be consistent with... |
| `value_range` | list[list] | Yes | The range of random numbers for each input tensor `[min, max]`, quantity and `input_shape` consistency. Special values:`[-inf, inf]`,`[nan, nan]`,`[0, 0]`; Optional parameters correspond to positions with `[0, 0]` or `null` |
| `note` | string | Yes | A brief description of the usage case, recommended format:`<dtype>-<data-size>-<aligned-or-unaligned>-<feature>` |

> **Note (baseline is externalized)**: Performance baseline `baseline_perf_us` and hardware lower bound `t_hw_us` **Not written into cases.yaml / cases.csv**, has been unified and externalized to `<bench>/metadata/<hardware>.json`(Forced by) `BaselineStore` Load according to hardware. Writing these two fields in the cases file will result in consistency testing `tests/ut/test_cases_yaml_csv_consistency.py` (`test_yaml_no_baseline_fields` / `test_csv_no_baseline_columns`) will be considered a failure.

### Handling of optional parameters for 4.3 and input_shape

When the operator has optional input parameters, use `null` to indicate that the parameter is not used:

```yaml
# Example of optional parameters: offset for QuantMatmul, bias optional for pertoken_scale
input_shape:
- [1024, 3584]      # x (Required)
- [3584, 3584]      # weight (Required)
- [3584]            # scale (Required)
- null              # offset (Not used)
- null              # pertoken_scale (Not used)
- null              # bias (Not used)
dtype: [int8, int8, float32, null, null, null]
value_range:
- [-128, 127]
- [-128, 127]
- [0.001, 0.01]
- [0, 0]            # Fill with zero values when not in use
- [0, 0]
- [0, 0]
attrs: {offset: null, pertoken_scale: null, bias: null, output_dtype: float16}
```

### 4.4 dtype Single-value shorthand

When all input tensors use the same data type, single-value shorthand can be used:

```yaml
# Example of single-value shorthand: All tensors use float32
input_shape:
- [[1024, 1024], [1024, 1024]]   # TensorList x1 (2 tensors)
- [[1024, 1024], [1024, 1024]]   # TensorList x2 (2 tensors)
- [[1024, 1024], [1024, 1024]]   # TensorList x3 (2 tensors)
dtype: [float32]                  # Single-value shorthand automatically expands to 6 float32
```

The validation logic automatically expands the single-value dtype into a list of the same length as input_shape.

### Design principles for 4.5 cases

Design cases that cover scenarios based on evaluation objectives. For example, current tasks should cover general scenarios (suggesting 20 + cases):
**Note: Current scenarios are for reference only**
| Scenario categories | Description |
|---------|------|
| **Benchmark scenarios** | Aligned shape (multiple of 64), typical kernel/stride/padding |
| **Parameter variations** | Different combinations of kernelSize, stride, padding, and dilations |
| **Non-aligned shapes** | Shapes that are not aligned with 64, such as prime numbers and odd numbers |
| **Multi-shaped shapes** | Small shapes, large shapes, extreme shapes |
| **Special values** | inf, nan, zero values, boundary values (such as float16's 65504) |
| **Data type coverage** | There must be at least one case for float16, float32, and bfloat16 |

### Special values for 4.6 value_range

| Value range. | Meaning |
|------|------|
| `[-1, 1]` | Random values evenly distributed within the [-1, 1] range |
| `[-inf, inf]` | Including positive and negative infinity |
| `[nan, nan]` | NaN values |
| `[0, 0]` | All zeros |
| `[-65504, 65504]` | float16 can represent the maximum range. |

---

## 5. cases.csv

The test case definition file contains the same content as cases.yaml. The CSV format is convenient for manual review and diffing.

### Definitions of columns in 5.1.

| Column names | Fields corresponding to cases.yaml | Explanation of the CSV format. |
|------|---------------------|-------------|
| `operator` | `operator` | Strings. |
| `case_id` | `case_id` | Integers. |
| `input_shape` | `input_shape` | Array strings in JSON, such as `"[[2, 64, 32, 32], [64, 1, 3, 3], [64]]"` |
| `dtype` | `dtype` | Array strings in JSON, such as `"['float16', 'float16', 'float16']"` |
| `attrs` | `attrs` | Python dict strings, such as `"{'kernelSize': [3, 3], 'stride': [1, 1]}"` |
| `value_range` | `value_range` | Array strings in JSON, such as `"[[-1, 1], [-1, 1], [-0.1, 0.1]]"` |
| `note` | `note` | Strings. |

> `cases.csv` Similarly**Without** `baseline_perf_us` / `t_hw_us` Columns (baseline has been externalized to `<bench>/metadata/<hardware>.json`See § 4.2 for notes).

### Consistency requirements for 5.2.

- `cases.csv` and `cases.yaml` of**The number of test cases and field values must be exactly the same.**
- When modifying test cases, both files must be updated simultaneously.**The order must be consistent; no jumps or repetitions are allowed.**
- `case_id` The order must be consistent; no skipping or repetition is allowed.

---

## 6 task files must be checked for consistency with the release list.

Please confirm before submission:

- [ ] `proto.yaml` of `formula` and `golden.py` The formulas in the docstring are consistent.
- [ ] `proto.yaml` of `schema` The parameter names are consistent with `golden.py` the function parameter names.
- [ ] `proto.yaml` of `inputs`/`outputs` The dtype list is consistent with `desc.md` the data type table.
- [ ] `proto.yaml` of `difficulty` It is consistent with the `levelN/` directory hierarchy.
- [ ] `proto.yaml` of `attrs` The key names are consistent with `cases.yaml`/`cases.csv` of `attrs` the key names.
- [ ] `cases.yaml` and `cases.csv` Content is exactly the same
- [ ] `desc.md` The Golden code block in the middle is consistent with `golden.py` The content is the same
- [ ] `desc.md` The parameter names in the operator sample code are consistent with `proto.yaml` schema
- [ ] `golden.py` Only import `torch`No additional dependencies
- [ ] `golden.py` Middle `get_input`/`get_output`(If any) The return value is a list, and its length is the same as the proto.yaml inputs/outputs
- [ ] `proto.yaml` The types are named uniformly:`ListInt`/`ListFloat`/`Int`/`float`/`bool`

- [ ] The changes in the formal task suite have been synchronized with the manifest summary, metadata, platform support scope, and version/release testing
- [ ] PR differentiates from CPU, verification, and compilation with target NPU, accuracy, and performance acceptance results
