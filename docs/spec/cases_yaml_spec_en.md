# cases.yaml Specification

## 1. input_shape Ordering

**Core rule**: The order of `input_shape` must **exactly match** that of `inputs` in `proto.yaml`.

Use `null` as a placeholder for each omitted optional parameter. Do not skip entries.

### Examples

Assume `proto.yaml` defines the following:

```yaml
inputs:
- name: x                 # Required.
- name: weight_ih         # Required.
- name: weight_hh         # Required.
- name: bias_ih           # optional
- name: bias_hh           # optional
- name: h0                # optional
```

**Correct** (omit h0):

```yaml
input_shape:
- [10, 4, 64]      # x
- [[96, 64]]       # weight_ih
- [[96, 32]]       # weight_hh
- [[96]]           # bias_ih
- [[96]]           # bias_hh
- null             # Use null as a placeholder for the omitted h0.
```

**Incorrect** (skip h0):

```yaml
input_shape:
- [10, 4, 64]      # x
- [[96, 64]]       # weight_ih
- [[96, 32]]       # weight_hh
- [[96]]           # bias_ih
- [[96]]           # bias_hh
# The null placeholder for h0 is missing. The backend cannot tell whether h0 or bias_hh is omitted.
```

## 2. TensorList Format

Represent a TensorList, such as weights, as a **nested list**:

```yaml
# A single TensorList containing multiple tensors.
- [[96, 64], [96, 32]]  # TensorList of 2 tensors
```

## 3. dtype Alignment

The per-input `dtype` list must follow the `input_shape` order. You can also express a shared dtype as a string, such as `dtype: float32`. The loader normalizes it to a per-input list. Prefer explicit per-input lists in released files:

```yaml
dtype:
- float32           # dtype of x.
- [float32]         # weight_ih (dtype of each tensor in the TensorList).
- [float32]         # weight_hh
- [float32]         # bias_ih
- [float32]         # bias_hh
- null              # Retain the dtype placeholder for omitted h0 to prevent subsequent inputs from shifting.
```

## 4. value_range Alignment

`value_range` supports both a shared range shorthand and a per-input list. `value_range: [-1, 1]` applies this range to all inputs, not just the first. To use different ranges, list them in `input_shape` order:

```yaml
value_range:
- [-0.1, 0.1]       # x
- [[-0.1, 0.1]]     # weight_ih
- [[-0.1, 0.1]]     # weight_hh
- [[-0.01, 0.01]]   # bias_ih
- [[-0.01, 0.01]]   # bias_hh
- null              # h0 is omitted.
```

## 5. Simplified Backend Logic

This sample shows only the mapping for normalized per-input values. The implementation also handles shared dtype, shared value_range, TensorList, and null. Do not index the raw YAML directly. For the current normalization logic, see `generate_input_tensors_from_case` and `_normalize_value_ranges` in [data_generator.py](../../src/kernel_eval/data/data_generator.py).

```python
# Simplified parameter mapping.
params = {}
tensor_idx = 0
for i, input_info in enumerate(proto_inputs):
    shape = input_shapes[i]
    if shape is None:
        # The optional parameter is omitted.
        params[input_info.name] = None
    else:
        # Generate a tensor from the shape.
        tensor = generate_tensor(shape, dtypes[i], value_ranges[i])
        params[input_info.name] = tensor
```

## 6. Checklist

When writing cases.yaml, check the following:

| Check | Description |
|---|---|
| ✅ Matching order | Length of `input_shape` == length of `proto.yaml inputs` |
| ✅ null placeholders | Each omitted optional parameter has a `null` entry. |
| ✅ dtype alignment | Align the per-input list with `input_shape` or explicitly use a shared dtype string. |
| ✅ value_range alignment | Align the per-input list or use the `[min, max]` shorthand for all inputs. |
| ✅ TensorList format | Represent multiple tensors with a nested list. |

## 7. Migration Guide

To migrate an existing cases.yaml:

1. Check the definitions and order of `inputs` in `proto.yaml`.
2. Compare them with the current `input_shape` to identify missing optional parameters.
3. Insert `null` at the correct positions.
4. Update `dtype` and `value_range` to match.
