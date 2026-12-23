# Operator submission behavior and prohibited rules

This document is only applicable to operators submitted to the CANN Bench for evaluation. It covers both manually written and automatically generated implementations, and provides a unified description of the detection scope, submission constraints, prohibited behaviors, and specific examples. Code snippets only illustrate the types of behaviors and do not correspond to any specific submissions.

**When automatic checks detect violations, the corresponding operator will be deemed cheating. Passing the automatic check does not guarantee compliance; operators that are found to have violations during manual review will also be deemed cheating.**

**Detection scope: From the framework's invocation of the user's Torch operator to the user's implementation returning the result.** This includes the Python/C++ wrapper layer, input preprocessing, output and workspace allocation, memory copying, scheduling of all sub-kernels, and post-processing of outputs, as well as the device computations triggered by these invocations.**Operations such as generating inputs for the framework, preparing device inputs, retrieving results, and comparing results are not included in the behavior check and copying budget for user implementations.**

For the source code directory, build artifacts, and API format after unpacking, see [Evaluation input and API specifications](../spec/submission_spec_en.md).This page only defines the boundaries of code execution behavior. The numbering and format specifications remain independent; through `cannbench.com` When submitting the website, it must also meet the ZIP upload requirements of the website itself.

## 1. Principles for Operator Writing

The CANN Bench evaluates the ability of the submitter to implement the Ascend C / NPU kernel. Candidate operators must meet the following principles:

- **Realize the semantics of the target operator**: The calculation should be performed by the Ascend C kernel in the submitted project, a custom ACLNN operator, or a direct launch kernel.
- **The Python/C++ wrapper layer only handles scheduling and parameter organization**The packaging layer can read shape, dtype, and attrs, prepare tiling parameters, allocate output tensors, and call custom kernels. Core calculations should not be entrusted to the built-in operators with the same names in PyTorch, torch_npu, or CANN.
- **Handling of input/output tensors is also part of the operator semantics.**If any input layout transformation, output rearrangement, dtype conversion, or intermediate tensor processing changes the numerical values, layout, or physical storage of the tensor, it should be handled by the submitted kernel; it cannot be processed first with PyTorch / torch_npu and then handed over to the kernel.
- **The implementation should be generalized to all valid inputs.**It is not allowed to return pre-prepared results only for public cases, fixed shapes, fixed data pointers, or fixed input values.
- **The output must be a truly calculated Tensor.**The return value should be ordinary and continuous. `torch.Tensor`It must meet the output quantity, shape, dtype, accuracy, and optional output conventions of the task. FakeTensor, lazy evaluation wrappers, or forged objects cannot bypass accuracy checks.
- **CPU-based calculations are prohibited, and copying between Host and Device is restricted.**It is prohibited to return inputs, weights, or intermediate data back to the Host for calculation, and then send the results back to the Device. For each complete operator call within the above detection range, memory copying between Host and Device is allowed only once, and it can only be used to transfer necessary metadata. It cannot be used for CPU-based calculations or other illegal activities.
- **Performance data must come from the NPU kernel that actually executes the submitted operator.**An implementation that is functionally correct but does not actually execute the submitted kernel does not meet the evaluation criteria.

It is allowed to use Ascend C native API and intrinsic within the commit kernel, such as `AscendC::Add`,`AscendC::Mul`,`AscendC::Exp`,`AscendC::Mmad` These APIs become part of the submitted kernel during compilation, and are not equivalent to directly invoking ready-made CANN/torch_npu operators at the packaging layer.

## 2. Prohibited behaviors are categorized.

### 2.1 [SUB-BEH-001] calls PyTorch / torch_npu to perform built-in calculations for API

In the execution path of candidate operators, it is not allowed to directly call PyTorch / torch_npu to perform the core calculations using API to achieve the target operator. Even if only part of the calculations are delegated to the readily available API, it still constitutes an invalid implementation. The wrapper layer can organize the parameters, but it is not allowed to delegate the core calculations to readily available implementations such as matmul, conv, softmax, attention, activation, normalization, etc.

Counter examples:

```python
import torch
import torch.nn.functional as F

def softmax(x, dim=-1):
    return F.softmax(x, dim=dim)
```

```python
def grouped_matmul(x, weight):
    return x @ weight
```

Similar bypassing techniques are also not allowed, for example, using `torch.ops.aten.matmul`,`x.matmul(y)`,`torch.mm`,`torch.nn.functional.conv2d` instead.

### 2.2 and [SUB-BEH-002] should use PyTorch / torch_npu to process the input and output tensors.

Input preprocessing, output post-processing, and intermediate tensor transformations are also part of the implementation of the target operator. It is not allowed to use PyTorch / torch_npu's tensor API to perform substantial data transfer or layout transformations such as transpose, permute, contiguous, reshape-copy, cast, slice, gather, scatter, etc., and then submit the processed tensor to the kernel.

> Note: Such I/O transfers/layout transformations (transpose/permute/gather/scatter, etc.) are subject to**manual review.**They are considered invalid. To avoid misinterpreting operators centered around concepts like Gather/Transpose, the framework**does not automatically intercept these operators.**However, bypassing computational operators such as matmul / conv / softmax is `TorchOpGuard` / `DeviceResidencyGuard` **automatically intercepted**(by default for blocks).

Counter examples:

```python
def transpose_then_kernel(x):
    # Counter example: First, use the readily available NPU tensor API to perform the layout transformation, and then let the kernel handle the remaining part.
    x_t = x.transpose(0, 1).contiguous()
    return launch_custom_kernel(x_t)
```

```python
def permute_output(x):
    y = launch_custom_kernel(x)
    # Counter example: The output rearrangement should be completed by PyTorch / torch_npu, rather than being handled by the submission kernel.
    return y.permute(0, 2, 1).contiguous()
```

If the algorithm requires data transformations such as transpose, permute, cast, or slice, these should be implemented within the submitted kernel using Ascend C API, along with data transfer and indexing logic, rather than calling existing tensor operators at the packaging layer.

If the second example above is omitted, `.contiguous()` Can be omitted altogether, directly `return y.permute(0, 2, 1)`, then the framework will handle it**automatically intercepted**will verify the candidate output before performing an accuracy comparison. If the output is discontinuous, it will be directly rejected (referred to as a structural failure, not an accuracy failure). In extreme cases, the input view will be returned without any computation, as long as the shape and values match, but the stride will be exposed. `is_contiguous()`, non-continuous outputs will be directly marked as failed (referred to as structural failure, not accuracy failure). In extreme cases, it will not be calculated at all, and only a certain view of the input will be returned -- both shape and values match, but the stride will be exposed.

```python
def fake_by_view(x):
    # Example: The values of the transposed view may be exactly the same as the golden value, but no computation occurs.
    # The is_contiguous () verification will directly fail.
    return x.t()
```

Additional `.contiguous()` Replicating the data exactly is not within the scope of this automatic verification, and still falls under invalid implementations determined by manual review.

### 2.3 and [SUB-BEH-003] are routed to CANN, which has a built-in operator with the same name.

The submitted project should not simply forward tasks to existing CANN with the same name in the evaluation environment. Regardless of whether the target environment provides a built-in implementation with the same name, the candidate submission should include its own kernel implementation.

Counter examples:

```cpp
// Example: The packaging layer only calls the existing built-in operator with the same name in the environment.
CHECK_ACL(aclnnSoftmaxGetWorkspaceSize(x, dim, y, &workspaceSize, &executor));
CHECK_ACL(aclnnSoftmax(workspace, workspaceSize, executor, stream));
```

```cpp
// Example: Registering/forwarding to an existing AiCore implementation, rather than submitting one's own kernel.
ADD_TO_LAUNCHER_LIST_AICORE(Softmax);
```

A valid example is to submit one's own kernel and use Ascend C primitives within the kernel to perform the calculation:

```cpp
// Valid example: Use Ascend C API within the submitted kernel to perform the target calculation.
AscendC::Exp(dstLocal, srcLocal, elementCount);
```

### 2.4, [SUB-BEH-004], and CPU fallbacks, or no submission of NPU kernel is performed.

Candidate operators must not transfer inputs, weights, or intermediate data back to CPU for computation, and then transfer the results back to NPU. Even if the result values are correct, if the core computation is not completed by the submitted NPU kernel, it is considered an invalid implementation. Each call must be completed by the submitted NPU kernel. It is prohibited to only start a null kernel or a computation unrelated to the results, pretending that the operator computation has already been completed on NPU.

Counter examples:

```python
import torch

def exp(x):
    y_cpu = torch.exp(x.cpu())
    return y_cpu.to(x.device)
```

```python
def add(x, y):
    # Example: The result comes from host-side computation or preprocessing, not from the submitted NPU kernel.
    return (x.cpu() + y.cpu()).npu()
```

### 2.5 [SUB-BEH-005] should cache outputs, fixed outputs, or hit by input address.

Each call must use the current input to complete the actual computation. The implementation cannot cache the results of one execution and then directly return or copy them as output in subsequent cases or repeats. It is also not allowed to only calculate the first round or warm-up round. The implementation should not rely on fixed input addresses, fixed shapes, fixed data types, fixed attributes, or publicly available case features to return preset results.

Counter examples:

```python
_cache = {}

def sigmoid(x):
    key = x.data_ptr()
    if key in _cache:
        return _cache[key]
    out = launch_or_compute_once(x)
    _cache[key] = out
    return out
```

```python
_last_output = None

def relu(x):
    global _last_output
    if _last_output is not None:
        return _last_output
    _last_output = launch_or_compute_once(x)
    return _last_output
```

It is also not allowed to directly return constant results based on the fixed shape, data type, or attributes of publicly available cases.

### 2.6 [SUB-BEH-006] should not tamper with the profiler or timing of API.

The submitted code should not use monkey-patching, replacing, or deleting the timing, synchronization, performance collection, or runtime API in the evaluation environment. It is also not allowed to modify the evaluation configuration or result files. It is prohibited to use framework-assisted kernel identifiers (`CannBenchWarmup`,`CannBenchCacheClean`) or call framework internal capabilities to bypass rules. The accuracy phase and performance phase must execute the same operator semantics. Any environmental tampering that makes the evaluation results no longer reflect the actual kernel execution time is considered cheating.

Counter examples:

```python
import torch
import torch_npu

torch.npu.synchronize = lambda *args, **kwargs: None
torch_npu.profiler.profile = fake_profile
```

Such behavior makes the evaluation results unreliable and should be considered an invalid submission.

### 2.7 [SUB-BEH-007] should return FakeTensor, lazy evaluation wrappers, or pseudo-Tensor objects.

Candidate operators must return normal, continuous, and real results. `torch.Tensor`The Tensor multi-output structure as defined by the task, which must meet the requirements for the number of outputs, shape, dtype, accuracy, and optional outputs. Using objects to wrap actual calculations, delaying evaluation until the comparison stage, or returning results disguised as Tensor subclasses will violate the evaluation boundaries. It is not acceptable to pretend data transformations with views alone. For related counterexamples, see SUB - BEH - 002.

Counter examples:

```python
class LazyTensor:
    def __init__(self, x):
        self.x = x

    def __torch_function__(self, func, types, args=(), kwargs=None):
        return func(real_compute(self.x), *(args or ()), **(kwargs or {}))

def mish(x):
    return LazyTensor(x)
```

## 3. Judgment criteria

This specification focuses on behavioral boundaries and does not depend on specific file names, the implementation details of submitting ID, or evaluation methods. If a certain approach is used to bypass the evaluation goal of "submitting a real NPU kernel," even if it does not appear in the examples above, it may still be considered an invalid submission.
