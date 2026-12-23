# MatmulReduceScatter Operator API

## 1. Operator Overview

MatmulReduceScatter is a MC2-based fusion operator, used for integrating calculations from MatMul and communication from ReduceScatter. The operator first performs matrix multiplication for its own rank, then executes ReduceScatter within the communication domain, and splits the reduced result along the 0 dimension into each rank.

**Main Use Cases**:
- After matrix multiplication in large model tensor parallel scenarios, communication is performed using ReduceScatter.
- It is necessary to parallelize MatMul calculations with communication tasks for inference or training tasks.
- Reduce-scatter scenarios in models such as GPT, LLaMA, and BLOOM, involving TP dimensions.

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Supports FLOAT16 and BFLOAT16 input/output.
- `x1` Only supports two-dimensional ND input; does not support transpose.
- `x2` Supports two-dimensional ND input, with both transpose and non-transpose scenarios.
- `reduce_op` Currently, only supported. `"sum"`
- Requires HCCL communication domain; each case in the benchmark will initiate a process corresponding to a rank.

## 2. Operator Definition

### Formula

$$
mm = x1 \times x2 + bias
$$

$$
y = ReduceScatter(mm, op=sum)
$$

where:
- `x1` Left matrix for matrix multiplication, with shape `[M, K]`
- `x2` Right matrix for matrix multiplication, shape when not transposed `[K, N]`Input shape in transpose scenario `[N, K]`
- `bias` Optional one-dimensional offset, shape `[N]`
- `ReduceScatter` For each rank `mm` Perform sum reduction and output along the 0 dimension, shape `[M / rank_size, N]`

### Calculation steps

1. Based on `is_trans_b` Determine whether to `x2` perform transpose in the sense of matrix multiplication.
2. Execute matrix multiplication `x1 @ x2`.
3. When `bias` If non-empty, add bias to the matrix multiplication result.
4. Execute ReduceScatter on the matrix multiplication results for each rank within the HCCL communication domain.
5. Return the reduced slice corresponding to the current rank.

## 3. API Specification

### Prototype

```python
cann_bench.matmul_reduce_scatter(
    x1: Tensor,
    x2: Tensor,
    hcomm_info: str,
    world_size: int,
    reduce_op: str = "sum",
    bias: Optional[Tensor] = None,
    is_trans_b: bool = False,
) -> Tensor
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x1 | Tensor | Required | Left matrix for matrix multiplication, shape `[M, K]`dtype: float16 / bfloat16 |
| x2 | Tensor | Required | Right matrix for matrix multiplication.`is_trans_b=False` Shape when `[K, N]`;`is_trans_b=True` Shape when `[N, K]` |
| hcomm_info | str | Required | Name of HCCL communication domain, obtained from the communication library API; the benchmark runner will pass it after initializing each rank. |
| world_size | int | Required | Number of ranks within the communication domain |
| reduce_op | str | `"sum"` | ReduceScatter reduction type, currently only supported `"sum"` |
| bias | Tensor? | None | Optional bias, with shape being `[N]` |
| is_trans_b | bool | False | Whether to use in transpose form `x2` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[M / world_size, N]` | and `x1` same | Output slice of the current rank after ReduceScatter |

### Data Types

| x1 dtype | x2 dtype | bias dtype | Output dtype |
|----------|----------|------------|------------|
| float16 | float16 | float16 / None | float16 |
| bfloat16 | bfloat16 | bfloat16 / None | bfloat16 |

### Constraints

- `x1` and `x2` Must be a two-dimensional ND Tensor, and the dtype must be consistent.
- `x1` The shape be `[M, K]`, where `M` It must be divisible by `world_size` Integer division.
- `x2` The K-axis must match that of `x1` The K-axis must match that of
- `x2` Supports both transpose and non-transpose scenarios, only non-continuous tensors in two-axis transpose are supported.
- `x1` Only non-transpose scenario is supported.
- `reduce_op` Currently, only supported. `"sum"`.
- `hcomm_info` Must come from the current HCCL communication domain; all ranks must use the same communication domain.
- `commTurn` Semantic is fixed as 0`streamMode` Semantic is fixed as stop-on-failure
- The current benchmark case uses `world_size=8`, sourced from `mc2_test/excel/aclnnMatmulReduceScatter.xlsx` of `level0` sheet; 910D case in this case is not used `david_excel` 910D sample case is not used

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `M` | 2048 ~ 16384 | Measured range of cases.csv, must be able to be included in `world_size` Spatial dimensions |
| `K` | 512 ~ 5120 | cases.csv must have typical shapes of GPT / LLaMA / BLOOM / Z1 |
| `N` | 4096 ~ 12288 | Measured range of cases.csv |
| `world_size` | 8 | Current benchmark case is fixed to 8 card |
| `reduce_op` | `"sum"` | Only unique value supported in current version |
| `is_trans_b` | True | Current cases.csv covers transpose right matrix scenario |
| dtype | float16 / bfloat16 | x1, x2, bias, and output dtype must be consistent |

For product and networking constraints, refer to the document aclnnMatmulReduceScatter: Atlas A2 supports 2, 4, 8 cards, and HCCS all mesh; Atlas A3 supports 2, 4, 8, 16, 32 cards, and HCCS double ring; Ascend 950PR/950DT supports 2, 4, 8, 16, 32, 64 cards, and HCCS all mesh. On Atlas A2/A3, the implementation is non-deterministic by default, while on Ascend 950PR/950DT, it is deterministic by default.

## 4. Accuracy Requirements

This task uses the tensor comparison logic of cann-bench for verification, and `proto.yaml` sets accuracy thresholds for float16/bfloat16. `0.005`.

**Error Metrics**:

1. Average relative error (MERE):

   $$
   \text{MERE} = \text{avg}\left(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+1e-7}\right)
   $$

2. Maximum relative error (MARE):

   $$
   \text{MARE} = \max\left(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+1e-7}\right)
   $$

When the output of the candidate operator meets the threshold requirements both with Golden output, the accuracy is considered passed.

## 5. Standard Golden Code

```python
import torch
import torch.distributed as dist


def matmul_reduce_scatter(
    x1: torch.Tensor,
    x2: torch.Tensor,
    hcomm_info: str,
    world_size: int,
    reduce_op: str = "sum",
    bias: torch.Tensor = None,
    is_trans_b: bool = False,
) -> torch.Tensor:
    """
    MatmulReduceScatter Golden reference implementation

    The benchmark runner will be responsible for initializing the communication domain of HCCL and passing it to hcomm_info;
    The Golden side uses torch.distributed's ReduceScatter to construct reference results.
    """
    if reduce_op != "sum":
        raise ValueError("matmul_reduce_scatter only supports reduce_op='sum'")

    weight = x2.transpose(0, 1) if is_trans_b else x2
    mm = torch.matmul(x1.float(), weight.float())
    if bias is not None:
        mm = mm + bias.float()
    mm = mm.to(dtype=x1.dtype).contiguous()

    output = torch.empty(
        mm.shape[0] // world_size,
        mm.shape[1],
        dtype=mm.dtype,
        device=mm.device,
    )
    dist.reduce_scatter_tensor(output, mm, op=dist.ReduceOp.SUM)
    return output
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

world_size = 8
M, K, N = 16384, 640, 5120

x1 = torch.randn(M, K, dtype=torch.float16, device="npu")
x2 = torch.randn(N, K, dtype=torch.float16, device="npu")
hcomm_info = "<hccl-comm-name>"

y = cann_bench.matmul_reduce_scatter(
    x1,
    x2,
    hcomm_info,
    world_size,
    reduce_op="sum",
    bias=None,
    is_trans_b=True,
)

# y.shape: [M / world_size, N]
```

### Description of the benchmark

This task is not a single-processor operator case study. In the case, `attrs.mc2_distributed: true`cann-bench will launch `world_size` rank processes for each case, initialize the HCCL communication domain, and then call the candidate implementations. The candidate source code package needs to expose `cann_bench.matmul_reduce_scatter` or `torch.ops.cann_bench.matmul_reduce_scatter`.
