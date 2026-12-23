# MoeDistributeDispatchV2 Operator API

## 1. Operator Overview

MoeDistributeDispatchV2 is a MC2-based fusion operator used in the token dispatch phase of MoE (Mixture-of-Experts) scenarios. The operator performs quantization on local token data (optional) and executes AllToAllV communication in the EP (Expert Parallelism) domain. When the TP (Tensor Parallelism) domain is present, additional AllGatherV communication is performed. The output includes extended token features, dynamic quantization parameters, and auxiliary information for use. `MoeDistributeCombineV2` Auxiliary information used.

**Main Use Cases**:
- Token dispatch stage in the inference/training of large models MoE
- Scenarios where quantization, token expansion, and AllToAllV / AllGatherV communication need to be integrated
- and `MoeDistributeCombineV2` The supporting EP + TP distributed MoE pipeline

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Supports FLOAT16, BFLOAT16 input/output (non-quantization scenario)
- `x` For two-dimensional ND input,`expert_ids` For two-dimensional INT32 input
- Supports optional inputs `x_active_mask`,`expert_scales`,`elastic_info` Similar inputs
- Requires HCCL communication domain; each case in the benchmark will initiate a process corresponding to a rank.
- Must be consistent with `MoeDistributeCombineV2` or `MoeDistributeCombineAddRmsNorm` Supporting

## 2. Operator Definition

### Formula

Non-quantization scenario (`quant_mode = 0`):

$$
allToAllXOut = AllToAllV(x)
$$

$$
expandXOut =
\begin{cases}
AllToAllV(x), & \text{without a TP communicator} \\
AllGatherV(allToAllXOut), & \text{with a TP communicator}
\end{cases}
$$

Dynamic quantization scenario (`quant_mode = 2`):

$$
xFp32 = CastToFp32(x) \times scales \\
dynamicScales = dstTypeMax / Max(Abs(xFp32)) \\
quantOut = CastToInt8(xFp32 \times dynamicScales) \\
allToAllXOut = AllToAllV(quantOut) \\
expandXOut =
\begin{cases}
AllToAllV(quantOut), & \text{without TP} \\
AllGatherV(allToAllXOut), & \text{with TP}
\end{cases}
$$

where:
- `x` Local input for the current rank, shape is `[BS, H]`
- `expert_ids` Expert index for each token in topK, shape is `[BS, K]`
- `A` Indicates the maximum number of tokens that this card needs to distribute, determined by `bs`,`ep_world_size`,`shared_expert_num`,`shared_expert_rank_num`,`moe_expert_num`,`k` etc.
- `tp_world_size = 0` or `1` Indicates no TP domain communication

### Calculation steps

1. Based on `quant_mode` Determine whether to `x` Perform quantization.
2. Execute AllToAllV within the EP communication domain, routing tokens to the corresponding rank based on experts.
3. When `tp_world_size > 1` Execute AllGatherV within the TP communication domain.
4. Output extended token features `expand_x`, dynamic quantization parameters `dynamic_scales`, as well as auxiliary information `assist_info_for_combine`,`expert_token_nums`,`ep_recv_counts`,`tp_recv_counts`,`expand_scales`.

## 3. API Specification

### Prototype

```python
cann_bench.moe_distribute_dispatch_v2(
    x: Tensor,
    expert_ids: Tensor,
    hcomm_info: str,
    world_size: int,
    moe_expert_num: int,
    tp_world_size: int = 0,
    shared_expert_num: int = 1,
    shared_expert_rank_num: int = 0,
    quant_mode: int = 0,
    activeMask_Dim: int = 0,
    is_combine_x: int = 0,
    comm_mode: int = 0,
    is_elastic: int = 0,
    zero_expert_num: int = 0,
    copy_expert_num: int = 0,
    const_expert_num: int = 0,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Local token input for the current rank, shape is `[BS, H]`dtype: float16 / bfloat16 |
| expert_ids | Tensor | Required | Expert index for each token in topK, shape is `[BS, K]`, dtype is int32 |
| hcomm_info | str | Required | Name of the HCCL EP communication domain, obtained through the communication library API; benchmark runner will pass it after initializing each rank |
| world_size | int | Required | Number of ranks within the EP communication domain (`ep_world_size`) |
| moe_expert_num | int | Required | Total number of experts in MoE |
| tp_world_size | int | 0 | Size of the TP communication domain. 0 or 1 indicates no TP domain communication |
| shared_expert_num | int | 1 | Number of shared experts |
| shared_expert_rank_num | int | 0 | Number of ranks occupied by shared experts |
| quant_mode | int | 0 | Quantization mode: 0 indicates non-quantization, 2 indicates dynamic quantization with pertoken |
| activeMask_Dim | int | 0 | `x_active_mask` Dimension: 0 indicates no input, 1 indicates 1D `[BS,]`2 indicates 2D `[BS, K]` |
| is_combine_x | int | 0 | Whether input is provided `expert_scales`(Weight used in the combine phase) |
| comm_mode | int | 0 | Communication algorithm mode: 0 indicates default (empty string), 2 indicates hierarchy |
| is_elastic | int | 0 | Whether input is provided `elastic_info` |
| zero_expert_num | int | 0 | Number of zero experts |
| copy_expert_num | int | 0 | Number of copy experts |
| const_expert_num | int | 0 | Number of const experts |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| expand_x | `[max(tp_world_size,1)*A, H]` | and `x` same | Extended token features |
| dynamic_scales | `[A]` or `[A, ceil(H/128)]` | float32 | Dynamic quantization scaling parameters (shape may be different when quant_mode = 0) `[A]`) |
| assist_info_for_combine | `[A*128, ]` | int32 | Auxiliary information for CombineV2 |
| expert_token_nums | `[localExpertNum, ]` | int64 | Number of tokens received by each local expert |
| ep_recv_counts | `[ep_world_size*max(tp_world_size,1)*localExpertNum, ]` | int32 | Number of tokens received from each rank in the EP domain |
| tp_recv_counts | `[tp_world_size, ]` | int32 | Number of tokens received from each rank in the TP domain (may be empty when TP is not provided) |
| expand_scales | `[A, ]` | float32 | Extended expert weights (valid when is_combine_x = 1) |

### Data Types

| x dtype | expert_ids dtype | Output dtype |
|---------|------------------|------------|
| float16 | int32 | float16 |
| bfloat16 | int32 | bfloat16 |

### Constraints

- `x` Must be a two-dimensional ND Tensor, dtype supports float16 / bfloat16
- `expert_ids` Must be a two-dimensional ND Tensor, dtype is int32, and the 1 dimension must be specified `K` Must meet the requirements `0 < K <= moe_expert_num`.
- `ep_rank_id` Value range is `[0, ep_world_size)`.
- `shared_expert_rank_num` Must meet:`shared_expert_rank_num % shared_expert_num == 0`(When `shared_expert_rank_num > 0` When applicable)
- `moe_expert_num % (ep_world_size - shared_expert_rank_num) == 0`.
- Currently used in all benchmark cases `world_size=8`(From ops-transformer UT) `Test_dispatch_combine_16die_V2`).
- `hcomm_info` Must come from the current HCCL communication domain, all ranks must use the same EP communication domain.

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `BS` | 1 ~ 512 | Measured range of cases.csv |
| `H` | 1024 ~ 8192 | Measured range of cases.csv must be an integer multiple of 32 |
| `K` | 1 ~ 16 | Measured range of cases.csv must meet the requirements `K <= moe_expert_num` |
| `world_size` | 8 | Current benchmark case is fixed to 8 card |
| `tp_world_size` | 0 / 1 / 2 | 0 / 1 indicates no TP, while 2 indicates the presence of TP communication. |
| `moe_expert_num` | 2 ~ 512 | Measured range of cases.csv |
| `shared_expert_num` | 0 ~ 3 | 0 indicates no shared experts. |
| `shared_expert_rank_num` | 0 ~ 6 | Must meet the requirements `shared_expert_rank_num % shared_expert_num == 0` |
| `quant_mode` | 0 | The current cases.csv only covers non-quantized scenarios. |
| `activeMask_Dim` | 0 / 1 / 2 | 0=None, 1=1D, 2=2D |
| dtype | float16 / bfloat16 | The input and output data types must be consistent. |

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


def moe_distribute_dispatch_v2(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    hcomm_info: str,
    world_size: int,
    moe_expert_num: int,
    tp_world_size: int = 0,
    shared_expert_num: int = 1,
    shared_expert_rank_num: int = 0,
    quant_mode: int = 0,
    activeMask_Dim: int = 0,
    is_combine_x: int = 0,
    comm_mode: int = 0,
    is_elastic: int = 0,
    zero_expert_num: int = 0,
    copy_expert_num: int = 0,
    const_expert_num: int = 0,
):
    """
    Simplified golden reference implementation of MoeDistributeDispatchV2.

    The benchmark runner will be responsible for initializing the communication domain of HCCL, generating expert routes, and passing them to hcomm_info;
    The Golden side uses torch.distributed's all_to_all_single / all_gather to construct reference results.
    """
    # TODO: Implement full multi-rank golden reference with token routing,
    #       AllToAllV, optional AllGatherV, and auxiliary output generation.
    raise NotImplementedError(
        "MoeDistributeDispatchV2 golden reference is not yet implemented. "
        "The real benchmark path uses MC2DistributedEvaluator with HCCL."
    )
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

world_size = 8
bs, h, k = 32, 7168, 8
moe_expert_num = 256

x = torch.randn(bs, h, dtype=torch.bfloat16, device="npu")
expert_ids = torch.randint(0, moe_expert_num, (bs, k), dtype=torch.int32, device="npu")
hcomm_info = "<hccl-comm-name>"

expand_x, dynamic_scales, assist_info, expert_token_nums, ep_recv_counts, tp_recv_counts, expand_scales = (
    cann_bench.moe_distribute_dispatch_v2(
        x,
        expert_ids,
        hcomm_info,
        world_size,
        moe_expert_num,
        tp_world_size=0,
        quant_mode=0,
    )
)

# expand_x.shape: [A, H]
```

### Description of the benchmark

This task is not a single-processor operator case study. In the case, `attrs.mc2_distributed: true`cann-bench will launch `world_size` rank processes for each case, initialize the HCCL communication domain, and then call the candidate implementations. The candidate source code package needs to expose `cann_bench.moe_distribute_dispatch_v2` or `torch.ops.cann_bench.moe_distribute_dispatch_v2`.

**TODO**:
- [ ] In `mc2_distributed_runner.py` Added in the middle. `_golden_moe_distribute_dispatch_v2` Multi-process Golden implementation.
- [ ] In `mc2_distributed_runner.py` Added in the middle. `_call_moe_distribute_dispatch_v2` Candidate call encapsulation.
- [ ] In `ops-transformer/torch_extension/cann_bench/__init__.py` Registered in the middle. `moe_distribute_dispatch_v2` torch adapter
- [ ] Supplementary information. `golden.py` Reference implementation for single-process CPU (used for metadata checking and smoke testing).
