# K3KdaDecoderLayerE2E Operator API

## 1. Operator Overview

The KDA-type decoder layer of Kimi K3 (93 layer, 69 layer) consists of an attention sub-layer and a LatentMoE sub-layer.
This task combines**The entire layer end-to-end**Into a multi-die collaborative megakernel: from the attention branch of AttnRes
From the start to the write-back of the MoE residual to the carrier, it covers two sub-layers and two carrier updates. The complete mathematics of the two sub-layers
In § 2, it is stated that the attention sub-layers are aligned row by row. `modeling_kimi_linear.py` The KimiDeltaAttention and
The fused_recurrent_kda kernel of fla; MoE sub-layers are aligned row by row; KimiMoEGate, KimiSparseMoeBlock
And SituAndMul.

**Submission format (hard constraint)**: The entire layer is**Single kernel submission**——From host to device in one go, from device to host in one go. The layer returns once all calculations within it and all communications between die's are completed. All computations within the layer and all communications between die's must be initiated and completed by the device side within one kernel; the host does not participate in any scheduling, synchronization, or communication within the layer.
The device is returned at once, and the layer is returned once it is completed. All calculations within the layer and all communications between die must be done within this time.
Within a kernel, the operations are initiated and completed by the device side, and the host does not participate in any scheduling, synchronization, or communication within the layer.
For more details, see § 2 "Parallel Semantics and Correctness Contract".

**Difficulty grading**: Cataloged as L5 according to the current difficulty of the warehouse (with the highest being L5);**Recommended rating: L6**——At least four
The difficulty axis of L5 is coupled with the same kernel: ① Communication orchestration among multiple die's within the kernel (TP/SP communication and EP dispatch/combine are all initiated by the device side; there is no precedent for task sets); ② Expert routing and weight flow for data dependencies
All dispatch/combine operations are initiated by the device side (no precedent for task sets); ② Expert routing for data dependencies and weight flow
(The routing results determine the memory access and communication patterns at runtime; under full configuration of K3, there are two routing expert weights (logically equivalent to bf16).)
The total amount is approximately 55 to GiB. In the current network, the deployment of MXFP4 requires each die to reside at approximately 2.2 to GB. Capacity management itself is like a wall); ③ The fp32 state delta-rule recursive long chain (error along)
Token chain and global propagation across two sub-layers); ④ Full-layer fusion span (32 input / 19 attributes / 4 output, conv and
Recursive state update semantics, two AttnRes mixed head-tail coupling. Output is observable only at the end of the layer, not within the layer.
No verifiable sections, cannot be verified in segments. To be upgraded after adding L6 files in the repository.

Multi-card semantics:`world_size ∈ {4, 8, 16}` Task attributes. Tensor parallelism, sequence parallelism, expert parallelism
The way of splitting and the collection communication algorithm are at the discretion of the implementer (with their own distribution declarations or optimization), evaluation is based on
"Global input → Global output and state update" criteria.**Main shape**world_size = 8, B = 8, Tmax = 8
(q_len = 8); In public cases, K3 scaling configuration is used (see § 6), K3 full configuration is the design target.

Current baseline (POD 128K, TP16 × DP2, EP32, per die per layer, steady-state measurement; baseline is orchestrated by the host)
Operator chain, this form is only for performance comparison in this task.**No**Legal submission forms):

| Caliber | Attention sub-layer | MoE sub-layer | Entire layer |
|---|---|---|---|
| Kernel time | 137.3 us | 225.2 us | 362.5 us |
| With gap span (target comparison) | 209.1 us | 265.8 us | 474.9 us |
| Theoretical lower bound (lane/flow method) | | | Pod caliber approximately 200 ~ 240 us; 8 die caliber approximately 235 ~ 280 us |

## 2. Operator Definition

### Operators (for physically symmetric inputs, it is an identity transformation), ensuring that any random input is valid:

- `B` Number of requests,`Tmax` Number of token slots per request,`seq_lens[b]` Number of valid tokens (varlen right padding)
- `H` Hidden dimensions;`Hq`/`HV` Number of q,k / v headers (GVA:`HV = G·Hq`);`Kd`/`Vd` q,k / v header dimensions
- `Dc = 2·Hq·Kd + HV·Vd` Number of convolution channels (channel order q | k | v);`W` Convolution width
- `NB` Number of AttnRes snapshots visible at this layer; decay gate low-rank bottleneck dimension remains constant `Kd`(Output dimension of f_a)
- `S ∈ R^{HV×Kd×Vd}` Recursion state (fp32);`ℓ = gate_lower_bound`
- MoE side:`E` Number of routing experts,`k` Number of activations per token,`L` Latent dimension
   (routed_expert_hidden_size),`I` Expert intermediate dimension (moe_intermediate_size),
  `Is = 2I` Shared expert intermediate dimension (num_shared_experts = 2),`β_s / lβ` Parameters of SituAndMul
- All normalized `ε = rms_eps`;`RMSNorm(u; γ) = u · rsqrt(mean(u²) + ε) · γ`

### Mathematical definition (per token, global semantics)

**Mixing and snapshot of A1 and AttnRes**(Align `modeling_kimi_linear._apply_attn_res`). For each
token, let `V = [r_1, …, r_NB, x] ∈ R^{(NB+1)×H}`(Snapshot concatenated with current carrier):

```text
*V̂_i = V_i · rsqrt(mean(V_i ²) + ε) (Normalized per vector RMS)*
*s_i = Σ _H V̂_i ⊙ (γ_res ⊙ w_res) (In this branch, γ_res= attnres_attn_norm_w, w_res = attnres_attn_proj_w)*
p     = softmax(s)
*x_mix = Σ_i p_i · V_i (Weighted is the unnormalized V)*
```

`NB = 0` when `x_mix = x`. Snapshot:`append_snapshot = True`(Corresponding to
`layer_idx % attn_res_block_size == 0`) at `block_residual_out = concat(block_residual, x)`
(Additional**Unmixed**x), and the residual carrier at this layer is set to empty; otherwise `block_residual_out = block_residual`
Pass through bit by bit.

**Attention between A2 ~ A5 and KDA**(Align `fla/layers/kda.py` and `fused_recurrent_kda` Inside the kernel formula):

```text
h        = RMSNorm(x_mix; rms_in_w)
[q|k|v]  = SiLU(CausalConv1dUpdate(h·[Wq|Wk|Wv], conv_state))    # Channel-by-channel wide W causal convolution, with state
f        = (h·Wf1)·Wf2 + dt_bias                                 # Decayed gate low-rank two levels (f_a / f_b, no bias), [HV, Kd]
*g = ℓ · sigmoid(exp(A_log) ⊙ f) (ℓ ≠ null, K3 takes ℓ = -5.0)*
         *= -exp(A_log) ⊙ softplus(f) (ℓ = null branch)*
*β = sigmoid(h·Wb) (allow_neg_eigval time × 2)*
*q̂ = q / sqrt(Σ_Kd q² + 1e-6) · scale (scale defaults to 1 /√Kd)*
k̂        = k / sqrt(Σ_Kd k² + 1e-6)
*S_t = S_ {t - 1} ⊙ exp(g_t) (Decayed along Kd channels)*
*u_t = β_t ⊙ (v_t - S_tᵀ k̂_t) (Written after erasing)*
S_t      = S_t + k̂_t u_tᵀ
o_t      = S_tᵀ q̂_t
o        = RMSNorm_head(o; o_norm_w) ⊙ sigmoid(h·Wg)   # Output gate full-rank no bias (use_full_rank_gate = True); normalize first then multiply with gate
attn     = o · Wo
```

For GVA, q̂ and k̂ are along the head dimension `repeat_interleave` To HV. Recursively for each (b, h), initial values taken from
`recurrent_state` input, final values written `recurrent_state_out`. Convolution state is the most recent `W-1` one
pre-conv input (old first), only advances with valid tokens.

**A6 carrier updated**(Align `_forward_attn_residual` of prefix_sum semantics):
`x2 = x + attn`; Snapshot layer `x2 = attn`(Carrier inherited from snapshot). Residual base is**Unmixed**of x.

**LatentMoE sub-layer (M1 ~ M6)**, for each token:

```text
M1  m  = AttnResMix(x2, R_out)                      # Formula same as A1; branch parameters replaced with
    h2 = RMSNorm(m; post_attn_norm_w, ε)            # attnres_mlp_norm_w / attnres_mlp_proj_w；
                                                    # R_out is the updated snapshot sequence at this layer (the snapshot layer is NB + 1).
M2  logits = h2 · Wrᵀ                               # The scoring is performed on fp32.
    s      = sigmoid(logits)
    idx    = topk(s + bias_e, k)                    # The correction score (noaux_tc) is used for selection, without sorting.
    w      = s[idx]                                 # The weighting is based on the unadjusted original scores.
    *When num_expert_group > topk_group, first select groups based on the sum of top2 within each group. Outside the groups, -inf is used, followed by topk.*
    *When moe_renormalize, w = w / (Σ_k w + 1e-20); w = w · routed_scaling_factor.*
M3  z = h2 · W_lat_down                             # [L]
    *For each expert e in idx:*
      gu    = z · W_gu[e]                           # [2I], the first I are gate, the last I are up.
      act   = β_s·tanh(gate/β_s)·sigmoid(gate) ⊙ (lβ·tanh(up/lβ))     # SituAndMul
      e_out = act · W_dn[e]                         # [L]
    y_lat = Σ_k w · e_out                           # Weighted summation of latent space.
M4  y_lat = RMSNorm(y_lat; latent_norm_w, ε)        # latent_moe_use_norm=true
    y_r   = y_lat · W_lat_up                        # [H]
M5  shared = SituAndMul(h2 · W_sh_gu) · W_sh_dn     # Shared experts are in the hidden space.
    moe    = y_r + shared
M6  y = x2 + moe                                    # Carrier residual; padding position y = 0.
```

### Parallel semantics and correctness contract.

- **Submission format (hard constraint)**: The entire layer is**Single kernel submission**——The host should be deployed only once (input before the layer).
  Positioned, output after layer retrieval), all computations within the layer and communication between all dies (TP / SP collective communication, EP
  The dispatch/combine and state exchange must be initiated and completed by the device side within this kernel.
  It is not allowed to break down into a sequence of host-arranged kernels, nor is it allowed to use the host-side HCCL/aclnn call as an internal step. Device↔host round-trips within the layer are not allowed, and multiple stream submissions are not permitted. Multi-core within the kernel.
  Steps: No round-trip between device↔host in the layer is allowed, and multiple streams cannot be submitted. Multiple cores within the kernel
  (AIC / AIV / SDMA) and the inter-core flow scheduling determine the degree of implementation freedom. The performance timing caliber refers to the single submission
  End-to-end time on the device side (from input to output).
- `world_size ∈ {4, 8, 16}`.The evaluation harness is in `world_size` Each die is started with a copy of this kernel.
  Start each die with one copy of the kernel.
- The default input is placed as a full copy (all logical tensors are visible to each die); the implementer can provide a copy along with the kernel.
  Distribution declaration, specifying the desired splitting method for each input and which die the corresponding output/state belongs to
  Partitioning provided, where the harness distributes inputs as declared, collects outputs, and reconciles with the global golden state
- `recurrent_state` Physical arrangement (e.g., v-first) `[Vd, Kd]`Can be declared by the implementation, with logical reconciliation
  All according to `[B, HV, Kd, Vd]`.
- Current network reference (only for performance comparison): The EP group spans the entire pod (32 die, with 28 experts per die)
  Dispatch/combine serves as a fusion communication kernel, sharing experts with independent streams and routing paths overlapping—this is a chain of operators organized by host orchestration, not meeting the submission format constraints of this task
  The operator chain form of host orchestration does not meet the submission form constraints of this task.

## 3. API Specification

### Prototype

See the schema of proto.yaml (32 input, 19 attributes, 4 output)

### Input Parameters

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| x | [B, Tmax, H] | bf16/fp16/fp32 | Carrier implicit state (prefix_sum), varlen right padding |
| seq_lens | [B] | int32 | Number of valid tokens, 1..Tmax |
| block_residual | [B, Tmax, NB, H] | Same as x | AttnRes snapshot |
| conv_state | [B, Dc, W-1] | Same as x | Convolution history, semantics of in-place updates |
| recurrent_state | [B, HV, Kd, Vd] | fp32 | Recursive state, semantics of in-place updates |
| w_q / w_k | [H, Hq·Kd] | Same as x | Projection weights, delivered by FRACTAL_NZ |
| w_v | [H, HV·Vd] | Same as x | NZ |
| w_conv | [Dc, W] | Same as x | No bias, channel order q\|k\|v |
| w_f1 / w_f2 | [H, Kd] / [Kd, HV·Kd] | Same as x | Low-rank attenuation gate f_a / f_b, no bias; f_a is ND (following the current network), f_b is NZ |
| w_b | [H, HV] | Same as x | Beta projection, NZ |
| w_g | [H, HV·Vd] | Same as x | Full-rank output gate (use_full_rank_gate = True), no bias, NZ |
| A_log / dt_bias | [HV] / [HV·Kd] | fp32 | Gate parameters |
| rms_in_w / o_norm_w | [H] / [Vd] | Same as x | Normalized weights |
| w_o | [HV·Vd, H] | Same as x | Output projection, NZ |
| attnres_attn_norm_w / attnres_attn_proj_w | [H] | Same as x | AttnRes attention branch parameters |
| attnres_mlp_norm_w / attnres_mlp_proj_w | [H] | Same as x | AttnRes MLP branch parameters |
| post_attn_norm_w | [H] | Same as x | post-attention RMSNorm |
| router_w | [E, H] | Same as x | Routing scoring weights, scoring fp32 |
| router_bias | [E] | fp32 | Selection correction bias, only involved in selection, not in weighting |
| w_latent_down / w_latent_up | [H,L] / [L,H] | Same as x | Latent projection (NZ, current network bf16) |
| latent_norm_w | [L] | Same as x | latent RMSNorm |
| w_expert_gate_up | [E, L, 2I] | Same as x | Expert gate\|Up (first I column of gate) |
| w_expert_down | [E, I, L] | Same as x | Expert down |
| w_shared_gate_up / w_shared_down | [H,2Is] / [Is,H] | Same as x | Shared expert (current bf16) |

### Output

| Output | Shape | dtype | Description |
|---|---|---|---|
| y | [B, Tmax, H] | Same as x | Output of entire layer (including MoE residual), padding position is 0 |
| conv_state_out | [B, Dc, W-1] | Same as conv_state | Advances only with valid tokens |
| recurrent_state_out | [B, HV, Kd, Vd] | fp32 | |
| block_residual_out | [B, Tmax, NB(+1), H] | Same as x | Non-snapshot layer, each bit equal to input (negative test item) |

### Constraints

1. Recursive state and delta feedback fp32; routing scoring, SituAndMul, latent weighted summation according to golden
   The fp32 semantics (the modeling source code is the fp32 computation).
2. Weight arrangement follows the existing network: the attenuation gate w_f1 is changed to ND, and the remaining projections (including the full-rank output gate w_g, and latent projections) are NZ.
   Implementation cannot assume off-line adjustment of arrangement; other arrangements must be converted within the kernel and counted as time consumption
3. **Expert weight quantization**: The weight of the existing network routing expert is MXFP4 (group=32 symmetric quantization). Activate it.
   (The group consists of the sum of DynamicMxQuant within the group.)
   The weights of delivery experts and golden are precise mathematics; the implementer can quantify them within the kernel, but they must meet certain requirements.
   Precision threshold. The quantization fidelity variant with MXFP4 tensor as input is an extension item for subsequent tasks.
4. Total number of experts E does not decrease with the number of dies (K3 remains 896); EP sharding is a matter of implementation freedom
5. Top-k ranking breaks the rule of torch.topk; expert enumeration order does not affect results (permutation invariance has been verified)
6. Non-snapshot layer block_residual_out, unaccessed state slots are passed through bit by bit (negative test item)
7. `HV % Hq == 0`.**Hard constraints on routing parameters**(Explicit verification of golden values, violation results in ValueError loss):
   `E % num_expert_group == 0` And `E / num_expert_group >= 2`(The components are within the group)
   Sum of top2s);`1 <= topk_group <= num_expert_group`;
   `1 <= top_k <= topk_group · (E / num_expert_group)`(Otherwise, top-k will be selected)
   Experts in the masked group). Regression testing is described in
   `tests/ut/test_k3_grouped_routing_constraints.py`.
8. The range of values for gates and normalization (for value_range cases) is part of the stability conditions:
   `A_log ∈ [0, ln16]`,`dt_bias ∈ [-6.9, -2.25]`The normalized weights are taken from around 1,
   Recursion is stable under any random input.
9. **For hard constraints on submission format, see § 2**: Single kernel, single stream, no host participation within the layer; violation means
   invalid submission.

### Supported Scope

- `B ∈ [1, 64]`,`Tmax ∈ [1, 16]`(decode/predictive decode field; main caliber B= world_size, Tmax= 8)
- `H ∈ [1024, 8192]`,`E ∈ [32, 896]`,`k ∈ [4, 16]`,`L ∈ [512, 3584]`,`I ∈ [384, 3072]`
- Public case main configuration (K3 scaling, case 1 ~ 6): `H= 3584, Hq= HV = 48, Kd=Vd= 128, W= 4,
  E=112, k=16, L=1024, I=768, β_s=4.0, lβ=25.0, ℓ=-5.0, ε=1e-5`
- Kimi K3 full configuration (design target point, not included in public cases, see § 6): `H= 7168, Hq= HV = 96,
  Kd=Vd= 128, W= 4, E= 896, k= 16, L= 3584, I= 3072`, other parameters are the same as above

## 4. Accuracy Requirements

| dtype | Threshold |
|---|---|
| float32 | 0.001 |
| float16 | 0.005 |
| bfloat16 | 0.02 |

Calibration aperture: err = |a − b| / max(|b|, 1e-3). MERE ≤ threshold, MARE ≤ 10 × threshold, fp64_cpu oracle is
true value, output is converted back to the dtype of the test case for comparison.**All 20 public cases have been successfully tested on the CPU side**
(Multiple seeds, 0 fails; the lower limit of MARE for each dtype is exactly one quantization step, with 19x~51x remaining, step by step
values are as noted in the proto comments), no pending items. Negative tests (tampering with pass-through slots, padding bits) and reordering
The margin for correct implementation (expert replacement, token-by-token naive path) has been verified.

## 5. Standard Golden Code

See the same directory. `golden.py`:`k3_kda_decoder_layer_e2e`(plain, internal fp32) and
`k3_kda_decoder_layer_e2e_oracle`(following input accuracy). Verified: MoE path
(w_expert_down / w_shared_down / w_latent_up) degenerates into a pure attention sub-layer when set to zero and remains independent.
The golden value is exactly equal bit by bit; the entire layer and independent token-by-token naive implementation of fp64 are compared to the level of 1e-15; expert replacement
remains unchanged; chain state consistency (sequential state invocation == single invocation).

## 6. Additional Information

### The main case matches the design target point of K3.

Public main case (case 1, K3 scaling configuration): world_size = 8, B = 8, request × Tmax = 8 (q_len = 8),
bf16, NB=8,`H=3584, Hq=HV=48, E=112, L=1024, I=768`—— maintaining the layer structure of K3,
B/T/ws configuration and all mechanisms (AttnRes, snapshot, GVA, group routing available, double expert weight flow),
The size can be scaled down to the default evaluation link (fp64_cpu oracle hosting CPU) and can be universally executed and calibrated.

Full matching of K3`H=7168, Hq=HV=96, E=896, L=3584, I=3072`is the design target point, **not included**
in the public case**: The original input for this specification is approximately 56 GiB (bf16, including w_expert_gate_up +
The total expert weight of w_expert_down is 55.1 GiB. By default, when the fp64_cpu oracle remains in the original input,
a copy of fp64 is constructed, which only enters the oracle at a peak of approximately 4 ~ 5 times the original byte size (several hundred GiB), which does not meet the requirements.
"Public cases must be generally executable in the default evaluation chain." With full configuration, B=8 × T=8 × ws=8 activates each die.
Workload and 32 -die pod baseline are equal (64 token × number of dies per 12 head = 128 token × number of dies per die).
In the 6 header, weighted traffic is 2 times the traffic per die of the pod (TP8 shards); the performance of this specification is benchmarked against hardware-side standards.
The t_hw metadata is anchored (comparison method see repository README: ratio scale + operator-specific anchoring + lower-bound ratio). If correctness verification requires full configuration review, it is a subsequent extension item for large memory- dedicated collections.
Ratio to the lower bound), if full review is required for correctness verification, it belongs to the subsequent expansion items of the dedicated large memory collection.

### Performance reference (current network profiling, per die per layer)

The entire layer baseline 474.9 us (including gaps; host scheduling operator chain specifications); after idealization, the cube/weight flow lanes are
Longest lane: Under the pod's lower bound, approximately 200 ~ 240 us; under the 8 die's lower bound, approximately 235 ~ 280 us (assuming clustered routing).

### Degradation and combination relationships

- When the MoE weights (w_expert_down / w_shared_down / w_latent_up) are set to zero, it degenerates to a pure KDA.
  The attention sub-layer has been solidified as an equivalent test; the KDA attention sub-layer as a separate task is a subsequent extension item.
- `E = k` And when renormalized, it degenerates to the weighted average of dense latent FFN.
  `num_expert_group = 1` That is, the K3 configuration (no group-based routing restrictions).
- MLA-type layers (24 layers within 93 layers) are not within the scope of this task.

### References

- Kimi Team, "Kimi K3: Open Frontier Intelligence", arXiv:2607.24653
- Kimi Team, "Kimi Linear: An Expressive, Efficient Attention Architecture", arXiv:2510.26692
- moonshotai/Kimi-K3 (HuggingFace): config.json, modeling_kimi_linear.py (KimiMoEGate /
  KimiSparseMoeBlock / SituAndMul / KimiDeltaAttention / KimiDecoderLayer._forward_attn_residual)
- fla-org/flash-linear-attention: fla/layers/kda.py, fla/ops/kda/fused_recurrent.py,
  fla/ops/kda/naive.py, fla/modules/fused_norm_gate.py
- Cann-bench bench_lab / kernel_bench / level5: gated_deltanet2_chunkwise (inherited recursion).
  decoder_layer_megakernel (Whole-Layer Fusion Precedent), colocated_prefill_decode (Multi-Load Scheduling Precedent)
