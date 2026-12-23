# npu_benchmark_bench

From within `ascendc-kernelgen-data` of `npu_benchmark`(Selected by operator type from L3/L4)
Operator evaluation task set (aligned with the user's final selection)

- Source: Internal npu_benchmark L3 (21 units)/L4 (104 units)
- This bench: 54 operators (L3, 6, L4, 48)
- Table of Contents:`bench_lab/npu_benchmark_bench/level3/<op>`,`level4/<op>`
- Each operator includes `proto.yaml` / `golden.py` / `desc.md` / `cases.yaml` / `cases.csv`
- Operators with "internal random initialization of weights" in the source implementation have been upgraded to explicit proto inputs, ensuring deterministic results
- 20 cases for each operator, covering dtype, alignment/non-alignment, small/medium/large shape, and attribute variations

## Duplicate removal with bench_lab existing suite

In the initial 45 task suite, there are 12 tasks that overlap with existing suites `bench_lab` Existing suites (mainly) `cv_agent_fa_bench`,
`omni-ops_bench`,`research_bench`) Overlapped tasks, removed:

- **Tasks with the same name as 6**:`bigbird_attention`,`crossformer_attention`,`dense_sparse_attention`,
  `longformer_attention`,`multi_head_latent_attention`,`window_attention`
- **Tasks with the same operator but different names as 6**:`flash_attention_v2`,`fused_infer_attention_score`,
  `paged_attention`,`block_sparse_attn_fwd`,`gqa_sparse_fwd`,`dsa_lightning_indexer`

Tasks added to 21 `bench_lab` No corresponding tasks in the middle:

- **Visual attention module tasks for 16**: DAModule, DoubleAttention, GCModule, GlobalFilter,
  HaloAttention, MUSEAttention, MobileViTAttention, OutlookAttention, PSA,
  Parallel/Sequential PolarizedSelfAttention, S2Attention, SKAttention,
  ShuffleAttention, SpatialGroupEnhance, TripletAttention
- **Reverse and complement tasks for 5**: NsaTopkSparseAttentionBwd, BlockSparseAttnBwd,
  FlexAttentionBwd, Mamba2Bwd, FusedRecurrentGatedDeltaRule

## Coverage types

- L3: col2im, IoU, CropAndResize, DeformableOffsets, UpsampleNearest3D, SpatialTransformer
- Core attention for L4: FusionAttention / SelfAttention / MHA / DecoderMhaAttention /
  ViTAttention / HSTUAttention / FlexAttention
- Sparse and long sequence for L4: NSA / MSA / SLA / JaggedDenseFA / JaggedSoftmax / JaggedJaggedBmmBwd /
  Linformer / Nystrom / EMSA / Axial
- Linear attention / state space for L4: OlmoHybridGdn / Gdn2 / Mamba2Bwd /
  FusedRecurrentGatedDeltaRule
- Visual attention for L4: BAM / CBAM / CoT / CoordAtt / CrissCross / WeightedPermuteMLP /
  DAModule / DoubleAttention / GCModule / GlobalFilter / Halo / MUSE / MobileViT /
  Outlook / PSA / PolarizedSelfAttention / S2 / SK / Shuffle / SGE / Triplet
- Reverse for L4: SDPA -Bwd / NSA -Bwd / BlockSparse -Bwd / FlexAttention -Bwd

## Execution

```bash
cd cann-bench
PYTHONPATH=src python3 -m kernel_eval.cli list --task-dir bench_lab/npu_benchmark_bench
```

> This bench will be placed in `bench_lab/` the incubation area to avoid disruption `tasks/suite_manifest.json` of
> Season2, 60 – invariants of the task; can be promoted to PR after approval. `tasks/level3|level4/`.
