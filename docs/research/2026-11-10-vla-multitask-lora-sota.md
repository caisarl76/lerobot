# Multi-task VLA training without losing per-task performance: open-source methods (survey, 2026-11-10)

Question: how do we train one GR00T N1.7 (or another SOTA VLA) on the multi-task G1 teleop dataset
(`mncai/g1-teleop-multitask-20261109-v0`, tag `v0.1-noS4`) without each task losing performance to the others,
and without keeping one full model per task (VRAM and throughput at deploy)? Humanoid Everyday (HE) stays as the
pretraining source; it does not match our robot evaluation setup.

All the methods below work the same way: a frozen shared base plus a small task-specific part.

## Methods

| Method | Mechanism | Base VLA | Reported result | Code |
|---|---|---|---|---|
| **CORAL** ([arXiv 2603.09298](https://arxiv.org/abs/2603.09298), Mar 2026) | Frozen VLA + one LoRA expert per task (r 16, α 32; attention of the VLM **and** the action head). The instruction selects the expert (client-side lookup, no gating net). On a switch the expert is merged into the weights (≤100 ms), so inference costs nothing extra. | π0.5, SimVLA | LIBERO π0.5 96.9 → 98.4. Real Galaxea R1: one model jointly fully fine-tuned on 8 variants averages **24.5 %**; CORAL ≈ separate full fine-tunes. 26 MB/expert at 0.8B; 40 experts ≈ 1 GB. | [LUOyk1999/CORAL](https://github.com/LUOyk1999/CORAL) |
| **PolicyWeave** ([arXiv 2609.33125](https://arxiv.org/abs/2609.33125), Sep 2026) | Per-task LoRA (r 8) on the action model's hidden layers only. VLM, action encoder/decoder and normalization stats are frozen ("shared action interface"). At episode start: score experts from the first observation + instruction, sparse weighted merge, fixed for the episode. | **GR00T N1.5** | RoboCasa 18 tasks: individual 65.6 / **co-training 58.1** / PolicyWeave 64.7; after RL 76.2 / 60.7 / 74.1. Real Piper: 67.5 vs GR00T N1.5 co-trained 42.5. Keeping the action interface raised static merging from 17.0 to 52.8. | none (project page only) |
| **MergeVLA** ([arXiv 2511.18810](https://arxiv.org/abs/2511.18810), CVPR 2026) | Task-masked LoRA in the VLM, cross-attention-only action expert, per-task head, router from the first observation. | own | ≈ or > individual experts (LIBERO, RoboTwin, real SO101). Plain task-arithmetic merging of VLAs gives ~0 %. | [MergeVLA/MergeVLA](https://github.com/MergeVLA/MergeVLA) |
| **CLARE** ([arXiv 2601.09512](https://arxiv.org/abs/2601.09512), RA-L 2026) | Continual learning: FFN adapters added only for novel tasks (~2 % params/task), autoencoder router, no task label. | LIBERO VLA | No forgetting across sequential tasks. | [tum-lsy/clare](https://github.com/tum-lsy/clare) |
| **MoE action heads**: [HiMoE-VLA](https://arxiv.org/html/2512.05693v2), [SmolVLA-MoE](https://arxiv.org/abs/2610.30732) | Token-routed MoE FFNs in the action head (an architecture change, not an add-on). | PaliGemma, SmolVLA | SmolVLA-MoE LIBERO 84.3 vs 82.8 dense. | [HiMoE-VLA](https://github.com/ZhiyingDu/HiMoE-VLA); SmolVLA-MoE repo 404 |
| MoIRA ([arXiv 2507.01843](https://arxiv.org/abs/2507.01843)) | Text-routed adapter experts | GR00T N1, π0 | GR1 humanoid + LIBERO, beats generalists | none found |

Generic multi-task LoRA, only worth borrowing if plain per-task LoRA is too weak:
[FlyLoRA](https://github.com/gfyddha/FlyLoRA) (NeurIPS'25) and [SMoRA](https://arxiv.org/pdf/2501.15103).

## GR00T N1.7 facts (checked 2026-11-10)

- Official Isaac-GR00T (2a08eec and current main) has **no LoRA for N1.7**: `FinetuneConfig` only has
  `tune_llm/visual/projector/diffusion_model`. `peft==0.17.1` is a dependency but N1.7 code never uses it. NVIDIA's
  LoRA recipe stopped at N1.5. Community port: [jinnymo/gr00t-n17-lora](https://github.com/jinnymo/gr00t-n17-lora).
- LeRobot: the generic `--peft` path (`PeftConfig`, `PreTrainedPolicy.wrap_with_peft`) works for any policy, but
  GR00T has no `_get_default_peft_targets`. The `lora_*` fields in `configuration_groot.py` are dead N1.5 leftovers.
- N1.7 parameter sizes (from `multitask_groot_official46_mt261109_task_he`, all fp32): backbone 1.52 B; action
  head DiT (`action_head.model`) 1.09 B; action encoder 233 M; vl_self_attention 201 M; state encoder 55 M; action
  decoder 38 M. A full per-task copy of the DiT is ~4.4 GB of VRAM.
- The DiT's 192 attention/FF linears (32 blocks × `attn1.to_q/k/v/to_out.0`, `ff.net.0.proj`, `ff.net.2`) hold
  931 M parameters. LoRA r 16 on them is **14.4 M parameters ≈ 58 MB fp32 per task**.
- Isaac fine-tunes from a checkpoint **override** the checkpoint's normalization stats with the new dataset's stats
  by default (`data.override_pretraining_statistics = True`). Per-task adapters on a shared base must turn this off.

## Does joint training actually hurt?

The evidence is mixed. Joint training is clearly worse on RoboCasa (GR00T N1.5, −7.5 points vs individual) and on
CORAL's real robot (20 demos per variant). Most VLAs train jointly on LIBERO without loss. So measure on our data:
the joint Isaac multi-task GR00T runs (`mt261109_task_{he,base}`) are the control.

## Recommendation

Per-task (task-family) LoRA experts on the GR00T N1.7 DiT, on top of the joint multi-task model. Keep the shared
action interface (PolicyWeave): encoders, decoder, VLM and stats frozen. Pick the expert from the operator's task
prompt (CORAL); we need no learned router because the prompt is known at deploy. Serve one base plus N adapters
in one process. Implementation plan: `docs/superpowers/plans/2026-11-10-g1-groot-n17-lora.md`.

Other sources: [GR00T N1.7 blog](https://huggingface.co/blog/nvidia/gr00t-n1-7),
[GR00T N1.7 B1K multi-task fine-tune](https://huggingface.co/kmy17518/gr00t-n1.7-b1k-multitask),
[Simple Recipe: VLAs as continual learners](https://www.emergentmind.com/papers/2603.11653),
[real-world VLA continual learning](https://arxiv.org/html/2605.26820).
