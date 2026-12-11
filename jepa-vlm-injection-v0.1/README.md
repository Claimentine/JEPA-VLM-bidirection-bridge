# JEPA ↔ VLM Bidirectional Injection

Code for coupling a frozen **V-JEPA 2** video world model and a **Qwen3-VL-2B-Thinking**
vision-language model in both directions, trained jointly:

- **Forward (JEPA → VLM).** V-JEPA 2 latents of a video clip are injected into the VLM's
  decoder layers 12–15 through gated cross-attention (`LayerWiseJEPAInjector`). The VLM then
  answers a two-choice "what happens next?" question about the clip.
- **Reverse (VLM → JEPA).** Hidden states of the VLM (decoder layers 0, 4, …, 24, 27),
  computed on the clip, the question and the answer, guide a video-latent predictor
  (`CortexGuidedVideoPredictor` from ThinkJEPA) that predicts the next clip's V-JEPA 2 latents.
- **Shared parts.** A `CrossModalBridge` maps between the two embedding spaces for both
  directions. Optionally, a LoRA on the VLM is trained by both losses at once.

> **Status: research code, pre-release.** Results will be added with the paper.
> TODO before publishing: authors, citation, final results table.

## How training works

One training step takes one forward QA item and one reverse pair (×2 for gradient
accumulation) and minimises `cross-entropy(forward) + MSE(reverse)`:

| Component | Trained? | Size |
|---|---|---|
| V-JEPA 2 ViT-L encoder | frozen; features are precomputed | — |
| Qwen3-VL-2B-Thinking base weights | frozen | 2.2B |
| VLM LoRA (all 301 `nn.Linear`, A Kaiming / B zero, fp32 masters) | stage 2 only | 13.6M at r=8 |
| Forward injector (cross-attention into layers 12–15) | yes | 75.6M |
| Reverse predictor (12 layers, width 384, from scratch) | yes | 29.2M |
| Cross-modal bridge (2-layer MLPs, hidden 2048) | yes | 12.6M |

The recipe has two stages:

1. **Stage 1:** the VLM is frozen, and the injector, predictor and bridge train at `--lr`.
2. **Stage 2:** from `--stage2_start_step`, the VLM LoRA trains too, at `--vlm_lr` after
   `--vlm_warmup_steps`. The other modules follow a cosine schedule to 0.

Some details:

- **Symmetric scoring.** Forward answers are scored with both A/B option orders
  (`--symmetric_options`), so a preference for one letter cancels out.
- **Live guidance.** The reverse guidance is recomputed every step through the
  LoRA-adapted VLM (`--live_vlm`).
- **Gradient clipping** is per parameter group: injector/predictor/bridge, and the LoRA.

**Multi-GPU (DDP).** Launch with `torchrun`; the code is
[`train_joint_coupled_normalized.py`](vans_qa/full_scale/train_joint_coupled_normalized.py).

1. Rank 0's weights are broadcast to every rank, including the randomly initialised LoRA A
   matrices.
2. Each rank trains on a disjoint shard of the shuffled data.
3. Every step, all trainable gradients are all-reduced and averaged over the pairs that
   trained on any rank. Every rank therefore applies the same update to one model.
4. `--ddp_check_every N` compares a weight fingerprint across ranks.

## Repository layout

```
common/                         model code shared by all scripts
  jepa_injection_model.py         forward injector + decoder-layer injection hook
  cross_modal_bridge.py           shared JEPA<->VLM bridge
  lora.py                         dependency-free LoRA (Linear / MultiheadAttention)
  live_vlm_guidance.py            gradient-carrying VLM guidance for the reverse direction
vans_qa/full_scale/             training, evaluation and data pipeline (flat; scripts import each other)
  train_joint_coupled_normalized.py   main joint trainer (single GPU or DDP)
  train_qa_full.py                    forward direction (also standalone)
  train_latent_world_model_full.py    reverse direction (also standalone)
  eval_forward_checkpoint.py          forward QA evaluation of any checkpoint
  probe_egodex_reverse_adapter.py     reverse-direction probe on EgoDex trajectories
  build_* / extract_* / fetch_* / download_*   data pipeline, see below
third_party/                    vendored V-JEPA 2 video utilities (own licenses inside)
scripts/patch_thinkjepa.sh      one-time patch of a ThinkJEPA checkout
examples/k8s/                   example Kubernetes jobs (single GPU, DDP, feature extraction)
environment-*.yml               conda environments
```

## Setup

```bash
conda env create -f environment-qwen3vl.yml      # training / evaluation
conda env create -f environment-thinkjepa.yml    # feature extraction
git clone https://github.com/Hai-chao-Zhang/ThinkJEPA
THINKJEPA_ROOT=/path/to/ThinkJEPA ./scripts/patch_thinkjepa.sh
```

Environment variables read by the scripts:

| Variable | Meaning |
|---|---|
| `THINKJEPA_ROOT` | ThinkJEPA checkout (predictor and V-JEPA 2 helpers) |
| `VJEPA2_CKPT` | V-JEPA 2 ViT-L checkpoint (`vitl.pt`) |
| `VANS_ROOT`, `VANS_WORK_ROOT` | metadata root and large-data root (clips, feature caches) |
| `EGO4D_REVERSE_GUIDED_ROOT` | Ego4D reverse-pair cache and past clips |
| `HF_HOME` | Hugging Face cache (Qwen3-VL weights) |
| `FORCE_QWENVL_VIDEO_READER=decord` | video reader for qwen-vl-utils |
| `LAB22_API_KEY` or AWS credentials | Ego4D download access (Ego4D data only) |

Some scripts still fall back to paths from our clusters when a variable is unset. Set them
explicitly.

## Data pipeline

The datasets themselves are **not** distributed with this code (see below).

1. **VANS / COIN / YouCook2 clips.** `download_videos.py`, `download_youcook_videos.py`, then
   `step1_coin_fixed.py`, `step1_youcook_fixed.py` (cut step clips).
2. **Forward QA splits.**
   1. `build_qa_pairs_full.py`
   2. `build_qa_pairs_temporal.py`
   3. `build_qa_split_temporal_v3.py`
   4. `build_qa_split_temporal_v4.py` produces the **video-disjoint** train/val/test split:
      hard distractors from the same video, easy ones from another video of the same part.
3. **Features.** `extract_vjepa_features_full.py` (forward) and
   `extract_vlm_guidance_paired.py` (reverse pairs).
4. **Ego4D reverse pairs.**
   1. `extract_ego4d_reverse_guided.py` (via `extract_ego4d_longaxis.py`)
   2. `build_ego4d_expansion.py` / `build_ego4d_expansion2.py` choose non-overlapping
      narration pairs per video, video-disjoint by recording group.
   3. `fetch_ego4d_past_clips.py` cuts the clips.
   4. `extract_ego4d_expansion_feats.py` extracts their V-JEPA 2 features.
5. **Reverse training set.** `build_reverse_merged_split.py --forward_split <v4 split>`
   merges all reverse sources. It assigns every reverse pair to the same part
   (train/val/test) as its video in the forward split. The two directions share the VLM
   LoRA, so this alignment prevents forward val/test videos from being seen in reverse
   training.
6. **Out-of-domain benchmarks.** `build_tempcompass_qa_split.py`,
   `build_mvbench_qa_split.py`, `build_youcook2_qa_split*.py`, `extract_crosstask_qa.py`.

## Training

Single GPU, stage 2 from a stage-1 checkpoint:

```bash
python vans_qa/full_scale/train_joint_coupled_normalized.py \
  --qa_split qa_split_temporal_v4.json \
  --cache_dir <reverse cache dir> --rev_qa_split qa_split_reverse_merged_v4.json \
  --disable_norm --cycle_loss_weight 0 --bridge_hidden_dim 2048 \
  --live_vlm --symmetric_options --grad_clip_norm 1.0 --grad_accum_steps 2 \
  --lora_vlm --lora_vlm_r 8 --lora_vlm_alpha 16 --lora_vlm_dropout 0.05 \
  --lr 1e-5 --vlm_lr 1e-4 \
  --lr_schedule two_stage --stage2_start_step 1000 --vlm_warmup_steps 200 \
  --resume_from <stage-1 step_1000.pt> \
  --max_steps 3000 --val_every_steps 500 --save_every_steps 500 \
  --out_dir runs/joint_lora
```

Multi-GPU: the same arguments under `torchrun --standalone --nproc_per_node=<N>`, plus
`--ddp_check_every 10` to verify that the replicas stay identical.
[`examples/k8s/`](examples/k8s/) has complete job files.

## Models and data

This repository's license covers **only the code**. Each model and dataset has its own
terms, and you must obtain each one yourself:

| Resource | Source / terms |
|---|---|
| Qwen3-VL-2B-Thinking | Hugging Face `Qwen/Qwen3-VL-2B-Thinking`, under its model license |
| V-JEPA 2 | `facebookresearch/vjepa2`, under its license |
| ThinkJEPA | `Hai-chao-Zhang/ThinkJEPA`, under its license |
| VANS QA annotations | Hugging Face `KlingTeam/VANS` |
| COIN, YouCook2, CrossTask, TempCompass, MVBench, EgoDex | the respective dataset terms; videos come from their original sources |
| Ego4D | requires the Ego4D license agreement; the data may not be redistributed |

## License

MIT; see [LICENSE](LICENSE). Vendored code in `third_party/` keeps its original MIT
(Meta Platforms) and Apache-2.0 licenses.

## Citation

TODO
