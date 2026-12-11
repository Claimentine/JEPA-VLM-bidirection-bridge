# Example Kubernetes jobs

Taken from our runs on a Kubernetes GPU cluster and generalised: replace
`<namespace>`, `<conda-pvc>` (a volume holding the conda envs and ThinkJEPA under /home/jovyan),
`<data-pvc>` (data mounted at /data) and `<repo-url>`. Paths under /data follow our layout;
adjust them to yours. Header comments describe the experiment each job ran.

- `train_single_gpu.yaml` -- stage-2 joint training with VLM LoRA on one GPU
- `train_ddp_2gpu.yaml` -- the same recipe with torchrun DDP on 2 GPUs (one pod)
- `extract_expansion_features.yaml` -- V-JEPA 2 features for Ego4D expansion clips (one shard)
