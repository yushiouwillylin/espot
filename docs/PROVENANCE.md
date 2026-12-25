# Provenance: which code produced the paper's runs

The training runs were made with three snapshots of the training package, merged into `training/` for this
release. Every run folder records the snapshot's code fingerprint (`gda version`: a hash of `src/gda/*.py` and
`configs/**/*.yaml`) in `runtime_segments.jsonl`, next to the GPU, library versions and seeds.

| Runs | Snapshot | Code fingerprint |
|---|---|---|
| complete-review study (50 runs: n = 4–64 × 10 replicates) | the training package as used on the clusters (Oct 2026) | `3f2355a259a29ace` |
| + rating-only records study (40 runs: n = 4–32 × 10; n = 64 is the complete study's run) | the same science code plus execution-only additions: a memory preflight, opt-in faster batch splits for large GPUs, per-stage gradient checkpointing | recorded in each run |
| epoch ablation (2+0, 3+0 for the 10 full64 replicates) | the complete-study package plus `gda sft-continue` | `a0d1b3a113a9853c` |

`training/` = the + rating-only snapshot, plus `gda sft-continue` (`sft_continue.py`, `hub.py`), the synthetic
fixture (`fixture.py`), cluster-neutral scripts and docs. Against the snapshots that made the runs:

* **Identical:** the recipe (`configs/recipe/sft1_grpo2.yaml`), both study files, the data config, and the data,
  selection, reward, seeding, SFT-target and record code. `gda version` gives the same study fingerprints as the
  snapshots (complete `214cbb2a59bfe724`, + rating-only `5bf216b733a3e075`) and the same recipe hash
  (`ed8c38679b633d5e`), so run folder names (e.g. `nested_reps10_v1_complete32_rep01_6d1fdfcd`) and seeds come out the same.
* **Changed, execution only (same math):** `configs/execution/auto.yaml` (the opt-in `fast` tiers and the preflight
  switch), `gpu.py`, `preflight.py`, and the gradient-checkpointing switch in `sft.py` / `grpo.py` / `sft_continue.py`.
* **Changed, no effect on runs:** `cli.py` (the `sft-continue` command and the study chosen by `GDA_STUDY`), the
  environment files (paths), `tracking.py` (a comment), and the SLURM scripts (`scripts/slurm/`, generic).

The code fingerprint of `training/` differs from all three snapshots, as it must for any change to the source or
configs.

**Evaluation.** `evaluation/` is the evaluation package that scored every run (version 1.1.0; each scored run's
`run_info.json` records the package version, the metric-code version, the panel hash and the scoring configuration),
plus the scripts that scored the epoch ablation with the same settings (`docs/SFT_CONTINUE_EVAL.md`) and the
fixture config for the smoke run. The scoring environment was torch 2.8.0, vLLM 0.10.2, transformers 4.56.2,
PEFT 0.18.0 (locked per study in `_env_lock.json`).

**GPUs.** The runs used RTX A6000 and L40S GPUs (48 GB); within a replicate, all budgets ran on one GPU model.
