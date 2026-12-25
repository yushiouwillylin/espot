# Evaluating the epoch ablation (2+0, 3+0) exactly like 1+0 and 1+2

For each of the 10 full64 replicates, `gda sft-continue` (training) adds one and two SFT epochs to the replicate's
1+0 adapter (`training/docs/SFT_ABLATION.md`). This page scores those adapters on the **stratified** panel with the
paper's settings: same panel, generation seeds, encoders, metrics, perplexity and library versions. Results go to a
new folder, `eval_results/sft_continue_full64_v1/`; nothing existing is changed.

The scripts below assume the paper's evaluation (`eval_results/rlda_replicates_v1/`) is on the same machine, because
they check the new evaluation against it. Run from `evaluation/` after `source scripts/cluster/env.sh`.

## 1. Put the continued runs in their own folder

The continued adapters live in `runs/<run>/sft_continue/epoch_{2,3}/`. If they were trained elsewhere, unpack them
into `$GDA_PROJECT_ROOT/sft_continue_v1/runs/` (the paper's `runs/` folder stays untouched):

```bash
mkdir -p $GDA_PROJECT_ROOT/sft_continue_v1
tar -xf full64_sft_continue.tar -C $GDA_PROJECT_ROOT/sft_continue_v1
```

## 2. Verify (CPU, reads only)

```bash
python scripts/cluster/verify_sft_continue.py        # expect "10/10 replicates pass"
```

It checks each adapter's commit marker and sha256, that every epoch finished, that the 2+0 start adapter is byte for
byte the 1+0 adapter that was evaluated, that 3+0 starts from 2+0, and that seeds and data match the evaluated run.

## 3. Config identical to the paper's (CPU)

```bash
python scripts/cluster/sft_continue_setup.py
python -m gda_eval.cli --config configs/eval_sft_continue.yaml runs
python -m gda_eval.cli --config configs/eval_sft_continue.yaml pending --panel stratified --no-base
```

The setup writes `configs/eval_sft_continue.yaml` from `configs/eval.yaml` and stops unless the generation, feature,
metric, perplexity and base-model settings equal what each of the paper's 10 full64 runs recorded in its
`run_info.json`. It copies the paper's 1+0 adapters next to 2+0 / 3+0 (checkpoints `sft`, `sft2`, `sft3`) and the
paper's environment lock, so the GPU stages refuse other library versions.

## 4. Score (GPU), one replicate first

```bash
bash scripts/slurm/sb.sh gpu --export=ALL,LIMIT=1 scripts/slurm/eval_sft_continue.sbatch
bash scripts/slurm/sb.sh cpu scripts/slurm/collect_sft_continue.sbatch
python scripts/cluster/compare_with_paper.py          # panel, versions and settings == the paper's
bash scripts/slurm/sb.sh gpu scripts/slurm/eval_sft_continue.sbatch       # the remaining replicates
bash scripts/slurm/sb.sh cpu scripts/slurm/collect_sft_continue.sbatch
python scripts/cluster/compare_with_paper.py
bash scripts/cluster/pack_sft_continue.sh             # ~/gda_sft_continue_eval_results_<date>.tar
```

About 1–1.5 GPU-hours per replicate on an RTX A6000 / L40S. The ablation tables of the paper are built from the
collected tables by `examples/04_epoch_ablation.ipynb`.
