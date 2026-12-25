# Running the study on a SLURM cluster

What this study does: `docs/INCOMPLETE.md`. What the steps produce: `docs/WORKFLOW.md`.

Works on any SLURM cluster whose GPUs have bf16 and at least 22 GiB (H200, H100, A100, L40S, L40,
A6000, A40, L4 ...; not T4 or V100), with internet on the login node. Personal and cluster values
live in one file, `scripts/slurm/site.env` (the folder name is historical; the scripts are
generic SLURM). Which study this folder runs is fixed in `scripts/slurm/package.env`.

How the repo handles common cluster limits:

- **Python env** (~8-10 GB, ~40-60k files) is built with `uv`, which downloads its own Python 3.12.
  One env serves both the complete and the incomplete package.
- **Project root** (`GDA_PROJECT_ROOT`, ~12 GB per 50-run study): panel data 0.6 GB, models 7.5 GB,
  runs about 75 MB each when finished. Shared by both packages; run folder names never collide.
- **Wall-time limit** (`GDA_TIME`): each job gets a signal 15 minutes before the limit, stops,
  resubmits itself, and the next job resumes from the newest checkpoint (at most ~100 steps lost).
- **One GPU type per replicate** (`GDA_GPU_TYPE`): a resumed run never switches hardware, and all
  budgets of a replicate are compared on the same hardware.
- **Offline compute nodes** are fine: models are downloaded once on the login node; W&B falls back
  to offline mode and is uploaded from the login node.
- **Checkpoints are deleted automatically** when a run finishes; adapters, logs and records stay.

## 1. Put the code on the cluster

```bash
ssh <you>@<login-host>
tmux new -s gda                        # survives a dropped connection; reattach: tmux attach -t gda
git clone https://github.com/yushiouwillylin/espot.git && cd espot/training
```

## 2. Fill in site.env, then set up (once, ~30-60 min, mostly downloading)

The training data is the folder that the data pipeline (`data/` in the repository) builds from the
UCSD Goodreads download. Pack it where you built it with `gda bundle --out gda_panel_bundle.tar`
(the 9 files training reads, with checksums) and copy it to the cluster:
`scp gda_panel_bundle.tar <you>@<login-host>:<GDA_PROJECT_ROOT>/`. The Goodreads reviews cannot be
redistributed, so the bundle is not part of the release.

```bash
nano scripts/slurm/site.env         # every FILL_IN: GDA_PROJECT_ROOT, GDA_ACCOUNT, WANDB_ENTITY
bash scripts/slurm/setup_env.sh     # env -> data -> models -> select -> storage report
source scripts/slurm/env.sh
gda version                         # code and study fingerprints
```

The study is chosen per command or in `scripts/slurm/package.env`: `GDA_STUDY=nested_reps10`
(complete reviews only, the default) or `GDA_STUDY=nested_reps10_incomplete` (+ rating-only records,
with `GDA_TEST_ARM=incomplete4`). Both share the env, data, models and project directory.

## 3. Weights & Biases: your own account, private (optional)

1. Create the project `goodreads-da` under your W&B username with visibility **Private** before any
   job runs.
2. On the login node: `source scripts/slurm/env.sh && wandb login` (key from wandb.ai/authorize;
   stored in your `~/.netrc`; never put it in the repo, a chat or the logbook).
3. `WANDB_ENTITY` in `site.env` = your username. Without W&B: `GDA_REPORT_TO=none`.

Each job prints `== tracking: wandb, W&B mode online|offline`. Offline means the compute nodes
have no internet: keep `scripts/slurm/wandb_sync.sh --loop` running in tmux on the login node.
Only numbers and configs go to W&B. Runs are tagged `incomplete` (and `full64`).

## 4. Smoke job (any GPU, ~30-60 min): does everything run?

8 books, toy sizes, arm `incomplete4` (64 records per book: 4 complete + 60 rating-only):

```bash
source scripts/slurm/env.sh
scripts/slurm/submit.sh smoke
squeue -u $USER
tail -n 40 $GDA_PROJECT_ROOT/logs/gda-smoke-incomplete4-r1_*.out
gda status --profile smoke            # want: sft=done grpo=done
```

The log should show `[sft] ... rows (32 complete)` out of 512, both `memory preflight passed`
lines, and committed SFT and GRPO adapters.

## 5. Pilot job (~1-2 h): real sizes, speed, resume

The real recipe on all 3000 books (`incomplete4`, the 192,000-example SFT), stopped after 60 SFT
and 80 GRPO steps. It checks the batch split fits (memory preflight), kills GRPO after its step-40
checkpoint and restarts it (must print `RESUME TEST PASSED`), and measures speed:

```bash
sinfo -o "%P %G %D %t" | grep -i gpu                      # GPU types and how many are idle
GDA_GPU_TYPE=<type> scripts/slurm/submit.sh pilot                    # standard split
gda progress --profile pilot --project                    # afterwards: hours per run, jobs per run
```

Optional, on H200 or L40-class GPUs: compare the opt-in `fast` split (same math, see
`docs/INCOMPLETE.md`). Remove the first pilot, then rerun with it:

```bash
gda clean --profile pilot --remove-test-runs --yes
GDA_GPU_TYPE=<type> GDA_SPEED=fast scripts/slurm/submit.sh pilot
```

Keep whichever is faster: set `GDA_SPEED` (and, if you use one type for everything, `GDA_GPU_TYPE`)
in `site.env`. If a preflight fails, it prints the `GDA_SET` value to use instead.

## 6. The study runs

```bash
scripts/slurm/submit.sh study 1-10                         # all 50 runs on GDA_GPU_TYPE
GDA_GPU_TYPE=h200 scripts/slurm/submit.sh study 1-5        # or split replicates across GPU types
GDA_GPU_TYPE=l40  scripts/slurm/submit.sh study 6-10
gda progress                                                  # all runs
```

`submit.sh` skips runs that are finished, queued or running, so re-running it is safe. It refuses
to put budgets of one replicate on different GPU types.

## Monitoring

```bash
gda progress [--history 5]           # per run: stage, step/total, ETA, loss, reward, "STALE?" if silent
squeue -u $USER
column -t -s $'\t' $GDA_PROJECT_ROOT/logs/ledger.tsv | tail -20     # every job event
```

In W&B: filter tags `real` + `grpo`, **Group by** `science.complete_k` to see the 5 budgets with a
band across replicates. Useful panels: `align/rating_tv_vs_panel64`,
`align/text_dist_to_panel64_humans`, `align/text_dist_to_peers`, `align/text_available_fraction`,
`align/valid_fraction`, `train/completions/mean_length`, `train/loss` (SFT). `train/reward` stays
near 0.01 by construction. These are training diagnostics; the paper's numbers come from the
evaluation on held-out books.

## Packing results

```bash
cd $GDA_PROJECT_ROOT
tar --exclude='checkpoint-*' --exclude='*_SMOKE' --exclude='*_PILOT' \
    -cf ~/gda_incomplete_results_<name>_<date>.tar runs/*_incomplete*_rep* runs/*_full64_rep* logs/ledger.tsv
```

About 75 MB per run. Keep the output of `gda version` with it. Nothing is uploaded automatically,
and nothing on the cluster is backed up.

## Without SLURM

On a single GPU machine the same code runs directly (no automatic resubmission):

```bash
source scripts/slurm/env.sh
gda train --arm incomplete4 --replicate 1 --stage all     # re-run the same command to resume
```
