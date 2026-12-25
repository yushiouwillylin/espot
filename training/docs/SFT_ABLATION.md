# SFT-only ablation: 2+0 and 3+0 (full64, 10 replicates)

Request (KW): on the main dataset (stratified sample, complete reviews, n = 64), add SFT-only models
with 2 and 3 SFT epochs and 0 ESPOT epochs, for all 10 replicates, continuing from the stored 1+0
models, with the same seeds, data and split as 1+0, so all comparisons are paired by replicate.

| Model | Where | Made by |
|---|---|---|
| 1+0 | `runs/<run>/sft/final_adapter` | the replicate study (exists) |
| 1+1, 1+2 | `runs/<run>/permanent_epoch_adapters/grpo/epoch_1p00`, `runs/<run>/grpo/final_adapter` | the replicate study (exist) |
| **2+0** | `runs/<run>/sft_continue/epoch_2/final_adapter` | `gda sft-continue --to-epoch 2` (new) |
| **3+0** | `runs/<run>/sft_continue/epoch_3/final_adapter` | `gda sft-continue --to-epoch 3` (new) |

`<run>` = `nested_reps10_v1_full64_rep{01..10}_<hash>`, e.g. `nested_reps10_v1_full64_rep05_17c4a307`.

## What is held fixed, and what cannot be

Identical to each replicate's own 1+0 stage (checked by the code, not assumed):

- **Run identity.** Same study, arm, replicate and run folder. The job refuses to start unless the
  copied `science.json` matches what this code derives (same recipe, data config and seeds).
  `gda version` prints code fingerprint `3f2355a259a29ace` for the unmodified science code, the
  value recorded by every cluster run (`runtime_segments.jsonl`); the ablation adds files, so it
  prints a new code fingerprint, while the study fingerprint is unchanged.
- **Data and split.** The same training view (all 64 reviews of the 3,000 training books =
  192,000 rows), the same prompts and masked targets (`gda.sft.build_sft_rows`), the same
  200 held-out test books (evaluation is unchanged).
- **Start point.** The committed 1+0 adapter, with its sha256 checked against its commit marker,
  its LoRA config checked against the recipe, and its step count checked: it must be the end of a
  full epoch over this view (4,000 of 4,000 steps).
- **SFT recipe.** lr 1e-5, linear decay to 0, no warmup, 48 rows per optimizer step, fused AdamW
  (0.9, 0.999, 1e-8, no weight decay), grad clip 1.0, LoRA dropout 0.05, length-grouped batches,
  bf16. The LoRA (r 8, alpha 16, q_proj and v_proj) is loaded, not re-initialised.
- **Data order.** The replicate's own `sft_data_order` seed. Epoch 2 uses the sampler's epoch
  index 1 and epoch 3 uses index 2, which is exactly the row order a 2- or 3-epoch SFT run would
  have used for those epochs.

New, and to state in the paper:

- **Optimizer and schedule restart.** The 1+0 run kept only the LoRA weights. Each added epoch
  starts a fresh AdamW, and the learning rate restarts at 1e-5 and decays linearly to 0 over that
  epoch. So 2+0 is "1+0, then one more SFT epoch", not the same as one 2-epoch SFT run with a
  single schedule. ESPOT starts from the 1+0 adapter the same way (fresh optimizer, own schedule),
  so at a matched budget 1+1 vs 2+0 and 1+2 vs 3+0 differ only in what the added epochs train on.
- **Dropout seed.** LoRA-dropout masks use a seed derived from the replicate's `sft_dropout` seed
  and the epoch (`gda.sft_continue.dropout_seed`), recorded in `continuation.json`.
- **Hardware.** The 1+0 runs of replicates 1-5 ran on RTX A6000s, 6-10 on L40S; the continuation
  ran on L40S. It runs on any bf16 GPU with >= 22 GiB: the row order depends only on the seed and the
  48-row logical batch, the paper's continuation pinned the split to 16 x 3 on every GPU
  (`GDA_SET="execution.physical_batch.sft_micro_rows=16"`), and a job that resumes on another GPU
  model keeps its checkpoint's split (`gda.sft_continue.resume_split`). Every job segment's GPU is
  listed in `continuation.json`.

Each finished epoch writes `sft_continue/epoch_k/continuation.json`, which records the start
adapter's path and sha256, all seeds, the data-order index, the GPU plan, library versions and the
code fingerprint.

## Cost

Measured: one full64 SFT epoch = 4,000 steps; on an RTX A6000, 5.85 s/step, about 6.5 h. Per
replicate, 2+0 then 3+0 is about 13 A6000-hours (about 130 for all 10). An H200 should be
noticeably faster; the smoke job shows the speed. Jobs resubmit themselves before the time limit and resume.

## Steps on a SLURM cluster

The 10 full64 run folders with their committed 1+0 adapters (`sft/final_adapter`) must be under
`$GDA_PROJECT_ROOT/runs/`, either trained there or copied from where they were trained (the
continuation needs only `science.json`, `run_contract.json` and `sft/final_adapter/`). The data and
models are the ones `scripts/slurm/setup_env.sh` installs for training.

```bash
source scripts/slurm/site.env && source $GDA_VENV/bin/activate
export GDA_SET="execution.physical_batch.sft_micro_rows=16"     # the paper's split (math unchanged)
gda sft-continue --arm full64 --check            # all 10: "2+0 ready", "3+0 blocked" (waits for 2+0)
scripts/slurm/submit.sh continue-smoke           # minutes: smoke 1+0 -> 2+0 -> 3+0 in a _SMOKE folder
scripts/slurm/submit.sh continue 1-10            # one job per replicate: 2+0 then 3+0
gda sft-continue --arm full64 --check            # until every line says done
```

After an out-of-memory error in the first steps, halve the micro-batch
(`GDA_SET="execution.physical_batch.sft_micro_rows=8"`) and resubmit; the math is unchanged (still
48 rows per step). Results: `runs/<run>/sft_continue/epoch_{2,3}/final_adapter` and
`continuation.json`. Evaluate them with the evaluation package on the same stratified panel and with
the same generation seeds as 1+0 / 1+2 (`evaluation/docs/SFT_CONTINUE_EVAL.md`).
