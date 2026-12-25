# training: the `gda` package (SFT, then ESPOT via GRPO)

One code path for every training run of the paper: the Colab notebooks, the SLURM jobs and the smoke test call the
same functions (`gda.pipeline.prepare`, `gda.pipeline.run_stage`) through the `gda` command.

```bash
pip install -r requirements/train.txt && pip install -e .      # pinned: torch 2.8, transformers 4.56.2, TRL 0.21,
                                                                # PEFT 0.18, vLLM 0.10.2 (a CUDA GPU with bf16, >= 22 GB)
```

## What is fixed, what varies

| Config | Fixes | Changes the run? |
|---|---|---|
| `configs/recipe/sft1_grpo2.yaml` | the recipe: SFT 1 epoch (lr 1e-5, 48 rows per step), ESPOT 2 epochs (GRPO, lr 1e-6, 16 completions per book, 4 books per rollout), LoRA r 8 on q/v, reward weights 0.2 rating / 0.8 text | yes (never edit for the paper's runs) |
| `configs/study/nested_reps10.yaml` | complete reviews only: budgets 64/32/16/8/4 × 10 replicates; the study name fixes every seed | yes |
| `configs/study/nested_reps10_incomplete.yaml` | + rating-only records: the same budgets, seeds and reviews, plus the other 64 − n ratings | yes |
| `configs/data/stratified_k64_legacy01.yaml` | which dataset files are read | yes |
| `configs/execution/auto.yaml` | how a step is split on the GPU at hand (micro-batches, vLLM memory) | no (same math) |
| `configs/env/*.yaml` | paths only (Colab, local, SLURM) | no |
| `configs/smoke.yaml`, `configs/pilot.yaml` | test profiles: 8 books at toy sizes; the real recipe with capped steps | own `_SMOKE` / `_PILOT` folders |

Each replicate derives independent seeds for the review selection, LoRA initialisation, SFT order and dropout, ESPOT
book order, rollouts and step shuffle (`gda.seeding`). A run's folder name hashes the recipe, data, arm, replicate and
seeds, so a changed recipe can never overwrite a finished run.

## Where to start

* **Smoke test on Colab** (synthetic data, an L4 or A100): `examples/03_smoke_run.ipynb` in the repository root. It
  builds the fixture (`python -m gda.fixture`), trains a smoke run and scores it.
* **The full study on a SLURM cluster:** `docs/RUNNING.md` (commands), `docs/WORKFLOW.md` (inputs, seeds, outputs),
  `docs/INCOMPLETE.md` (the + rating-only condition), `docs/SFT_ABLATION.md` (the 2+0 / 3+0 epoch ablation). The data
  folder is built from the UCSD Goodreads download by the notebooks in `data/`.

## Commands

```
gda plan     [--grid FILE]                                   list the study's runs
gda select   [--verify-legacy]                               build / verify review selections (CPU)
gda prefetch                                                 download the two pinned models
gda train    --arm complete4 --replicate 1 --stage sft|grpo|all [--profile smoke|pilot]
gda status   [--profile ...] [--arm A] [--replicate R]       committed adapters per run
gda progress [--profile ...] [--history N] [--project]       live progress; projected hours per run
gda clean    [--profile ...] [--yes] [--remove-test-runs]    delete checkpoints of finished stages
gda where    --arm A --replicate R [--profile ...]           print the run folder
gda bundle   --out FILE.tar                                  tar exactly the data files training reads
gda version                                                  code + study fingerprints (must match across sites)
gda sft-continue --arm full64 --replicate R --to-epoch 2|3   epoch ablation (--check: no GPU, status)
python -m gda.fixture --out DIR [--encode]                   synthetic project folder for smoke tests
```

All take `--study` (default `nested_reps10`), `--env colab|local|slurm|...` and `--set layer.key=value`.
Recipe or data overrides give the run a new folder name; execution and env overrides do not.

## Run folder

```
runs/<study>_<arm>_rep<NN>_<hash>[_SMOKE|_PILOT]/
  science.json  execution.json  runtime_segments.jsonl  run_contract.json  final_training_summary.json
  progress/{sft,grpo}.jsonl                                live progress (gda progress)
  sft/final_adapter/   grpo/final_adapter/                 committed adapters (_ADAPTER_COMPLETE.json: sha256)
  permanent_epoch_adapters/{sft,grpo}/epoch_*              milestone adapters
  sft_continue/epoch_{2,3}/final_adapter/                  epoch ablation (gda sft-continue)
```

`run_contract.json` is what the evaluation reads (model, rating mode, what the run saw).

## Tests

```bash
PYTHONPATH=src python -m pytest -q tests        # CPU only, about 10 s
```
