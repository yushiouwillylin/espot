# How the study works: inputs, training, outputs

This document explains, without assuming any AI assistant, what goes in, what the code does,
and what comes out and where it is stored, including what the 50 runs look like on the cluster.
For the commands to run, see `docs/RUNNING.md`.

> **Incomplete-review package:** the examples below use the complete study (arms `complete<n>`).
> Everything here applies unchanged except what `docs/INCOMPLETE.md` lists: 64 records per book at
> every budget (n complete + 64 - n rating-only), a 64-rating GRPO target, 4000 SFT steps, and arm
> names `incomplete<n>`. Seeds, folders, outputs and monitoring work exactly as described here.

```
 INPUTS                          ONE RUN (one budget x one replicate)                 OUTPUTS
 ------                          ------------------------------------                 -------
 gda_panel_bundle.tar  ─┐        1. pick this run's seeds
   (3000 books x 64     │        2. pick k of the 64 reviews per book (nested)       runs/<run name>/
    human reviews,      ├──────► 3. SFT: imitate those k reviews (1 epoch)      ───► adapters (LoRA weights)
    their embeddings)   │        4. GRPO: generate, score vs those k reviews,         + records (what was run)
 2 public models ───────┤           update (2 epochs)                                 + logs (how it went)
 code + configs ────────┘        5. write records, adapters, logs
```

## 1. The design in one paragraph

A base model (Qwen2.5-3B-Instruct) learns to write Goodreads-style reviews, a rating group
(low/neutral/high) plus review text, whose distribution matches real readers of each book. Each
training book has a fixed panel of 64 real reviews. The question is how many of them the model
needs: each training run sees only k complete reviews per book (k = 64, 32, 16, 8 or 4; called
the "budget" or "arm"). To show the answer doesn't depend on luck, everything random is redrawn
10 times ("replicates"): 5 budgets x 10 replicates = 50 runs.

## 2. Inputs

### The data bundle (`gda_panel_bundle.tar`, about 0.6 GB)

It is produced once from the dataset folder that the data pipeline (`data/` in the repository)
builds from the UCSD Goodreads download, with `gda bundle`; every site then uses the identical file.
It contains review text and is therefore not part of the release. Setup unpacks it into the project directory (`GDA_PROJECT_ROOT`) and checks
every file against the checksum list inside it (`GDA_BUNDLE_SHA256SUMS`).

| File (under `data/goodreads/processed/...`) | What it holds | Used for |
|---|---|---|
| `.../K64_visible25_train3000_test750/dataset_manifest.json` | Index of the dataset: paths, counts, fingerprints | Finding and validating everything else |
| `.../prompts/*_train.jsonl` | One prompt per training book (title, authors, year, publisher, description) | SFT and GRPO prompts |
| `.../prompts/*_test.jsonl` | The 750 held-out test books | Only to check no test book is used in training |
| `.../trace_conditions/full_trace/manifest.json` | Describes the 64-review panel | Validation |
| `.../trace_conditions/full_trace/train_trace_visibility.parquet` | The 3000 x 64 = 192,000 panel reviews: book, review id, star rating | Choosing reviews; rating targets |
| `.../trace_conditions/full_trace/train_visible_reviews.parquet` | The text of those reviews | SFT targets |
| `.../embeddings/text_only__.../embeddings.float16.npy` + `manifest.json` | One 1024-number vector per human review, from Qwen3-Embedding-0.6B | The GRPO text reward |
| `nested_complete_review_selections/stratified/stratified_K64_train3000_seed20260926_v1.json` | The saved choice of 32/16/8/4 reviews per book for replicate 1 | Replicate 1's reviews |

### The two models (downloaded by setup from Hugging Face; public, no account needed)

| Model | Role | Size |
|---|---|---|
| `Qwen/Qwen2.5-3B-Instruct` at revision `aa8e7253...` | The model being trained (the "policy") | ~6.2 GB |
| `Qwen/Qwen3-Embedding-0.6B` at revision `97b0c614...` | Turns generated review text into vectors for the reward | ~1.2 GB |

Pinning the revisions means everyone downloads the same bytes. They are stored under
`$GDA_PROJECT_ROOT/base_models/`.

### The code and configs

| Config | Fixes | May change? |
|---|---|---|
| `configs/recipe/sft1_grpo2.yaml` | The training recipe: SFT 1 epoch at lr 1e-5, 48 rows per step; GRPO 2 epochs at lr 1e-6, 16 completions per book, 4 books per rollout; LoRA rank 8 on attention q/v; the reward weights | No |
| `configs/study/nested_reps10.yaml` | Budgets 64/32/16/8/4, 10 replicates, study name `nested_reps10_v1` (which fixes all seeds) | No |
| `configs/data/stratified_k64_legacy01.yaml` | Which dataset files to read | No |
| `configs/execution/auto.yaml` | How work is split on the GPU at hand (micro-batches). Never changes the math | Only through `GDA_SET` |
| `scripts/slurm/site.env` | Your paths, SLURM account, GPU type, W&B user | Yes: it's yours |

## 3. Seeds: what is random, and how it is controlled

Each replicate has 7 independent random "streams". Each stream's seed is computed from
`(study name, replicate number, stream name)` with a hash, so anyone with the same code gets the
same numbers. Nobody types seeds in.

| Stream | What it randomizes |
|---|---|
| `selection` | Which k of each book's 64 reviews the run sees |
| `lora_init` | The starting values of the trainable LoRA weights |
| `sft_data_order` | The order SFT sees its examples in |
| `sft_dropout` | Dropout during SFT |
| `grpo_book_order` | The order of books in GRPO |
| `grpo_rollout` | The sampling of each generated review during GRPO |
| `grpo_step_shuffle` | How each GRPO rollout is split across optimizer steps |

The actual values (`gda plan` lists all of them):

| Replicate | selection | lora_init | grpo_rollout | (4 more streams) |
|---|---|---|---|---|
| 1 | 20260926 (the saved selection) | 1951264612 | 1583617699 | ... |
| 2 | 426752561 | 767414795 | 1084514059 | ... |
| 3 | 959320147 | 143637966 | 2062417695 | ... |
| 10 | 2136822195 | 1607334747 | 432614240 | ... |

Two rules make the comparison between budgets clean:

- **Within a replicate, all 5 budgets share every seed.** They also share the review choice,
  which is nested: each book's 4 reviews are among its 8, which are among its 16, then 32, then
  all 64. So complete4 and complete32 in replicate 3 differ only in k.
- **Between replicates, every seed changes.** The spread across the 10 replicates is the
  "robustness to randomness" the paper reports.

`full64` uses all 64 reviews, so it has no selection seed; its other 6 seeds are the replicate's.

## 4. What one run does, step by step

Take `complete8`, replicate 2, as an example.

**Step 1: prepare** (a few minutes)
- Reads the bundle and checks it: 3000 training books, 750 test books, 64 reviews per book,
  the 512-token review cap, and the right embedding model.
- Builds or loads replicate 2's review selection (seed 426752561): 8 of the 64 reviews per book.
  It is saved once as `selections/stratified_K64_train3000/uniform_nested_seed426752561.json` and
  reused by all budgets of replicate 2.
- Builds the training data:
  - 3000 books x 8 reviews = 24,000 SFT examples (prompt -> `{"review_rating_group": ..., "review_text": ...}`);
  - per book, the rating mix of those 8 reviews (e.g. 6/8 high, 2/8 neutral), the GRPO rating target;
  - per book and rating group, the embeddings of those 8 reviews, the GRPO text target.
- Detects the GPU and chooses how to split each batch into micro-batches. This never changes the math.
- Writes the run's records (section 5).

**Step 2: SFT, supervised fine-tuning** (1 epoch)
- The model learns to reproduce the chosen reviews. Only the answer tokens are trained; the
  prompt tokens are masked out.
- 48 examples per optimizer step, so 24,000 / 48 = 500 steps for complete8.
- Saves an adapter at half an epoch and at the end.

| Budget | SFT examples | SFT steps | Adapters saved at steps |
|---|---|---|---|
| full64 | 192,000 | 4000 | 2000, 4000 |
| complete32 | 96,000 | 2000 | 1000, 2000 |
| complete16 | 48,000 | 1000 | 500, 1000 |
| complete8 | 24,000 | 500 | 250, 500 |
| complete4 | 12,000 | 250 | 125, 250 |

**Step 3: GRPO, reinforcement learning** (2 epochs, 6000 steps for every budget)
- Starts from this run's SFT adapter.
- In each "rollout", the model generates 16 reviews for each of 4 books (64 generations).
- Each generated review gets a reward:
  - **Validity:** a review that isn't valid JSON in the right format, or is over 512 tokens, gets -10.
  - **Rating term (weight 0.2):** rewards a review whose rating group is under-represented among
    the book's 16 generations, compared with the book's human rating mix (from the k chosen reviews).
  - **Text term (weight 0.8):** rewards a review that is far from the book's other generations with
    the same rating (diversity) and close to the same-rating human reviews (realism), in embedding space.
  - Both terms are standardized within each book, plus 0.01 for valid output. So the average
    reward is always about 0.01, and the useful signal is in the differences between a book's 16 reviews.
- The model is updated to make higher-reward reviews more likely: 4 optimizer steps per rollout,
  750 rollouts per epoch (3000 books / 4), so 3000 steps per epoch and 6000 in total.
- Saves adapters at 0.5, 1.0, 1.5 and 2.0 epochs (steps 1500, 3000, 4500, 6000).
- Every rollout also logs alignment diagnostics against the full 64-review panel (section 6).
  These never affect training.

**Step 4: finish**
- Writes the final summary.
- Deletes the rolling checkpoints, which were only needed to resume. Adapters and records stay.

**If the job hits the cluster's time limit**
- About 15 minutes before the limit, the job stops, submits a copy of itself, and the copy
  continues from the last checkpoint (saved every ~100 steps).
- Finished stages are skipped, so the copy picks up exactly where training was.

## 5. Outputs: what is stored where

### The project directory on the cluster (`GDA_PROJECT_ROOT`)

```
GDA_PROJECT_ROOT/
├── data/goodreads/processed/...          the unpacked bundle (inputs, read-only)
├── GDA_BUNDLE_SHA256SUMS                 checksums of the inputs
├── base_models/                          the two pinned models (~7.5 GB)
├── selections/stratified_K64_train3000/  replicate 2-10 review choices, one file per replicate
│   ├── uniform_nested_seed426752561.json      (replicate 2)
│   └── ...                                    (replicate 1 uses the saved file inside data/)
├── runs/                                 ONE FOLDER PER TRAINING RUN (the results)
├── logs/
│   ├── ledger.tsv                        one line per job event: submitted/started/resubmitted/failed/finished
│   └── gda-real-complete8-r2_<jobid>.out the printed output of each job
└── wandb/                                W&B files waiting to upload (only if compute nodes are offline)
```

### One run folder

Name: `<study>_<budget>_rep<NN>_<8-character code>`, for example
`nested_reps10_v1_complete8_rep02_550c62fe`. The 8-character code is a hash of the study, recipe,
data, budget, replicate and seeds. Different code means a different experiment, so a changed
recipe can never write into an old run's folder. Test runs end in `_SMOKE` or `_PILOT`.

```
nested_reps10_v1_complete8_rep02_550c62fe/
├── science.json               WHAT was run: budget, replicate, all 7 seeds, full recipe, data config
├── execution.json             HOW it was run: GPU, micro-batch split, memory settings
├── runtime_segments.jsonl     one line per job that worked on this run: date, GPU, library versions,
│                              code fingerprint (several lines = it was resubmitted)
├── run_contract.json          what the evaluation reads: model, rating mode, which
│                              reviews were visible, selection seed and fingerprint, dataset fingerprints
├── final_training_summary.json  short summary + paths of the final adapters
├── tokenizer/                 the tokenizer, once per run (identical to the base model's; ~11 MB)
├── sft/final_adapter/         the trained LoRA after SFT (adapter_config.json + ~7 MB weights)
├── grpo/final_adapter/        the trained LoRA after GRPO: the main result (same two files)
├── grpo/reward_summary.jsonl  one line per rollout: valid fraction, rating mix, alignment diagnostics
├── permanent_epoch_adapters/
│   ├── sft/epoch_0p50/  sft/epoch_1p00/                          (LoRA weights only, ~7 MB each)
│   └── grpo/epoch_0p50/ grpo/epoch_1p00/ grpo/epoch_1p50/ grpo/epoch_2p00/
├── logs_sft.csv  logs_grpo.csv    every logged training step: loss, learning rate, reward, length ...
└── progress/                  live progress while training: sft.jsonl, grpo.jsonl (+ *_latest.json)
```

Every adapter folder carries a `_ADAPTER_COMPLETE.json` marker with checksums. An adapter folder
without the marker was interrupted while saving; the training code treats it as missing.

Adapters hold only LoRA weights (1.84 M parameters, ~7 MB). The tokenizer never changes in
training, so it is stored once per run in `tokenizer/`; evaluation loads the base model's tokenizer
anyway. A finished run folder is about 75 MB: 8 adapters, one tokenizer, logs.

## 6. What the 50 runs look like on the cluster

After replicates 1 and 2, `runs/` contains:

```
runs/
├── nested_reps10_v1_full64_rep01_88d79182/
├── nested_reps10_v1_complete32_rep01_6d1fdfcd/
├── nested_reps10_v1_complete16_rep01_fb6cdb99/
├── nested_reps10_v1_complete8_rep01_e5d5d5f3/
├── nested_reps10_v1_complete4_rep01_e2aca737/
├── nested_reps10_v1_full64_rep02_d563c6dc/
├── nested_reps10_v1_complete32_rep02_101c3338/
├── nested_reps10_v1_complete16_rep02_33282eb1/
├── nested_reps10_v1_complete8_rep02_550c62fe/
└── nested_reps10_v1_complete4_rep02_3c715560/
```

Every folder has the same layout (section 5). What differs:

| Compared | What is the same | What differs |
|---|---|---|
| Two budgets, same replicate (complete8_rep02 vs complete4_rep02) | All 7 seeds; the reviews (complete4's are a subset of complete8's) | k: how many reviews per book, hence SFT size and the GRPO targets |
| Same budget, two replicates (complete8_rep01 vs complete8_rep02) | Recipe, books, model | All 7 seeds: which 8 reviews, initialization, data order, generation sampling |
| Same run at two sites | Folder name, seeds, reviews, recipe (same `gda version`) | GPU and floating-point noise; recorded in `execution.json` and `runtime_segments.jsonl` |

The full study is 50 such folders. Each replicate's 5 runs are submitted together with
`submit.sh study <replicate>`; `gda plan` lists them all and `gda status` shows which are finished.

## 7. Watching training

| Where | What you see |
|---|---|
| `gda progress` | One line per run: stage, step/total, time left, latest loss/reward, "STALE?" if a running job stopped reporting |
| `logs/ledger.tsv` | Every job event, with job ids and GPU |
| W&B (your own private project) | Live curves. Each run is two W&B runs (`...-sft`, `...-grpo`) in one group, tagged with budget, `repNN`, stage and GPU. Filter tags `real`+`grpo`, group by `science.complete_k`: 5 curves (one per budget), each with a band across replicates |

The useful W&B curves for GRPO:
- `align/rating_tv_vs_panel64`: distance between the generated rating mix and the full 64-review
  panel's mix (0 = identical).
- `align/text_dist_to_panel64_humans`: how close generated text is to the human reviews (lower = closer).
- `align/text_dist_to_peers`: diversity among a book's generations; a steady drop means collapse.
- `align/valid_fraction`, `align/rating_term_active_fraction`, `train/completions/mean_length`.

`train/reward` stays near 0.01 by design (section 4). For SFT, watch `train/loss`.

All of these are measured on training books. The paper's numbers come from the evaluation
(`evaluation/`) on held-out test books.

## 8. After training: evaluation

1. Copy finished run folders without `checkpoint-*` folders (`docs/RUNNING.md`, "Packing results")
   to where the evaluation runs (the same cluster works: `evaluation/docs/CLUSTER_SETUP.md`).
2. The evaluation package (`evaluation/`) loads each run's `sft/final_adapter` and
   `grpo/final_adapter`, generates 64 reviews for each of the 200 held-out books of each panel and
   compares their distribution with the books' human reviews, using `run_contract.json` to know
   exactly what each run saw.
3. The paper's tables and figures are built from the collected tables
   (`examples/01_reproduce_paper.ipynb`): budgets are compared within each replicate (paired) and
   the spread across the 10 replicates is reported.
