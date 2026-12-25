# evaluation: the `gda_eval` package (per-run evaluation)

Scores every training run on frozen panels of held-out books and writes the tables behind every table and figure of
the paper. **RLDA** in file and checkpoint names is the method's earlier name: checkpoint `rlda2` = SFT + ESPOT (1+2),
`sft` = SFT (1+0).

* Each run is scored once per panel and never re-scored when other runs are added.
* Group comparisons (budgets, genres, seeds) only read tables.
* The same code runs from a Colab notebook (`notebooks/03_eval_colab.ipynb`) or as SLURM jobs (`scripts/slurm/`).
* Settings live in one file: `configs/eval.yaml` (the paper's settings). `configs/eval_fixture.yaml` scores the smoke
  run on the synthetic fixture with the same settings (`examples/03_smoke_run.ipynb`).

```bash
pip install -e .            # on a GPU machine with the training environment (../training/requirements/train.txt)
python tests/run_tests.py   # CPU tests
```

Further reading:
* `docs/STUDY.md`: design, panels, metrics, uncertainty, and which file feeds which paper element.
* `docs/CLUSTER_SETUP.md`: running on a SLURM cluster next to the training (what to copy, jobs).
* `docs/SFT_CONTINUE_EVAL.md`: evaluating the epoch ablation (2+0, 3+0) exactly like 1+0 and 1+2.

---------------------------------------------------------------------------------------------------
## 1. What gets read

All paths are relative to the project root (`project_root` in `configs/eval.yaml`).

| What | Where | Used for |
|---|---|---|
| Stratified dataset (`data/` pipeline) | `data/goodreads/processed/incomplete_trace_fixed_panel/stratified/K64_visible25_train3000_test750/` | in-domain panel (test split), and the list of 3,000 **training** books excluded from every panel |
| 8 genre datasets | `.../young_adult/K64_visible25`; `.../{mystery_thriller_crime, history_biography, children, romance, fantasy_paranormal, comics_graphic}/K64_visible25_trainmax3000`; `.../poetry/K64_eval147` | genre panels: 200 books per genre from all splits (poetry: 147) |
| Book list of the earlier stratified evaluation | `eval_results/goodreads_tracecondition_SFT2_GRPO2_20261004_stratified_test_n200/full/selected_books.json` | the same 200 stratified test books as the paper draft |
| Models | `base_models/{Qwen__Qwen2.5-3B-Instruct, Qwen__Qwen3-Embedding-0.6B, BAAI__bge-m3, intfloat__e5-large-v2, nlptown__bert-base-multilingual-uncased-sentiment, SamLowe__roberta-base-go_emotions}` | policy base + evaluators (never downloaded unless `allow_model_download: true`) |
| Trained runs | `runs/nested_reps10_v1_*/` (`run_contract.json`, `sft/final_adapter`, `permanent_epoch_adapters/grpo/epoch_2p00`) | SFT and SFT+RLDA2 adapters; arm, budget and replicate come from `run_contract.json` |

**Panels.** `gda-eval panels build` turns the datasets into small frozen panels under
`eval_panels/rlda_v1/<panel>/` (books, rendered prompts, human reviews, hashes). Selection works as follows:

* Every panel excludes the stratified training books, matched by item_key, book_id and work_id.
* The selected books are re-checked against the training list, and the result is recorded in
  `panel.json → training_overlap`.
* The stratified panel imports the earlier 200 books. If that file is missing, it falls back to the
  same 200-book hash rule.
* Genre panels take the first 200 eligible books in a stable hash order.

After `panels freeze`, a panel also holds the human-side features.

**On the cluster** the panels arrive as `eval_panels_bundle.tar` (built on Colab, where all datasets are)
and are frozen there, so the human-side features come from the same environment as the generated side;
the code refuses panels frozen elsewhere. Models and runs are the training's own. See `docs/CLUSTER_SETUP.md`.

---------------------------------------------------------------------------------------------------
## 2. Run it on Colab

1. Put the repository on Drive (or clone it in the Colab session) and set `project_root` to the folder that holds
   `data/`, `runs/` and `base_models/`.
2. Open `notebooks/03_eval_colab.ipynb` on an A100 runtime and run the cells top to bottom with `SMOKE = True`: a
   3-book smoke test into `eval_results/rlda_replicates_v1/_smoke/`. Check the printed summary:
   * SFT `validity.support_valid_rate` should be about 0.95 or higher. A much lower rate means the evaluation prompt
     differs from the training prompt.
   * `<ckpt>/PPL_DONE.json` should say `"mode": "prefix_cache"`.
3. Set `SMOKE = False` and run again. `score-pending` scores the base model once per panel and then every finished
   run that is not scored yet. If the session dies, rerun the cell; finished stages and committed generation chunks
   are reused.
4. The last cell collects the tables, draws the figures and shows the main table.

## 3. Run it on a SLURM cluster (next to the training)

Full walkthrough: `docs/CLUSTER_SETUP.md`. In short:

```bash
# where the data is: notebooks/cluster_companion_colab.ipynb Part 1 -> eval_panels_bundle.tar
# copy eval_panels_bundle.tar to $GDA_PROJECT_ROOT/ on the cluster
cd espot/evaluation && source scripts/cluster/env.sh       # training site.env + training venv
bash scripts/cluster/unpack_panels.sh                      # untar + verify checksums
python -m gda_eval.cli prefetch                            # 4 evaluator models (login node)
python -m gda_eval.cli doctor && python tests/run_tests.py
bash scripts/slurm/sb.sh gpu scripts/slurm/eval_panels.sbatch   # freeze panels, score the base model
bash scripts/slurm/sb.sh gpu scripts/slurm/smoke.sbatch         # 3-book check of every GPU path
bash scripts/slurm/submit_pending.sh                       # finished runs; MAX_PARALLEL=2
bash scripts/slurm/sb.sh cpu scripts/slurm/collect.sbatch  # tables
bash scripts/cluster/pack_results.sh                       # ~/gda_eval_results_<date>.tar
```

---------------------------------------------------------------------------------------------------
## 4. What is computed per run

Both checkpoints of every run are scored on each panel that takes its budget:

* `sft`: SFT, 1 epoch.
* `rlda2`: SFT + 2 RLDA epochs.

The stratified panel takes all 50 runs; the genre panels take the 10 budget-64 runs.

* **Generation.**
  * 72 attempts per book (T = 1.0, top-p 0.95, JSON early stop), then small top-up rounds until each book
    has **64 support-valid reviews**.
  * The first 64 valid draws by sample index are scored, so every model is scored on exactly 64 reviews
    per book, matching the 64 human reviews.
  * Validity/format rates use the first 64 attempts.
* **Seeds.** hash(eval_seed, replicate, book, round).
  * SFT and SFT+RLDA of the same replicate share their draws. These common random numbers make the
    within-run difference less noisy.
  * Different replicates get independent draws.
* **Embeddings and classifiers.** Notebook 03's pooling and long-text rules apply.
  * Embeddings: Qwen3-Embedding-0.6B (main; the reward's embedder), plus BGE-M3 and E5 (held-out).
  * Classifiers: 5-star sentiment, GoEmotions.
  * Human reviews are re-encoded with the same code.
* **Human-review perplexity** given the human rating (notebook 03 definition). Each book prompt is
  encoded once and reused for its reviews (parity-checked against the full path).
* **Metrics per book:**
  * rating JS/W1, length W1, duplicate rate;
  * per encoder: energy distance (+ d_gh, d_gg, d_hh, precision, coverage) and RBF/IMQ MMD at h0 × {0.5, 1, 2};
  * a joint rating × text MMD (new);
  * sentiment W1/JS/TV + vector energy, emotion W1/vector energy;
  * validity rates and PPL.

  Conditional versions are computed per rating group.
* **Within-run comparison:** SFT+RLDA2 − SFT, paired over books with the notebook's book bootstrap.
  This is done three ways: marginal, per rating group with pairwise-matched counts, and the strict
  all-groups aggregate.

The parser, metric formulas, bandwidth rule and bootstrap are the notebook's own functions.
`tests/test_parity_notebook.py` executes the notebook's code and checks for identical outputs.

### Output layout

```
eval_results/rlda_replicates_v1/<panel>/<run_name>/
  run_info.json  DONE.json  timings.jsonl
  sft/ rlda2/ (base/)  generations.parquet      every attempt, parse status, `selected`
                       features/rows.parquet     the 64 scored reviews per book (texts)
                       features/<evaluator>.npy  aligned with rows.parquet (embeddings: float16)
                       human_nll.parquet         per human review NLL
                       book_metrics.parquet      one row per book, every metric
                       conditional.parquet       one row per (book, rating group)
  paired/  paired_marginal.csv  paired_conditional.csv  conditional_matched.parquet
eval_results/rlda_replicates_v1/_collected/        <- `gda-eval collect` + `gda-eval figures`
```

### Collected tables and figures

`collect` writes the run-level tables:
* `runs.csv`, `book_metrics.parquet`, `run_summary.csv`, `seed_summary.csv`;
* `paired_within_run.csv`, `paired_conditional.csv`, `seed_consistency.csv`;
* `rating_props.csv`, `human_baseline.csv`, `variance_components.csv`;
* `compute_summary.csv`, `panels_summary.csv`, `panels_overlap.csv`.

`figures` (default: stratified panel, case-study budget 64) writes:
* main table: `table_main_stratified_n64.{csv,tex}` (Base / SFT / SFT+RLDA, improvement, k/10, human split-half);
* other tables: validity, robustness, genre and variance tables, plus qualitative examples;
* figures: rating mixture, conditional deltas, book scatter, energy components, budget curves, seed
  consistency, reward vs. held-out embedders, variance shares, genre deltas.

`docs/STUDY.md` Section 9 maps each to the paper. Columns are named `<representation>.<metric>`, e.g.:
* `reward_qwen.energy_distance`, `heldout_bge_m3.energy_distance`, `rating.js`, `sentiment5.vector_energy`;
* `ppl.ppl_token_weighted`: the paper's perplexity row is the token-weighted one.

Lower is better for every distance and NLL.

---------------------------------------------------------------------------------------------------
## 5. Cost and safeguards

* **Run time.** Rough A100 time per checkpoint on a 200-book panel: ~4 min generation, ~1–2 min PPL,
  ~2 min features, ~1 min metrics, so one (panel, run) is ~20 min plus model loading.
  * Study size: 50 stratified + 80 genre (panel, run) pairs + 9 base rows. That is roughly 45–55 GPU-hours
    in total; actual seconds are recorded in `compute_summary.csv`.
  * Freezing all 9 panels takes ~20 min once.
* **Environment lock.** `eval_root/_env_lock.json` is written on first use. GPU stages refuse to run
  under different vllm/torch/transformers/peft versions unless `allow_env_change: true`.
* **Panel freeze environment.** `FROZEN.json` records the torch/transformers versions. The features stage
  refuses a panel frozen under other versions.
* **Panel and config check.** `run_info.json` stores the panel hash and a config fingerprint. Rescoring
  into the same folder with a different panel or config is refused. The `vllm` section is not part of
  the fingerprint, so memory settings can change.
* **Markers.** Every stage writes a marker with sha256 of its outputs; `DONE.json` closes a run.
* **Submission guard.** `submit_pending.sh` refuses while other gda-eval jobs are queued, so two jobs
  never write the same folder.

## 6. Tested here vs. on your GPU

**Tested in this bundle (CPU).**
* Notebook parity: parser, rating/energy/kernel/bandwidth, sentiment/emotion, bootstrap.
* An end-to-end synthetic study covering:
  * panel build: pooled splits, training-book exclusion by item_key and book_id, short pools, import;
  * freeze; generation with top-ups via a fake backend; features via a fake encoder; metrics and paired tables;
  * budget-based panel assignment, CLI, collect (including the variance decomposition), and every table and figure.

**Not executed here:** vLLM generation, the HF encoders and perplexity. The build environment has no
GPU or torch. Run the smoke test first: it exercises exactly those paths on 3 books.

Run the CPU tests: `PYTHONPATH=. python tests/run_tests.py`.
