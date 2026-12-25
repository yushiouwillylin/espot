# Study design and evaluation protocol (RLDA replicate study)

This file is the scientific reference for the evaluation: what is compared, on which books, with
which metrics, and how the paper's tables and figures come out of the stored outputs.
Commands: `README.md` and `docs/CLUSTER_SETUP.md`.

---------------------------------------------------------------------------------------------------
## 1. Question

Does RLDA (GRPO with a distributional reward computed in the Qwen3-Embedding-0.6B space) move a
review generator's per-book distribution of (rating, review text) closer to the human distribution
than supervised fine-tuning alone? Is the improvement consistent across training seeds and across
training budgets, and does it hold on held-out books, on held-out genres and in embedding spaces
the reward never used?

## 2. What is trained (inputs to this evaluation, not produced here)

| | |
|---|---|
| Policy | Qwen2.5-3B-Instruct (revision `aa8e7253…`) + LoRA |
| Recipe | SFT 1 epoch, then RLDA (GRPO) 2 epochs, from the SFT adapter |
| Study | `nested_reps10_v1`: 10 replicates × 5 budgets = 50 runs |
| Budget | complete human reviews per training book: 64, 32, 16, 8, 4 (parsed from the arm name, e.g. `complete64` → 64) |
| Training books | the 3,000 books of the stratified dataset's **train** split |
| Rating target | `grouped_3`: low (1–2★), neutral (3★), high (4–5★) |

Each run provides two checkpoints, and this evaluation compares only these two within a run:

* `sft` = SFT, 1 epoch (`sft/final_adapter`)
* `rlda2` = SFT + 2 RLDA epochs (`permanent_epoch_adapters/grpo/epoch_2p00`)

The untuned base model is scored once per panel as a reference row.

## 3. Evaluation panels (which books)

A panel is a fixed set of books, each with exactly 64 human reviews. It is built once, hashed and frozen,
and every run is scored on the same books.

| Panel | Source | Books | Scored runs |
|---|---|---|---|
| `stratified` (in-domain) | stratified dataset, **test** split; the same 200 books as the earlier notebook-03 evaluation (imported `selected_books.json`; fallback: 200 by hash rule) | 200 | all 50 runs |
| 8 genre panels: young_adult, mystery_thriller_crime, history_biography, children, romance, fantasy_paranormal, comics_graphic, poetry | the genre's dataset, **all** prompt splits pooled, first 200 in a stable hash order (`prepared_subset_v1`, seed 123) | 200 (poetry: all 147) | the 10 budget-64 runs |

**Exclusion rule (every panel):** no panel book may be one of the 3,000 stratified training books.
Books are matched on `item_key`, `book_id` and `work_id` (so another edition of a training book is
also excluded). `panels build` re-checks the selected books against the training list and records the
result in `panel.json → training_overlap` (`selected_books_overlapping: 0`).

The genre datasets' own train/test labels do not matter: no model in this study was trained on
them. `panels build` checks that the pooled splits use the same prompt template (same section headers)
and records which split each book came from (`books.parquet → pool_split`, `panel.json → selected_by_split`).
Genre panels may share books with the stratified test panel and with each other (a book can
carry several genres); `panels_overlap.csv` reports the counts.

**Why the same books for every run.** All 50 runs see identical books, prompts and human reviews,
so differences between runs (seeds, budgets) are not confounded by which books were drawn. The
book-to-book variation is still part of the uncertainty: the paired book bootstrap (per run) and the
variance decomposition (across runs) treat books as a sample from a population (Section 7).

## 4. Generation protocol

* Prompt: the training chat template, rendered by the policy tokenizer; the rendered prompt is checked
  against the frozen panel before generating.
* Sampling: temperature 1.0, top-p 0.95, `max_new_tokens` 768, JSON early stop.
* **Fixed number of valid samples.** Round 0 draws 72 attempts per book. Top-up rounds of
  `max(8, 2 × shortfall)` follow, up to 6 rounds, until every book has 64 support-valid reviews. The
  first 64 valid draws by sample index are scored, so every model is compared at n = 64 generated vs
  64 human reviews per book, and finite-sample bias is the same for every model.
* Validity rates (strict JSON, format recovered, truncated, over-length, invalid) use the first 64
  attempts. They are reported separately (`table_validity_*`), because scoring is conditional on validity.
* **Seeds (common random numbers).** seed = hash(eval_seed 123, replicate, book, round). `sft` and
  `rlda2` of the same replicate use identical seeds, which reduces the noise of the within-run difference.
  Different replicates get independent draws. Run names never enter the seed.

## 5. Representations

| Key | Model | Role |
|---|---|---|
| `reward_qwen` | Qwen3-Embedding-0.6B (last-token pooling, 1024-d) | **main embedder**; it is the reward's space (in-objective) |
| `heldout_bge_m3` | BAAI/bge-m3 (CLS) | held-out embedder: RLDA never optimised it |
| `heldout_e5` | intfloat/e5-large-v2 (mean, "query: ", 512-token chunks) | held-out embedder |
| `sentiment5` | nlptown 5-star sentiment classifier | interpretable attribute |
| `emotions` | SamLowe go_emotions (28 labels) | interpretable attribute |

Human reviews are re-encoded with exactly the same code and settings as generated reviews.
`qwen_consistency_vs_01.json` documents how far notebook 01's stored vectors were from this
re-encoding; it is a record, not an input.

## 6. Metrics (per book, then mean over books)

Column names are `<representation>.<metric>`. **Lower is better** for every distance and NLL.

| Column | Definition |
|---|---|
| `<enc>.energy_distance` | 2·d(g,h) − d(g,g) − d(h,h): mean Euclidean distances; within-sample means exclude the diagonal |
| `<enc>.d_gh`, `.d_gg`, `.d_hh` | the three terms. d(h,h) is the same for every model, so Δenergy = 2·Δd_gh − Δd_gg (`fig_energy_components`) |
| `<enc>.precision_distance`, `.coverage_distance` | mean nearest-human distance of generated texts / nearest-generated distance of human texts |
| `<enc>.diversity_gap` | abs(d_gg − d_hh) |
| `<enc>.{rbf,imq}_h{0p5,1,2}` | unbiased MMD² with bandwidth h0 × {0.5, 1, 2}; h0 = median positive within-book human distance on the panel (human texts only, frozen) |
| `<enc>.joint_{rbf,imq}_h1` | unbiased MMD² with k((r,x),(r′,x′)) = 1[r = r′]·k(x,x′): rating mixture and rating-conditional text in one number (new; not in notebook 03) |
| `rating.js`, `rating.w1` | JS divergence / W1 between generated and human rating-group distributions |
| `length.w1` | W1 between review lengths in words |
| `surface.duplicate_rate` | share of generated reviews that duplicate another after normalisation |
| `sentiment5.{hard,soft}_{w1,js,tv}`, `.vector_energy` | star-label distances (hard argmax / soft probabilities); energy between probability vectors |
| `emotions.joint_w1`, `.vector_energy`, `…_mean` | emotion-score distances (vector energy between 28-d score vectors) |
| `ppl.ppl_token_weighted` | human-review perplexity under the model, given the prompt and the human rating; exp of total NLL / total tokens over the panel (**the paper's perplexity**) |
| `ppl.ppl_equal_book_review` | exp of the mean per-review mean NLL (each review and book weighted equally) |
| `validity.*` | see Section 4 |

**Conditional metrics** (`conditional.parquet`, `paired_conditional.csv`) compute the text metrics
within each rating group. Both models are subsampled to the same count per (book, group), which needs
at least 2 human and 4 generated reviews. Scopes:

* `conditional`: per rating group.
* `conditional_all_targets`: only books where all three groups are evaluable.

The formulas, parser, bandwidth rule and bootstrap are notebook 03's own functions, and
`tests/test_parity_notebook.py` executes the notebook to check identical outputs.

## 7. Comparisons and uncertainty

1. **Within a run** (`paired/paired_marginal.csv`, collected as `paired_within_run.csv`):
   Δ = rlda2 − sft per book, averaged over books. Each row gives:
   * a paired book bootstrap CI (10,000 resamples) and a t interval;
   * the number and share of books where RLDA is lower.

   These intervals describe book-sampling uncertainty **for the two trained checkpoints of that
   run**. They say nothing about training-seed variation.
2. **Across replicates** (`seed_consistency.csv`). There are no formal significance tests across
   10 seeds. The report shows:
   * mean and SD of Δ over replicates, with min and max;
   * the number of replicates where RLDA is better (`n_improved`);
   * the number of replicates whose book CI excludes zero (`n_ci_below_zero`);
   * the relative improvement in % (mean ± SD).
3. **Where the uncertainty comes from** (`variance_components.csv`, `table_variance_<panel>`, `fig_variance_<panel>`).
   * Model: for each panel, budget and metric, the books × seeds matrix (of a checkpoint's values, or
     of Δ) is decomposed with a two-way random-effects ANOVA, x[b,s] = μ + book_b + seed_s + e_bs.
   * Variance components: σ²_seed (training seed), σ²_book, and σ²_e (seed × book interaction plus
     generation noise, which cannot be separated with one generation per run).
   * SE of the reported mean: √(σ²_book/B + σ²_seed/S + σ²_e/(BS)), with each component's share.
   * `projected_se_S{s}_B{b}`: the SE that S seeds and B books would give. This answers "more seeds
     or more books?" for future studies.
   * `seed_sd_over_within_run_se` compares the SD of run means across seeds with the within-run book
     SE. A ratio well above 1 means seed variation dominates the run-to-run spread.

**Relative change** = (RLDA − SFT)/SFT, computed per replicate and then averaged. **Improvement %** is
the negative of the relative change. Main-table entries are mean ± SD over replicates; SDs use n − 1.

## 8. Reference points

* **Base model:** the untuned policy, one row per panel.
* **Human split-half** (`human_baseline.csv`, last column of the main table): each book's 64 human
  reviews are split into two fixed halves of 32 and the same metrics are computed between them.
  * For energy and MMD (unbiased within-sample terms) the expected value is about 0. The spread shows
    the noise level of a perfect model.
  * Plug-in metrics (rating JS/W1, length W1) are biased upward at n = 32, so their "floor" is
    conservative (higher than the true value at n = 64).
  * There is no human row for perplexity.

## 9. From outputs to the paper

All in `eval_root/_collected/`. Tables and figures for the case study use budget 64 (`*_n64`).

| Paper element | Table | Figure |
|---|---|---|
| Evaluation data (books, exclusions, rating mix, lengths) | `panels_summary.csv`, `panels_overlap.csv` | — |
| Main results: Base / SFT / SFT+RLDA, improvement, k/10 improved, human floor | `table_main_stratified_n64.{csv,tex}` | — |
| Rating mixture | `rating_props.csv` | `fig_rating_mixture_stratified_n64` |
| Rating-conditional text | `paired_conditional.csv` (scope `conditional`) | `fig_conditional_deltas_stratified_n64` |
| Per-book view, % of books improved | `book_metrics.parquet`, `paired_within_run.csv` | `fig_book_scatter_stratified_n64_rep<k>` (first replicate; `--seed` picks another) |
| Closer to humans vs. more diverse | `energy_components_stratified_n64.csv` | `fig_energy_components_stratified_n64` |
| Budget curves | `run_summary.csv`, `seed_summary.csv` | `fig_budget_curves_stratified` |
| Consistency across seeds, every budget | `seed_consistency.csv` | `fig_seed_consistency_stratified` |
| Held-out embedders (reward hacking check) | `reward_vs_heldout_stratified.csv`, `reward_vs_heldout_stats_stratified.csv` | `fig_reward_vs_heldout_stratified` |
| Robustness to embedder / kernel / bandwidth | `table_robustness_stratified_n64.{csv,tex}` | — |
| Genre generalisation | `table_genres_n64.csv` | `fig_genre_deltas_n64` |
| Variance decomposition, design | `variance_components.csv`, `table_variance_stratified.csv` | `fig_variance_stratified` |
| Validity and output quality (appendix) | `table_validity_stratified_n64.{csv,tex}` | — |
| Qualitative examples (appendix) | `examples_stratified_n64.csv` (first valid reviews, not cherry-picked) | — |
| Compute | `compute_summary.csv`, `runs.csv` (`seconds_*`) | — |

Other budgets: `gda-eval figures --budget 16` writes the same case-study files tagged `n16`.

## 10. Analyses added beyond the draft, and why

* **Human split-half reference.** A scale for "how close is close": what a perfect model would score
  with the same estimator.
* **Variance decomposition and design projection.** Separates training-seed from book-sampling
  uncertainty and shows what more seeds or books would buy.
* **Energy components.** Shows whether RLDA lowers the energy by moving outputs towards human
  reviews (d_gh ↓) or by spreading them out (d_gg ↑). A d_gg drop is a sign of mode collapse.
* **Reward vs. held-out embedders.** Improvement in the optimised space that does not carry over to
  BGE-M3/E5 would indicate reward hacking. One dot per (budget, replicate).
* **Robustness table.** The effect under every encoder × {energy, RBF/IMQ MMD at three bandwidths,
  joint MMD}. It guards against a result that depends on one metric choice.
* **Joint rating × text MMD.** One number that penalises the right text paired with the wrong rating.
* **Validity / top-up cost table.** Makes the conditioning on valid outputs visible.
* **Panel data table and overlap.** Documents exactly which books were used and that none were trained on.
* **Compute cost.** Wall-clock per stage and per run (`timings.jsonl` in every run folder).

## 11. Limitations to state in the paper

* `reward_qwen` is the space the reward optimises. Gains there are partly by construction; the
  held-out embedders and classifiers are the stronger evidence.
* With one generation per (run, book), the seed × book interaction cannot be separated from generation noise.
* Metrics are computed on valid outputs only; validity is reported separately.
* Poetry has 147 books; other genre panels have 200. Genre panels can share books with each other
  and with the stratified test panel, but never with the training books.
* The human split-half uses 32 vs 32 reviews, while model comparisons use 64 vs 64 (see Section 8).
* Ten seeds support consistency statements (k/10, mean ± SD), not formal tests across seeds.
