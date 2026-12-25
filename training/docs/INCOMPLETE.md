# The incomplete-review study (+ rating-only records)

Read this first; `docs/WORKFLOW.md` covers the machinery shared with the complete study
(inputs, seeds, outputs, monitoring), and `docs/RUNNING.md` the commands.

## 1. The question

The complete study trained each run on n complete reviews per book (rating + text), n = 64, 32,
16, 8, 4. In practice many readers leave a star rating without writing a review. This study asks
what those ratings add: at budget n, each book trains on the **same n complete reviews** as the
complete run, **plus its other 64 − n reviews as rating-only records** (the rating, no text).

| Budget n | Complete study saw | Incomplete study sees | Ratings in the GRPO target | Texts in the GRPO target |
|---|---|---|---|---|
| 64 | 64 complete | 64 complete (no rating-only records exist) | 64 | 64 |
| 32 | 32 | 32 complete + 32 rating-only | 64 | 32 |
| 16 | 16 | 16 + 48 | 64 | 16 |
| 8 | 8 | 8 + 56 | 64 | 8 |
| 4 | 4 | 4 + 60 | 64 | 4 |

At n = 64 the incomplete and complete conditions are the same run (`full64`); it is included so
this study spans all five budgets on one cluster.

**Study:** 5 budgets × 10 replicates = 50 runs (`full64`, `incomplete32/16/8/4`, replicates 1–10).

## 2. Prompts and targets

The prompt is identical for SFT, GRPO and evaluation, and identical to the complete study:

```
<|im_start|>system
Write one realistic Goodreads-style user review. Return exactly one valid JSON object with fields
in this order: review_rating_group and review_text. The rating group must be low, neutral, or high,
where low means 1–2 stars, neutral means 3 stars, and high means 4–5 stars. Return no Markdown or
extra text.<|im_end|>
<|im_start|>user
### Book Information
Title: ... / Author(s): ... / Publication year: ... / Publisher: ... / Description: ...

### Task
Generate one realistic Goodreads reader response for this book. Return only:
{"review_rating_group": "<low, neutral, or high>", "review_text": "<nonempty review prose>"}<|im_end|>
<|im_start|>assistant
```

**SFT targets** (the loss covers only these tokens; the prompt is masked):

| Record | Target after the prompt | Ends with `<|im_end|>`? |
|---|---|---|
| Complete (n per book) | `{"review_rating_group": "high", "review_text": "Glad I finally read ..."}` | yes |
| Rating-only (64 − n per book) | `{"review_rating_group": "low", "review_text": "` (~13 tokens) | **no**: stops at the opening quote |

Rating-only records teach the rating mix of all 64 readers without inventing text, and never
teach the model to stop before writing a review.

**GRPO (RLDA):** same prompt; the model writes the full JSON, 16 times per book. Reward:
- rating term (weight 0.2): the 16 generated ratings versus **all 64 human ratings**;
- text term (weight 0.8): each generated review versus the **n human texts** with the same rating
  group (diversity among the book's generations, closeness to the humans), in Qwen3-Embedding space;
- +0.01 for valid JSON, −10 for invalid or >512-token reviews; standardized within each book.

The reward code is unchanged from the complete study; only its targets differ.

**Rating groups without a human text.** If a book's 64 ratings include, say, "low" but none of its
n texts is low, a generated "low" review gets only the rating term. This is the notebook's
behaviour and is kept. Its size grows as n shrinks (0.3% of rating mass at n = 32 in the notebook
audit); W&B logs the share of generations that had a text reference per rollout
(`align/text_available_fraction`).

## 3. Recipe and pairing

- **Recipe:** unchanged (`recipe/sft1_grpo2`: SFT 1 epoch lr 1e-5, 48 rows/step; GRPO 2 epochs
  lr 1e-6, 16 generations/book, 4 books/rollout; LoRA r8 on attention q/v).
- **SFT size:** 64 records per book at every budget = 192,000 examples = **4000 SFT steps** per run
  (complete study: 250–4000). Each complete review is still seen once; rating-only examples are
  short. Equal epochs are not equal compute.
- **GRPO:** 6000 steps, as in the complete study.
- **Seeds are paired with the complete study.** The study file uses the complete study's name,
  `nested_reps10_v1`, so incomplete replicate r reuses complete replicate r's 7 seeds and nested
  review selection (replicate 1: the saved seed-20260926 file). `complete8` rep 3 and
  `incomplete8` rep 3 see the same 8 reviews and start from the same LoRA weights.
- **Run folders:** `runs/nested_reps10_v1_incomplete8_rep03_<hash>/` (same layout as the complete
  study). `full64` folders have the same names as the complete study's, because they are the same run.

## 4. Compute and the optional speed setting

From the notebook's A100-80 timings: SFT about 2.2 h and GRPO about 7–8.5 h per run, so
9–11 A100-hours per run, roughly 500 for the 50 runs. The pilot projects it for your GPU
(`gda progress --profile pilot --project`).

`GDA_SPEED=fast` in `site.env` is **opt-in** and changes no math, only how each logical batch is
split on the GPU:

| GPU (memory) | standard (default) | fast |
|---|---|---|
| H200 (141 GB) | SFT 48 rows/pass; GRPO 16/pass with activation recomputation; vLLM 42 GiB | GRPO 8/pass **without** recomputation (about a quarter less compute in each update); vLLM 20 GiB |
| H100 / A100-80 | 48 / 16 | same |
| L40, L40S, A6000 (48 GB) | SFT 16, GRPO 8 | GRPO 16 per pass (half the update passes) |

Expect a modest gain (roughly 5–15% per run); most of a GRPO step is generation, which the GPU's
memory bandwidth decides (an H200 is about twice an A100 there on its own). Before each stage a
**memory preflight** runs one forward+backward pass at the worst-case batch shape, so a split that
does not fit fails in the first minute with the exact setting to lower, not hours into a run.
Choose `standard` or `fast` at the pilot and keep it for the whole study.

**GPU types:** every budget of a replicate runs on one GPU type (the comparison between budgets
is within a replicate). Different replicates may use different types, e.g. replicates 1–5 on
H200 and 6–10 on L40; `submit.sh` refuses to split one replicate across types.
