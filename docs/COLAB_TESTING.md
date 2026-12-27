# Testing the release on Colab (authors' checklist before making anything public)

Everything stays private while you test. Each step lists what "passed" looks like. If a step fails, note the cell and
the last lines of its output.

## 0. Access while the repositories are private

* **GitHub:** create a fine-grained token at github.com → Settings → Developer settings → Fine-grained tokens, with
  *Repository access: only `yushiouwillylin/espot`* and *Contents: read-only*. In Colab, add it as a secret named
  `GH_TOKEN` (key icon in the left bar) and allow notebook access. Open a notebook from GitHub in Colab with
  File → Open notebook → GitHub (tick "Include private repos").
* **Hugging Face:** create a token at huggingface.co/settings/tokens. **Write** for the upload notebook, **Read** is
  enough for the examples. Save it as a Colab secret named `HF_TOKEN` (key icon, Notebook access on): the
  notebooks use it automatically. Otherwise type it into Colab's login prompt; never paste it into a cell.

## 1. Stage the adapters and results (dry run, CPU runtime, ~30–60 min)

`release/stage_and_upload.ipynb` with `DRY_RUN = True` (the default). It reads Drive, uploads nothing.

Passed if:
* the inventory says `adapters ok: 200 of 200 expected` and lists no `MISSING` (rows marked `ok, copies differ` are
  fine: two valid copies of one run, the complete study's copy is kept; send me the list if there are any);
* the check says `OK, nothing private or textual found`;
* `skipped` lists nothing you expected to be there.

## 2. Tier 0 on the staged results, before uploading (same Colab session, CPU)

Open `examples/01_reproduce_paper.ipynb` and set, in its setup cell, `DATA_SOURCE = "local"` and
`RESULTS_DIR = "/content/espot_release/results"`. Run all.

Passed if every cell runs, and Table 2 (section §1) prints the paper's numbers: SFT Qwen energy distance
0.0368 (0.0004), SFT + ESPOT 0.0327 (0.0005), improvement +11.2. Figures go to `/content/espot_paper/paper/`.

## 3. Upload (private)

Back in `release/stage_and_upload.ipynb`: set `DRY_RUN = False`, run cell 1, then the last cell, and paste the write
token when asked. Passed if it prints two `uploaded ... (private)` lines. Both repositories then appear under
huggingface.co/Willy719, marked private.

## 4. Tier 0 from Hugging Face (new session, CPU)

`examples/01_reproduce_paper.ipynb` with the defaults (`DATA_SOURCE = "hub"`). With a Colab secret `HF_TOKEN` (Notebook access on) nothing else is needed; otherwise run `huggingface_hub.login()` first
(read token). Passed if it matches step 2. Then `examples/04_epoch_ablation.ipynb`: passed if it prints
`paper 1+0 and 1+2 reproduce Table 2` and writes the three `.tex` tables.

## 5. Tier 1: try the adapters (T4 GPU, ~10 min)

`examples/02_try_adapters.ipynb`, Run all, read token at the login cell. Passed if both adapters load, the summary
shows valid JSON for nearly all reviews of SFT and SFT + ESPOT, and the base model writes mostly `high` reviews
(about 96% in the paper).

## 6. Tier 2: smoke run (L4 or A100 GPU, ~30–45 min)

`examples/03_smoke_run.ipynb`, with the `GH_TOKEN` secret set. Run all (the two optional cells at the end can be
skipped). Passed if the training cell ends with `sft=done grpo=done`, the evaluation cell ends with
`smoke: finished`, and the last table has rows for `base`, `sft` and `rlda2`.

## 7. Make public

When you decide to release: on GitHub, Settings → General → Danger zone → Change visibility; on Hugging Face, each
repository's Settings → Make public. Once the paper has its arXiv number, add it to the BibTeX in `README.md`,
`CITATION.cff` and the two cards (cell 7 of the upload notebook).
