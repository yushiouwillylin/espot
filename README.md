# ESPOT: Aligning LLMs with Human Response Distributions via Energy Score Post-Training

Code, adapters and results for the Goodreads experiments of *Aligning LLMs with Human Response Distributions via Energy Score Post-Training* (Yu-Shiou Willy Lin, Kaizheng Wang,
Yaqi Duan, Garud Iyengar; Columbia University and New York University). ESPOT fine-tunes a language model so
that the **distribution** of its responses to a prompt matches the distribution of human responses, using an energy-score
reward inside GRPO. Here, Qwen2.5-3B-Instruct learns to write book reviews (a rating group and a review text) whose
distribution matches each book's human reviews on Goodreads.

| | Where |
|---|---|
| Code (this repository) | `training/` (SFT, then ESPOT via GRPO), `evaluation/` (per-run evaluation), `examples/`, `data/` |
| LoRA adapters (200: every model behind a table or figure) | Hugging Face: [`Willy719/espot-goodreads-qwen2.5-3b-lora`](https://huggingface.co/Willy719/espot-goodreads-qwen2.5-3b-lora) |
| Evaluation results (every table and figure, no review text) | Hugging Face: [`Willy719/espot-goodreads-results`](https://huggingface.co/datasets/Willy719/espot-goodreads-results) |

## Four ways in, from no setup to the full study

| Tier | Notebook | Needs | What it does |
|---|---|---|---|
| **0. Reproduce the paper** | `examples/01_reproduce_paper.ipynb` | CPU (free Colab) | rebuilds every table and figure from the released results; `examples/04_epoch_ablation.ipynb` adds the epoch-ablation tables |
| **1. Try the models** | `examples/02_try_adapters.ipynb` | 1 GPU (a free Colab T4 works) | loads released adapters, samples reviews for any book with the paper's prompt and sampling settings |
| **2. Smoke run** | `examples/03_smoke_run.ipynb` | Colab L4 or A100 (bf16, ≥ 22 GB) | trains and evaluates end to end on a small synthetic dataset with the real code paths (~30–45 min) |
| **3. Full study** | `training/docs/RUNNING.md`, `evaluation/docs/CLUSTER_SETUP.md` | a SLURM cluster with 48 GB-class GPUs | the paper's runs: 9–20 GPU-hours per run, about 1,240 GPU-hours in all |

Tiers 0–2 run from Colab without any Goodreads data. Tier 3 needs the dataset, rebuilt from the UCSD download with the
notebooks in `data/` (the reviews cannot be redistributed).

## The experiments

* **Data.** A proportional stratified sample of 3,000 training and 750 test books across eight genres, with a fixed
  panel of 64 English reviews per book. The prompt holds only book metadata; the model answers with JSON
  `{"review_rating_group": "low|neutral|high", "review_text": "..."}`.
* **Training.** LoRA (r 8, q/v) on Qwen2.5-3B-Instruct: 1 epoch of SFT, then 2 epochs of ESPOT (GRPO, 16 responses
  per prompt). The reward combines an energy score for the rating distribution (weight 0.2) and for the
  rating-conditional distribution of Qwen3-Embedding review embeddings (weight 0.8).
* **Studies.** Review budgets n = 4, 8, 16, 32, 64 complete reviews per training book, each with 10 replicates;
  a second condition adds the ratings (without text) of the other 64 − n reviews; an epoch ablation continues SFT for
  one and two more epochs (2+0, 3+0) to compare with SFT + ESPOT (1+2) at the same number of epochs.
* **Evaluation.** 64 sampled reviews per book for 200 held-out books (plus 8 genre panels), compared with the books'
  64 human reviews: energy distances under Qwen3-Embedding (the reward's encoder), BGE-M3 and E5 (held out), rating
  JS / W₁, length W₁, sentiment and emotion distances, and perplexity of the human reviews.

## Repository layout

```
training/      gda: data loading, review selection, SFT, ESPOT (GRPO + energy-score reward), SLURM scripts, tests
evaluation/    gda_eval: panels, generation (vLLM), encoders, metrics, collection, figures, SLURM scripts, tests
examples/      the tier 0-2 notebooks and the epoch-ablation tables
data/          the dataset-building notebooks and how to check a rebuild against the released IDs
release/       how the adapters and results were staged and uploaded (for the authors)
docs/          testing checklist (COLAB_TESTING.md), provenance of the paper's runs (PROVENANCE.md)
tests/         checks that tie the packages, configs and notebooks together (CPU)
```

## Tests (CPU, about a minute)

```bash
pip install numpy pandas pyyaml scipy pytest
PYTHONPATH=training/src python -m pytest -q training/tests
(cd evaluation && python tests/run_tests.py)
PYTHONPATH=training/src:evaluation python -m pytest -q tests
```

## License and data

Code: MIT (`LICENSE`). The adapters are derived from Qwen2.5-3B-Instruct and follow its license (Qwen Research
License). The Goodreads data (Wan & McAuley, 2018; Wan et al., 2019) is for academic use only and is not included.

## Citation

```bibtex
@article{lin2026espot,
  title   = {Aligning {LLMs} with Human Response Distributions via Energy Score Post-Training},
  author  = {Lin, Yu-Shiou Willy and Wang, Kaizheng and Duan, Yaqi and Iyengar, Garud},
  journal = {arXiv preprint},
  year    = {2026}
}
```
