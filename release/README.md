# release: how the adapters and results were published

`stage_and_upload.ipynb` (Colab with the authors' Google Drive) builds the two Hugging Face repositories from the
original files:

* **`Willy719/espot-goodreads-qwen2.5-3b-lora`** (model): the LoRA adapters behind every table and figure,
  `<arm>/rep<NN>/<checkpoint>/` (`sft1_espot0` = SFT, `sft1_espot2` = SFT + ESPOT, `sft2_espot0` / `sft3_espot0` =
  the epoch ablation), each with `provenance.json`; `runs.csv` with every adapter's seeds and sha256.
* **`Willy719/espot-goodreads-results`** (dataset): the collected evaluation tables of every study, the evaluation
  panels and splits as IDs, the KL tables; no review text.

It runs as a dry run by default: it checks every adapter against the sha256 in its commit marker, strips text columns
from every table (keeping word counts), shortens absolute paths, scans everything it staged for text, paths and e-mail
addresses, and prints an inventory. Uploading needs `DRY_RUN = False` and a write token; the repositories are created
private. The order of checks before going public is in `docs/COLAB_TESTING.md`.
