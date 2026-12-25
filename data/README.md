# data: rebuilding the Goodreads datasets

The experiments use the UCSD Book Graph (Goodreads), collected in late 2017 from public shelves:

* Mengting Wan, Julian McAuley. *Item Recommendation on Monotonic Behavior Chains.* RecSys 2018.
* Mengting Wan, Rishabh Misra, Ndapa Nakashole, Julian McAuley. *Fine-Grained Spoiler Detection from Large-Scale
  Review Corpora.* ACL 2019.

The dataset is for academic use only and may not be redistributed, so **no review text is part of this release**.
Download it from the dataset's page (<https://mengtingwan.github.io/data/goodreads.html>) and rebuild the training and
evaluation data with the notebooks below.

## The pipeline (`pipeline/`, the authors' Colab notebooks, outputs removed)

| Notebook | Builds |
|---|---|
| `00_prompts.ipynb` | cleaned books and reviews; the book prompts (title, authors, publication year, publisher and a description) |
| `00_human_review_embeddings.ipynb` | Qwen3-Embedding-0.6B vectors of the human reviews (the reward's text representation) |
| `01_build_stratified_dataset.ipynb` | the training dataset: proportional stratified sample of 3,000 training and 750 test books across 8 genres, a fixed panel of 64 English reviews per book, trace conditions, embeddings (`data/goodreads/processed/incomplete_trace_fixed_panel/stratified/K64_visible25_train3000_test750/`) |
| `01_build_genre_datasets.ipynb` | the 8 genre datasets the genre evaluation panels are drawn from |

Each notebook's first cells describe its settings; every seed and setting is written into the dataset manifest it
produces. The training package reads the stratified folder directly (`training/configs/data/stratified_k64_legacy01.yaml`),
and `gda bundle` packs exactly the files training needs for a cluster.

## Checking a rebuild against the paper's data

The released results (Hugging Face dataset `Willy719/espot-goodreads-results`) carry the IDs of everything the paper
used, without text:

| File | Contents |
|---|---|
| `splits/stratified_{train,test}_books.csv` | `item_key` and `book_id` of the 3,000 training and 750 test books |
| `splits/stratified_train_reviews.parquet` | `canonical_row_idx`, `item_key`, `review_id` of the 192,000 training-panel reviews |
| `splits/review_selections/*.json` | the nested choice of 32 / 16 / 8 / 4 reviews per book for each replicate (canonical row indices) |
| `splits/stratified_dataset_manifest.json` | the manifest of the paper's dataset folder (counts, fingerprints, settings) |
| `panels/<panel>/books.parquet`, `human_reviews.parquet` | the 200 books of each evaluation panel and their 64 human reviews (IDs, rating group, word count) |

A rebuild that matches these IDs reproduces the paper's data. `gda select --verify-legacy` checks that the review
selection of replicate 1 is reproduced by the training code's selection algorithm.
