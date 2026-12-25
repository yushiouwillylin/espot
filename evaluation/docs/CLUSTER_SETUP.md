# Running the evaluation on a SLURM cluster, next to the training

This guide fits the cluster setup the training already made (`training/docs/RUNNING.md`). The
evaluation reuses that setup and installs nothing new (the numbers below are from a 32 GB project quota):

| Training setup (already there) | How the evaluation uses it |
|---|---|
| `training/scripts/slurm/site.env`: `GDA_PROJECT_ROOT`, `GDA_ACCOUNT`, `GDA_PARTITION`, `GDA_GPU_TYPE`, `HF_HOME` | `scripts/cluster/env.sh` sources it; nothing to fill in |
| Python venv `$GDA_VENV` (`~/venvs/gda`: torch 2.8, vLLM 0.10.2, transformers 4.56.2, peft 0.18) | activated read-only; nothing is installed into it |
| `$GDA_PROJECT_ROOT` (e.g. `/scratch/<you>/gda`, not backed up) | the evaluation's project root: `eval_panels/` and `eval_results/` are added next to `data/`, `runs/`, `base_models/` |
| `runs/nested_reps10_v1_<arm>_rep<NN>_<hash>/` with `sft/final_adapter`, `permanent_epoch_adapters/grpo/epoch_2p00`, `grpo/final_adapter` | read-only. A run is scored once `grpo/final_adapter` is committed; `_SMOKE`/`_PILOT` runs are ignored |
| `base_models/Qwen__Qwen2.5-3B-Instruct__aa8e72537993`, `base_models/Qwen__Qwen3-Embedding-0.6B__97b0c614be4d` | reused: the policy and the reward's exact embedder |
| Code and data copied with `scp` (training: `gda_panel_bundle.tar` made on Colab) | same: `eval_panels_bundle.tar` made on Colab, copied with `scp` |
| Login node for light work only; GPU work via `sbatch`; tmux | same rules |

No access to where the data was built is needed on the cluster. Results leave the cluster as a tar, the same way as
the training results.

---------------------------------------------------------------------------------------------------
## 1. On Colab: build the panels and make the panel bundle (CPU runtime, ~10 min)

The cluster has only the training's stratified files. It lacks the test-book human reviews and the
8 genre datasets, so the panels are built where the data is, like `gda bundle` for training.

1. Put the repository where the data is (Colab with Drive, or a workstation).
2. Open `notebooks/cluster_companion_colab.ipynb` and run the first cell and the Part 1 cell. Part 1:
   * builds the 9 panels and the 3-book smoke panel;
   * prints the panel summary;
   * writes `eval_panels_bundle.tar` in the project root.
3. Download that tar to your laptop.

## 2. From your laptop: copy the panel bundle (same host and folder as for training)

```bash
scp eval_panels_bundle.tar <you>@<login-host>:<GDA_PROJECT_ROOT>/
```

`<GDA_PROJECT_ROOT>` is the value in your `site.env`.

## 3. On the login node: unpack, fetch the 4 evaluator models, check

```bash
tmux new -s eval                                 # a second session next to the training's
cd ~/espot/evaluation                            # the same clone as the training
source scripts/cluster/env.sh                    # = training site.env + training venv
bash scripts/cluster/unpack_panels.sh            # untar + "all panel checksums match"
python -m gda_eval.cli prefetch                  # BGE-M3, E5, sentiment, emotions (~5 GB), like `gda prefetch`
python -m gda_eval.cli doctor                    # every line OK or WARN
python tests/run_tests.py                        # "all tests passed" (~2 min, one core)
du -sh $GDA_PROJECT_ROOT/*                       # quota check
```

About `prefetch`:
* It downloads only what is missing. The policy and the Qwen3 embedder are found in the training's
  `base_models/`.
* It is a download, so it follows the login-node rule the same way `gda prefetch` does. Nothing on the
  login node imports torch.

**Storage (a 32 GB quota).**

| Item | Size |
|---|---|
| Training's own use | ~12 GB |
| Evaluator models | ~5 GB |
| Panels with human features | ~1 GB |
| Results | ~2 GB |

Generated-review embeddings would add ~21 GB, so on this cluster they are deleted as soon as a run is
scored. `env.sh` sets `GDA_EVAL_KEEP_EMBEDDINGS=false`. The review texts and all metrics stay, and
the embeddings can be recomputed from the texts later. If you get more space, export
`GDA_EVAL_KEEP_EMBEDDINGS=true` before the first scoring job.

## 4. GPU jobs (always through `scripts/slurm/sb.sh`)

`sb.sh` adds `--account`, `--partition` and `--gres=gpu:$GDA_GPU_TYPE:1` from `site.env`, so the
evaluation uses the same GPU model as the training study.

```bash
bash scripts/slurm/sb.sh gpu scripts/slurm/eval_panels.sbatch   # freeze 9 panels + base model (~2 h)
bash scripts/slurm/sb.sh gpu scripts/slurm/smoke.sbatch         # 3 books, every GPU path (~30 min)
```

**Check the smoke test:**
* SFT `validity.support_valid_rate` is about 0.95 or higher;
* `PPL_DONE.json` reports `prefix_cache`;
* the job ends without errors.

**Then score the finished runs:**

```bash
bash scripts/slurm/submit_pending.sh             # one array task per (panel, run); MAX_PARALLEL=2
python -m gda_eval.cli status
```

* `MAX_PARALLEL=2` leaves GPUs for training on a shared account.
* Re-run `submit_pending.sh` whenever more training runs have finished. It skips scored pairs and
  refuses while evaluation jobs are still queued.
* Each array task fits well inside the 12 h limit: ~30 min for a stratified pair.

## 5. Tables, figures, results

```bash
bash scripts/slurm/sb.sh cpu scripts/slurm/collect.sbatch      # tables in eval_results/.../_collected/
bash scripts/cluster/pack_results.sh                           # ~/gda_eval_results_<date>.tar
```

* From the laptop: `scp <you>@<login-host>:~/gda_eval_results_<date>.tar .`
* Make the figures with Part 2 of `notebooks/cluster_companion_colab.ipynb`. The training venv has
  no matplotlib, and nothing is installed into it.
* Nothing on the cluster is backed up, so copy a results tar off after each batch of runs.
