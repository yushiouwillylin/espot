#!/usr/bin/env python
"""Compare the ablation's evaluation with the paper's, and build the ablation table (login node, pandas).

    python scripts/cluster/compare_with_paper.py        # table -> <new eval_root>/_collected/ablation_table_n64.csv

Reads (stratified panel, full64 runs only):
  eval_results/sft_continue_full64_v1/_collected/run_summary.csv     sft (1+0 re-scored), sft2 (2+0), sft3 (3+0)
  eval_results/rlda_replicates_v1/_collected/run_summary.csv         paper: sft (1+0), rlda2 (1+2)
  eval_results/rlda_replicates_v1_rlda1/_collected/run_summary.csv   paper: rlda1 (1+1), if present
and each run's run_info.json in both roots.
Prints (1) the reproduction check: re-scored 1+0 vs the paper's 1+0 per replicate; (2) panel hash and
package/metric versions per run vs the paper; (3) the table: mean (sd over replicates) of 1+0, 2+0, 3+0,
1+1, 1+2, with the number of replicates in each cell. Exit 1 if a check fails.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

METRICS = ["reward_qwen.energy_distance", "heldout_bge_m3.energy_distance", "heldout_e5.energy_distance",
           "rating.js", "length.w1", "ppl.mean_review_nll", "validity.support_valid_rate"]
ORDER = [("1+0", "new", "sft"), ("2+0", "new", "sft2"), ("3+0", "new", "sft3"),
         ("1+1", "rlda1", "rlda1"), ("1+2", "paper", "rlda2")]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None)
ap.add_argument("--tolerance", type=float, default=0.02, help="max relative |re-scored - paper| for 1+0 energy distances")
a = ap.parse_args()
root = Path(os.environ.get("GOODREADS_PROJECT_ROOT") or os.environ.get("GDA_PROJECT_ROOT") or "")
roots = {"new": root / "eval_results/sft_continue_full64_v1", "paper": root / "eval_results/rlda_replicates_v1",
         "rlda1": root / "eval_results/rlda_replicates_v1_rlda1"}


def load(name):
    p = roots[name] / "_collected" / "run_summary.csv"
    if not p.is_file():
        return None
    d = pd.read_csv(p)
    return d[(d["panel"] == "stratified") & (d["arm"] == "full64")]


new, paper, rlda1 = load("new"), load("paper"), load("rlda1")
if new is None or paper is None:
    sys.exit("run_summary.csv missing (run collect for the new root first).")
metrics = [m for m in METRICS if m in new.columns and m in paper.columns]
bad = 0

print("== 1. reproduction check: 1+0 re-scored here vs the paper's 1+0 (same adapter, seeds, panel)")
a_ = new[new.checkpoint == "sft"].set_index("replicate")[metrics]
b_ = paper[paper.checkpoint == "sft"].set_index("replicate")[metrics]
both = a_.index.intersection(b_.index)
for rep in sorted(both):
    rel = {m: (a_.at[rep, m] - b_.at[rep, m]) / b_.at[rep, m] if b_.at[rep, m] else 0.0 for m in metrics}
    worst = max(abs(rel[m]) for m in metrics if "energy_distance" in m)
    flag = "OK " if worst <= a.tolerance else "BAD"
    bad += flag == "BAD"
    print(f"  rep{rep:02d} {flag} max rel. diff in energy distances {worst:.4f}  "
          + "  ".join(f"{m.split('.')[0]}={a_.at[rep, m]:.4f}/{b_.at[rep, m]:.4f}" for m in metrics if "energy" in m))

print("\n== 2. panel hash and code versions per run (new vs paper)")
for run in sorted(new["run_name"].unique()):
    i_new = json.loads((roots["new"] / "stratified" / run / "run_info.json").read_text())
    i_pap = json.loads((roots["paper"] / "stratified" / run / "run_info.json").read_text())
    keys = ["panel_hash", "package_version", "metric_code_version"]
    diff = [k for k in keys if i_new.get(k) != i_pap.get(k)]
    same_cfg = all(i_new["config"].get(k) == i_pap["config"].get(k)
                   for k in ["generation", "features", "metrics", "ppl", "base_model"])
    ok = not diff and same_cfg
    bad += not ok
    print(f"  {'OK ' if ok else 'BAD'} {run}" + (f"  differs: {diff}" if diff else "")
          + ("" if same_cfg else "  scoring config differs"))

print("\n== 3. ablation table (stratified, n=64): mean (sd over replicates) [replicates]")
rows = []
for label, src, ckpt in ORDER:
    d = {"new": new, "paper": paper, "rlda1": rlda1}[src]
    if d is None:
        continue
    d = d[d.checkpoint == ckpt]
    row = {"model": label, "n_replicates": d["replicate"].nunique()}
    for m in metrics:          # a metric the source did not compute (1+1 was scored without PPL) stays empty
        row[m + ".mean"], row[m + ".sd"] = (d[m].mean(), d[m].std(ddof=1)) if m in d else (float("nan"),) * 2
    rows.append(row)
table = pd.DataFrame(rows)
for r in rows:
    print(f"  {r['model']}  [{r['n_replicates']}]  " + "  ".join(
        f"{m.split('.')[0]} {r[m + '.mean']:.4f} ({r[m + '.sd']:.4f})" if r[m + '.mean'] == r[m + '.mean']
        else f"{m.split('.')[0]} -" for m in metrics if not m.startswith("validity")))
out = Path(a.out) if a.out else roots["new"] / "_collected" / "ablation_table_n64.csv"
table.to_csv(out, index=False)
print(f"\nwrote {out}")
sys.exit(1 if bad else 0)
