#!/usr/bin/env python
"""Set up the SFT-only ablation's evaluation so it is identical to the paper's (login node, no torch).

    python scripts/cluster/sft_continue_setup.py

1. Writes configs/eval_sft_continue.yaml from THIS installation's configs/eval.yaml, changing only:
     paths.runs_dir  -> sft_continue_v1/runs                 (the unpacked results tar; runs/ is not touched)
     paths.eval_root -> eval_results/sft_continue_full64_v1   (new folder; existing results are not touched)
     checkpoints     -> sft  = the paper's 1+0 (same candidates as eval.yaml), re-scored as a reproduction check
                        sft2 = sft_continue/epoch_2/final_adapter (2+0)
                        sft3 = sft_continue/epoch_3/final_adapter (3+0)
     comparison      -> reference sft, candidate sft3
     panels          -> stratified only, budgets [64]
2. Checks that generation, features, metrics, ppl and base_model are IDENTICAL to what the paper's 10 full64
   runs recorded in eval_results/rlda_replicates_v1/stratified/<run>/run_info.json. Stops otherwise.
3. Copies each run's 1+0 adapter, from the exact path the paper's run_info.json records, into
   sft_continue_v1/runs/<run>/sft/final_adapter (only if absent; checks sha256 against its commit marker).
4. Copies the paper's eval_results/rlda_replicates_v1/_env_lock.json into the new eval_root, so every GPU
   stage refuses to run under other vllm/torch/transformers/peft versions than the paper's.
Generation seeds are hash(eval_seed, replicate, book, round), independent of the checkpoint, so 1+0, 2+0,
3+0 (here) and 1+1, 1+2 (paper) are sampled with the same random numbers. Safe to re-run.
"""
import copy
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[2]
SRC = HERE / "configs" / "eval.yaml"
DST = HERE / "configs" / "eval_sft_continue.yaml"
ROOT = Path(os.environ.get("GOODREADS_PROJECT_ROOT") or os.environ.get("GDA_PROJECT_ROOT") or "")
PAPER = ROOT / "eval_results" / "rlda_replicates_v1"
NEW_RUNS = ROOT / "sft_continue_v1" / "runs"
SCORING = ["generation", "features", "metrics", "ppl", "base_model"]


def stop(msg):
    sys.exit(f"STOP: {msg}\nNothing more was changed. Ask the study owner.")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


if not ROOT.parts or not (ROOT / "runs").is_dir():
    stop("GOODREADS_PROJECT_ROOT is not set or has no runs/: run `source scripts/cluster/env.sh` first.")
runs = sorted(p for p in NEW_RUNS.glob("nested_reps10_v1_full64_rep*") if p.is_dir())
if len(runs) != 10:
    stop(f"{NEW_RUNS} has {len(runs)} full64 run folders, expected 10 (unpack the tar first, step S1).")

# ---- 1. config
cfg = yaml.safe_load(SRC.read_text())
new = copy.deepcopy(cfg)
new["paths"]["runs_dir"] = "sft_continue_v1/runs"
new["paths"]["eval_root"] = "eval_results/sft_continue_full64_v1"
new["checkpoints"] = {"sft": list(cfg["checkpoints"]["sft"]),
                      "sft2": ["sft_continue/epoch_2/final_adapter"],
                      "sft3": ["sft_continue/epoch_3/final_adapter"]}
new["comparison"] = {"reference": "sft", "candidate": "sft3"}
if "stratified" not in cfg.get("panels", {}):
    stop("configs/eval.yaml has no 'stratified' panel.")
strat = copy.deepcopy(cfg["panels"]["stratified"])
strat["budgets"] = [64]
new["panels"] = {"stratified": strat}

# ---- 2. identical to what the paper's runs recorded
records = {}
for run in runs:
    info_path = PAPER / "stratified" / run.name / "run_info.json"
    if not info_path.is_file():
        stop(f"the paper's record {info_path} is missing: cannot prove the settings are identical.")
    info = json.loads(info_path.read_text())
    stored = info.get("config", {})
    diff = [k for k in SCORING if json.dumps(stored.get(k), sort_keys=True) != json.dumps(new.get(k), sort_keys=True)]
    if diff:
        stop(f"configs/eval.yaml differs from what {run.name} was scored with in the paper, in: {diff}")
    records[run.name] = info
print(f"OK  scoring settings ({', '.join(SCORING)}) identical to the paper's 10 full64 runs")
hashes = {i.get("panel_hash") for i in records.values()}
versions = {(i.get("package_version"), i.get("metric_code_version")) for i in records.values()}
print(f"OK  paper's panel hash {sorted(hashes)}, package/metric versions {sorted(versions)} (re-checked after S4)")

text = ("# SFT-only ablation (1+0 re-scored, 2+0, 3+0), full64 x 10 replicates, stratified panel.\n"
        "# Written by scripts/cluster/sft_continue_setup.py from configs/eval.yaml; scoring sections are\n"
        "# identical to the paper's records. Do not edit by hand.\n"
        + yaml.safe_dump(new, sort_keys=False, default_flow_style=False, width=110))
if DST.exists() and DST.read_text() != text:
    stop(f"{DST} exists and differs from what this script writes.")
if not DST.exists():
    DST.write_text(text)
print(f"OK  {DST.relative_to(HERE)}  (checkpoints sft, sft2, sft3; eval_root {new['paths']['eval_root']})")

# ---- 3. the paper's 1+0 adapters next to 2+0 / 3+0
for run in runs:
    paper_path = (records[run.name].get("run", {}).get("checkpoints") or {}).get("sft")
    src = Path(paper_path) if paper_path else ROOT / "runs" / run.name / "sft" / "final_adapter"
    if not src.is_dir():
        stop(f"the paper's 1+0 adapter {src} does not exist.")
    dst = run / "sft" / "final_adapter"
    if not dst.exists():
        shutil.copytree(src, dst)
    for f in src.iterdir():
        if f.is_file() and (not (dst / f.name).is_file() or sha256(f) != sha256(dst / f.name)):
            stop(f"{dst / f.name} differs from the paper's {f}.")
print(f"OK  1+0 adapters copied from the paths the paper scored ({len(runs)} runs, byte-identical)")

# ---- 4. same library versions as the paper
lock_src = PAPER / "_env_lock.json"
lock_dst = ROOT / new["paths"]["eval_root"] / "_env_lock.json"
if not lock_src.is_file():
    stop(f"{lock_src} is missing.")
lock_dst.parent.mkdir(parents=True, exist_ok=True)
if not lock_dst.exists():
    shutil.copy2(lock_src, lock_dst)
elif json.loads(lock_dst.read_text()).get("vllm") != json.loads(lock_src.read_text()).get("vllm"):
    stop(f"{lock_dst} differs from the paper's lock.")
lock = json.loads(lock_dst.read_text())
print(f"OK  env lock = paper's: vllm {lock.get('vllm')}, torch {lock.get('torch')}, "
      f"transformers {lock.get('transformers')}, peft {lock.get('peft')}, first GPU {lock.get('gpu_first_seen')}")
