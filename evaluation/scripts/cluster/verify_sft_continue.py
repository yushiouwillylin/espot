#!/usr/bin/env python
"""Verify the SFT-only ablation results (2+0, 3+0) before they are evaluated. Standard library only.

    python scripts/cluster/verify_sft_continue.py [--project-root DIR] [--folder sft_continue_v1]

Reads   $GDA_PROJECT_ROOT/<folder>/runs/nested_reps10_v1_full64_repNN_<hash>/   (the unpacked results tar)
and     $GDA_PROJECT_ROOT/runs/<same name>/sft/final_adapter/                   (the 1+0 that was evaluated)
Never writes anything. Exit 0 only if all 10 replicates pass every check:
  * 2+0 and 3+0 adapters committed; every file matches the sha256 in _ADAPTER_COMPLETE.json;
    each finished its epoch (global_step == max_steps);
  * 2+0 started from THIS cluster's 1+0 adapter of the same run (sha256 of adapter_model.safetensors);
  * 3+0 started from the 2+0 adapter in the tar;
  * data order = the run's own sft_data_order seed at sampler epoch index 1 (2+0) / 2 (3+0);
  * run_contract.json in the tar = the one in the evaluated run folder (same seeds, data, replicate).
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

RUN_RE = re.compile(r"^nested_reps10_v1_full64_rep(\d{2})_[0-9a-f]{8}$")
MARKER = "_ADAPTER_COMPLETE.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_adapter(path):
    """(problems, marker) for a committed adapter folder."""
    path = Path(path)
    if not (path / MARKER).is_file():
        return [f"{path}: no {MARKER}"], {}
    marker = json.loads((path / MARKER).read_text())
    problems = []
    for name, meta in marker.get("files", {}).items():
        f = path / name
        if not f.is_file():
            problems.append(f"{f}: missing")
        elif f.stat().st_size != meta.get("bytes"):
            problems.append(f"{f}: size {f.stat().st_size} != {meta.get('bytes')}")
        elif meta.get("sha256") and sha256(f) != meta["sha256"]:
            problems.append(f"{f}: sha256 differs from {MARKER}")
    if marker.get("max_steps") is not None and marker.get("global_step") != marker.get("max_steps"):
        problems.append(f"{path}: stopped at step {marker.get('global_step')} of {marker.get('max_steps')}")
    return problems, marker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=os.environ.get("GDA_PROJECT_ROOT") or os.environ.get("GOODREADS_PROJECT_ROOT"))
    ap.add_argument("--folder", default="sft_continue_v1")
    a = ap.parse_args()
    if not a.project_root:
        sys.exit("Set GDA_PROJECT_ROOT (source scripts/cluster/env.sh) or pass --project-root.")
    root = Path(a.project_root)
    new_runs = root / a.folder / "runs"
    old_runs = root / "runs"
    runs = sorted(p for p in new_runs.glob("nested_reps10_v1_full64_rep*") if RUN_RE.match(p.name))
    print(f"results: {new_runs}  ({len(runs)} full64 run folders)\nevaluated 1+0 models: {old_runs}\n")
    ok_count, rows = 0, []
    for run in runs:
        rep = int(RUN_RE.match(run.name).group(1))
        problems, notes = [], []
        contract_new = run / "run_contract.json"
        contract_old = old_runs / run.name / "run_contract.json"
        if not contract_new.is_file():
            problems.append("run_contract.json missing in the tar")
            seeds = {}
        else:
            c = json.loads(contract_new.read_text())
            seeds = c.get("experiment_config", {}).get("seed", {})
            if c.get("experiment_config", {}).get("replicate") != rep:
                problems.append("run_contract replicate does not match the folder name")
            if contract_old.is_file():
                o = json.loads(contract_old.read_text())
                if o.get("experiment_config", {}).get("seed") != seeds:
                    problems.append("seeds differ from the evaluated run's run_contract.json")
                if o.get("dataset") != c.get("dataset"):
                    problems.append("dataset fingerprints differ from the evaluated run")
            else:
                notes.append("evaluated run folder not found (cannot compare run_contract)")
        weights = {}
        gpus = set()
        for epoch in (2, 3):
            d = run / "sft_continue" / f"epoch_{epoch}"
            p, marker = check_adapter(d / "final_adapter")
            problems += p
            if marker:
                weights[epoch] = marker["files"].get("adapter_model.safetensors", {}).get("sha256")
            cont = d / "continuation.json"
            if not cont.is_file():
                problems.append(f"epoch_{epoch}/continuation.json missing")
                continue
            cj = json.loads(cont.read_text())
            s = cj.get("seeds", {})
            if cj.get("total_sft_epochs") != epoch:
                problems.append(f"epoch_{epoch}: total_sft_epochs={cj.get('total_sft_epochs')}")
            if seeds and s.get("sft_data_order") != seeds.get("sft_data_order"):
                problems.append(f"epoch_{epoch}: data-order seed {s.get('sft_data_order')} != run's {seeds.get('sft_data_order')}")
            if s.get("sampler_epoch_index") != epoch - 1:
                problems.append(f"epoch_{epoch}: sampler epoch index {s.get('sampler_epoch_index')} != {epoch - 1}")
            for seg in cj.get("segments", []):
                gpus.add(str(seg.get("gpu")))
            init = cj.get("init_adapter_sha256")
            if epoch == 2:
                one = old_runs / run.name / "sft" / "final_adapter" / "adapter_model.safetensors"
                if one.is_file():
                    if sha256(one) != init:
                        problems.append("2+0 did NOT start from this cluster's 1+0 adapter (sha256 differs)")
                else:
                    notes.append("evaluated 1+0 adapter not found here (start point not compared)")
            elif weights.get(2) and init != weights[2]:
                problems.append("3+0 did not start from the 2+0 adapter in the tar")
        status = "PASS" if not problems else "FAIL"
        ok_count += not problems
        rows.append((rep, run.name, status, ",".join(sorted(gpus)) or "?", problems, notes))
    for rep, name, status, gpu, problems, notes in rows:
        print(f"rep{rep:02d}  {status}  gpu={gpu:24s} {name}")
        for p in problems:
            print(f"        FAIL: {p}")
        for n in notes:
            print(f"        note: {n}")
    missing = sorted(set(range(1, 11)) - {r[0] for r in rows})
    if missing:
        print(f"\nmissing replicates: {missing}")
    print(f"\n{ok_count}/10 replicates pass")
    sys.exit(0 if ok_count == 10 and not missing else 1)


if __name__ == "__main__":
    main()
