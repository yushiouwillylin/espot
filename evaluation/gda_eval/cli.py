"""Command line: `python -m gda_eval.cli <command>` (or `gda-eval <command>` once installed).

  panels build  [--panel NAME ...] [--overwrite]   CPU: write eval_panels/<panel>/ from notebook-01 data
  panels freeze [--panel NAME ...] [--overwrite]   GPU: human features, bandwidths, split-half baseline
  panels summary                                   CPU: panels_summary.csv / panels_overlap.csv
  panels bundle --out FILE.tar                     tar the built (unfrozen) panels + sha256 list for a cluster
  prefetch [--dry-run]                             LOGIN NODE: download missing models at fixed revisions
  runs                                             list training runs found under runs_dir
  status                                           panels built/frozen, runs found/scored/pending
  doctor [--remote]                                check setup: paths, models, packages, GPU, rclone, SLURM
  pending [--panel ...] [--write-list FILE]        (panel, run) pairs not scored yet
  score --run-dir DIR [--panel ...]                score one run (all assigned panels by default)
  score-base [--panel ...]                         score the untuned base model once per panel
  score-pending [--panel ...] [--limit N]          score everything pending, one after another
  collect                                          gather tables into eval_root/_collected/
  figures [--panel stratified] [--budget 64]      paper figures + tables from the collected tables
  smoke [--run-dir DIR]                            3-book end-to-end check (use before real runs)
  env                                              print package versions and GPU
Global options go before the command: --config FILE, --set key.path=value (repeatable), --smoke.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .common import log, read_table
from .config import load_config


def _panels(cfg, requested):
    names = list(cfg["panels"])
    if not requested or requested == ["all"]:
        return names
    unknown = set(requested) - set(names)
    if unknown:
        raise SystemExit(f"Unknown panel(s): {sorted(unknown)}; configured: {names}")
    return requested


def _run_from_dir(cfg, run_dir):
    from .runs import describe_run, run_record
    return run_record(describe_run(cfg, run_dir), cfg)


def _pending(cfg, panels, include_base=True):
    from .runs import discover_runs, runs_for_panel
    from .score import is_done
    registry = discover_runs(cfg)
    jobs = []
    for panel in panels:
        if include_base and not is_done(cfg, panel, "base"):
            jobs.append((panel, "base", ""))
        if len(registry):
            for row in runs_for_panel(cfg, registry, panel).itertuples(index=False):
                if not is_done(cfg, panel, row.run_name):
                    jobs.append((panel, row.run_name, row.run_dir))
    return jobs


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gda-eval", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--smoke", action="store_true", help="tiny end-to-end mode with separate outputs")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("panels")
    p.add_argument("action", choices=["build", "freeze", "summary", "bundle"])
    p.add_argument("--panel", nargs="*", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--out", default=None, help="bundle: output .tar path")
    p = sub.add_parser("prefetch")
    p.add_argument("--dry-run", action="store_true")

    sub.add_parser("runs")
    sub.add_parser("status")
    p = sub.add_parser("doctor")
    p.add_argument("--remote", action="store_true", help="also list the Drive project folder with rclone")
    p = sub.add_parser("pending")
    p.add_argument("--panel", nargs="*", default=None)
    p.add_argument("--write-list", default=None)
    p.add_argument("--no-base", action="store_true")

    p = sub.add_parser("score")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--panel", nargs="*", default=None)
    p.add_argument("--stages", nargs="*", default=None)
    p.add_argument("--no-isolate", action="store_true")

    p = sub.add_parser("score-base")
    p.add_argument("--panel", nargs="*", default=None)
    p.add_argument("--no-isolate", action="store_true")

    p = sub.add_parser("score-pending")
    p.add_argument("--panel", nargs="*", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no-base", action="store_true")

    p = sub.add_parser("stage")
    p.add_argument("--stage", required=True)
    p.add_argument("--panel", required=True)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--base", action="store_true")

    sub.add_parser("collect")
    p = sub.add_parser("figures")
    p.add_argument("--panel", default="stratified")
    p.add_argument("--budget", type=int, default=None, help="case-study budget (default: case_study_budget)")
    p.add_argument("--arm", default=None, help="optional: restrict the case study to one arm name")
    p.add_argument("--seed", type=int, default=None, help="replicate for the per-book scatter (default: first)")

    p = sub.add_parser("smoke")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--panel", default="stratified")

    sub.add_parser("env")
    args = parser.parse_args(argv)

    smoke = args.smoke or args.command == "smoke"
    overrides = list(args.overrides) + (["smoke=true"] if smoke else [])
    cfg = load_config(args.config, overrides)
    config_path = args.config
    pass_overrides = list(args.overrides)

    if args.command == "panels":
        from .panel import build_panel, freeze_panel, summarize_panels
        if args.action == "summary":
            summary, _ = summarize_panels(cfg, cfg.eval_root / "_collected")
            print(summary.to_string(index=False) if len(summary) else "no panels built yet")
            return 0
        if args.action == "bundle":
            return bundle_panels(cfg, args.out)
        for name in _panels(cfg, args.panel):
            if args.action == "build":
                build_panel(cfg, name, overwrite=args.overwrite)
            else:
                freeze_panel(cfg, name, overwrite=args.overwrite)
    elif args.command == "runs":
        from .runs import discover_runs
        frame = discover_runs(cfg)
        if len(frame):
            print(frame[["run_name", "arm", "budget", "replicate", "complete"]].to_string(index=False))
    elif args.command == "status":
        print_status(cfg)
    elif args.command == "doctor":
        return run_doctor(cfg, remote=args.remote)
    elif args.command == "prefetch":
        from .models import prefetch_models
        prefetch_models(cfg, dry_run=args.dry_run)
    elif args.command == "pending":
        jobs = _pending(cfg, _panels(cfg, args.panel), include_base=not args.no_base)
        for panel, name, run_dir in jobs:
            print(f"{panel}\t{name}\t{run_dir}")
        if args.write_list:
            Path(args.write_list).write_text("".join(f"{p}\t{n}\t{d}\n" for p, n, d in jobs))
            log(f"{len(jobs)} jobs -> {args.write_list}")
    elif args.command == "score":
        from .score import score
        run = _run_from_dir(cfg, args.run_dir)
        panels = args.panel or [p for p in cfg["panels"] if _assigned(cfg, p, run)]
        for panel in panels:
            score(cfg, run, panel, args.stages, not args.no_isolate, config_path, pass_overrides)
    elif args.command == "score-base":
        from .runs import base_run
        from .score import score
        for panel in _panels(cfg, args.panel):
            score(cfg, base_run(cfg), panel, None, not args.no_isolate, config_path, pass_overrides)
    elif args.command == "score-pending":
        from .runs import base_run
        from .score import score
        jobs = _pending(cfg, _panels(cfg, args.panel), include_base=not args.no_base)
        for i, (panel, name, run_dir) in enumerate(jobs[: args.limit] if args.limit else jobs):
            log(f"[{i + 1}/{len(jobs)}] {panel} / {name}")
            run = base_run(cfg) if name == "base" else _run_from_dir(cfg, run_dir)
            score(cfg, run, panel, None, True, config_path, pass_overrides)
    elif args.command == "stage":
        from .runs import base_run
        from .score import run_stage
        run = base_run(cfg) if args.base else _run_from_dir(cfg, args.run_dir)
        run_stage(cfg, run, args.panel, args.stage)
    elif args.command == "collect":
        from .collect import collect
        collect(cfg)
    elif args.command == "figures":
        from .figures import make_all
        make_all(cfg, panel=args.panel, budget=args.budget, arm=args.arm, scatter_replicate=args.seed)
    elif args.command == "smoke":
        run_smoke(cfg, args, config_path, pass_overrides)
    elif args.command == "env":
        import os

        from .score import _gpu_name, _versions
        gpu = _gpu_name() if os.environ.get("SLURM_JOB_ID") else "not checked (login node: no torch import)"
        print({"gpu": gpu, **_versions(), "project_root": str(cfg.project_root),
               "eval_root": str(cfg.eval_root), "panels_dir": str(cfg.panels_dir)})
    return 0


def _assigned(cfg, panel, run):
    from .runs import panel_accepts
    return panel_accepts(cfg, panel, run)


def print_status(cfg):
    """One screen for a human or an agent: what exists, what is scored, what is left."""
    import pandas as pd

    from .common import json_load
    from .panel import panel_dir
    from .runs import discover_runs, runs_for_panel
    from .score import is_done, output_dir
    registry = discover_runs(cfg, write=False)
    rows = []
    for panel in cfg["panels"]:
        meta = json_load(panel_dir(cfg, panel) / "panel.json")
        frozen = (panel_dir(cfg, panel) / "features" / "FROZEN.json").is_file()
        assigned = runs_for_panel(cfg, registry, panel) if len(registry) else registry
        names = list(assigned["run_name"]) if len(assigned) else []
        done = [n for n in names if is_done(cfg, panel, n)]
        started = [n for n in names if n not in done and (output_dir(cfg, panel, n) / "run_info.json").is_file()]
        rows.append({"panel": panel, "built": meta is not None, "books": (meta or {}).get("n_books"),
                     "frozen": frozen, "base_done": is_done(cfg, panel, "base"),
                     "runs_assigned": len(names), "runs_done": len(done), "runs_started_not_done": len(started),
                     "runs_pending": len(names) - len(done)})
    print(f"project_root: {cfg.project_root}\neval_root:    {cfg.eval_root}")
    n_complete = int(registry["complete"].sum()) if len(registry) else 0
    print(f"training runs found: {len(registry)} ({n_complete} with both checkpoints)")
    if len(registry):
        by_budget = registry.groupby("budget")["complete"].agg(["size", "sum"]).rename(
            columns={"size": "found", "sum": "complete"})
        print(by_budget.to_string())
    print(pd.DataFrame(rows).to_string(index=False))
    collected = cfg.eval_root / "_collected" / "runs.csv"
    print(f"collected tables: {'yes' if collected.is_file() else 'not yet'} ({collected.parent})")


def run_doctor(cfg, remote=False):
    """Setup check for a new machine. Prints OK / WARN / FAIL lines; exit code 1 on any FAIL."""
    import importlib.metadata as md
    import os
    import shutil
    import subprocess

    from .common import json_load
    from .panel import load_manifest, panel_dir
    rows = []

    def add(level, item, detail=""):
        rows.append((level, item, detail))

    root = cfg.project_root
    if not root.is_dir():
        add("FAIL", "project_root", f"{root} does not exist (set GOODREADS_PROJECT_ROOT)")
    else:
        probe = root / ".gda_eval_write_probe"
        try:
            probe.write_text("ok")
            probe.unlink()
            free = shutil.disk_usage(root).free / 1e9
            add("OK" if free > 60 else "WARN", "project_root", f"{root} (writable, {free:.0f} GB free; the study needs ~60 GB)")
        except OSError as exc:
            add("FAIL", "project_root", f"{root} not writable: {exc}")
    for name in ("numpy", "scipy", "pandas", "yaml", "huggingface_hub"):
        try:
            __import__(name)
            add("OK", f"python: {name}")
        except ImportError:
            add("FAIL", f"python: {name}", "missing in this environment")
    try:
        __import__("matplotlib")
        add("OK", "python: matplotlib")
    except ImportError:
        add("WARN", "python: matplotlib", "missing: make figures on Colab/laptop from _collected/ (tables work)")
    gpu_stack = {}
    for name in ("pyarrow", "vllm", "torch", "transformers", "peft"):
        try:
            gpu_stack[name] = md.version(name)
            add("OK", f"python: {name}", gpu_stack[name])
        except md.PackageNotFoundError:
            level = "WARN" if name == "pyarrow" else "FAIL"
            add(level, f"python: {name}", "missing (needed for GPU stages)" if level == "FAIL" else
                "missing: tables fall back to pickle")
    lock = json_load(cfg.eval_root / "_env_lock.json")
    if lock:
        diff = {k: (lock.get(k), gpu_stack.get(k)) for k in ("vllm", "torch", "transformers", "peft")
                if lock.get(k) != gpu_stack.get(k)}
        add("FAIL" if diff else "OK", "env lock", f"differs: {diff}" if diff else "matches _env_lock.json")
    else:
        add("OK", "env lock", "not created yet (first GPU stage creates it)")
    if "torch" in gpu_stack and os.environ.get("SLURM_JOB_ID"):   # never import torch on a login node
        try:
            import torch
            if torch.cuda.is_available():
                mem = torch.cuda.get_device_properties(0).total_memory / 2**30
                add("OK", "GPU", f"{torch.cuda.get_device_name(0)}, {mem:.0f} GiB")
            else:
                add("WARN", "GPU", "none visible (fine on a login node; GPU stages run in jobs)")
        except Exception as exc:  # broken CUDA install
            add("FAIL", "GPU", f"torch import/CUDA error: {exc}")
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        add("OK" if os.environ.get(var) == "1" else "WARN", f"env {var}",
            os.environ.get(var, "unset (source scripts/cluster/env.sh)"))
    from .models import resolve_model_path
    models = [("policy base", cfg["base_model"]["id"], cfg["base_model"].get("local_dir"),
               cfg["base_model"].get("revision"))]
    for group in ("encoders", "classifiers"):
        for name, spec in cfg["features"].get(group, {}).items():
            models.append((name, spec["model_id"], spec.get("local_dir"), spec.get("revision")))
    for label, model_id, local, revision in models:
        try:
            add("OK", f"model: {label}", str(resolve_model_path(cfg, model_id, local, revision)))
        except (FileNotFoundError, RuntimeError) as exc:
            add("FAIL", f"model: {label}", f"{model_id} missing (python -m gda_eval.cli prefetch)"
                if isinstance(exc, FileNotFoundError) else str(exc))
    for name, panel_cfg in cfg["panels"].items():
        meta = json_load(panel_dir(cfg, name) / "panel.json")
        frozen = (panel_dir(cfg, name) / "features" / "FROZEN.json").is_file()
        if meta:
            add("OK" if frozen else "WARN", f"panel: {name}",
                f"{meta['n_books']} books, {'frozen' if frozen else 'NOT frozen (panels freeze)'}")
            continue
        try:
            load_manifest(cfg, panel_cfg["dataset"])
            add("WARN", f"panel: {name}", "not built; dataset inputs present (panels build)")
        except FileNotFoundError:
            add("FAIL", f"panel: {name}", "not built: build on Colab (panels build + bundle), then unpack here")
    runs_dir = cfg.dir("runs_dir")
    n_runs = len(list(runs_dir.glob(cfg["study"].get("run_glob", "*")))) if runs_dir.is_dir() else 0
    add("OK" if n_runs else "WARN", "training runs", f"{n_runs} folders under {runs_dir}")
    for tool in ("sbatch", "squeue"):
        add("OK" if shutil.which(tool) else "WARN", f"command: {tool}", shutil.which(tool) or "not on PATH")
    remote_spec = os.environ.get("GDA_DRIVE_REMOTE", "gdrive:Distributional_Alignment/Openended_Text_Exploration")
    if shutil.which("rclone"):
        remotes = subprocess.run(["rclone", "listremotes"], capture_output=True, text=True).stdout.split()
        name = remote_spec.split(":")[0] + ":"
        add("OK" if name in remotes else "WARN", "rclone remote", f"{name} {'configured' if name in remotes else 'not configured (rclone config)'}")
        if remote and name in remotes:
            res = subprocess.run(["rclone", "lsd", remote_spec], capture_output=True, text=True, timeout=120)
            add("OK" if res.returncode == 0 else "FAIL", "rclone access", remote_spec if res.returncode == 0
                else res.stderr.strip()[-300:])
    for var in ("SBATCH_ACCOUNT", "SBATCH_PARTITION"):
        if os.environ.get(var):
            add("OK", f"env {var}", os.environ[var])
    width = max(len(r[1]) for r in rows)
    for level, item, detail in rows:
        print(f"{level:<5} {item:<{width}}  {detail}")
    n_fail = sum(r[0] == "FAIL" for r in rows)
    print(f"\n{n_fail} FAIL, {sum(r[0] == 'WARN' for r in rows)} WARN")
    return 1 if n_fail else 0


def bundle_panels(cfg, out):
    """Tar built panels (without features/: freezing happens where scoring runs) + a sha256 list.

    Paths inside the tar are relative to project_root, so on the cluster:
      tar -xf FILE.tar -C $GDA_PROJECT_ROOT && (cd $GDA_PROJECT_ROOT && sha256sum -c EVAL_PANELS_SHA256SUMS)
    Includes the smoke panels (eval_panels/.../_smoke) when they were built.
    """
    import hashlib
    import io
    import tarfile

    if not out:
        raise SystemExit("panels bundle needs --out FILE.tar")
    root = cfg.project_root
    base = cfg.dir("panels_dir")
    files = sorted(p for p in base.rglob("*") if p.is_file() and "features" not in p.relative_to(base).parts)
    if not files:
        raise SystemExit(f"No built panels under {base}: run `panels build` (and `--smoke panels build`) first.")
    lines = []
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(root)}")
    sums = ("\n".join(lines) + "\n").encode()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w") as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(root)))
        info = tarfile.TarInfo("EVAL_PANELS_SHA256SUMS")
        info.size = len(sums)
        tar.addfile(info, io.BytesIO(sums))
    size = Path(out).stat().st_size / 2**20
    panels = sorted({p.relative_to(base).parts[0] if p.relative_to(base).parts[0] != "_smoke"
                     else "_smoke/" + p.relative_to(base).parts[1] for p in files})
    log(f"bundle: {out} ({size:.1f} MB, {len(files)} files; panels: {', '.join(panels)})")
    return 0


def run_smoke(cfg, args, config_path, overrides):
    """Build + freeze a 3-book panel, score the base model and one run, collect."""
    from .collect import collect
    from .panel import build_panel, freeze_panel
    from .runs import base_run, discover_runs, run_record
    from .score import score

    build_panel(cfg, args.panel)
    freeze_panel(cfg, args.panel)
    score(cfg, base_run(cfg), args.panel, None, True, config_path, overrides)
    if args.run_dir:
        run = _run_from_dir(cfg, args.run_dir)
    else:
        registry = discover_runs(cfg, write=False)
        done = registry[registry["complete"]] if len(registry) else registry
        if not len(done):
            log("smoke: no finished training run found; scored the base model only")
            collect(cfg)
            return
        run = run_record(done.iloc[0].to_dict(), cfg)
    score(cfg, run, args.panel, None, True, config_path, overrides)
    tables = collect(cfg)
    summary = tables.get("summary")
    if summary is not None:
        cols = ["run_name", "checkpoint", "n_books", "reward_qwen.energy_distance", "rating.js",
                "ppl.ppl_token_weighted", "validity.support_valid_rate"]
        print(summary[[c for c in cols if c in summary]].to_string(index=False))
    log("smoke: finished. Inspect eval_root/_smoke/_collected before running the full study.")


if __name__ == "__main__":
    sys.exit(main())
