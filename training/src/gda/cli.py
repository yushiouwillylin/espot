"""Command line: the HPC driver. Every command resolves the same RunContext the notebook uses.

  gda plan     [--grid grids/x.txt]                       list the study's runs (and write a grid file)
  gda select   [--verify-legacy]                          build / verify review selections (CPU, seconds)
  gda prefetch                                            download the two pinned models (login node)
  gda train    --arm complete4 --replicate 1 --stage sft|grpo|all [--profile smoke|pilot]
  gda status   [--profile ...]                            which runs have committed adapters
  gda progress [--profile ...] [--arm A] [--replicate R] [--history N] [--project]
                                                          live progress; --project: hours per full run
  gda clean    [--profile ...] [--yes] [--remove-test-runs]
                                                          delete rolling checkpoints of finished stages
  gda where    --arm complete4 --replicate 1 [--profile ...]   print the run folder
  gda bundle   --out FILE.tar                             (Colab) tar exactly the panel files a cluster needs
  gda version                                             code + study fingerprints: must match across sites
  gda sft-continue --arm full64 --replicate R --to-epoch 2|3 [--check]
                                                          SFT-only ablation: 2+0 / 3+0 from the run's 1+0 adapter

Common: --study (default $GDA_STUDY, else nested_reps10), --env colab|insomnia|cluster|local, --set layer.key=value.
Test profiles: --profile smoke (8 books, toy sizes), --profile pilot (real recipe, capped steps);
--smoke is shorthand for --profile smoke. Test runs live in their own *_SMOKE / *_PILOT folders.
"""
from __future__ import annotations

import argparse
import os
import sys


def _common(p):
    p.add_argument("--study", default=os.environ.get("GDA_STUDY", "nested_reps10"),
                   help="study file in configs/study/ (default: $GDA_STUDY, set by scripts/slurm/package.env)")
    p.add_argument("--env", default=None, help="colab | insomnia | cluster | local (auto-detected)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="layer.key=value")
    p.add_argument("--profile", choices=["smoke", "pilot"], default=None)
    p.add_argument("--smoke", action="store_true", help="same as --profile smoke")


def _run_filter(p, required=False):
    p.add_argument("--arm", required=required)
    p.add_argument("--replicate", type=int, required=required)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gda", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); _common(p); p.add_argument("--grid")
    p = sub.add_parser("select"); _common(p); p.add_argument("--verify-legacy", action="store_true")
    p = sub.add_parser("prefetch"); _common(p)
    p = sub.add_parser("train"); _common(p); _run_filter(p, required=True)
    p.add_argument("--stage", choices=["sft", "grpo", "all"], default="all")
    p.add_argument("--allow-unsupported-gpu", action="store_true")
    p = sub.add_parser("status"); _common(p); _run_filter(p)
    p = sub.add_parser("progress"); _common(p); _run_filter(p)
    p.add_argument("--history", type=int, default=0, help="also print the last N progress lines per stage")
    p.add_argument("--project", action="store_true", help="project full-run hours from these runs' speed")
    p = sub.add_parser("clean"); _common(p); _run_filter(p)
    p.add_argument("--yes", action="store_true", help="actually delete (default: dry run)")
    p.add_argument("--remove-test-runs", action="store_true", help="delete whole *_SMOKE/*_PILOT run folders")
    p = sub.add_parser("where"); _common(p); _run_filter(p, required=True)
    p = sub.add_parser("bundle"); _common(p); p.add_argument("--out", required=True)
    p = sub.add_parser("version"); _common(p)
    p = sub.add_parser("sft-continue", help="SFT-only ablation: k+0 from the run's committed (k-1)+0 adapter")
    _common(p); _run_filter(p)
    p.add_argument("--to-epoch", type=int, choices=[2, 3], help="total SFT epochs after this step")
    p.add_argument("--check", action="store_true", help="no GPU: report which k+0 adapters are done/ready")
    p.add_argument("--verify-hashes", action="store_true", help="with --check: also re-hash the adapters")
    p.add_argument("--allow-unsupported-gpu", action="store_true")
    args = parser.parse_args(argv)
    profile = args.profile or ("smoke" if args.smoke else "")

    from gda import runtime_env
    from gda.config import build_context, load_yaml, parse_overrides, set_dotted
    from gda.study import expand, write_grid

    study_cfg = load_yaml(f"study/{args.study}")
    for key, value in parse_overrides(args.overrides):     # same study overrides build_context applies
        if key.startswith("study."):
            set_dotted(study_cfg, key[len("study."):], value)
    runs = expand(study_cfg)
    if getattr(args, "arm", None):
        runs = [r for r in runs if r.arm == args.arm]
    if getattr(args, "replicate", None):
        runs = [r for r in runs if r.replicate == args.replicate]
    if not runs:
        print("No run matches.")
        return 1

    def ctx_for(arm, replicate):
        return build_context(args.study, arm, replicate, env=args.env, overrides=args.overrides, profile=profile)

    if args.cmd == "plan":
        for r in runs:
            print(f"{r.arm:14s} rep{r.replicate:02d}  selection={r.seeds['selection']}  {r.block}")
        print(f"{len(runs)} runs; arms: {sorted({r.arm for r in runs})}")
        if args.grid:
            write_grid(runs, args.grid)
            print(f"grid written: {args.grid}")
        return 0

    if args.cmd == "version":
        # Two sites run the SAME study only if these match: same code+configs and same run list/seeds.
        from gda.config import stable_hash
        from gda.records import code_fingerprint
        ctx0 = ctx_for(runs[0].arm, runs[0].replicate)
        full = expand(study_cfg, recipe_hash=ctx0.run.recipe_hash)
        study_fp = stable_hash([[r.run_name, r.seeds] for r in full], 16)
        code = code_fingerprint()
        print(f"code      {code['code_sha256']}  ({code['files']} source/config files"
              + (f", git {code['git_commit'][:10]}" if code.get("git_commit") else "") + ")")
        print(f"study     {args.study} (seed name {study_cfg['study']})  {len(full)} runs  fingerprint {study_fp}")
        print(f"recipe    {study_cfg['recipe']}  hash {ctx0.run.recipe_hash}")
        ex = next(r for r in full if r.seeds["selection"] is not None)
        print(f"example   {ex.run_name}  selection seed {ex.seeds['selection']}")
        return 0

    if args.cmd == "where":
        print(ctx_for(runs[0].arm, runs[0].replicate).run_dir)
        return 0

    if args.cmd in ("status", "progress", "clean"):
        return _inspect(args, runs, ctx_for, profile)

    ctx = ctx_for(runs[0].arm, runs[0].replicate)
    runtime_env.apply(ctx.env)

    if args.cmd == "sft-continue":
        return _sft_continue(args, runs, ctx_for)

    if args.cmd == "bundle":
        from gda.data import load_panel, panel_source_files
        from gda.progress import write_bundle
        load_panel(ctx)                                   # full validation before shipping anything
        info = write_bundle(panel_source_files(ctx), ctx.paths.project_root, args.out)
        print(f"bundle: {info['out']} ({info['bytes'] / 2**30:.2f} GiB, {len(info['files'])} files)")
        for f in info["files"]:
            print("  ", f)
        return 0

    if args.cmd == "select":
        from gda.data import load_panel
        from gda.selection import family_for_seed, verify_legacy_family
        panel = load_panel(ctx)
        if args.verify_legacy:
            report = verify_legacy_family(ctx, panel.full_reviews)
            print(report)
            if not report["port_reproduces_saved_family"]:
                print("FAIL: the ported sampler does not reproduce the saved family.")
                return 1
        for seed in sorted({r.seeds["selection"] for r in runs if r.seeds["selection"] is not None}):
            _, info = family_for_seed(ctx, panel.reviews, seed, full_reviews=panel.full_reviews)
            print(f"selection seed {seed}: {info['source']} fingerprint {str(info['fingerprint'])[:16]}")
        return 0

    if args.cmd == "prefetch":
        from gda.models import resolve_model
        r = ctx.recipe
        for model_id, rev in [(r["model"]["id"], r["model"]["revision"]),
                              (r["reward"]["encoder"]["id"], r["reward"]["encoder"]["revision"])]:
            print(resolve_model(ctx, model_id, rev, stage=False))
        return 0

    from gda.pipeline import prepare, run_stage
    prep = prepare(ctx, allow_unsupported_gpu=args.allow_unsupported_gpu)
    run_stage(prep, args.stage)
    return 0


def _inspect(args, runs, ctx_for, profile) -> int:
    """status / progress / clean: read the run folders only (no torch, safe on a login node)."""
    from gda.progress import (STAGES, cleanable, du_bytes, fmt_duration, full_run_steps, progress_line,
                              project, read_history, remove, stage_state, steady_sec_per_step)
    from gda.records import adapter_complete

    rows = []
    for r in runs:
        c = ctx_for(r.arm, r.replicate)
        committed = {s: adapter_complete(c.run_dir / s / "final_adapter") for s in STAGES}
        rows.append((r, c, committed))

    if args.cmd == "status":
        for r, c, done in rows:
            print(f"{c.run_name:64s} sft={'done' if done['sft'] else '-':4s} grpo={'done' if done['grpo'] else '-'}")
        print(f"{sum(d['grpo'] for _, _, d in rows)}/{len(rows)} runs finished")
        return 0

    if args.cmd == "progress":
        speeds = {s: [] for s in STAGES}
        gpus = set()
        for r, c, done in rows:
            if not c.run_dir.exists():
                continue
            states = {s: stage_state(c.run_dir, s, done[s]) for s in STAGES}
            print(progress_line(c.run_name, states))
            for s in STAGES:
                hist = read_history(c.run_dir, s)
                sec = steady_sec_per_step(hist)
                if sec:
                    speeds[s].append(sec)
                    gpus.add(hist[-1].get("gpu"))
                if args.history and hist:
                    for h in hist[-args.history:]:
                        m = h.get("metrics") or {}
                        keep = {k: m[k] for k in ("loss", "reward", "reward_std", "grad_norm", "learning_rate",
                                                  "completions/mean_length") if k in m}
                        print(f"    {s} {h.get('status'):8s} step {h.get('step')}/{h.get('max_steps')} "
                              f"s/step {h.get('sec_per_step')} gpu {h.get('gpu_used_gib')} GiB {keep}")
        if not any(c.run_dir.exists() for _, c, _ in rows):
            print("No run folders yet.")
        if args.project:
            sec = {s: (sum(v) / len(v) if v else None) for s, v in speeds.items()}
            print(f"\nMeasured on {sorted(g for g in gpus if g) or ['?']}: "
                  + ", ".join(f"{s} {v:.2f} s/step" if v else f"{s} -" for s, v in sec.items()))
            real = _real_ctx(args, rows[0][0])            # full-size recipe, whatever profile was measured
            study_runs = _all_study_runs(args)
            arms = {}
            for r in study_runs:
                arms.setdefault(r.arm, full_run_steps(real.study, real.recipe, real.data, r.complete_k, r.rating_only))
            if not all(sec.values()):
                print("No steady speed measured yet for both stages (needs a run with progress history "
                      "past its warm-up, e.g. a finished pilot).")
                return 0
            table = project(sec, arms)
            total = 0.0
            print(f"{'arm':14s} {'sft steps':>9s} {'sft h':>6s} {'grpo steps':>10s} {'grpo h':>6s} {'total h':>7s} {'12h jobs':>8s}")
            for row in table:
                n = sum(1 for r in study_runs if r.arm == row["arm"])
                total += (row["total_hours"] or 0) * n
                print(f"{row['arm']:14s} {row['sft_steps']:9d} {row['sft_hours'] or '-':>6} {row['grpo_steps']:10d} "
                      f"{row['grpo_hours'] or '-':>6} {row['total_hours'] or '-':>7} {row['jobs_of_12h'] or '-':>8}")
            print(f"Whole study ({len(study_runs)} runs): about {total:.0f} GPU-hours "
                  f"({fmt_duration(total * 3600)}), excluding queue time.")
        return 0

    # clean
    if args.remove_test_runs:
        if not profile:
            print("--remove-test-runs needs --profile smoke or --profile pilot (real runs are never removed).")
            return 1
        targets = [c.run_dir for _, c, _ in rows if c.run_dir.exists()]
    else:
        targets = [p for _, c, done in rows for p in cleanable(c.run_dir, done)]
    size = sum(du_bytes(p) for p in targets)
    for p in targets:
        print(("deleting " if args.yes else "would delete ") + str(p))
    print(f"{len(targets)} paths, {size / 2**30:.2f} GiB" + ("" if args.yes else "  (dry run: add --yes)"))
    if args.yes and targets:
        remove(targets, rows[0][1].paths.project_root)
    return 0


def _sft_continue(args, runs, ctx_for) -> int:
    from gda import sft_continue as sc
    if args.check:                                   # login-node safe: no torch
        epochs = [args.to_epoch] if args.to_epoch else [2, 3]
        bad = 0
        for r in runs:
            c = ctx_for(r.arm, r.replicate)
            ident = sc.check_run_identity(c) if c.run_dir.exists() else [f"{c.run_dir} not found"]
            if ident:
                print(f"{c.run_name:52s} run folder: {ident[0]}")
                bad += 1
                continue
            for e in epochs:
                st = sc.status(c, e, verify_hashes=args.verify_hashes)
                print(st.line(c.run_name))
        return 1 if bad else 0
    if not args.to_epoch:
        print("--to-epoch 2|3 is required (or use --check).")
        return 1
    if len(runs) != 1:
        print("Give --arm and --replicate: one run per training process.")
        return 1
    from gda import runtime_env
    ctx = ctx_for(runs[0].arm, runs[0].replicate)
    runtime_env.apply(ctx.env)
    prep = sc.prepare_continuation(ctx, allow_unsupported_gpu=args.allow_unsupported_gpu)
    sc.run_continuation(prep, args.to_epoch)
    return 0



def _real_ctx(args, run):
    from gda.config import build_context
    return build_context(args.study, run.arm, run.replicate, env=args.env, overrides=args.overrides)


def _all_study_runs(args):
    from gda.config import load_yaml, parse_overrides, set_dotted
    from gda.study import expand
    cfg = load_yaml(f"study/{args.study}")
    for key, value in parse_overrides(args.overrides):
        if key.startswith("study."):
            set_dotted(cfg, key[len("study."):], value)
    return expand(cfg)


if __name__ == "__main__":
    sys.exit(main())
