"""End-to-end CPU test on a synthetic project: panel build -> freeze -> generate (fake
backend) -> features (fake encoder) -> metrics -> paired -> collect.

GPU paths (vLLM, HF encoders, perplexity) are replaced by deterministic fakes; the
data plumbing, selection, metrics, markers and tables are the real code.
"""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

os.environ.setdefault("GDA_EVAL_TABLE_FALLBACK", "pickle")

import numpy as np
import pandas as pd

from gda_eval.common import json_dump, json_load, read_table, save_npy, write_marker, write_table
from gda_eval.config import load_config
from gda_eval.features import feature_specs


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 0
    all_special_ids = [0]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages) + "<|assistant|>"

    def encode(self, text, add_special_tokens=False):
        return [1 + (int(hashlib.md5(w.encode()).hexdigest(), 16) % 1000) for w in str(text).split()]

    def __call__(self, texts, **kwargs):
        return {"length": [len(str(t).split()) for t in texts]}


def fake_vector(text, dim, salt):
    seed = int(hashlib.sha256(f"{salt}|{text}".encode()).hexdigest()[:8], 16)
    v = np.random.default_rng(seed).normal(size=dim)
    return v / np.linalg.norm(v)


def fake_encode(cfg):
    def encode(populations, out_paths):
        for name, spec, kind in feature_specs(cfg):
            for pop, texts in populations.items():
                if kind == "embedding":
                    values = np.stack([fake_vector(t, 16, name) for t in texts]).astype("float16")
                elif kind == "categorical":
                    raw = np.stack([np.abs(fake_vector(t, 5, name)) + 0.05 for t in texts])
                    values = (raw / raw.sum(1, keepdims=True)).astype("float32")
                else:
                    values = np.stack([(fake_vector(t, 28, name) + 1) / 2 for t in texts]).clip(0, 1).astype("float32")
                save_npy(values, out_paths[(name, pop)])
    return encode


def make_dataset(root, scope, splits, n_reviews=64, start_row=0):
    """splits: {split: [item_key or (item_key, book_id)]}. Writes prompt_<split> + prompt_all."""
    folder = root / "data" / "goodreads" / "processed" / "incomplete_trace_fixed_panel" / scope / "K64_test"
    (folder / "prompts").mkdir(parents=True)
    (folder / "canonical").mkdir(parents=True)
    old_root = "/content/drive/MyDrive/X/data/goodreads/processed/incomplete_trace_fixed_panel/" + scope + "/K64_test"
    paths = {"dataset_root": old_root}
    rng = np.random.default_rng(len(scope))
    rows, idx, everything = [], start_row, []
    for split, items in splits.items():
        prompts = []
        for entry in items:
            item, book = entry if isinstance(entry, tuple) else (entry, f"b{entry}")
            prompts.append({"item_key": item, "book_id": book,
                            "generation_prompt": f"Title: Book {item}\nAuthor: A\n### Task\nold"})
            for j in range(n_reviews):
                rating = int(rng.choice([1, 2, 3, 4, 5], p=[.08, .07, .2, .35, .3]))
                rows.append({"canonical_row_idx": idx, "item_key": item, "split": split, "rating": rating,
                             "review_text": f"Human review {j} of {item} with words "
                                            + " ".join(f"w{int(x)}" for x in rng.integers(0, 40, 6)),
                             "review_policy_tokens": 20, "title": f"Book {item}"})
                idx += 1
        everything += prompts
        with open(folder / "prompts" / f"prompt_{split}.jsonl", "w") as f:
            for row in prompts:
                f.write(json.dumps(row) + "\n")
        paths[f"prompt_{split}"] = old_root + f"/prompts/prompt_{split}.jsonl"
    with open(folder / "prompts" / "prompt_all.jsonl", "w") as f:
        for row in everything:
            f.write(json.dumps(row) + "\n")
    paths["prompt_all"] = old_root + "/prompts/prompt_all.jsonl"
    paths["restricted_full_human_reviews"] = old_root + "/canonical/human_reviews.parquet"
    write_table(pd.DataFrame(rows), folder / "canonical" / "human_reviews.parquet")
    manifest = {"scope_name": scope, "canonical_review_fingerprint": f"fp_{scope}",
                "fixed_panel_design": {"max_review_text_policy_tokens": 512}, "paths": paths}
    json_dump(manifest, folder / "dataset_manifest.json")
    return folder, idx


def make_run(root, name, arm, replicate):
    run = root / "runs" / name
    for rel in ("sft/final_adapter", "permanent_epoch_adapters/grpo/epoch_2p00"):
        (run / rel).mkdir(parents=True)
        (run / rel / "adapter_config.json").write_text(json.dumps({"r": 8}))
        (run / rel / "adapter_model.safetensors").write_bytes(os.urandom(64))
    json_dump({"dataset": {"canonical_review_fingerprint": "fp_stratified"},
               "experiment_config": {"study": "nested_reps10_v1", "arm": arm, "replicate": replicate,
                                     "rating_target": {"mode": "grouped_3"},
                                     "materialization": {"visible_texts_per_book": int(arm.replace("complete", ""))}}},
              run / "run_contract.json")
    return run


def run():
    tmp = Path(tempfile.mkdtemp(prefix="gda_eval_test_"))
    try:
        strat_train = [f"t{i:03d}" for i in range(12)]
        strat_items = [f"s{i:03d}" for i in range(12)]
        strat_dir, next_row = make_dataset(tmp, "stratified", {"train": strat_train, "test": strat_items})
        # genre pool: 6 new test books, 2 that are stratified TRAIN books (one by item_key, one only by
        # book_id), 1 that is a stratified TEST book (allowed), and 4 genre-train books (allowed)
        poetry_test = [f"p{i:03d}" for i in range(6)] + ["t000", ("p_dup", "bt001"), ("p_s000", "bs000")]
        poetry_train = [f"q{i:03d}" for i in range(4)]
        poetry_dir, _ = make_dataset(tmp, "poetry", {"test": poetry_test, "train": poetry_train},
                                     start_row=next_row)
        imported = tmp / "eval_results" / "old" / "full" / "selected_books.json"
        json_dump({"item_keys": strat_items[:8]}, imported)
        cfg = load_config(None, [f"project_root={tmp}", "ppl.enabled=false", "metrics.bootstrap_reps=300",
                                 "generation.valid_per_book=16", "generation.validity_attempts=16",
                                 "generation.first_round_attempts=18", "vllm.books_per_chunk=3"])
        assert cfg["case_study_budget"] == 64 and cfg["training_reference"]["splits"] == ["train"]
        cfg["panels"] = {
            "stratified": {"dataset": str(strat_dir), "pool_splits": ["test"], "budgets": "all",
                           "selection": {"mode": "import", "path": str(imported)}},
            "poetry": {"dataset": str(poetry_dir), "pool_splits": "all", "budgets": [64],
                       "selection": {"mode": "hash_subset", "n": 200, "seed": 123, "allow_fewer": True}},
        }
        from gda_eval.panel import Panel, build_panel, freeze_panel, select_items, summarize_panels
        tok = FakeTokenizer()
        meta = build_panel(cfg, "stratified", tokenizer=tok)
        assert meta["n_books"] == 8 and meta["selection"]["mode"] == "import" and meta["in_domain"]
        assert meta["training_overlap"]["excluded_books"] == 0 and meta["pool_splits"] == ["test"]
        meta_p = build_panel(cfg, "poetry", tokenizer=tok)
        assert meta_p["pool_splits"] == ["test", "train"], meta_p["pool_splits"]       # prompt_all ignored
        assert meta_p["training_overlap"]["excluded_books"] == 2, meta_p["training_overlap"]
        assert meta_p["training_overlap"]["matched_by"]["book_id"] >= 2
        assert meta_p["n_books"] == 11 and meta_p["selection"]["pool_short"], meta_p["selection"]
        assert meta_p["selected_by_split"] == {"test": 7, "train": 4} and not meta_p["in_domain"]
        books_p = Panel(cfg, "poetry").books
        assert not {"t000", "p_dup"} & set(books_p["item_key"]) and "p_s000" in set(books_p["item_key"])
        assert len(Panel(cfg, "poetry").human) == 11 * 64
        try:
            select_items(cfg, "x", {"selection": {"mode": "hash_subset", "n": 50}}, ["a", "b"], "test")
            raise AssertionError("expected ValueError without allow_fewer")
        except ValueError:
            pass
        # same rule as notebook 03's prepared_subset_v1, stable under input order
        a, _ = select_items(cfg, "x", {"selection": {"mode": "hash_subset", "n": 3}}, list("abcdefg"), "test")
        b, _ = select_items(cfg, "x", {"selection": {"mode": "hash_subset", "n": 3}}, list("gfedcba"), "test")
        assert a == b and len(a) == 3
        from gda_eval.panel import prompt_signature
        assert meta_p["prompt_template_headers"] == ["### Task"]
        assert prompt_signature(["a\n### Task\nx", "b\n### Task\n# 1 favourite"]) == ("### Task",)
        assert prompt_signature(["### Task"]) != prompt_signature(["### Instructions"])
        for name in ("stratified", "poetry"):
            freeze_panel(cfg, name, encode_fn=fake_encode(cfg))
        panel = Panel(cfg, "stratified")
        assert panel.frozen and set(panel.bandwidths()) == {"reward_qwen", "heldout_bge_m3", "heldout_e5"}
        baseline = read_table(panel.dir / "features" / "human_split_half.parquet")
        assert len(baseline) == 8 and baseline["reward_qwen.energy_distance"].notna().all()
        summary_p, overlap_p = summarize_panels(cfg)
        assert overlap_p["shared_books"].tolist() == [1], overlap_p
        assert summary_p.set_index("panel").loc["poetry", "training_books_excluded"] == 2

        # runs
        runs = [make_run(tmp, f"nested_reps10_v1_complete{n}_rep{r:02d}_abcd", f"complete{n}", r)
                for n in (8, 64) for r in (1, 2, 3)]
        (tmp / "runs" / "nested_reps10_v1_complete4_rep01_x_SMOKE").mkdir()
        from gda_eval.runs import discover_runs, run_record, runs_for_panel, base_run
        registry = discover_runs(cfg)
        assert len(registry) == 6 and registry["complete"].all()
        assert len(runs_for_panel(cfg, registry, "poetry")) == 3
        assert len(runs_for_panel(cfg, registry, "stratified")) == 6
        from gda_eval.cli import _assigned
        assert _assigned(cfg, "poetry", {"arm": "complete64", "budget": 64})
        assert not _assigned(cfg, "poetry", {"arm": "complete8", "budget": 8})

        from gda_eval.generate import FakeBackend, generate_checkpoint
        from gda_eval import score as S
        backend = FakeBackend(invalid_rate=0.15)
        lengths = lambda texts: np.asarray([len(t.split()) for t in texts])

        def score_fake(run_rec, panel_name):
            p = Panel(cfg, panel_name)
            out = S.output_dir(cfg, panel_name, run_rec["run_name"])
            out.mkdir(parents=True, exist_ok=True)
            json_dump({"run": run_rec, "panel_hash": p.meta["panel_hash"],
                       "config_fingerprint": S.config_fingerprint(cfg)}, out / "run_info.json")
            for i, (label, path) in enumerate(run_rec["checkpoints"].items()):
                lora = (label, i + 1, path) if path else None
                target = out / label / "generations.parquet"
                frame = generate_checkpoint(backend, cfg, p.schema, p.books, run_rec["replicate"], target,
                                            lengths, 512, lora=lora, label=label)
                assert frame.groupby("item_key")["selected"].sum().eq(16).all()
                write_marker(out / label / "GEN_DONE.json", [target])
                # fake perplexity output in the real schema
                from gda_eval.ppl import nll_frame
                rng = np.random.default_rng(i)
                fake_examples = [{"n_tokens": int(n)} for n in rng.integers(20, 200, len(p.human))]
                sums = np.asarray([e["n_tokens"] for e in fake_examples]) * rng.uniform(2.5, 3.0, len(p.human))
                write_table(nll_frame(p.human, fake_examples, sums), out / label / "human_nll.parquet")
            S.stage_features(cfg, run_rec, p, out, encode_fn=fake_encode(cfg))
            S.run_stage(cfg, run_rec, panel_name, "metrics")
            return out

        out = score_fake(base_run(cfg), "stratified")
        bm = read_table(out / "base" / "book_metrics.parquet")
        assert len(bm) == 8 and bm["validity.n_selected"].eq(16).all()
        for row in registry.itertuples(index=False):
            rec = run_record(row._asdict(), cfg)
            out = score_fake(rec, "stratified")
            paired = pd.read_csv(out / "paired" / "paired_marginal.csv")
            assert {"reward_qwen.energy_distance", "rating.js", "sentiment5.vector_energy"} <= set(paired["metric"])
            assert paired["n_paired_books"].eq(8).all()
            pc = pd.read_csv(out / "paired" / "paired_conditional.csv")
            assert set(pc["scope"]) <= {"conditional", "conditional_all_targets"}
            if rec["budget"] == 64:
                score_fake(rec, "poetry")

        # common random numbers: same replicate -> same seeds for sft and rlda2
        g1 = read_table(out / "sft" / "generations.parquet")
        g2 = read_table(out / "rlda2" / "generations.parquet")
        first = g1[g1["round"] == 0].groupby("item_key")["generation_seed"].first()
        assert first.equals(g2[g2["round"] == 0].groupby("item_key")["generation_seed"].first())

        # CLI plumbing: re-run the metrics stage of one run through the command line.
        import yaml
        from gda_eval.cli import main as cli_main
        cfg_file = tmp / "eval_test.yaml"
        cfg_file.write_text(yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}))
        target = S.output_dir(cfg, "stratified", registry.iloc[0]["run_name"])
        (target / "DONE.json").unlink()
        (target / "sft" / "book_metrics.parquet").unlink()
        assert cli_main(["--config", str(cfg_file), "stage", "--stage", "metrics", "--panel", "stratified",
                         "--run-dir", registry.iloc[0]["run_dir"]]) == 0
        assert (target / "DONE.json").is_file() and (target / "sft" / "book_metrics.parquet").is_file()
        assert cli_main(["--config", str(cfg_file), "pending", "--no-base"]) == 0

        from gda_eval.collect import collect
        tables = collect(cfg)
        coll = cfg.eval_root / "_collected"
        summary = pd.read_csv(coll / "run_summary.csv")
        assert set(summary["checkpoint"]) == {"base", "sft", "rlda2"}
        assert summary["ppl.ppl_token_weighted"].between(np.exp(2.4), np.exp(3.1)).all()
        pw = pd.read_csv(coll / "paired_within_run.csv")
        assert pw.loc[pw.metric == "ppl.nll_token_weighted", "ppl_ratio_candidate_over_reference"].notna().all()
        cons = pd.read_csv(coll / "seed_consistency.csv")
        row = cons[(cons.panel == "stratified") & (cons.budget == 64) & (cons.metric == "reward_qwen.energy_distance")
                   & (cons.scope == "marginal")]
        assert len(row) == 1 and int(row["n_replicates"].iloc[0]) == 3
        assert (coll / "human_baseline.csv").is_file() and (coll / "conditional_matched.parquet").is_file()
        vc = pd.read_csv(coll / "variance_components.csv")
        q = vc[(vc.panel == "stratified") & (vc.budget == 64) & (vc.metric == "reward_qwen.energy_distance")]
        assert set(q["quantity"]) == {"level:sft", "level:rlda2", "delta:rlda2-sft"}, set(q["quantity"])
        r = q.iloc[0]
        assert abs(r.share_seed + r.share_book + r.share_residual - 1) < 1e-9 and r.n_seeds == 3 and r.n_books == 8
        assert (coll / "compute_summary.csv").is_file() and (coll / "panels_summary.csv").is_file()
        runs_csv = pd.read_csv(coll / "runs.csv")
        assert runs_csv["seconds_metrics"].notna().all()

        # two-way decomposition recovers known components
        from gda_eval.collect import two_way_components
        rng = np.random.default_rng(0)
        x = (rng.normal(0, 2.0, (400, 1)) + rng.normal(0, 0.5, (1, 40)) + rng.normal(0, 1.0, (400, 40)))
        comp = two_way_components(x)
        assert abs(comp["sd_book"] - 2.0) < 0.25 and abs(comp["sd_seed"] - 0.5) < 0.2 and abs(comp["sd_residual"] - 1) < 0.05

        try:
            import matplotlib  # noqa: F401
            have_mpl = True
        except ImportError:      # e.g. the training venv on the cluster: figures are made on Colab
            have_mpl = False
            print("matplotlib missing: skipping the figures part of the test")
        from gda_eval.figures import make_all
        if have_mpl:
            make_all(cfg)
        for name in (() if not have_mpl else ("table_main_stratified_n64.csv", "table_main_stratified_n64.tex",
                     "table_validity_stratified_n64.csv", "table_robustness_stratified_n64.csv",
                     "table_genres_n64.csv", "table_variance_stratified.csv", "examples_stratified_n64.csv",
                     "reward_vs_heldout_stratified.csv", "energy_components_stratified_n64.csv")):
            assert (coll / name).is_file(), name
        for name in (() if not have_mpl else ("fig_rating_mixture_stratified_n64", "fig_conditional_deltas_stratified_n64",
                     "fig_energy_components_stratified_n64", "fig_budget_curves_stratified",
                     "fig_seed_consistency_stratified", "fig_reward_vs_heldout_stratified",
                     "fig_variance_stratified", "fig_genre_deltas_n64")):
            assert (coll / "figures" / f"{name}.png").is_file(), name
        if have_mpl:
            main = pd.read_csv(coll / "table_main_stratified_n64.csv")
            assert main["n_replicates"].eq(3).all() and main["human_split_half"].notna().any()
            genres = pd.read_csv(coll / "table_genres_n64.csv")
            assert set(genres["panel"]) == {"stratified", "poetry"}
            ex = pd.read_csv(coll / "examples_stratified_n64.csv")
            assert {"human", "base", "sft (rep 1)", "rlda2 (rep 1)"} <= set(ex["source"])

        # model folders in the training repo's layout: base_models/<org>__<name>__<rev12>
        from gda_eval.models import resolve_model_path
        def fake_model(folder):
            folder.mkdir(parents=True)
            (folder / "config.json").write_text("{}")
            (folder / "model.safetensors").write_bytes(b"0")
        fake_model(tmp / "base_models" / "Org__M__abcdef123456")
        assert resolve_model_path(cfg, "Org/M", None, "abcdef1234567890").name == "Org__M__abcdef123456"
        assert resolve_model_path(cfg, "Org/M").name == "Org__M__abcdef123456"
        fake_model(tmp / "base_models" / "Org__M__0123456789ab")
        try:
            resolve_model_path(cfg, "Org/M")
            raise AssertionError("expected ambiguity error with two revisions and none configured")
        except RuntimeError:
            pass

        # panel bundle for the cluster: tar + checksums, no features/
        import tarfile
        bundle = tmp / "eval_panels_bundle.tar"
        assert cli_main(["--config", str(cfg_file), "panels", "bundle", "--out", str(bundle)]) == 0
        names = tarfile.open(bundle).getnames()
        assert "EVAL_PANELS_SHA256SUMS" in names and "eval_panels/rlda_v1/stratified/panel.json" in names
        assert not any("/features/" in n for n in names)

        # runs still being trained (grpo/ without final_adapter) are not picked up
        unfinished = make_run(tmp, "nested_reps10_v1_complete64_rep09_abcd", "complete64", 9)
        (unfinished / "grpo" / "checkpoint-40").mkdir(parents=True)
        from gda_eval.runs import describe_run
        assert not describe_run(cfg, unfinished)["complete"]

        # storage: generated embeddings are dropped after scoring when keep_generated_embeddings=false
        rec = run_record(registry.iloc[1].to_dict(), cfg)
        out = S.output_dir(cfg, "stratified", rec["run_name"])
        lean = {**cfg, "storage": {"keep_generated_embeddings": "false"}}
        removed = S.prune_generated_embeddings(lean, rec, out)
        assert removed and not (out / "sft" / "features" / "reward_qwen.npy").exists()
        assert (out / "sft" / "features" / "rows.parquet").is_file() and (out / "sft" / "FEAT_PRUNED.json").is_file()
        assert (out / "sft" / "features" / "sentiment5.npy").is_file()      # classifier outputs stay
        assert cli_main(["--config", str(cfg_file), "status"]) == 0
        assert cli_main(["--config", str(cfg_file), "doctor"]) == 1      # synthetic project has no models

        # panels frozen under another torch/transformers are refused by the features stage
        frozen_path = Panel(cfg, "stratified").dir / "features" / "FROZEN.json"
        frozen = json_load(frozen_path)
        assert "versions" in frozen and set(frozen["versions"]) == {"torch", "transformers"}
        json_dump({**frozen, "versions": {"torch": "0.0-other", "transformers": None}}, frozen_path)
        rec = run_record(registry.iloc[0].to_dict(), cfg)
        try:
            S.stage_features(cfg, rec, Panel(cfg, "stratified"), S.output_dir(cfg, "stratified", rec["run_name"]))
            raise AssertionError("expected a refusal for a panel frozen in another environment")
        except RuntimeError as exc:
            assert "frozen" in str(exc)
        json_dump(frozen, frozen_path)
        print("CPU pipeline: OK", {k: len(v) for k, v in tables.items()})
        return tmp, cfg
    except Exception:
        print("test dir kept at", tmp)
        raise


if __name__ == "__main__":
    tmp, cfg = run()
    if os.environ.get("KEEP") != "1":
        shutil.rmtree(tmp)
