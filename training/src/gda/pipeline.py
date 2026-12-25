"""The one code path both drivers use: the HPC CLI (gda.cli) and the Colab notebook.

prepare(ctx)  -> load the 01 panel, the review selection, the training view,
                 tokenizer, prompts, GPU plan; write the run records
run_sft(prep) -> masked SFT              (gda.sft)
run_grpo(prep)-> joint-output GRPO        (gda.grpo)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from gda.config import RunContext
from gda.data import FULL_PANEL, Panel, TrainingView, attach_texts, build_view, load_panel
from gda.prompts import RatingSchema, render_book_prompt, schema
from gda.selection import family_for_seed


@dataclass
class Prepared:
    ctx: RunContext
    schema: RatingSchema
    panel: Panel
    view: TrainingView
    tokenizer: object
    policy_path: Path
    reward_model_path: Path
    book_prompt: dict
    plan: object


def build_training_view(ctx: RunContext, panel: Panel, rs: RatingSchema) -> TrainingView:
    run = ctx.run
    if run.complete_k < FULL_PANEL:
        budgets = [int(k) for k in ctx.data["selection"]["budgets"]]
        if run.complete_k not in budgets:
            raise ValueError(f"complete_k={run.complete_k} is not one of the selection budgets {budgets}.")
        rows, info = family_for_seed(ctx, panel.reviews, run.seeds["selection"], full_reviews=panel.full_reviews)
        complete_rows = rows[str(run.complete_k)]
    else:
        complete_rows, info = None, {"selection_seed": None, "fingerprint": None, "source": "all 64 panel reviews"}
    view = build_view(panel.reviews, panel.items, complete_rows, run.complete_k, run.rating_only, rs, run.arm, info)
    return attach_texts(view, panel.texts_path)


def check_reward_encoder(ctx: RunContext, panel: Panel) -> None:
    enc = ctx.recipe["reward"]["encoder"]
    m = panel.embedding_manifest
    if str(m.get("model_id")) != enc["id"]:
        raise RuntimeError(f"Human embeddings were made with {m.get('model_id')}, recipe says {enc['id']}.")
    shape = tuple(map(int, m["embedding_shape"]))
    if shape[1] != int(enc["dim"]):
        raise RuntimeError(f"Embedding dim {shape[1]} != recipe dim {enc['dim']}.")
    payload = m.get("embedding_signature_payload", {})
    revision = m.get("model_revision") or m.get("revision") or payload.get("model_revision") or payload.get("revision")
    if revision and str(revision) != enc["revision"]:
        raise RuntimeError(f"Human embeddings used revision {revision}, recipe says {enc['revision']}.")


def prepare(ctx: RunContext, *, need_gpu: bool = True, allow_unsupported_gpu: bool = False,
            verbose: bool = True) -> Prepared:
    from gda.models import load_tokenizer, resolve_model
    from gda.records import save_run_tokenizer, write_run_records

    say = print if verbose else (lambda *a, **k: None)
    rs = schema(ctx.recipe["format"]["rating_mode"])
    say(f"[prepare] run {ctx.run_name}\n[prepare] run folder {ctx.run_dir}")
    panel = load_panel(ctx, verbose)
    check_reward_encoder(ctx, panel)
    view = build_training_view(ctx, panel, rs)
    say(f"[prepare] view {view.arm}: {len(view.records)} training records, "
        f"{int(view.records['trace_observed'].sum())} with text; selection {view.selection.get('source')}")

    policy_path = resolve_model(ctx, ctx.recipe["model"]["id"], ctx.recipe["model"]["revision"])
    enc = ctx.recipe["reward"]["encoder"]
    reward_path = resolve_model(ctx, enc["id"], enc["revision"])
    tok = load_tokenizer(policy_path)
    book_prompt = {str(i): render_book_prompt(tok, gp, rs)
                   for i, gp in zip(panel.prompts["item_key"], panel.prompts["generation_prompt"])}
    lengths = [len(x) for x in tok(list(book_prompt.values()), add_special_tokens=False)["input_ids"]]
    if max(lengths) > int(ctx.recipe["format"]["prompt_max_tokens"]):
        raise RuntimeError(f"A prompt has {max(lengths)} tokens > prompt_max_tokens; nothing is truncated.")
    say(f"[prepare] prompts: longest {max(lengths)} tokens, mean {sum(lengths) / len(lengths):.0f}")

    plan = None
    if need_gpu:
        from gda.gpu import plan_execution
        plan = plan_execution(ctx, allow_unsupported=allow_unsupported_gpu)
        say(f"[prepare] GPU {plan.gpu_name} {plan.memory_gib} GiB -> SFT {plan.sft_micro}x{plan.sft_accum}, "
            f"GRPO {plan.grpo_micro}x{plan.grpo_accum}, vLLM memory {plan.vllm_gpu_memory_utilization}, "
            f"Liger {plan.liger_sft}")
    write_run_records(ctx, panel, view, plan)
    save_run_tokenizer(ctx.run_dir, tok)
    return Prepared(ctx, rs, panel, view, tok, policy_path, reward_path, book_prompt, plan)


def run_stage(prep: Prepared, stage: str):
    from gda.records import adapter_complete, write_final_summary
    from gda.seeding import SCHEMA
    if stage not in ("sft", "grpo", "all"):
        raise ValueError("stage must be sft, grpo or all")
    out = {}
    if stage in ("sft", "all"):
        from gda.sft import run_sft
        out["sft"] = run_sft(prep)
    if stage in ("grpo", "all"):
        from gda.grpo import run_grpo
        out["grpo"] = run_grpo(prep)
    # One summary, built from what is committed on disk (re-running a finished stage never drops fields).
    run_dir = prep.ctx.run_dir
    committed = {f"{s}_final_adapter": str(run_dir / s / "final_adapter")
                 for s in ("sft", "grpo") if adapter_complete(run_dir / s / "final_adapter")}
    write_final_summary(prep.ctx, prep.view, {**committed, "seed_schema": SCHEMA,
                                              "plan": prep.plan.to_dict() if prep.plan else None})
    return out
