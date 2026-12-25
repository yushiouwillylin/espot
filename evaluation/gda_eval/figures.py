"""Paper tables and figures from eval_root/_collected/ (static PDF + PNG, CSV + TeX).

Everything is drawn from the collected tables, so figures can be restyled or rebuilt
without touching GPU outputs. Replicates are always visible: thin lines or small dots
per replicate, a bold mark for the mean over replicates. "Case study" outputs use one
training budget (`case_study_budget`, default 64 complete reviews per book); files are
tagged `<panel>_n<budget>`.

Tables
  table_main_<panel>_n64            Base / SFT / SFT+RLDA (mean ± SD over replicates), improvement,
                                    replicates improved, human split-half reference
  table_validity_<panel>_n64        output validity, top-up cost, duplicates, length (appendix)
  table_robustness_<panel>_n64      the RLDA effect under every encoder x kernel x bandwidth
  table_genres_n64                  per genre panel: SFT, RLDA, relative change, replicates improved
  table_variance_<panel>            where the uncertainty of the reported mean comes from
  examples_<panel>_n64.csv          first valid reviews of a few books (base/SFT/RLDA/human)
  reward_vs_heldout_<panel>.csv     per (budget, replicate) relative change in each embedding space
Figures
  fig_rating_mixture_<panel>_n64    mean within-book low/neutral/high shares
  fig_conditional_deltas_<panel>_n64  RLDA - SFT per rating group and encoder
  fig_book_scatter_<panel>_n64_repK per-book Qwen energy, SFT vs SFT+RLDA
  fig_energy_components_<panel>_n64 Delta energy = 2 Delta d(gen,human) - Delta d(gen,gen), per encoder
  fig_budget_curves_<panel>         energy vs complete-review budget, three encoders
  fig_seed_consistency_<panel>      per-replicate RLDA - SFT at every budget
  fig_reward_vs_heldout_<panel>     reward-space change vs held-out-space change (Goodhart check)
  fig_variance_<panel>              seed / book / residual share of the variance of the mean delta
  fig_genre_deltas_n64              relative change per genre panel (+ in-domain panel)
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .common import log, read_table, stable_hash, write_csv

# Validated default palette (dataviz reference instance, light mode).
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SFT_COLOR, RLDA_COLOR, THIRD = "#2a78d6", "#eb6834", "#1baf7a"
LOW, NEUTRAL, HIGH = "#e34948", "#c3c2b7", "#2a78d6"   # diverging pair, gray midpoint
BUDGET_RAMP = ["#bcd5f3", "#86b3ea", "#4f91e0", "#2a78d6", "#1b558f", "#123a63"]  # ordinal, light -> dark

ENCODERS = [("reward_qwen", "Qwen3-Emb (reward space)"), ("heldout_bge_m3", "BGE-M3"), ("heldout_e5", "E5")]
TABLE_METRICS = [
    ("Text distribution", "reward_qwen.energy_distance", "Qwen energy discrepancy"),
    ("Text distribution", "heldout_bge_m3.energy_distance", "BGE-M3 energy discrepancy"),
    ("Text distribution", "heldout_e5.energy_distance", "E5 energy discrepancy"),
    ("Text distribution", "reward_qwen.joint_rbf_h1", "Joint rating-text MMD (Qwen, RBF)"),
    ("Text distribution", "ppl.ppl_token_weighted", "Human-text perplexity"),
    ("Rating and length", "rating.js", "Rating JS"),
    ("Rating and length", "rating.w1", "Rating $W_1$"),
    ("Rating and length", "length.w1", "Length $W_1$"),
    ("Interpretable attributes", "sentiment5.vector_energy", "Sentiment-vector energy"),
    ("Interpretable attributes", "emotions.vector_energy", "Emotion-vector energy"),
]
VALIDITY_METRICS = [
    ("validity.support_valid_rate", "Support-valid rate (first 64 attempts)", "up"),
    ("validity.strict_json_rate", "Strict JSON rate", "up"),
    ("validity.format_recovered_rate", "Format recovered", "down"),
    ("validity.length_truncated_rate", "Length truncated", "down"),
    ("validity.overlength_rate", "Over the review-length support", "down"),
    ("validity.genuine_invalid_rate", "Genuinely invalid", "down"),
    ("validity.n_attempts_total", "Attempts per book to reach the valid target", "down"),
    ("surface.duplicate_rate", "Duplicate-review rate", "down"),
    ("length.gen_mean_words", "Mean review length (words)", "none"),
]


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 1.5,
    })
    return plt


def _save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    import matplotlib.pyplot as plt
    plt.close(fig)
    log(f"figure: {out / name}.png")


def _load(cfg):
    root = cfg.eval_root / "_collected"
    tables = {"root": root}
    for name in ("run_summary", "paired_within_run", "paired_conditional", "seed_consistency",
                 "rating_props", "human_baseline", "runs", "variance_components"):
        path = root / f"{name}.csv"
        tables[name] = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    path = root / "book_metrics.parquet"
    tables["books"] = read_table(path) if path.is_file() else pd.DataFrame()
    return tables


def _case(frame, budget, arm=None):
    """Rows of one training configuration (budget, optionally a named arm)."""
    if frame.empty or "budget" not in frame:
        return frame.iloc[0:0] if len(frame.columns) else frame
    q = frame[frame["arm"] == arm] if arm else frame[pd.to_numeric(frame["budget"], errors="coerce") == budget]
    arms = q["arm"].dropna().unique()
    if len(arms) > 1:
        raise ValueError(f"budget {budget} matches several arms {sorted(arms)}; pass --arm")
    return q


def _label(tag):
    return f"budget {tag[1:]}" if tag.startswith("n") and tag[1:].isdigit() else tag


def _rel(delta, reference):
    return np.where(np.asarray(reference, float) != 0, 100 * np.asarray(delta, float) / np.asarray(reference, float),
                    np.nan)


def _fmt(value, digits):
    return "--" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def _digits(metric):
    return 2 if metric.startswith(("ppl", "length", "validity.n_")) else 4


# ------------------------------------------------------------ tables
def main_table(cfg, t, panel, budget, arm, tag):
    ref, cand = cfg["comparison"]["reference"], cfg["comparison"]["candidate"]
    s = t["run_summary"]
    base = s[(s.panel == panel) & (s.checkpoint == "base")]
    runs = _case(s[s.panel == panel], budget, arm)
    floor = t["human_baseline"]
    floor = floor[floor.panel == panel] if len(floor) else floor
    rows = []
    for group, metric, label in TABLE_METRICS:
        if metric not in s:
            continue
        wide = runs.pivot_table(index="replicate", columns="checkpoint", values=metric)
        if ref not in wide or cand not in wide:
            continue
        pct = 100 * (wide[ref] - wide[cand]) / wide[ref]
        rows.append({"group": group, "metric": metric, "label": label,
                     "base": float(base[metric].iloc[0]) if len(base) else np.nan,
                     "sft_mean": wide[ref].mean(), "sft_sd": wide[ref].std(),
                     "rlda_mean": wide[cand].mean(), "rlda_sd": wide[cand].std(),
                     "improvement_pct_mean": pct.mean(), "improvement_pct_sd": pct.std(),
                     "n_replicates": int(len(wide)), "n_improved": int((wide[cand] < wide[ref]).sum()),
                     "human_split_half": (float(floor[metric].iloc[0]) if len(floor) and metric in floor
                                          else np.nan)})
    table = pd.DataFrame(rows)
    out = t["root"]
    write_csv(table, out / f"table_main_{panel}_{tag}.csv")
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Metric & Base & SFT & SFT+RLDA & Improvement (\%) & Improved & Human halves \\", r"\midrule"]
    for group, block in table.groupby("group", sort=False):
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{group}}}}} \\")
        for r in block.itertuples(index=False):
            d = _digits(r.metric)
            lines.append(f"{r.label} $\\downarrow$ & {_fmt(r.base, d)} & {_fmt(r.sft_mean, d)} $\\pm$ "
                         f"{_fmt(r.sft_sd, d)} & {_fmt(r.rlda_mean, d)} $\\pm$ {_fmt(r.rlda_sd, d)} & "
                         f"${r.improvement_pct_mean:+.1f} \\pm {r.improvement_pct_sd:.1f}$ & "
                         f"{r.n_improved}/{r.n_replicates} & {_fmt(r.human_split_half, d)} \\\\")
        lines.append(r"\addlinespace[3pt]")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"% Human halves: the same metric between two disjoint halves (32 vs 32) of each book's human",
              r"% reviews. Energy/MMD use unbiased within-sample terms, so this is ~0 up to noise; plug-in",
              r"% metrics (rating JS/W1, length W1) are biased upward at n = 32, so their floor is conservative."]
    (out / f"table_main_{panel}_{tag}.tex").write_text("\n".join(lines) + "\n")
    log(f"table: {out / f'table_main_{panel}_{tag}.csv'}")
    return table


def validity_table(cfg, t, panel, budget, arm, tag):
    ref, cand = cfg["comparison"]["reference"], cfg["comparison"]["candidate"]
    s = t["run_summary"]
    base = s[(s.panel == panel) & (s.checkpoint == "base")]
    runs = _case(s[s.panel == panel], budget, arm)
    rows = []
    for metric, label, direction in VALIDITY_METRICS:
        if metric not in s:
            continue
        row = {"metric": metric, "label": label, "better": direction,
               "base": float(base[metric].iloc[0]) if len(base) else np.nan}
        for ckpt, name in ((ref, "sft"), (cand, "rlda")):
            v = runs[runs.checkpoint == ckpt][metric]
            row[f"{name}_mean"], row[f"{name}_sd"], row[f"{name}_min"] = v.mean(), v.std(), v.min()
        rows.append(row)
    table = pd.DataFrame(rows)
    write_csv(table, t["root"] / f"table_validity_{panel}_{tag}.csv")
    lines = [r"\begin{tabular}{lccc}", r"\toprule", r"Quantity & Base & SFT & SFT+RLDA \\", r"\midrule"]
    for r in table.itertuples(index=False):
        d = 1 if r.metric.endswith(("n_attempts_total", "mean_words")) else 3
        lines.append(f"{r.label} & {_fmt(r.base, d)} & {_fmt(r.sft_mean, d)} $\\pm$ {_fmt(r.sft_sd, d)} & "
                     f"{_fmt(r.rlda_mean, d)} $\\pm$ {_fmt(r.rlda_sd, d)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (t["root"] / f"table_validity_{panel}_{tag}.tex").write_text("\n".join(lines) + "\n")
    return table


def robustness_table(cfg, t, panel, budget, arm, tag):
    """The marginal RLDA effect under every embedding x discrepancy x bandwidth choice."""
    c = t["seed_consistency"]
    if c.empty:
        return pd.DataFrame()
    c = _case(c[(c.panel == panel) & (c.scope == "marginal")], budget, arm)
    pattern = re.compile(r"^(energy_distance|(rbf|imq)_h[0-9p.]+|joint_(rbf|imq)_h1)$")
    rows = []
    for enc, title in ENCODERS:
        q = c[c.representation == enc]
        for r in q.itertuples(index=False):
            name = r.metric.split(".", 1)[1]
            if not pattern.match(name):
                continue
            rows.append({"encoder": enc, "encoder_label": title, "discrepancy": name,
                         "mean_pct_improvement": r.mean_pct_improvement, "sd_pct_improvement": r.sd_pct_improvement,
                         "n_improved": int(r.n_improved), "n_ci_below_zero": int(r.n_ci_below_zero),
                         "n_replicates": int(r.n_replicates)})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    order = {n: i for i, n in enumerate(["energy_distance"])}
    table["_o"] = table["discrepancy"].map(lambda n: (order.get(n, 1), n))
    table = table.sort_values(["encoder", "_o"]).drop(columns="_o")
    write_csv(table, t["root"] / f"table_robustness_{panel}_{tag}.csv")
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Embedding & Discrepancy & Improvement (\%) & Improved & Book-CI excludes 0 \\", r"\midrule"]
    for r in table.itertuples(index=False):
        lines.append(f"{r.encoder_label} & {r.discrepancy.replace('_', ' ')} & ${r.mean_pct_improvement:+.1f} "
                     f"\\pm {r.sd_pct_improvement:.1f}$ & {r.n_improved}/{r.n_replicates} & "
                     f"{r.n_ci_below_zero}/{r.n_replicates} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (t["root"] / f"table_robustness_{panel}_{tag}.tex").write_text("\n".join(lines) + "\n")
    return table


def genre_table(cfg, t, budget, arm, tag, metric="reward_qwen.energy_distance"):
    p = t["paired_within_run"]
    if p.empty:
        return pd.DataFrame()
    p = _case(p[(p.scope == "marginal") & (p.metric == metric)], budget, arm).copy()
    if p.empty:
        return pd.DataFrame()
    p["rel"] = _rel(p["delta"], p["reference_mean"])
    rows = []
    ref_panel = (cfg.get("training_reference") or {}).get("panel", "stratified")
    for panel, g in p.groupby("panel"):
        rows.append({"panel": panel, "in_domain": panel == ref_panel, "n_books": int(g["n_paired_books"].median()),
                     "sft_mean": g["reference_mean"].mean(), "rlda_mean": g["candidate_mean"].mean(),
                     "rel_change_pct_mean": g["rel"].mean(), "rel_change_pct_sd": g["rel"].std(),
                     "n_improved": int((g["delta"] < 0).sum()), "n_ci_below_zero": int((g["ci_high"] < 0).sum()),
                     "n_replicates": int(len(g)),
                     "fraction_books_improved_mean": g["fraction_books_candidate_better"].mean()})
    table = pd.DataFrame(rows).sort_values(["in_domain", "rel_change_pct_mean"], ascending=[False, True])
    write_csv(table, t["root"] / f"table_genres_{tag}.csv")
    return table


def variance_table(cfg, t, panel, metrics=None):
    v = t["variance_components"]
    if v.empty:
        return pd.DataFrame()
    metrics = metrics or [f"{e}.energy_distance" for e, _ in ENCODERS] + ["rating.js", "ppl.mean_review_nll"]
    q = v[(v.panel == panel) & v.metric.isin(metrics)].copy()
    if q.empty:
        return q
    keep = ["budget", "quantity", "metric", "n_books", "n_seeds", "grand_mean", "se_grand_mean", "sd_seed",
            "sd_book", "sd_residual", "share_seed", "share_book", "share_residual", "seed_sd_over_within_run_se"]
    keep += [c for c in q.columns if c.startswith("projected_se_")]
    q = q[keep].sort_values(["quantity", "metric", "budget"])
    write_csv(q, t["root"] / f"table_variance_{panel}.csv")
    return q


def examples_table(cfg, t, panel, budget, arm, tag, n_books=6, per_source=2):
    """The first valid reviews (selection rank order, no cherry-picking) for a few hash-chosen books."""
    from pathlib import Path

    from .panel import Panel
    runs = t["runs"]
    if runs.empty:
        return pd.DataFrame()
    runs = runs[runs.panel == panel]
    case = _case(runs[runs.run_name != "base"], budget, arm)
    if case.empty:
        return pd.DataFrame()
    run = case.sort_values("replicate").iloc[0]
    try:
        p = Panel(cfg, panel)
    except FileNotFoundError:
        return pd.DataFrame()
    titles = (dict(zip(p.books["item_key"], p.books["title"])) if "title" in p.books else
              dict(zip(p.human["item_key"], p.human["title"])) if "title" in p.human else {})
    books = sorted(p.items, key=lambda i: stable_hash(["examples_v1", i]))[:n_books]
    sources = [(str(run["dir"]), c, f"{c} (rep {int(run['replicate'])})") for c in str(run["checkpoints"]).split(",")]
    base = runs[runs.run_name == "base"]
    if len(base):
        sources.insert(0, (str(base.iloc[0]["dir"]), "base", "base"))
    rows = []
    for item in books:
        h = p.human[p.human.item_key == item]
        h = h.loc[sorted(h.index, key=lambda i: stable_hash(["examples_v1", int(h.loc[i, "canonical_row_idx"])]))]
        for r in h.head(per_source).itertuples(index=False):
            rows.append({"item_key": item, "title": titles.get(item), "source": "human",
                         "rating_target": r.rating_target, "review_text": r.review_text})
        for folder, ckpt, label in sources:
            path = Path(folder) / ckpt / "features" / "rows.parquet"
            if not path.is_file():
                continue
            g = read_table(path)
            g = g[g.item_key == item].sort_values("selected_rank").head(per_source)
            for r in g.itertuples(index=False):
                rows.append({"item_key": item, "title": titles.get(item), "source": label,
                             "rating_target": r.rating_target, "review_text": r.review_text})
    table = pd.DataFrame(rows)
    write_csv(table, t["root"] / f"examples_{panel}_{tag}.csv")
    return table


# ------------------------------------------------------------ figures
def fig_rating_mixture(cfg, t, panel, budget, arm, tag, plt):
    ref, cand = cfg["comparison"]["reference"], cfg["comparison"]["candidate"]
    r = t["rating_props"]
    r = r[r.panel == panel]
    labels = ["low", "neutral", "high"]
    if r.empty or not all(f"rating.gen_p_{k}" in r for k in labels):
        return
    sources = [("Human", r[[f"rating.human_p_{k}" for k in labels]].iloc[0].to_numpy(), None)]
    base = r[r.checkpoint == "base"]
    if len(base):
        sources.append(("Base", base[[f"rating.gen_p_{k}" for k in labels]].iloc[0].to_numpy(), None))
    case = _case(r, budget, arm)
    for ckpt, name in ((ref, "SFT"), (cand, "SFT+RLDA")):
        rows = case[case.checkpoint == ckpt][[f"rating.gen_p_{k}" for k in labels]]
        if len(rows):
            sources.append((name, rows.mean().to_numpy(), rows.to_numpy()))
    fig, ax = plt.subplots(figsize=(5.2, 0.45 * len(sources) + 0.9))
    colors = [LOW, NEUTRAL, HIGH]
    for i, (name, mean, _) in enumerate(sources[::-1]):
        left = 0.0
        for j, value in enumerate(mean):
            ax.barh(i, value, left=left, color=colors[j], height=0.62, edgecolor="white", linewidth=1.5)
            if value >= 0.08:
                ax.text(left + value / 2, i, f"{100 * value:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if j != 1 else INK)
            left += value
    ax.set_yticks(range(len(sources)), [s[0] for s in sources[::-1]])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    ax.legend(handles, ["low (1–2★)", "neutral (3★)", "high (4–5★)"], ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), fontsize=8)
    ax.set_xlabel(f"Mean within-book share ({_label(tag)}; model rows averaged over replicates)")
    _save(fig, t["root"] / "figures", f"fig_rating_mixture_{panel}_{tag}")


def _strip(ax, groups, values_by_group, color, label_mean=True):
    """Per-replicate dots + mean ± SD bar for each group (horizontal)."""
    for i, name in enumerate(groups):
        v = np.asarray(values_by_group.get(name, []), float)
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        jitter = (np.arange(len(v)) - (len(v) - 1) / 2) * 0.035
        ax.scatter(v, i + jitter, s=12, color=color, alpha=0.45, linewidths=0, zorder=3)
        mean, sd = v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0
        ax.errorbar(mean, i, xerr=sd, fmt="o", color=color, ms=6, lw=1.5, capsize=0, zorder=4,
                    markeredgecolor="white", markeredgewidth=1)
        if label_mean:
            ax.annotate(f"{(v < 0).sum()}/{len(v)}", (mean, i), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=7, color=INK_2)
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    ax.set_yticks(range(len(groups)), groups)
    ax.set_ylim(-0.6, len(groups) - 0.4)
    ax.grid(axis="y", visible=False)


def fig_conditional_deltas(cfg, t, panel, budget, arm, tag, plt):
    p = t["paired_conditional"]
    if p.empty:
        return
    p = _case(p[(p.panel == panel) & (p.scope == "conditional")], budget, arm)
    if p.empty:
        return
    targets = ["low", "neutral", "high"]
    fig, axes = plt.subplots(1, len(ENCODERS), figsize=(7.2, 2.2), sharey=True)
    for ax, (enc, title) in zip(np.atleast_1d(axes), ENCODERS):
        q = p[p.metric == f"{enc}.energy_distance"]
        values = {tg: q[q.rating_target == tg]["delta"].to_numpy() for tg in targets}
        _strip(ax, targets, values, RLDA_COLOR)
        ax.set_title(title)
        ax.set_xlabel("RLDA − SFT energy")
    np.atleast_1d(axes)[0].set_ylabel("Rating group")
    fig.suptitle(f"Rating-conditional text energy ({_label(tag)}). Dots: replicates; bar: mean ± SD; "
                 "label: replicates with RLDA lower", fontsize=8, color=INK_2, y=1.04)
    _save(fig, t["root"] / "figures", f"fig_conditional_deltas_{panel}_{tag}")


def fig_book_scatter(cfg, t, panel, budget, arm, tag, plt, replicate=None, metric="reward_qwen.energy_distance"):
    ref, cand = cfg["comparison"]["reference"], cfg["comparison"]["candidate"]
    b = t["books"]
    if b.empty or metric not in b:
        return
    b = _case(b[b.panel == panel], budget, arm)
    if not len(b):
        return
    replicate = replicate if replicate is not None else int(sorted(b.replicate.unique())[0])
    w = b[b.replicate == replicate].pivot_table(index="item_key", columns="checkpoint", values=metric)
    if ref not in w or cand not in w:
        return
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    lo, hi = float(np.nanmin(w[[ref, cand]].to_numpy())), float(np.nanmax(w[[ref, cand]].to_numpy()))
    pad = 0.05 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=AXIS, lw=1, zorder=1)
    better = w[cand] < w[ref]
    ax.scatter(w.loc[better, ref], w.loc[better, cand], s=14, color=RLDA_COLOR, alpha=0.75, linewidths=0,
               label=f"RLDA lower ({better.sum()}/{len(w)})", zorder=3)
    ax.scatter(w.loc[~better, ref], w.loc[~better, cand], s=14, color=SFT_COLOR, alpha=0.75, linewidths=0,
               label=f"SFT lower ({(~better).sum()}/{len(w)})", zorder=3)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("SFT")
    ax.set_ylabel("SFT+RLDA")
    ax.set_title(f"Per-book {metric.split('.')[0]} energy ({_label(tag)}, replicate {replicate})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.5)
    _save(fig, t["root"] / "figures", f"fig_book_scatter_{panel}_{tag}_rep{replicate}")


def fig_energy_components(cfg, t, panel, budget, arm, tag, plt):
    """Delta energy = 2*Delta d(gen,human) - Delta d(gen,gen)  (d(human,human) is shared)."""
    p = t["paired_within_run"]
    if p.empty:
        return
    p = _case(p[(p.panel == panel) & (p.scope == "marginal")], budget, arm)
    if p.empty:
        return
    groups = ["2·Δ d(gen, human)", "−Δ d(gen, gen)", "Δ energy"]
    fig, axes = plt.subplots(1, len(ENCODERS), figsize=(7.6, 2.0), sharey=True)
    rows = []
    for ax, (enc, title) in zip(np.atleast_1d(axes), ENCODERS):
        w = p[p.metric.isin([f"{enc}.d_gh", f"{enc}.d_gg", f"{enc}.energy_distance"])].pivot_table(
            index="replicate", columns="metric", values="delta")
        if w.shape[1] < 3:
            continue
        values = {groups[0]: 2 * w[f"{enc}.d_gh"].to_numpy(), groups[1]: -w[f"{enc}.d_gg"].to_numpy(),
                  groups[2]: w[f"{enc}.energy_distance"].to_numpy()}
        for rep, a, b_, c in zip(w.index, *values.values()):
            rows.append({"encoder": enc, "replicate": rep, "two_delta_d_gh": a, "minus_delta_d_gg": b_,
                         "delta_energy": c})
        _strip(ax, groups[::-1], values, RLDA_COLOR)
        ax.set_title(title)
        ax.set_xlabel("RLDA − SFT")
    fig.suptitle(f"What moves the energy ({_label(tag)}): closer to humans (first row) vs. more diverse "
                 "(second row). Negative = towards humans.", fontsize=8, color=INK_2, y=1.06)
    write_csv(pd.DataFrame(rows), t["root"] / f"energy_components_{panel}_{tag}.csv")
    _save(fig, t["root"] / "figures", f"fig_energy_components_{panel}_{tag}")


def fig_budget_curves(cfg, t, panel, plt):
    ref, cand = cfg["comparison"]["reference"], cfg["comparison"]["candidate"]
    s = t["run_summary"]
    s = s[(s.panel == panel) & (s.checkpoint.isin([ref, cand]))].dropna(subset=["budget"])
    if s.empty or s.budget.nunique() < 2:
        return
    fig, axes = plt.subplots(1, len(ENCODERS), figsize=(7.4, 2.5))
    for ax, (enc, title) in zip(np.atleast_1d(axes), ENCODERS):
        metric = f"{enc}.energy_distance"
        if metric not in s:
            continue
        for ckpt, color, name in ((ref, SFT_COLOR, "SFT"), (cand, RLDA_COLOR, "SFT+RLDA")):
            q = s[s.checkpoint == ckpt]
            for rep, g in q.groupby("replicate"):
                g = g.sort_values("budget")
                ax.plot(g.budget, g[metric], color=color, alpha=0.18, lw=0.8, zorder=2)
            mean = q.groupby("budget")[metric].mean()
            ax.plot(mean.index, mean.values, color=color, marker="o", ms=4.5, lw=1.5, zorder=3, label=name,
                    markeredgecolor="white", markeredgewidth=0.8)
        ax.set_xscale("log", base=2)
        budgets = sorted(s.budget.unique())
        ax.set_xticks(budgets, [str(int(b)) for b in budgets])
        ax.minorticks_off()
        ax.set_title(title)
        ax.set_xlabel("Complete reviews per training book")
    np.atleast_1d(axes)[0].set_ylabel("Energy (mean over books)")
    np.atleast_1d(axes)[0].legend(fontsize=7.5)
    fig.suptitle("Thin lines: replicates; bold: mean over replicates", fontsize=8, color=INK_2, y=1.03)
    fig.tight_layout()
    _save(fig, t["root"] / "figures", f"fig_budget_curves_{panel}")


def fig_seed_consistency(cfg, t, panel, plt, metrics=None):
    p = t["paired_within_run"]
    if p.empty:
        return
    metrics = metrics or [f"{e}.energy_distance" for e, _ in ENCODERS]
    p = p[(p.panel == panel) & (p.scope == "marginal")]
    budgets = sorted(p.budget.dropna().unique())
    if not budgets:
        return
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.5 * len(metrics), 0.42 * len(budgets) + 1.0), sharey=True)
    for ax, metric in zip(np.atleast_1d(axes), metrics):
        q = p[p.metric == metric]
        groups = [str(int(b)) for b in budgets]
        values = {str(int(b)): q[q.budget == b]["delta"].to_numpy() for b in budgets}
        _strip(ax, groups, values, RLDA_COLOR)
        ax.set_title(metric.split(".")[0])
        ax.set_xlabel("RLDA − SFT")
    np.atleast_1d(axes)[0].set_ylabel("Budget (complete reviews)")
    fig.suptitle("Within-run effect of RLDA per replicate (label: replicates with RLDA lower)",
                 fontsize=8, color=INK_2, y=1.03)
    _save(fig, t["root"] / "figures", f"fig_seed_consistency_{panel}")


def fig_reward_vs_heldout(cfg, t, panel, plt):
    """Does improvement in the reward's embedding space carry over to embedders RLDA never saw?"""
    p = t["paired_within_run"]
    if p.empty:
        return
    p = p[(p.panel == panel) & (p.scope == "marginal")
          & p.metric.isin([f"{e}.energy_distance" for e, _ in ENCODERS])].copy()
    if p.empty:
        return
    p["rel"] = _rel(p["delta"], p["reference_mean"])
    w = p.pivot_table(index=["budget", "replicate"], columns="representation", values="rel").reset_index()
    if "reward_qwen" not in w:
        return
    write_csv(w, t["root"] / f"reward_vs_heldout_{panel}.csv")
    held = [(e, n) for e, n in ENCODERS[1:] if e in w]
    if not held:
        return
    budgets = sorted(w["budget"].dropna().unique())
    if len(budgets) <= len(BUDGET_RAMP):
        ramp = [BUDGET_RAMP[int(i)] for i in np.round(np.linspace(1 if len(budgets) < len(BUDGET_RAMP) else 0,
                                                                   len(BUDGET_RAMP) - 1, len(budgets)))]
    else:
        ramp = [SFT_COLOR] * len(budgets)
    fig, axes = plt.subplots(1, len(held), figsize=(3.3 * len(held), 3.0))
    stats = []
    for ax, (enc, title) in zip(np.atleast_1d(axes), held):
        x, y = w["reward_qwen"].to_numpy(float), w[enc].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        both = np.r_[x[ok], y[ok], 0.0]
        span = float(both.max() - both.min()) or 1.0
        lim = [float(both.min()) - 0.08 * span, float(both.max()) + 0.08 * span]
        ax.plot(lim, lim, color=AXIS, lw=1, ls="--", zorder=1)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
        for b, color in zip(budgets, ramp):
            m = (w["budget"] == b).to_numpy() & ok
            ax.scatter(x[m], y[m], s=18, color=color, linewidths=0.4, edgecolors="white", zorder=3,
                       label=str(int(b)))
        r = float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 2 else np.nan
        stats.append({"heldout": enc, "pearson_r": r, "n_points": int(ok.sum()),
                      "share_points_both_improved": float(((x[ok] < 0) & (y[ok] < 0)).mean()) if ok.any() else np.nan})
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(f"{title}  (r = {r:.2f})" if np.isfinite(r) else title)
        ax.set_xlabel("Qwen (reward space): relative change, %")
        ax.set_ylabel(f"{title}: relative change, %")
    np.atleast_1d(axes)[-1].legend(title="Budget", fontsize=7, title_fontsize=7.5, loc="upper left",
                                   bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("RLDA − SFT energy, one dot per (budget, replicate). Below zero: closer to humans.",
                 fontsize=8, color=INK_2, y=1.03)
    fig.tight_layout()
    write_csv(pd.DataFrame(stats), t["root"] / f"reward_vs_heldout_stats_{panel}.csv")
    _save(fig, t["root"] / "figures", f"fig_reward_vs_heldout_{panel}")


def fig_variance(cfg, t, panel, plt, metric="reward_qwen.energy_distance"):
    v = t["variance_components"]
    if v.empty:
        return
    q = v[(v.panel == panel) & (v.metric == metric) & v.quantity.str.startswith("delta:")].sort_values("budget")
    if q.empty:
        return
    fig, ax = plt.subplots(figsize=(5.0, 0.38 * len(q) + 1.1))
    parts = [("share_seed", "training seed", THIRD), ("share_book", "book sample", INK_2),
             ("share_residual", "seed × book + generation", NEUTRAL)]
    labels = [str(int(b)) for b in q["budget"]]
    left = np.zeros(len(q))
    for col, name, color in parts:
        vals = q[col].fillna(0).to_numpy()
        ax.barh(range(len(q)), vals, left=left, color=color, height=0.6, edgecolor="white", linewidth=1.2,
                label=name)
        left += vals
    for i, r in enumerate(q.itertuples(index=False)):
        ax.text(1.01, i, f"SE {r.se_grand_mean:.4f}", va="center", fontsize=7, color=INK_2,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(q)), labels)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Budget")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    ax.set_xlabel(f"Share of the variance of the mean RLDA − SFT delta ({metric.split('.')[0]} energy)")
    _save(fig, t["root"] / "figures", f"fig_variance_{panel}")


def fig_genre_deltas(cfg, t, budget, arm, tag, plt, metric="reward_qwen.energy_distance"):
    p = t["paired_within_run"]
    if p.empty:
        return
    q = _case(p[(p.scope == "marginal") & (p.metric == metric)], budget, arm).copy()
    if q.empty or q.panel.nunique() < 2:
        return
    q["rel"] = _rel(q["delta"], q["reference_mean"])
    ref_panel = (cfg.get("training_reference") or {}).get("panel", "stratified")
    genres = q[q.panel != ref_panel].groupby("panel")["rel"].mean().sort_values().index.tolist()
    order = ([ref_panel] if ref_panel in set(q.panel) else []) + genres
    names = [f"{g} (in-domain)" if g == ref_panel else g.replace("_", " ") for g in order]
    fig, ax = plt.subplots(figsize=(4.8, 0.36 * len(order) + 1.0))
    _strip(ax, names[::-1], {n: q[q.panel == g]["rel"].to_numpy() for n, g in zip(names, order)}, RLDA_COLOR)
    if ref_panel in set(q.panel):
        ax.axhline(len(order) - 1.5, color=GRID, lw=1)
    ax.set_xlabel(f"RLDA vs SFT: relative change in {metric.split('.')[0]} energy (%)")
    ax.set_title(f"Held-out books by genre ({_label(tag)}); dots: replicates", fontsize=9)
    _save(fig, t["root"] / "figures", f"fig_genre_deltas_{tag}")


def make_all(cfg, panel="stratified", budget=None, arm=None, scatter_replicate=None):
    plt = _style()
    t = _load(cfg)
    if t["run_summary"].empty:
        log("figures: nothing collected yet (run `gda-eval collect`)")
        return
    budget = int(budget if budget is not None else cfg.get("case_study_budget", 64))
    tag = arm if arm else f"n{budget}"
    steps = [
        lambda: main_table(cfg, t, panel, budget, arm, tag),
        lambda: validity_table(cfg, t, panel, budget, arm, tag),
        lambda: robustness_table(cfg, t, panel, budget, arm, tag),
        lambda: genre_table(cfg, t, budget, arm, tag),
        lambda: variance_table(cfg, t, panel),
        lambda: examples_table(cfg, t, panel, budget, arm, tag),
        lambda: fig_rating_mixture(cfg, t, panel, budget, arm, tag, plt),
        lambda: fig_conditional_deltas(cfg, t, panel, budget, arm, tag, plt),
        lambda: fig_book_scatter(cfg, t, panel, budget, arm, tag, plt, scatter_replicate),
        lambda: fig_energy_components(cfg, t, panel, budget, arm, tag, plt),
        lambda: fig_budget_curves(cfg, t, panel, plt),
        lambda: fig_seed_consistency(cfg, t, panel, plt),
        lambda: fig_reward_vs_heldout(cfg, t, panel, plt),
        lambda: fig_variance(cfg, t, panel, plt),
        lambda: fig_genre_deltas(cfg, t, budget, arm, tag, plt),
    ]
    for step in steps:
        step()
