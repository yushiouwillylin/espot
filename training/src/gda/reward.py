"""Joint (rating, review) reward, ported from 02 Section 10.

reward = lambda_R * z(rating term) + lambda_T * z(text term) + valid bonus, per book group;
invalid completions get the fixed invalid reward. The scoring math is numpy so it
can be tested on CPU; the text encoder is injected as ``embed(texts) -> float32 [n, dim]``.
"""
from __future__ import annotations

import html
import json
import sys
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

BR_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def clean_review_text(text) -> str:
    text = html.unescape(str(text or ""))
    text = BR_RE.sub(" ", text)
    text = TAG_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


def completion_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("content", ""))
    if isinstance(value, list):
        return "".join(str(x.get("content", "") if isinstance(x, dict) else x) for x in value)
    return str(value or "")


def expand_to_completions(values, n: int) -> list:
    if values is None:
        raise ValueError("The reward function requires the item_key dataset column.")
    if isinstance(values, (str, int, float, np.integer, np.floating)):
        return [values] * n
    values = list(values)
    if len(values) == n:
        return values
    if values and n % len(values) == 0:
        return [v for v in values for _ in range(n // len(values))]
    raise ValueError(f"Cannot align {len(values)} metadata values with {n} completions.")


def parse_joint_completion(value, rating_field: str, labels, rating_mode: str) -> dict:
    combined = completion_text(value).strip()
    try:
        obj, end = json.JSONDecoder().raw_decode(combined)
        if combined[end:].strip():
            raise ValueError("trailing text")
        if not isinstance(obj, dict) or list(obj.keys()) != [rating_field, "review_text"]:
            raise ValueError("wrong fields or field order")
        rating = obj[rating_field]
        if rating_mode == "grouped_3":
            if not isinstance(rating, str) or rating not in labels:
                raise ValueError("invalid rating group")
        elif isinstance(rating, bool) or not isinstance(rating, int) or rating not in labels:
            raise ValueError("invalid exact rating")
        review = obj["review_text"]
        if not isinstance(review, str) or not review.strip():
            raise ValueError("empty review")
        review.encode("utf-8", errors="strict")   # reject lone surrogates before any tokenizer sees them
        return {"valid": True, "rating_key": str(rating), "review": review.strip()}
    except Exception as exc:
        return {"valid": False, "rating_key": None, "review": "", "error": str(exc)}


def zscore_available(values, mask, epsilon: float = 1e-6) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros(len(values), dtype=np.float64)
    if mask.sum() >= 2:
        selected = values[mask]
        std = float(selected.std(ddof=0))
        if std > epsilon:
            out[mask] = (selected - selected.mean()) / std
    return out


def total_variation(q: dict, p: dict) -> float:
    """Half the L1 distance between two rating distributions (0 = identical, 1 = disjoint)."""
    keys = set(q) | set(p)
    return 0.5 * float(sum(abs(q.get(k, 0.0) - p.get(k, 0.0)) for k in keys))


def _mean(values) -> float | None:
    return float(np.mean(values)) if len(values) else None


def unit_l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """L2 distance between unit vectors: sqrt(2 - 2 cos)."""
    return np.sqrt(np.clip(2.0 - 2.0 * (a @ b.T), 0.0, 4.0) + 1e-12)


class JointReward:
    def __init__(self, *, schema, rating_probs: dict, text_rows_by_cell: dict, embed, human_vectors,
                 review_token_lengths, reward_cfg: dict, num_generations: int, max_review_tokens: int,
                 log_path: Path | None = None, reference_rating_probs: dict | None = None,
                 reference_vectors=None):
        self.__name__ = "joint_reward"           # TRL logs reward columns by this name
        self.schema = schema
        self.rating_probs = rating_probs
        self.text_rows = text_rows_by_cell
        self.embed = embed
        self.human_vectors = human_vectors       # (item, key) -> float32 [m, dim] or None
        self.review_token_lengths = review_token_lengths
        self.G = int(num_generations)
        self.max_review_tokens = int(max_review_tokens)
        self.lr, self.lt = float(reward_cfg["lambda_rating"]), float(reward_cfg["lambda_text"])
        self.valid_bonus = float(reward_cfg["valid_json_bonus"])
        self.invalid = float(reward_cfg["invalid_reward"])
        self.min_same = int(reward_cfg["min_same_rating_generations"])
        self.text_enabled = self.lt != 0 and embed is not None
        self.log_path = Path(log_path) if log_path else None
        self.calls = 0
        self._buffer = []
        # Diagnostics only (never enter the reward): the full 64-review panel as a common reference.
        self.reference_rating_probs = reference_rating_probs   # item -> {label: share}
        self.reference_vectors = reference_vectors             # (item, label) -> float32 [m, dim] or None

    def __call__(self, completions, item_key=None, trainer_state=None, **kwargs):
        self.calls += 1
        n = len(completions)
        if n % self.G:
            raise RuntimeError("Completion batch is not divisible by num_generations.")
        items = list(map(str, expand_to_completions(item_key, n)))
        rs = self.schema
        parsed = [parse_joint_completion(c, rs.field, rs.labels, rs.mode) for c in completions]

        # Rewarded prose must live on the same <=512-token support as every human review.
        valid_idx = [i for i, p in enumerate(parsed) if p["valid"]]
        overlength = 0
        if valid_idx:
            for i in valid_idx:
                parsed[i]["review"] = clean_review_text(parsed[i]["review"])
            for i, tokens in zip(valid_idx, self.review_token_lengths([parsed[i]["review"] for i in valid_idx])):
                if int(tokens) > self.max_review_tokens:
                    parsed[i] = {"valid": False, "rating_key": None, "review": "",
                                 "error": f"review exceeds {self.max_review_tokens} policy tokens: {tokens}"}
                    overlength += 1

        groups = []
        for start in range(0, n, self.G):
            idx = list(range(start, start + self.G))
            group_items = set(items[start:start + self.G])
            if len(group_items) != 1:
                raise RuntimeError(f"Completions for one book are not contiguous: {sorted(group_items)}")
            groups.append((group_items.pop(), idx))

        # Embed only reviews that can receive a text term.
        candidates = []
        if self.text_enabled:
            for item, idx in groups:
                counts = Counter(parsed[i]["rating_key"] for i in idx if parsed[i]["valid"])
                candidates += [i for i in idx if parsed[i]["valid"] and counts[parsed[i]["rating_key"]] >= self.min_same
                               and (item, parsed[i]["rating_key"]) in self.text_rows]
        vectors, position = None, {}
        if candidates:
            vectors = np.asarray(self.embed([parsed[i]["review"] for i in candidates]), dtype=np.float32)
            position = {i: p for p, i in enumerate(candidates)}

        rewards = np.full(n, self.invalid, dtype=np.float64)
        valid_total = text_total = rating_active = 0
        diag = {"tv_target": [], "tv_panel": [], "to_humans": [], "to_panel": [], "to_peers": []}
        for item, idx in groups:
            local = [parsed[i] for i in idx]
            valid = np.array([p["valid"] for p in local], dtype=bool)
            valid_total += int(valid.sum())

            rating_score = np.zeros(self.G)
            if self.lr != 0:
                raw = np.full(self.G, np.nan)
                counts = Counter(p["rating_key"] for p in local if p["valid"])
                for k, p in enumerate(local):
                    if p["valid"]:
                        q_loo = (counts[p["rating_key"]] - 1) / (self.G - 1)
                        raw[k] = self.rating_probs[item][p["rating_key"]] - q_loo
                rating_score = zscore_available(raw, valid)
                rating_active += int(np.any(rating_score != 0))
            if valid.any():
                counts_v = Counter(p["rating_key"] for p in local if p["valid"])
                q = {str(lab): counts_v.get(str(lab), 0) / valid.sum() for lab in rs.labels}
                diag["tv_target"].append(total_variation(q, self.rating_probs[item]))
                if self.reference_rating_probs is not None:
                    diag["tv_panel"].append(total_variation(q, self.reference_rating_probs[item]))

            text_raw = np.full(self.G, np.nan)
            if vectors is not None:
                for key in map(str, rs.labels):
                    pos = [k for k, p in enumerate(local) if p["valid"] and p["rating_key"] == key]
                    if len(pos) < self.min_same:
                        continue
                    human = self.human_vectors(item, key)
                    if human is None or len(human) == 0:
                        continue
                    gen = vectors[[position[idx[k]] for k in pos]]
                    pairwise = unit_l2(gen, gen)
                    generated_term = (pairwise.sum(axis=1) - np.diag(pairwise)) / (len(pos) - 1)
                    human_term = unit_l2(gen, np.asarray(human, dtype=np.float32)).mean(axis=1)
                    for k, value in zip(pos, generated_term - human_term):
                        text_raw[k] = float(value)
                    diag["to_peers"] += generated_term.tolist()
                    diag["to_humans"] += human_term.tolist()
                    if self.reference_vectors is not None:
                        ref = self.reference_vectors(item, key)
                        if ref is not None and len(ref):
                            diag["to_panel"] += unit_l2(gen, np.asarray(ref, dtype=np.float32)).mean(axis=1).tolist()
            available = np.isfinite(text_raw)
            text_total += int(available.sum())
            text_score = zscore_available(text_raw, available)
            for k, gi in enumerate(idx):
                if valid[k]:
                    rewards[gi] = self.lr * rating_score[k] + self.lt * text_score[k] + self.valid_bonus

        if not np.isfinite(rewards).all():
            raise RuntimeError("Reward function produced a non-finite value.")
        self._buffer.append({
            "call": self.calls, "step": int(getattr(trainer_state, "global_step", 0) or 0), "n_completions": n,
            "valid_fraction": valid_total / n, "overlength_review_fraction": overlength / n,
            "text_available_fraction": text_total / n,
            # share of books whose completions disagree on the rating group: only those get a rating signal
            "rating_term_active_fraction": rating_active / len(groups),
            "rating_group_shares": {str(k): round(v / n, 4) for k, v in sorted(
                Counter(p["rating_key"] for p in parsed if p["valid"]).items())},
            "reward_mean": float(rewards.mean()), "reward_std": float(rewards.std(ddof=0)),
            # alignment diagnostics (lower distance = closer; these move as training works, while
            # reward_mean stays ~valid_json_bonus because the reward is z-scored within each book)
            "rating_tv_vs_target": _mean(diag["tv_target"]),
            "rating_tv_vs_panel64": _mean(diag["tv_panel"]),
            "text_dist_to_target_humans": _mean(diag["to_humans"]),
            "text_dist_to_panel64_humans": _mean(diag["to_panel"]),
            "text_dist_to_peers": _mean(diag["to_peers"]),
        })
        self._log_wandb(self._buffer[-1])
        self.flush()
        return rewards.tolist()

    @staticmethod
    def _log_wandb(row: dict) -> None:
        """Send the diagnostics to the open W&B run (if any), on the trainer's step axis."""
        wandb = sys.modules.get("wandb")
        if wandb is None or getattr(wandb, "run", None) is None:
            return
        out = {f"align/{k}": v for k, v in row.items()
               if k not in ("call", "step", "n_completions", "rating_group_shares") and v is not None}
        out.update({f"align/share_{k}": v for k, v in (row.get("rating_group_shares") or {}).items()})
        out["train/global_step"] = row["step"]
        wandb.log(out)

    def flush(self, force: bool = False):
        if not self.log_path or not self._buffer or (not force and len(self._buffer) < 25):
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            for row in self._buffer:
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._buffer.clear()


# --------------------------------------------------------------- GPU encoder
class RewardEncoder:
    """Frozen review-text encoder (Qwen3-Embedding-0.6B): last-token pooling, first `dim` dims, L2-normalized."""

    def __init__(self, model_path, *, dim: int, max_tokens: int, dtype_name: str = "bfloat16",
                 batch_size: int = 128, device: str = "cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_name]
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(str(model_path), trust_remote_code=True, dtype=self.dtype,
                                               low_cpu_mem_usage=True, attn_implementation="sdpa").to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.dim, self.max_tokens, self.batch_size = int(dim), int(max_tokens), int(batch_size)

    def __call__(self, texts) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = self.tokenizer([clean_review_text(t) for t in texts[start:start + self.batch_size]],
                                       padding=True, truncation=False, pad_to_multiple_of=8, return_tensors="pt")
                if int(batch["attention_mask"].sum(dim=1).max()) > self.max_tokens:
                    raise RuntimeError(f"A generated review exceeds the {self.max_tokens}-token embedding ceiling.")
                batch = batch.to(self.device)
                with torch.autocast("cuda", dtype=self.dtype):
                    hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"]
                if bool((mask[:, -1].sum() == mask.shape[0]).item()):
                    pooled = hidden[:, -1]
                else:
                    pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), mask.sum(dim=1) - 1]
                vec = torch.nn.functional.normalize(pooled[:, :self.dim].float(), p=2, dim=-1)
                out.append(vec.cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)
