"""Human-review perplexity given the human rating (notebook 03 Section 4b).

Definition unchanged: context = book chat prompt + JSON rating prefix
`{"<field>": <rating>, "review_text": "`; only the JSON-escaped review prose is
scored; prompt, rating, punctuation, EOS and padding are never scored; no truncation.

Speed-ups versus the notebook:
* the base model is loaded once per job and LoRA adapters are swapped;
* `prefix_cache` mode encodes each (book, rating) context once and reuses its KV
  cache for all reviews sharing it. The first book is scored both ways and the job
  falls back to the notebook's full path if they disagree beyond `parity_tolerance`.
"""

from __future__ import annotations

import copy
import gc
import inspect
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from .common import log, stable_hash


def build_examples(tokenizer, schema, chat_prompts, human):
    """One example per human review, in human-table order (sorted by item, row idx)."""
    examples, prefix_cache = [], {}
    for row in human.itertuples(index=False):
        item, target = str(row.item_key), str(row.rating_target)
        key = (item, target)
        if key not in prefix_cache:
            prefix = (chat_prompts[item]
                      + json.dumps({schema.field: schema.json_rating_value(target)}, ensure_ascii=False)[:-1]
                      + ', "review_text": "')
            prefix_cache[key] = tokenizer.encode(prefix, add_special_tokens=False)
        context_ids = prefix_cache[key]
        escaped = json.dumps(row.review_text, ensure_ascii=False)[1:-1]
        target_ids = tokenizer.encode(escaped, add_special_tokens=False)
        if not context_ids or not target_ids or set(target_ids).intersection(tokenizer.all_special_ids):
            raise RuntimeError(f"Empty input or special token in human prose: {row.canonical_row_idx}")
        examples.append({"context": key, "ids": context_ids + target_ids, "start": len(context_ids),
                         "n_tokens": len(target_ids)})
    return examples, prefix_cache


def examples_hash(examples):
    return stable_hash([(e["ids"], e["start"]) for e in examples], n=64)


# ------------------------------------------------------------ full (notebook) path
def _score_full_batch(model, examples, pad_id, device):
    import torch
    import torch.nn.functional as F

    length = max(len(e["ids"]) for e in examples)
    ids = torch.full((len(examples), length), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    positions = []
    for row, example in enumerate(examples):
        n, start = len(example["ids"]), example["start"]
        ids[row, :n] = torch.tensor(example["ids"], device=device)
        attention[row, :n] = 1
        positions.append(torch.arange(start - 1, n - 1, device=device))
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    subset = "logits_to_keep" in inspect.signature(core.forward).parameters
    kept = torch.unique(torch.cat(positions), sorted=True) if subset else None
    kwargs = {"logits_to_keep": kept} if subset else {}
    output = model(input_ids=ids, attention_mask=attention, use_cache=False, return_dict=True, **kwargs)
    sums = []
    for row, (example, pos) in enumerate(zip(examples, positions)):
        indices = torch.searchsorted(kept, pos) if subset else pos
        targets = ids[row, example["start"]:len(example["ids"])]
        total = 0.0
        for begin in range(0, len(targets), 64):
            logits = output.logits[row, indices[begin:begin + 64], :].float()
            total += F.cross_entropy(logits, targets[begin:begin + 64], reduction="none").double().sum().item()
        sums.append(total)
    return np.asarray(sums, np.float64)


# ------------------------------------------------------------ prefix-cache path
def _repeat_cache(cache, repeats):
    """Copy a 1-row KV cache to `repeats` rows across transformers versions."""
    import torch

    cache = copy.deepcopy(cache)
    if hasattr(cache, "batch_repeat_interleave"):
        cache.batch_repeat_interleave(repeats)
        return cache
    if hasattr(cache, "to_legacy_cache"):
        from transformers import DynamicCache
        legacy = tuple((k.repeat_interleave(repeats, 0), v.repeat_interleave(repeats, 0))
                       for k, v in cache.to_legacy_cache())
        return DynamicCache.from_legacy_cache(legacy)
    if isinstance(cache, tuple):
        return tuple((k.repeat_interleave(repeats, 0), v.repeat_interleave(repeats, 0)) for k, v in cache)
    raise RuntimeError("Unsupported KV-cache type for prefix reuse.")


def _score_prefix_group(model, context_ids, targets, pad_id, device, batch_size):
    """NLL sums for reviews that share one context. targets: list of token-id lists."""
    import torch
    import torch.nn.functional as F

    ctx = torch.tensor([context_ids], device=device)
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    keep_last = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(core.forward).parameters else {}
    out = model(input_ids=ctx, use_cache=True, return_dict=True, **keep_last)
    past, last_logits = out.past_key_values, out.logits[0, -1].float()
    p = len(context_ids)
    order = sorted(range(len(targets)), key=lambda i: len(targets[i]))
    sums = np.zeros(len(targets), np.float64)
    cursor = 0
    while cursor < len(order):
        batch = order[cursor:cursor + batch_size]
        try:
            b, length = len(batch), max(len(targets[i]) for i in batch)
            ids = torch.full((b, length), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((b, p + length), dtype=torch.long, device=device)
            mask[:, :p] = 1
            for row, i in enumerate(batch):
                ids[row, :len(targets[i])] = torch.tensor(targets[i], device=device)
                mask[row, p:p + len(targets[i])] = 1
            positions = (torch.arange(length, device=device) + p).unsqueeze(0).expand(b, -1)
            output = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                           past_key_values=_repeat_cache(past, b), use_cache=True, return_dict=True)
            for row, i in enumerate(batch):
                tgt = ids[row, :len(targets[i])]
                total = F.cross_entropy(last_logits[None], tgt[:1], reduction="sum").double().item()
                if len(tgt) > 1:
                    for begin in range(0, len(tgt) - 1, 64):
                        logits = output.logits[row, begin:min(begin + 64, len(tgt) - 1), :].float()
                        total += F.cross_entropy(logits, tgt[begin + 1:begin + 1 + len(logits)],
                                                 reduction="none").double().sum().item()
                sums[i] = total
            cursor += len(batch)
            del output
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            torch.cuda.empty_cache()
    return sums


# ------------------------------------------------------------ driver
class PerplexityScorer:
    def __init__(self, cfg, base_path, tokenizer):
        import torch
        from transformers import AutoModelForCausalLM

        self.cfg, self.tokenizer = cfg, tokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = cfg["ppl"].get("dtype", "auto")
        if dtype == "auto":
            dtype = "bfloat16" if self.device == "cuda" and torch.cuda.is_bf16_supported() else "float32"
        self.dtype_name = dtype
        log(f"PPL: loading base model once ({dtype})")
        self.base = AutoModelForCausalLM.from_pretrained(
            str(base_path), dtype=getattr(torch, dtype), attn_implementation="sdpa",
            local_files_only=True, low_cpu_mem_usage=True, trust_remote_code=True,
        ).to(self.device).eval()
        self.base.requires_grad_(False)
        self.model = self.base
        self.loaded = set()
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def use_adapter(self, name, path):
        from peft import PeftModel
        if path is None:
            if hasattr(self.model, "disable_adapter_layers"):
                self.model.disable_adapter_layers()
            return
        if self.model is self.base:
            self.model = PeftModel.from_pretrained(self.base, str(path), adapter_name=name, is_trainable=False)
        elif name not in self.loaded:
            self.model.load_adapter(str(path), adapter_name=name, is_trainable=False)
        self.loaded.add(name)
        if hasattr(self.model, "enable_adapter_layers"):
            self.model.enable_adapter_layers()
        self.model.set_adapter(name)
        self.model.eval()

    def score(self, examples, books):
        """Return per-review NLL sums (float64) and the mode actually used."""
        import torch

        mode = self.cfg["ppl"].get("mode", "prefix_cache")
        batch_size = int(self.cfg["ppl"].get("batch_size", 16))
        sums = np.full(len(examples), np.nan)
        by_book = defaultdict(list)
        for index, book in enumerate(books):
            by_book[book].append(index)
        parity = None
        with torch.inference_mode():
            if mode == "prefix_cache":
                first = list(by_book)[0]
                check = by_book[first][: int(self.cfg["ppl"].get("parity_check_reviews", 64))]
                try:
                    fast = self._prefix(examples, check, batch_size)
                    slow = self._full(examples, check, batch_size)
                    tokens = np.asarray([examples[i]["n_tokens"] for i in check], float)
                    gap = float(np.max(np.abs(fast - slow) / tokens))
                    parity = {"reviews": len(check), "max_abs_delta_mean_token_nll": gap}
                    if gap > float(self.cfg["ppl"].get("parity_tolerance", 0.02)):
                        log(f"PPL prefix-cache parity failed (gap={gap:.4g}); using full mode.")
                        mode = "full"
                except Exception as exc:  # unsupported cache API etc.
                    log(f"PPL prefix-cache unavailable ({type(exc).__name__}: {exc}); using full mode.")
                    parity = {"error": f"{type(exc).__name__}: {exc}"}
                    mode = "full"
            for book, indices in by_book.items():
                if mode == "prefix_cache":
                    sums[indices] = self._prefix(examples, indices, batch_size)
                else:
                    sums[indices] = self._full(examples, indices, batch_size)
        if not np.isfinite(sums).all() or (sums < 0).any():
            raise RuntimeError("Nonfinite or negative NLL.")
        return sums, {"mode": mode, "parity": parity, "dtype": self.dtype_name}

    def _full(self, examples, indices, batch_size):
        import torch
        order = sorted(indices, key=lambda i: len(examples[i]["ids"]))
        out = {}
        cursor = 0
        while cursor < len(order):
            batch = order[cursor:cursor + batch_size]
            try:
                values = _score_full_batch(self.model, [examples[i] for i in batch], self.pad_id, self.device)
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                torch.cuda.empty_cache()
                continue
            out.update(zip(batch, values))
            cursor += len(batch)
        return np.asarray([out[i] for i in indices])

    def _prefix(self, examples, indices, batch_size):
        groups = defaultdict(list)
        for i in indices:
            groups[examples[i]["context"]].append(i)
        out = {}
        for members in groups.values():
            first = examples[members[0]]
            context = first["ids"][:first["start"]]
            targets = [examples[i]["ids"][examples[i]["start"]:] for i in members]
            values = _score_prefix_group(self.model, context, targets, self.pad_id, self.device, batch_size)
            out.update(zip(members, values))
        return np.asarray([out[i] for i in indices])

    def close(self):
        import torch
        self.model = self.base = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def nll_frame(human, examples, sums):
    frame = human[["item_key", "canonical_row_idx", "rating", "rating_target"]].copy().reset_index(drop=True)
    frame["n_tokens"] = [e["n_tokens"] for e in examples]
    frame["nll_sum"] = sums
    return frame


def book_ppl(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.assign(nll_per_token=frame["nll_sum"] / frame["n_tokens"])
    books = frame.groupby("item_key", sort=True).agg(
        n_reviews=("canonical_row_idx", "size"), n_tokens=("n_tokens", "sum"),
        nll_sum=("nll_sum", "sum"), mean_review_nll=("nll_per_token", "mean")).reset_index()
    books["nll_token_weighted"] = books["nll_sum"] / books["n_tokens"]
    return books
