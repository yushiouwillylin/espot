"""Evaluator inference: embeddings and classifier probabilities.

Ported from notebook 03 Section 8 (`text_windows`, pooling, chunk_mean weighting,
L2 normalisation). Change: windows are sorted by token length and packed by a
token budget, so batches no longer pad every review to the longest one in a
random batch. Output order always matches the input order.
"""

from __future__ import annotations

import gc
import re

import numpy as np

from .common import clean_text, log
from .models import resolve_model_path


# ------------------------------------------------------------ tokenisation
def _evaluation_token_template(tokenizer):
    cached = getattr(tokenizer, "_goodreads_single_sequence_template", None)
    if cached is not None:
        return cached
    templates = []
    for probe in ("a small test", "Another sentence, with punctuation!"):
        raw = tokenizer(probe, add_special_tokens=False, truncation=False,
                        padding=False, verbose=False)["input_ids"]
        encoded = tokenizer(probe, add_special_tokens=True, truncation=False,
                            padding=False, return_special_tokens_mask=True,
                            return_attention_mask=True, verbose=False)
        ids = list(map(int, encoded["input_ids"]))
        special = list(encoded["special_tokens_mask"])
        positions = [i for i, flag in enumerate(special) if not flag]
        if (not positions or positions != list(range(positions[0], positions[-1] + 1))
                or ids[positions[0]:positions[-1] + 1] != list(raw)):
            raise RuntimeError(f"{type(tokenizer).__name__}: unsupported single-sequence token template.")
        lo, hi = positions[0], positions[-1] + 1
        template = {"before": ids[:lo], "after": ids[hi:], "types": None}
        if "token_type_ids" in encoded:
            types = list(map(int, encoded["token_type_ids"]))
            if len(set(types[lo:hi])) != 1:
                raise RuntimeError("The tokenizer uses a nonconstant single-sequence token type.")
            template["types"] = (types[:lo], types[lo], types[hi:])
        templates.append(template)
    if templates[0] != templates[1]:
        raise RuntimeError("The tokenizer's single-sequence wrapper depends on probe content.")
    tokenizer._goodreads_single_sequence_template = templates[0]
    return templates[0]


def _pack_evaluation_ids(tokenizer, ids):
    template = _evaluation_token_template(tokenizer)
    packed = template["before"] + list(map(int, ids)) + template["after"]
    result = {"input_ids": packed, "attention_mask": [1] * len(packed)}
    if template["types"] is not None:
        before, body, after = template["types"]
        result["token_type_ids"] = before + [body] * len(ids) + after
    return result


def text_windows(tokenizer, text, max_length, prefix="", long_text_policy="error"):
    """Notebook 03 verbatim: short inputs unchanged; long inputs split without re-tokenising."""
    max_length = int(max_length)
    if max_length < 2 or long_text_policy not in {"error", "truncate", "chunk_mean"}:
        raise ValueError("Invalid evaluator context limit or long-text policy.")
    text = clean_text(text)
    content = tokenizer(text, add_special_tokens=False, truncation=False,
                        padding=False, verbose=False)["input_ids"]
    prefix_ids = (tokenizer(prefix, add_special_tokens=False, truncation=False,
                            padding=False, verbose=False)["input_ids"] if prefix else [])
    full = tokenizer(prefix + text, add_special_tokens=True, truncation=False,
                     padding=False, return_attention_mask=True, verbose=False)
    full = {k: v for k, v in dict(full).items() if k in {"input_ids", "attention_mask", "token_type_ids"}}
    length = len(full["input_ids"])
    if length <= max_length:
        return [full], [max(1, len(content))], length, False, False
    if long_text_policy == "error":
        raise ValueError(f"Evaluator input has {length} tokens, limit {max_length}.")
    if long_text_policy == "truncate":
        encoded = tokenizer(prefix + text, add_special_tokens=True, truncation=True,
                            max_length=max_length, padding=False,
                            return_attention_mask=True, verbose=False)
        encoded = {k: v for k, v in dict(encoded).items()
                   if k in {"input_ids", "attention_mask", "token_type_ids"}}
        return [encoded], [max(1, len(encoded["input_ids"]))], length, False, True
    template = _evaluation_token_template(tokenizer)
    budget = max_length - len(prefix_ids) - len(template["before"]) - len(template["after"])
    if budget <= 0 or not content:
        raise ValueError("No positive content-token budget for long-review windows.")
    windows, weights = [], []
    for start in range(0, len(content), budget):
        segment = content[start:start + budget]
        encoded = _pack_evaluation_ids(tokenizer, prefix_ids + segment)
        if len(encoded["input_ids"]) > max_length:
            raise AssertionError("Constructed window exceeds the model input ceiling.")
        windows.append(encoded)
        weights.append(len(segment))
    if sum(weights) != len(content):
        raise AssertionError("Windowing did not cover each content token exactly once.")
    return windows, weights, length, True, False


def plan_windows(tokenizer, texts, max_length, prefix="", long_text_policy="error"):
    """Tokenise every text once. Returns windows, owner index, weight, and an audit."""
    windows, owners, weights = [], [], []
    lengths = np.empty(len(texts), np.int32)
    chunked = np.zeros(len(texts), bool)
    truncated = np.zeros(len(texts), bool)
    for i, text in enumerate(texts):
        packs, token_weights, length, was_chunked, was_truncated = text_windows(
            tokenizer, text, max_length, prefix, long_text_policy)
        windows.extend(packs)
        owners.extend([i] * len(packs))
        weights.extend(token_weights)
        lengths[i], chunked[i], truncated[i] = length, was_chunked, was_truncated
    audit = {"n_texts": len(texts), "n_windows": len(windows),
             "n_chunked": int(chunked.sum()), "n_truncated": int(truncated.sum()),
             "input_token_max": int(lengths.max()) if len(lengths) else 0,
             "input_token_p99": float(np.quantile(lengths, .99)) if len(lengths) else 0.0}
    return windows, np.asarray(owners, np.int64), np.asarray(weights, np.float64), audit


def length_sorted_batches(lengths, token_budget, max_batch=512):
    """Group indices (sorted by length, longest first) so that n * max_len <= budget."""
    order = np.argsort(-np.asarray(lengths), kind="stable")
    batches, current, current_max = [], [], 0
    for index in order:
        length = int(lengths[index])
        new_max = max(current_max, length)
        if current and (new_max * (len(current) + 1) > token_budget or len(current) >= max_batch):
            batches.append(current)
            current, new_max = [], length
        current.append(int(index))
        current_max = new_max
    if current:
        batches.append(current)
    return batches


# ------------------------------------------------------------ models
class TextModel:
    """One evaluator model kept resident while it encodes several populations."""

    def __init__(self, cfg, spec, kind="embedding"):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self.spec, self.kind = dict(spec), kind
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = (torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
                      else torch.float16 if self.device.type == "cuda" else torch.float32)
        path = resolve_model_path(cfg, spec["model_id"], spec.get("local_dir"), spec.get("revision"))
        self.path = path
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), padding_side="right",
                                                       trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        cls = AutoModel if kind == "embedding" else AutoModelForSequenceClassification
        self.model = cls.from_pretrained(str(path), dtype=self.dtype, trust_remote_code=True).to(self.device).eval()
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False
        self.labels = None
        if kind != "embedding":
            mapping = self.model.config.id2label
            self.labels = [str(mapping[i] if i in mapping else mapping[str(i)])
                           for i in range(self.model.config.num_labels)]
        self.commit = getattr(self.model.config, "_commit_hash", None)
        budget = cfg["features"].get("token_budget", "auto")
        if str(budget) == "auto":
            vram = (torch.cuda.get_device_properties(0).total_memory / 2**30
                    if self.device.type == "cuda" else 0)
            budget = 131072 if vram >= 70 else 65536 if vram >= 35 else 16384 if vram else 8192
        self.token_budget = int(budget)

    def close(self):
        import torch
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def encode(self, texts, desc=""):
        """Return (matrix float32 [n, d], audit). Same pooling/normalisation as notebook 03."""
        import torch

        spec = self.spec
        windows, owners, weights, audit = plan_windows(
            self.tokenizer, list(texts), spec.get("max_length", 512), spec.get("prefix", ""),
            spec.get("long_text_policy", "error"))
        lengths = np.asarray([len(w["input_ids"]) for w in windows])
        pooled = None
        denominators = np.zeros(len(texts), np.float64)
        budget = self.token_budget
        pending = length_sorted_batches(lengths, budget)
        done = 0
        while pending:
            batch = pending.pop(0)
            try:
                with torch.inference_mode():
                    values = self._forward([windows[i] for i in batch])
            except torch.cuda.OutOfMemoryError:
                if len(batch) == 1:
                    raise
                torch.cuda.empty_cache()
                half = len(batch) // 2
                pending = [batch[:half], batch[half:]] + pending
                continue
            if pooled is None:
                pooled = np.zeros((len(texts), values.shape[1]), np.float32)
            for j, window_index in enumerate(batch):
                owner = owners[window_index]
                pooled[owner] += float(weights[window_index]) * values[j]
                denominators[owner] += float(weights[window_index])
            done += len(batch)
        if (denominators <= 0).any():
            raise AssertionError("A document has no positively weighted token window.")
        pooled /= denominators[:, None]
        if self.kind == "embedding" and spec.get("normalize", True):
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            if (norms < 1e-12).any():
                raise RuntimeError("A normalized embedding has zero norm.")
            pooled /= np.maximum(norms, 1e-12)
        if not np.isfinite(pooled).all():
            raise RuntimeError(f"Nonfinite outputs from {spec['model_id']}.")
        audit.update({"model_id": spec["model_id"], "model_commit": self.commit,
                      "inference_dtype": str(self.dtype), "labels": self.labels,
                      "token_budget": budget, "population": desc})
        return pooled, audit

    def _forward(self, packs):
        import torch

        tokens = self.tokenizer.pad(packs, padding=True, return_tensors="pt")
        if tokens["input_ids"].shape[1] > int(self.spec.get("max_length", 512)):
            raise AssertionError("An oversized evaluator input reached batching.")
        tokens = {k: v.to(self.device) for k, v in tokens.items() if k in self.tokenizer.model_input_names}
        output = self.model(**tokens)
        if self.kind == "multilabel":
            features = output.logits.float().sigmoid()
        elif self.kind == "categorical":
            features = output.logits.float().softmax(dim=-1)
        else:
            hidden, mask = output.last_hidden_state, tokens["attention_mask"]
            pooling = self.spec.get("pooling", "mean")
            if pooling == "last":
                if bool((mask[:, -1].sum() == mask.shape[0]).item()):
                    features = hidden[:, -1]
                else:
                    lengths = mask.sum(dim=1) - 1
                    features = hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]
            elif pooling == "cls":
                features = hidden[:, 0]
            elif pooling == "mean":
                features = (hidden.float() * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            else:
                raise ValueError(f"Unsupported pooling: {pooling}")
            features = features.float()
            dim = self.spec.get("output_dim")
            if dim:
                features = features[:, :int(dim)]
        return features.float().cpu().numpy()


def sentiment_star_order(labels):
    """Validate nlptown labels and return the column order 1..5 stars (notebook 03 Section 12)."""
    stars = [int(re.search(r"[1-5]", label).group()) if re.search(r"[1-5]", label) else None
             for label in labels]
    if sorted(x for x in stars if x is not None) != [1, 2, 3, 4, 5]:
        raise ValueError(f"Unexpected five-level sentiment labels: {labels}")
    return np.argsort(stars)


def feature_specs(cfg):
    """[(name, spec, kind)] for every enabled evaluator, in a fixed order."""
    specs = []
    for name, spec in cfg["features"]["encoders"].items():
        if spec is not None and spec.get("enabled", True):
            specs.append((name, spec, "embedding"))
    for name, spec in cfg["features"]["classifiers"].items():
        if spec is not None and spec.get("enabled", True):
            specs.append((name, spec, spec["kind"]))
    return specs


def encode_all(cfg, populations, out_paths, store_dtype=None, skip_existing=True):
    """Encode {population: texts} with every evaluator; save each to out_paths[(name, pop)].

    One model is loaded at a time and reused for all populations. Returns audits.
    """
    from .common import json_dump, save_npy

    store_dtype = store_dtype or cfg["features"].get("storage_dtype", "float16")
    audits = {}
    for name, spec, kind in feature_specs(cfg):
        todo = {pop: texts for pop, texts in populations.items()
                if not (skip_existing and out_paths[(name, pop)].is_file())}
        if not todo:
            continue
        log(f"features: {name} on {list(todo)}")
        model = TextModel(cfg, spec, kind)
        try:
            for pop, texts in todo.items():
                values, audit = model.encode(texts, desc=pop)
                if name == "sentiment5":
                    order = sentiment_star_order(model.labels)
                    values = values[:, order]
                    audit["labels"] = [str(i) for i in range(1, 6)]
                dtype = store_dtype if kind == "embedding" else "float32"
                save_npy(values.astype(dtype), out_paths[(name, pop)])
                json_dump({**audit, "spec": spec, "kind": kind, "storage_dtype": dtype,
                           "model_path": str(model.path)},
                          out_paths[(name, pop)].with_suffix(".json"))
                audits[(name, pop)] = audit
        finally:
            model.close()
    return audits
