"""Natural joint (rating, review) generation with a fixed number of valid samples per book.

Changes from notebook 03 Section 5:
* sampling seed = hash(eval_seed, replicate, book, round): shared by all checkpoints
  of one replicate (common random numbers for SFT vs SFT+RLDA), independent across
  replicates, and independent of any display name;
* each book gets `first_round_attempts` draws, then small top-up rounds until it
  has `valid_per_book` support-valid reviews. Draws are i.i.d., so the first N valid
  ones are an i.i.d. sample of valid outputs; validity rates are reported separately
  on the first `validity_attempts` draws;
* chunks of books are committed to disk as they finish, so an interrupted job resumes.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .common import deterministic_uint64, log, read_table, stable_hash, write_table
from .parse import annotate_attempts

RAW_COLUMNS = ["item_key", "sample_idx", "round", "generation_seed", "raw_output", "finish_reason",
               "stop_reason", "stop_closure_reattached", "n_generated_tokens"]


def request_seed(eval_seed, replicate, item_key, round_index) -> int:
    return deterministic_uint64(eval_seed, "joint_v2", int(replicate), str(item_key), int(round_index)) % (2**31 - 1)


# ------------------------------------------------------------ backends
class VLLMBackend:
    """One engine per job; LoRA adapters are switched per checkpoint."""

    def __init__(self, cfg, base_path, max_lora_rank=None, enable_lora=True):
        import torch
        from vllm import LLM

        vcfg = cfg["vllm"]
        vram = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0

        def auto(value, large, medium, small):
            if str(value).lower() != "auto":
                return int(value)
            return int(large if vram >= 70 else medium if vram >= 35 else small)

        kwargs = dict(
            model=str(base_path), tokenizer=str(base_path), trust_remote_code=True,
            dtype="bfloat16" if torch.cuda.is_bf16_supported() else "float16",
            tensor_parallel_size=1, gpu_memory_utilization=float(vcfg["gpu_memory_utilization"]),
            max_model_len=int(vcfg["max_model_len"]),
            max_num_seqs=auto(vcfg.get("max_num_seqs", "auto"), 512, 256, 64),
            max_num_batched_tokens=auto(vcfg.get("max_num_batched_tokens", "auto"), 65536, 32768, 8192),
            enable_prefix_caching=bool(vcfg.get("enable_prefix_caching", True)),
            enable_chunked_prefill=True, generation_config="vllm",
            seed=int(cfg["generation"]["eval_seed"]), enforce_eager=False, disable_log_stats=True,
            enable_lora=bool(enable_lora), max_loras=1,
            max_lora_rank=int(max_lora_rank or vcfg.get("max_lora_rank", 64)),
        )
        optional = {"disable_log_stats", "enable_prefix_caching", "enable_chunked_prefill",
                    "generation_config", "max_num_batched_tokens", "max_num_seqs", "enforce_eager"}
        log("vLLM: initialising engine")
        while True:
            try:
                self.llm = LLM(**kwargs)
                break
            except TypeError as exc:
                import re
                match = re.search(r"unexpected keyword argument ['\"]([^'\"]+)['\"]", str(exc))
                key = match.group(1) if match else None
                if key not in optional or key not in kwargs:
                    raise
                log(f"vLLM: dropping unsupported optional argument {key}")
                kwargs.pop(key)
        self.engine_kwargs = {k: v for k, v in kwargs.items() if k not in {"model", "tokenizer"}}
        self.cfg = cfg

    def generate(self, requests, lora=None):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        g = self.cfg["generation"]
        params = []
        for request in requests:
            kwargs = dict(n=int(request["n"]), temperature=float(g["temperature"]), top_p=float(g["top_p"]),
                          max_tokens=int(g["max_new_tokens"]), seed=int(request["seed"]),
                          stop=["}"] if g.get("json_early_stop", True) else None,
                          include_stop_str_in_output=bool(g.get("json_early_stop", True)),
                          skip_special_tokens=True)
            try:
                params.append(SamplingParams(**kwargs))
            except TypeError:
                kwargs.pop("include_stop_str_in_output", None)
                params.append(SamplingParams(**kwargs))
        lora_request = LoRARequest(lora[0], int(lora[1]), str(lora[2])) if lora else None
        results = self.llm.generate([r["prompt"] for r in requests], sampling_params=params,
                                    lora_request=lora_request, use_tqdm=False)
        if len(results) != len(requests):
            raise RuntimeError("vLLM returned an incomplete request batch.")
        out = []
        for request, result in zip(requests, results):
            if len(result.outputs) != int(request["n"]):
                raise RuntimeError("vLLM returned fewer/more completions than requested.")
            out.append([{"text": str(c.text), "finish_reason": getattr(c, "finish_reason", None),
                         "stop_reason": getattr(c, "stop_reason", None),
                         "n_tokens": int(len(c.token_ids))} for c in result.outputs])
        return out

    def close(self):
        import gc

        import torch
        try:
            del self.llm
        except AttributeError:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ------------------------------------------------------------ generation driver
def _rows_from_outputs(request, outputs, json_early_stop=True):
    rows = []
    for offset, candidate in enumerate(outputs):
        raw, finish, stop = candidate["text"], candidate["finish_reason"], candidate["stop_reason"]
        reattached = False
        # Reattach only when vLLM confirms that the configured string stop was used.
        if json_early_stop and finish == "stop" and str(stop) == "}" and not raw.rstrip().endswith("}"):
            raw, reattached = raw.rstrip() + "}", True
        rows.append({"item_key": request["item_key"], "sample_idx": int(request["first_index"] + offset),
                     "round": int(request["round"]), "generation_seed": int(request["seed"]),
                     "raw_output": raw, "finish_reason": None if finish is None else str(finish),
                     "stop_reason": None if stop is None else str(stop),
                     "stop_closure_reattached": reattached, "n_generated_tokens": int(candidate["n_tokens"])})
    return rows


def generate_checkpoint(backend, cfg, schema, books, replicate, out_path, token_lengths_fn,
                        max_review_tokens, lora=None, label="model"):
    """Generate and parse attempts for one checkpoint; write generations parquet.

    books: DataFrame with item_key, chat_prompt. Returns the annotated frame.
    """
    g = cfg["generation"]
    target = int(g["valid_per_book"])
    parts_dir = Path(out_path).parent / f"_parts_{Path(out_path).stem}"
    parts_dir.mkdir(parents=True, exist_ok=True)
    prompts = dict(zip(books["item_key"].astype(str), books["chat_prompt"]))
    items = list(prompts)
    chunk_size = max(1, int(cfg["vllm"].get("books_per_chunk", 50)))
    frames = []
    for round_index in range(int(g["max_topup_rounds"]) + 1):
        done = pd.concat(frames, ignore_index=True) if frames else None
        requests = []
        for item in items:
            if done is None:
                n, first = int(g["first_round_attempts"]), 0
            else:
                book = done[done["item_key"] == item]
                valid = int(book["support_valid"].sum())
                if valid >= target:
                    continue
                n = max(int(g["topup_min_attempts"]), 2 * (target - valid))
                first = int(book["sample_idx"].max()) + 1
            requests.append({"item_key": item, "prompt": prompts[item], "n": n, "first_index": first,
                             "round": round_index, "seed": request_seed(g["eval_seed"], replicate, item, round_index)})
        if not requests:
            break
        if round_index:
            log(f"{label}: top-up round {round_index} for {len(requests)} books")
        for start in range(0, len(requests), chunk_size):
            chunk = requests[start:start + chunk_size]
            key = stable_hash([(r["item_key"], r["n"], r["first_index"], r["seed"]) for r in chunk], n=16)
            part = parts_dir / f"r{round_index:02d}_{start // chunk_size:04d}_{key}.parquet"
            if part.is_file():
                frames.append(read_table(part))
                continue
            outputs = backend.generate(chunk, lora=lora)
            rows = [row for request, out in zip(chunk, outputs)
                    for row in _rows_from_outputs(request, out, g.get("json_early_stop", True))]
            frame = pd.DataFrame(rows, columns=RAW_COLUMNS)
            frame = annotate_attempts(frame, schema, token_lengths_fn, max_review_tokens, g["parse_policy"])
            write_table(frame, part)
            frames.append(frame)
            log(f"{label}: committed {len(frame)} attempts ({start + len(chunk)}/{len(requests)} books, round {round_index})")
    frame = pd.concat(frames, ignore_index=True).sort_values(["item_key", "sample_idx"]).reset_index(drop=True)
    if frame.duplicated(["item_key", "sample_idx"]).any():
        raise RuntimeError("Duplicate (item_key, sample_idx) attempts; delete the _parts folder and rerun.")
    frame = mark_selection(frame, target)
    write_table(frame, out_path)
    for part in parts_dir.glob("*.parquet"):
        part.unlink()
    try:
        parts_dir.rmdir()
    except OSError:
        pass
    return frame


def mark_selection(frame, target):
    """selected = the first `target` support-valid attempts of each book by sample_idx."""
    frame = frame.sort_values(["item_key", "sample_idx"]).reset_index(drop=True)
    rank = frame["support_valid"].astype(int).groupby(frame["item_key"]).cumsum()
    frame["selected"] = frame["support_valid"] & (rank <= target)
    frame["selected_rank"] = np.where(frame["selected"], rank - 1, -1).astype(int)
    return frame


class FakeBackend:
    """Deterministic stand-in for tests: outputs depend only on (seed, index, lora)."""

    def __init__(self, invalid_rate=0.1):
        self.invalid_rate = invalid_rate
        self.calls = 0

    def generate(self, requests, lora=None):
        self.calls += 1
        out = []
        for request in requests:
            rng = np.random.default_rng([request["seed"], 0 if lora is None else int(lora[1])])
            rows = []
            for _ in range(int(request["n"])):
                u = rng.random()
                rating = ["low", "neutral", "high"][int(rng.integers(0, 3))]
                words = " ".join(f"word{int(x)}" for x in rng.integers(0, 50, size=int(rng.integers(3, 12))))
                if u < self.invalid_rate:
                    rows.append({"text": "not json at all", "finish_reason": "stop", "stop_reason": None, "n_tokens": 4})
                else:
                    text = f'{{"review_rating_group": "{rating}", "review_text": "Review {words}."'
                    rows.append({"text": text, "finish_reason": "stop", "stop_reason": "}", "n_tokens": 20})
            out.append(rows)
        return out

    def close(self):
        pass
