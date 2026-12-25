"""Per-request vLLM seeds keyed by the LOGICAL rollout (schema logical_v2). Pure; no torch.

A rollout is one vLLM call of books_per_rollout x num_generations requests, in
sampler order (each book's prompt repeated G times). Seeds depend on
(rollout stream seed, rollout index, request position, group size, prompt hash)
and on nothing about micro-batching, so any GPU split requests the same seeds.
"""
from __future__ import annotations

import hashlib
import struct

SCHEMA = "logical_v2"
_REQUEST = b"gda-grpo-vllm-request\0" + SCHEMA.encode() + b"\0"
_CALL = b"gda-grpo-vllm-call\0" + SCHEMA.encode() + b"\0"
_MOD = 2**63 - 1


def prompt_digest(prompt: str) -> bytes:
    if not isinstance(prompt, str):
        raise TypeError("This seed schema supports text-only prompts.")
    raw = prompt.encode("utf-8", errors="strict")
    return hashlib.sha256(b"text:utf8\0" + struct.pack(">Q", len(raw)) + raw).digest()


def request_seed(rollout_seed: int, rollout_index: int, position: int, group_size: int, digest: bytes) -> int:
    values = (rollout_seed, rollout_index, position, group_size)
    if any(int(v) < 0 for v in values):
        raise ValueError("Seed coordinates must be nonnegative.")
    framed = _REQUEST + struct.pack(">QQQQ", *map(int, values)) + bytes(digest)
    return int.from_bytes(hashlib.sha256(framed).digest()[:8], "big") % _MOD


def call_seed(rollout_seed: int, rollout_index: int) -> int:
    framed = _CALL + struct.pack(">QQ", int(rollout_seed), int(rollout_index))
    return int.from_bytes(hashlib.sha256(framed).digest()[:8], "big") % _MOD


def rollout_request_seeds(prompts: list, rollout_seed: int, rollout_index: int, group_size: int) -> list[int]:
    if len(prompts) % group_size:
        raise RuntimeError(f"{len(prompts)} requests do not split into groups of {group_size}.")
    seeds = []
    for start in range(0, len(prompts), group_size):
        group = prompts[start:start + group_size]
        if any(p != group[0] for p in group):
            raise RuntimeError("The G repeated requests for a book are not contiguous and identical.")
        digest = prompt_digest(group[0])
        seeds += [request_seed(rollout_seed, rollout_index, pos, group_size, digest)
                  for pos in range(start, start + group_size)]
    if len(set(seeds)) != len(seeds):
        raise RuntimeError("Duplicate request seeds in one rollout.")
    return seeds
