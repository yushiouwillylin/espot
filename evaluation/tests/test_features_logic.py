"""Length-sorted batching must not change outputs or their order (no torch needed)."""

import numpy as np

from gda_eval import features as F


class FakeTok:
    """Word-level tokenizer with a [CLS] ... [SEP] template."""

    def __call__(self, text, add_special_tokens=False, return_special_tokens_mask=False, **kw):
        ids = [len(w) + 10 for w in str(text).split()]
        if add_special_tokens:
            ids = [1] + ids + [2]
        out = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if return_special_tokens_mask:
            out["special_tokens_mask"] = [1] + [0] * (len(ids) - 2) + [1] if add_special_tokens else [0] * len(ids)
        return out


def run():
    rng = np.random.default_rng(0)
    texts = [" ".join("w" * int(k) for k in rng.integers(1, 8, int(n))) for n in rng.integers(1, 40, 57)]
    model = F.TextModel.__new__(F.TextModel)
    model.spec = {"model_id": "fake", "max_length": 12, "prefix": "", "long_text_policy": "chunk_mean",
                  "normalize": False}
    model.kind, model.tokenizer, model.token_budget = "categorical", FakeTok(), 40
    model.commit, model.labels, model.dtype = None, None, "float32"
    calls = []

    def fake_forward(packs):
        calls.append(len(packs))
        return np.asarray([[float(np.mean(p["input_ids"])), float(len(p["input_ids"]))] for p in packs])

    model._forward = fake_forward
    import contextlib
    import sys
    import types
    real = sys.modules.get("torch")
    if real is None:  # CPU test environment without torch: a minimal stand-in for encode()
        sys.modules["torch"] = types.SimpleNamespace(
            inference_mode=contextlib.nullcontext,
            cuda=types.SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=lambda: None))
    try:
        got, audit = model.encode(texts)
    finally:
        if real is None:
            del sys.modules["torch"]
    # reference: one window at a time, notebook weighting
    for i, text in enumerate(texts):
        windows, weights, *_ = F.text_windows(FakeTok(), text, 12, "", "chunk_mean")
        values = fake_forward(windows)
        expected = (np.asarray(weights)[:, None] * values).sum(0) / sum(weights)
        assert np.allclose(got[i], expected), i
    assert audit["n_chunked"] > 0 and len(calls) > 1
    lengths = np.asarray([3, 12, 7, 12, 5, 1, 9])
    for batch in F.length_sorted_batches(lengths, token_budget=24):
        assert len(batch) == 1 or len(batch) * lengths[batch].max() <= 24
    batches = F.length_sorted_batches(np.asarray([5, 1, 9, 3, 9, 2]), token_budget=18)
    assert sorted(sum(batches, [])) == list(range(6))
    print("features batching: OK", audit)


if __name__ == "__main__":
    run()
