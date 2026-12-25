"""Joint-output parsing, ported verbatim from notebook 03 Section 3 (+ Section 6 status logic).

Every function keeps the notebook's behaviour; the only change is that the rating
schema is passed explicitly instead of read from notebook globals.
"""

from __future__ import annotations

import json
import re

from .common import clean_text
from .schema import RatingSchema


def first_json(text):
    text = str(text)
    start = text.find("{")
    if start < 0:
        return None, None, None
    depth, in_string, escaped = 0, False, False
    for index, char in enumerate(text[start:], start):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        else:
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index + 1], start, index + 1
    return None, start, None


def plausible_review(text):
    text = clean_text(text)
    words = re.findall(r"\b[\w'’.-]+\b", text, flags=re.UNICODE)
    if text.lower() in {"", "none", "null", "n/a", "...", "<nonempty review prose>"}:
        return False
    return len(words) >= 2 and sum(ch.isalpha() for ch in text) >= 4


def strict_parse_full(raw, schema: RatingSchema):
    candidate, start, end = first_json(raw)
    if candidate is None:
        return None, "no_json" if start is None else "unclosed_json"
    if str(raw)[:start].strip() or str(raw)[end:].strip():
        return None, "extra_text"
    try:
        obj = json.loads(candidate)
    except Exception:
        return None, "invalid_json_syntax"
    if not isinstance(obj, dict) or set(obj) != {schema.field, "review_text"}:
        return None, "wrong_fields"
    target_key = schema.target_value_to_key(obj.get(schema.field))
    review = clean_text(obj.get("review_text", ""))
    if target_key is None:
        return None, "invalid_rating_target"
    if not review:
        return None, "empty_review"
    return {"rating_target": target_key, "review_text": review}, "strict_valid"


def relaxed_json_semantics(raw, schema: RatingSchema):
    candidate, _, _ = first_json(raw)
    if candidate is None:
        return None
    try:
        obj = json.loads(candidate)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    target_key = schema.target_value_to_key(obj.get(schema.field))
    review = clean_text(obj.get("review_text", ""))
    if target_key is None or not plausible_review(review):
        return None
    return {"rating_target": target_key, "review_text": review}


def strip_markdown_fence(text):
    text = str(text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s*```$", "", text).strip()


def ends_naturally(text):
    return bool(re.search(r"[.!?…][\"'’”\)\]]*$", clean_text(text)))


def manual_joint_semantics(raw, schema: RatingSchema):
    text = strip_markdown_fence(raw)
    field = re.escape(schema.field)
    target_pattern = r"low|neutral|high" if schema.mode == "grouped_3" else r"[1-5]"
    target_match = re.search(
        rf"[\"']?{field}[\"']?\s*:\s*[\"']?({target_pattern})[\"']?",
        text,
        flags=re.IGNORECASE,
    )
    if target_match is None:
        return None
    target_key = schema.target_value_to_key(target_match.group(1))
    review_match = re.search(
        r"[\"']?review_text[\"']?\s*:\s*([\"'])",
        text[target_match.end():],
        flags=re.IGNORECASE,
    )
    if target_key is None or review_match is None:
        return None
    start = target_match.end() + review_match.end()
    tail = text[start:]
    terminal = re.match(r"(?s)^(.*)[\"']\s*}\s*$", tail)
    had_closure = terminal is not None
    review = clean_text(terminal.group(1) if terminal else tail)
    if not plausible_review(review):
        return None
    return {"rating_target": target_key, "review_text": review, "had_closure": had_closure}


def parse_joint_attempt(raw, finish_reason, schema: RatingSchema):
    parsed, reason = strict_parse_full(raw, schema)
    if parsed is not None:
        return {**parsed, "strict_ok": True, "parse_class": "strict_valid", "parse_reason": reason}
    if str(finish_reason) == "length":
        return {
            "rating_target": None, "review_text": None, "strict_ok": False,
            "parse_class": "length_truncated", "parse_reason": reason,
        }
    relaxed = relaxed_json_semantics(raw, schema)
    if relaxed is not None:
        return {
            **relaxed, "strict_ok": False, "parse_class": "format_recovered",
            "parse_reason": "valid_json_with_minor_schema_or_surrounding_text",
        }
    manual = manual_joint_semantics(raw, schema)
    if manual is not None and (manual["had_closure"] or ends_naturally(manual["review_text"])):
        return {
            "rating_target": manual["rating_target"], "review_text": manual["review_text"],
            "strict_ok": False, "parse_class": "format_recovered",
            "parse_reason": "malformed_json_or_missing_final_closure",
        }
    return {
        "rating_target": None, "review_text": None, "strict_ok": False,
        "parse_class": "genuine_invalid", "parse_reason": reason,
    }


def valid_utf8(text) -> bool:
    if text is None:
        return True
    try:
        str(text).encode("utf-8", errors="strict")
        return True
    except UnicodeEncodeError:
        return False


def annotate_attempts(frame, schema: RatingSchema, token_lengths_fn, max_review_tokens: int,
                      parse_policy: str = "recover_formatting"):
    """Parse raw attempts and add the notebook's Section 6 columns in place.

    Adds: rating_target, review_text, strict_ok, parse_class, parse_reason,
    review_policy_tokens, within_review_support, support_valid, evaluation_status.
    """
    import numpy as np
    import pandas as pd

    if parse_policy not in {"strict", "recover_formatting"}:
        raise ValueError("parse_policy must be strict or recover_formatting")
    finish = frame["finish_reason"].tolist() if "finish_reason" in frame else [""] * len(frame)
    parsed = [parse_joint_attempt(raw, reason, schema) for raw, reason in zip(frame["raw_output"], finish)]
    parsed = pd.DataFrame(parsed, index=frame.index)
    for column in parsed.columns:
        frame[column] = parsed[column]
    bad_unicode = frame["review_text"].notna() & ~frame["review_text"].map(valid_utf8)
    frame.loc[bad_unicode, "parse_reason"] = "invalid_unicode_surrogate"
    frame.loc[bad_unicode, "review_text"] = None
    frame["review_policy_tokens"] = np.nan
    has_review = frame["review_text"].notna()
    if has_review.any():
        frame.loc[has_review, "review_policy_tokens"] = token_lengths_fn(
            frame.loc[has_review, "review_text"].astype(str).tolist())
    frame["within_review_support"] = (frame["review_policy_tokens"].notna()
                                      & frame["review_policy_tokens"].le(max_review_tokens))
    candidate_ok = frame["parse_class"].isin(["strict_valid", "format_recovered"])
    if parse_policy == "strict":
        candidate_ok = frame["parse_class"].eq("strict_valid")
    frame["support_valid"] = candidate_ok & frame["within_review_support"]
    frame["evaluation_status"] = frame["parse_class"]
    frame.loc[candidate_ok & ~frame["within_review_support"], "evaluation_status"] = "overlength"
    frame.loc[bad_unicode, "evaluation_status"] = "genuine_invalid"
    return frame
