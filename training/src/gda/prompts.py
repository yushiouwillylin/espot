"""Rating schema, prompt rendering and SFT targets (ported unchanged from the 02 notebooks)."""
from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class RatingSchema:
    mode: str
    field: str
    labels: tuple
    exact_to_target: dict
    target_to_exact: dict
    system_message: str
    task_message: str

    def target(self, exact_rating: int):
        return self.exact_to_target[int(exact_rating)]

    def key(self, exact_rating: int) -> str:
        return str(self.target(exact_rating))


GROUPED_3 = RatingSchema(
    mode="grouped_3",
    field="review_rating_group",
    labels=("low", "neutral", "high"),
    exact_to_target={1: "low", 2: "low", 3: "neutral", 4: "high", 5: "high"},
    target_to_exact={"low": [1, 2], "neutral": [3], "high": [4, 5]},
    system_message=(
        "Write one realistic Goodreads-style user review. Return exactly one valid JSON object "
        "with fields in this order: review_rating_group and review_text. The rating group must be "
        "low, neutral, or high, where low means 1–2 stars, neutral means 3 stars, and high means "
        "4–5 stars. Return no Markdown or extra text."
    ),
    task_message=(
        "### Task\nGenerate one realistic Goodreads reader response for this book. Return only:\n"
        '{"review_rating_group": "<low, neutral, or high>", "review_text": "<nonempty review prose>"}'
    ),
)

EXACT_5 = RatingSchema(
    mode="exact_5",
    field="review_rating",
    labels=(1, 2, 3, 4, 5),
    exact_to_target={i: i for i in range(1, 6)},
    target_to_exact={i: [i] for i in range(1, 6)},
    system_message=(
        "Write one realistic Goodreads-style user review. Return exactly one valid JSON object "
        "with fields in this order: review_rating and review_text. review_rating must be an integer "
        "from 1 to 5. Return no Markdown or extra text."
    ),
    task_message=(
        "### Task\nGenerate one realistic Goodreads reader response for this book. Return only:\n"
        '{"review_rating": <integer from 1 to 5>, "review_text": "<nonempty review prose>"}'
    ),
)

SCHEMAS = {"grouped_3": GROUPED_3, "exact_5": EXACT_5}


def schema(mode: str) -> RatingSchema:
    return SCHEMAS[mode]


def metadata_only(generation_prompt: str) -> str:
    return str(generation_prompt).split("### Task", 1)[0].rstrip()


def render_book_prompt(tokenizer, generation_prompt: str, rs: RatingSchema) -> str:
    user_message = metadata_only(generation_prompt) + "\n\n" + rs.task_message
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": rs.system_message}, {"role": "user", "content": user_message}],
        tokenize=False, add_generation_prompt=True,
    )


def full_target(rs: RatingSchema, exact_rating: int, review_text: str) -> str:
    return json.dumps({rs.field: rs.target(exact_rating), "review_text": str(review_text)},
                      ensure_ascii=False, separators=(", ", ": "))


def rating_only_target_prefix(rs: RatingSchema, exact_rating: int) -> str:
    value = json.dumps(rs.target(exact_rating), ensure_ascii=False)
    return f'{{"{rs.field}": {value}, "review_text": "'
