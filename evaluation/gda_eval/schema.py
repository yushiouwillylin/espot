"""Rating schema and prompt rendering, ported verbatim from notebook 03 Sections 2-3."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RatingSchema:
    mode: str
    field: str
    labels: tuple
    exact_to_target: dict
    ordered_support: tuple
    system_message: str
    full_task: str

    @property
    def label_keys(self) -> list:
        return [self.target_value_to_key(label) for label in self.labels]

    def target_value_to_key(self, value):
        if self.mode == "grouped_3":
            value = str(value).strip().lower()
            return value if value in {"low", "neutral", "high"} else None
        try:
            value = int(value)
        except Exception:
            return None
        return str(value) if 1 <= value <= 5 else None

    def exact_rating_to_target_key(self, rating):
        return self.target_value_to_key(self.exact_to_target[int(rating)])

    def json_rating_value(self, target_key):
        """Value written into the JSON rating field for a target key."""
        return target_key if self.mode == "grouped_3" else int(target_key)


GROUPED_3 = RatingSchema(
    mode="grouped_3",
    field="review_rating_group",
    labels=("low", "neutral", "high"),
    exact_to_target={1: "low", 2: "low", 3: "neutral", 4: "high", 5: "high"},
    ordered_support=(1.0, 2.0, 3.0),
    system_message=(
        "Write one realistic Goodreads-style user review. Return exactly one valid JSON object "
        "with fields in this order: review_rating_group and review_text. The rating group must be "
        "low, neutral, or high, where low means 1–2 stars, neutral means 3 stars, and high means "
        "4–5 stars. Return no Markdown or extra text."
    ),
    full_task=(
        "### Task\nGenerate one realistic Goodreads reader response for this book. Return only:\n"
        '{"review_rating_group": "<low, neutral, or high>", "review_text": "<nonempty review prose>"}'
    ),
)

EXACT_5 = RatingSchema(
    mode="exact_5",
    field="review_rating",
    labels=(1, 2, 3, 4, 5),
    exact_to_target={i: i for i in range(1, 6)},
    ordered_support=(1.0, 2.0, 3.0, 4.0, 5.0),
    system_message=(
        "Write one realistic Goodreads-style user review. Return exactly one valid JSON object "
        "with fields in this order: review_rating and review_text. review_rating must be an integer "
        "from 1 to 5. Return no Markdown or extra text."
    ),
    full_task=(
        "### Task\nGenerate one realistic Goodreads reader response for this book. Return only:\n"
        '{"review_rating": <integer from 1 to 5>, "review_text": "<nonempty review prose>"}'
    ),
)


def get_schema(mode: str) -> RatingSchema:
    mode = str(mode).strip().lower()
    if mode == "grouped_3":
        return GROUPED_3
    if mode == "exact_5":
        return EXACT_5
    raise ValueError(f"Unsupported rating target mode: {mode}")


def metadata_only_part(prompt) -> str:
    return str(prompt).split("### Task", 1)[0].rstrip()


def build_user_prompt(schema: RatingSchema, generation_prompt: str) -> str:
    return metadata_only_part(generation_prompt) + "\n\n" + schema.full_task


def render_chat_prompt(tokenizer, schema: RatingSchema, generation_prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": schema.system_message},
            {"role": "user", "content": build_user_prompt(schema, generation_prompt)},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
