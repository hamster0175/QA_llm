"""Tokenization helpers for question-answer teacher forcing."""

from __future__ import annotations

from typing import Any

import numpy as np


def encode_qa(
    tokenizer: Any,
    question: str,
    answer: str,
    max_length: int,
    return_offsets_mapping: bool = False,
) -> dict[str, Any]:
    """Encode ``[question; answer]`` and mark question/answer token positions.

    The tokenizer is called in pair mode so that sequence ownership can be
    recovered via ``sequence_ids()``. Tokens assigned to sequence ``0`` are
    question tokens; tokens assigned to sequence ``1`` are answer tokens;
    special tokens are excluded from both masks.
    """
    encoding = tokenizer(
        question,
        answer,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        return_attention_mask=True,
        return_offsets_mapping=return_offsets_mapping,
    )

    sequence_ids = _extract_sequence_ids(encoding)
    input_ids = np.asarray(encoding["input_ids"], dtype=np.int64)
    attention_mask = np.asarray(encoding["attention_mask"], dtype=np.int64)
    question_token_mask = np.asarray([seq_id == 0 for seq_id in sequence_ids], dtype=bool)
    answer_token_mask = np.asarray([seq_id == 1 for seq_id in sequence_ids], dtype=bool)

    if input_ids.ndim != 1:
        raise ValueError("encode_qa expects a single question-answer example")
    if not answer_token_mask.any():
        raise ValueError("Encoded sequence does not contain any answer tokens")
    if np.any(question_token_mask & answer_token_mask):
        raise ValueError("Question and answer token masks must not overlap")

    result: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "answer_token_mask": answer_token_mask,
        "question_token_mask": question_token_mask,
    }
    if return_offsets_mapping:
        if "offset_mapping" not in encoding:
            raise ValueError("Tokenizer encoding did not return offset_mapping")
        result["offset_mapping"] = [
            (int(start), int(end))
            for start, end in encoding["offset_mapping"]
        ]
    return result


def _extract_sequence_ids(encoding: Any) -> list[int | None]:
    """Extract per-token sequence ownership from a tokenizer encoding."""
    if hasattr(encoding, "sequence_ids"):
        return list(encoding.sequence_ids())
    raise ValueError(
        "Tokenizer encoding must provide sequence_ids() so question/answer "
        "token ownership can be recovered."
    )
