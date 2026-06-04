"""Tests for heuristic factual span extraction and alignment."""

from __future__ import annotations

import numpy as np

from qallmscan.factual_spans import (
    align_char_spans_to_token_positions,
    build_factual_token_mask,
    extract_factual_char_spans,
)


def test_extract_factual_char_spans_recognizes_entities_and_numbers() -> None:
    """Heuristics should surface common factual spans like names and years."""
    answer = "Microsoft was founded in 1995 in New York."
    spans = extract_factual_char_spans(
        question="When and where was Microsoft founded?",
        answer=answer,
    )
    extracted_texts = [answer[start:end] for start, end in spans]

    assert "Microsoft" in extracted_texts
    assert "1995" in extracted_texts
    assert "New York" in extracted_texts


def test_build_factual_token_mask_falls_back_for_short_non_entity_answers() -> None:
    """If no factual span is found, fallback should keep non-punctuation answer tokens."""
    answer = "Certainly."
    tokenizer_offsets = [(0, 9), (9, 10)]
    answer_token_positions = [4, 5]

    mask = build_factual_token_mask(
        question="Is that correct?",
        answer=answer,
        tokenizer_offsets=tokenizer_offsets,
        answer_token_positions=answer_token_positions,
        sequence_length=8,
    )

    assert mask.sum() == 1
    assert mask[4]
    assert not mask[5]


def test_align_and_mask_only_cover_answer_region() -> None:
    """Factual token selection must stay inside the provided answer token positions."""
    answer = "Microsoft was founded in 1995 in New York."
    tokenizer_offsets = [
        (0, 9),
        (10, 13),
        (14, 21),
        (22, 24),
        (25, 29),
        (30, 32),
        (33, 36),
        (37, 42),
        (42, 43),
    ]
    answer_token_positions = [5, 6, 7, 8, 9, 10, 11, 12, 13]
    spans = extract_factual_char_spans(
        question="When and where was Microsoft founded?",
        answer=answer,
    )

    aligned_positions = align_char_spans_to_token_positions(
        answer=answer,
        spans=spans,
        tokenizer_offsets=tokenizer_offsets,
        answer_token_positions=answer_token_positions,
    )
    mask = build_factual_token_mask(
        question="When and where was Microsoft founded?",
        answer=answer,
        tokenizer_offsets=tokenizer_offsets,
        answer_token_positions=answer_token_positions,
        sequence_length=16,
    )

    assert set(aligned_positions) == {5, 9, 11, 12}
    assert np.array_equal(np.where(mask)[0], np.array([5, 9, 11, 12]))
    assert not mask[:5].any()
    assert not mask[14:].any()
