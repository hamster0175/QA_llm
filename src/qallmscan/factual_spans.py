"""Heuristic factual token and span extraction for QA-LLMScan."""

from __future__ import annotations

import re
import string
from collections.abc import Iterable

import numpy as np

_YEAR_OR_NUMBER_PATTERN = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
_TITLECASE_SEQUENCE_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
_ACRONYM_PATTERN = re.compile(r"\b[A-Z]{2,}(?:\s+[A-Z]{2,})*\b")
_NOUN_PHRASE_PATTERN = re.compile(
    r"\b(?:the|a|an)\s+(?:[a-z]+(?:\s+[a-z]+){0,2})\b",
    flags=re.IGNORECASE,
)
_PUNCTUATION_CHARS = set(string.punctuation)


def extract_factual_char_spans(
    question: str,
    answer: str,
    mode: str = "heuristic",
) -> list[tuple[int, int]]:
    """Extract answer character spans that are likely to carry factual content.

    The default heuristic prefers:
    - numbers and years
    - title-cased entities
    - acronym-like spans
    - simple noun-phrase-shaped chunks
    """
    del question
    if mode != "heuristic":
        raise ValueError(f"Unsupported factual span mode: {mode}")

    span_candidates: list[tuple[int, int]] = []
    for pattern in (
        _YEAR_OR_NUMBER_PATTERN,
        _TITLECASE_SEQUENCE_PATTERN,
        _ACRONYM_PATTERN,
        _NOUN_PHRASE_PATTERN,
    ):
        span_candidates.extend(_collect_pattern_spans(pattern, answer))

    return _merge_spans(span_candidates)


def align_char_spans_to_token_positions(
    answer: str,
    spans: Iterable[tuple[int, int]],
    tokenizer_offsets: Iterable[tuple[int, int]],
    answer_token_positions: Iterable[int],
) -> list[int]:
    """Align answer character spans to absolute token positions.

    ``tokenizer_offsets`` must be aligned with ``answer_token_positions`` and
    use character offsets into the answer text. Tokens are selected when their
    answer-local character span overlaps any factual character span.
    """
    del answer
    normalized_spans = _merge_spans(list(spans))
    offsets = list(tokenizer_offsets)
    positions = list(answer_token_positions)
    if len(offsets) != len(positions):
        raise ValueError("tokenizer_offsets and answer_token_positions must have the same length")

    aligned_positions: list[int] = []
    for token_position, (start, end) in zip(positions, offsets):
        if start < 0 or end < start:
            raise ValueError("Invalid tokenizer offset encountered")
        if start == end:
            continue
        if any(_spans_overlap((start, end), span) for span in normalized_spans):
            aligned_positions.append(token_position)

    return aligned_positions


def build_factual_token_mask(
    question: str,
    answer: str,
    tokenizer_offsets: Iterable[tuple[int, int]],
    answer_token_positions: Iterable[int],
    sequence_length: int,
    mode: str = "heuristic",
) -> np.ndarray:
    """Build a sequence-length factual token mask restricted to answer tokens.

    If heuristic span extraction finds nothing, the mask falls back to all
    non-punctuation answer tokens so downstream causal scoring still has a
    meaningful answer-region target.
    """
    mask = np.zeros(sequence_length, dtype=bool)
    offsets = list(tokenizer_offsets)
    positions = list(answer_token_positions)
    spans = extract_factual_char_spans(question=question, answer=answer, mode=mode)
    selected_positions = align_char_spans_to_token_positions(
        answer=answer,
        spans=spans,
        tokenizer_offsets=offsets,
        answer_token_positions=positions,
    )

    if not selected_positions:
        selected_positions = _fallback_non_punctuation_positions(
            answer=answer,
            tokenizer_offsets=offsets,
            answer_token_positions=positions,
        )

    for position in selected_positions:
        if position < 0 or position >= sequence_length:
            raise ValueError("Answer token position is outside the sequence length")
        mask[position] = True
    return mask


def _collect_pattern_spans(pattern: re.Pattern[str], text: str) -> list[tuple[int, int]]:
    """Collect non-empty regex match spans."""
    return [(match.start(), match.end()) for match in pattern.finditer(text) if match.start() < match.end()]


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching character spans."""
    if not spans:
        return []
    sorted_spans = sorted(spans)
    merged: list[tuple[int, int]] = [sorted_spans[0]]
    for start, end in sorted_spans[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end:
            merged[-1] = (previous_start, max(previous_end, end))
            continue
        merged.append((start, end))
    return merged


def _spans_overlap(left: tuple[int, int], right: tuple[int, int]) -> bool:
    """Return whether two half-open spans overlap."""
    return left[0] < right[1] and right[0] < left[1]


def _fallback_non_punctuation_positions(
    answer: str,
    tokenizer_offsets: list[tuple[int, int]],
    answer_token_positions: list[int],
) -> list[int]:
    """Fallback to all answer tokens whose surface form is not pure punctuation."""
    selected_positions: list[int] = []
    for token_position, (start, end) in zip(answer_token_positions, tokenizer_offsets):
        if start == end:
            continue
        token_text = answer[start:end].strip()
        if token_text and not _is_punctuation_only(token_text):
            selected_positions.append(token_position)
    return selected_positions


def _is_punctuation_only(token_text: str) -> bool:
    """Return whether a token surface form is pure punctuation."""
    return all(char in _PUNCTUATION_CHARS for char in token_text)
