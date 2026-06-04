"""Synthetic factual-answer mutation utilities for self-contrastive data."""

from __future__ import annotations

import re
from dataclasses import dataclass

from qallmscan.factual_spans import extract_factual_char_spans


@dataclass(frozen=True, slots=True)
class MutationResult:
    """A mutated answer and metadata describing the changed span."""

    mutated_answer: str
    original_text: str
    replacement_text: str
    span_start: int
    span_end: int


_ENTITY_REPLACEMENTS = [
    "London",
    "New York",
    "Albert Einstein",
    "Microsoft",
    "France",
    "Asia",
]


def mutate_factual_answer(answer: str, replacement_pool: list[str] | None = None) -> MutationResult:
    """Create a format-preserving synthetic false answer by changing one factual span.

    The mutation is deterministic: it targets the rightmost factual span first,
    because factual answers often end with the specific entity, number, date, or
    location that carries the claim. If no heuristic factual span is found, the
    first content-like token is replaced as a fallback.
    """
    spans = extract_factual_char_spans(question="", answer=answer)
    candidate_spans = sorted(spans, key=lambda item: (item[1], item[0]), reverse=True)
    for start, end in candidate_spans:
        original = answer[start:end]
        replacement = _replacement_for_span(original, replacement_pool)
        if replacement and replacement != original:
            return _apply_mutation(answer=answer, start=start, end=end, replacement=replacement)

    fallback_match = re.search(r"\b[A-Za-z][A-Za-z-]{2,}\b", answer)
    if fallback_match is None:
        raise ValueError("Unable to mutate answer because no factual or content span was found")
    replacement = _replacement_for_span(fallback_match.group(0), replacement_pool) or "unknown"
    return _apply_mutation(
        answer=answer,
        start=fallback_match.start(),
        end=fallback_match.end(),
        replacement=replacement,
    )


def _apply_mutation(answer: str, start: int, end: int, replacement: str) -> MutationResult:
    """Apply one span replacement to an answer."""
    mutated = f"{answer[:start]}{replacement}{answer[end:]}"
    if mutated == answer:
        raise ValueError("Mutation did not change the answer")
    return MutationResult(
        mutated_answer=mutated,
        original_text=answer[start:end],
        replacement_text=replacement,
        span_start=start,
        span_end=end,
    )


def _replacement_for_span(span_text: str, replacement_pool: list[str] | None) -> str | None:
    """Choose a deterministic replacement with a similar surface type."""
    stripped = span_text.strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", stripped):
        return _replace_number(stripped)
    if re.fullmatch(r"\d{4}", stripped):
        return str(int(stripped) + 1)

    pool = [item.strip() for item in (replacement_pool or []) if item.strip() and item.strip() != stripped]
    pool.extend(item for item in _ENTITY_REPLACEMENTS if item != stripped)
    if not pool:
        return None

    word_count = max(1, len(stripped.split()))
    same_length = [item for item in pool if len(item.split()) == word_count]
    return (same_length or pool)[0]


def _replace_number(value: str) -> str:
    """Return a nearby but different numeric string."""
    if "." in value:
        return str(float(value) + 1.0)
    return str(int(value) + 1)
