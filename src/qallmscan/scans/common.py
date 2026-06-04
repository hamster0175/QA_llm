"""Shared scan-input preparation helpers for QA-LLMScan."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from qallmscan.factual_spans import build_factual_token_mask
from qallmscan.tokenization import encode_qa

_QUESTION_NUMBER_PATTERN = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
_QUESTION_TITLE_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
_QUESTION_ACRONYM_PATTERN = re.compile(r"\b[A-Z]{2,}(?:\s+[A-Z]{2,})*\b")
_WH_WORDS = {"what", "which", "who", "whom", "when", "where", "why", "how"}
_NEIGHBOR_WINDOW = 1


def prepare_scan_inputs(
    tokenizer: Any,
    question: str,
    answer: str,
    max_length: int,
    answer_mask_mode: str = "factual",
) -> dict[str, Any]:
    """Encode a QA sample and build reusable scan masks and positions."""
    encoded = encode_qa(
        tokenizer=tokenizer,
        question=question,
        answer=answer,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    input_ids = np.asarray(encoded["input_ids"], dtype=np.int64)
    attention_mask = np.asarray(encoded["attention_mask"], dtype=np.int64)
    question_token_mask = np.asarray(encoded["question_token_mask"], dtype=bool)
    answer_token_mask = np.asarray(encoded["answer_token_mask"], dtype=bool)
    offset_mapping = list(encoded["offset_mapping"])

    question_token_positions = np.where(question_token_mask)[0].tolist()
    answer_token_positions = np.where(answer_token_mask)[0].tolist()
    question_offsets = [offset_mapping[position] for position in question_token_positions]
    answer_offsets = [offset_mapping[position] for position in answer_token_positions]

    factual_mask = build_factual_token_mask(
        question=question,
        answer=answer,
        tokenizer_offsets=answer_offsets,
        answer_token_positions=answer_token_positions,
        sequence_length=input_ids.shape[0],
    )
    answer_target_mask = _resolve_answer_target_mask(
        answer_token_positions=answer_token_positions,
        factual_mask=factual_mask,
        sequence_length=input_ids.shape[0],
        mode=answer_mask_mode,
    )

    key_positions = identify_key_question_token_positions(
        question=question,
        tokenizer_offsets=question_offsets,
        question_token_positions=question_token_positions,
    )
    key_question_mask = np.asarray([position in key_positions for position in question_token_positions], dtype=bool)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "question_token_positions": question_token_positions,
        "answer_token_positions": answer_token_positions,
        "question_key_mask": key_question_mask,
        "factual_mask": factual_mask,
        "answer_target_mask": answer_target_mask,
        "offset_mapping": offset_mapping,
    }


def resolve_answer_mask_mode(config: Any, default: str = "factual") -> str:
    """Resolve the answer-token target mode from experiment config."""
    mode = str(config.detector_config.get("answer_mask_mode", default))
    if mode not in {"factual", "all_answer", "first_answer_token"}:
        raise ValueError(f"Unsupported answer_mask_mode: {mode}")
    return mode


def _resolve_answer_target_mask(
    answer_token_positions: list[int],
    factual_mask: np.ndarray,
    sequence_length: int,
    mode: str,
) -> np.ndarray:
    """Build the final answer-token target mask for a selected scan mode."""
    if mode == "factual":
        return factual_mask.astype(bool, copy=True)
    mask = np.zeros(sequence_length, dtype=bool)
    if mode == "all_answer":
        mask[answer_token_positions] = True
        return mask
    if mode == "first_answer_token":
        if not answer_token_positions:
            raise ValueError("Answer token positions are empty")
        mask[answer_token_positions[0]] = True
        return mask
    raise ValueError(f"Unsupported answer mask mode: {mode}")


def identify_key_question_token_positions(
    question: str,
    tokenizer_offsets: list[tuple[int, int]],
    question_token_positions: list[int],
) -> set[int]:
    """Identify heuristic key question tokens via spans and wh-word neighborhoods."""
    key_positions = set(
        _align_question_char_spans_to_positions(
            spans=_extract_key_question_char_spans(question),
            tokenizer_offsets=tokenizer_offsets,
            question_token_positions=question_token_positions,
        )
    )
    key_positions.update(_collect_wh_neighbor_positions(question, tokenizer_offsets, question_token_positions))
    return key_positions


def _extract_key_question_char_spans(question: str) -> list[tuple[int, int]]:
    """Extract heuristic key spans from the question text."""
    spans: list[tuple[int, int]] = []
    for pattern in (
        _QUESTION_NUMBER_PATTERN,
        _QUESTION_TITLE_PATTERN,
        _QUESTION_ACRONYM_PATTERN,
    ):
        spans.extend((match.start(), match.end()) for match in pattern.finditer(question))
    return _merge_spans(spans)


def _align_question_char_spans_to_positions(
    spans: list[tuple[int, int]],
    tokenizer_offsets: list[tuple[int, int]],
    question_token_positions: list[int],
) -> list[int]:
    """Map question character spans onto absolute token positions."""
    aligned: list[int] = []
    for token_position, (start, end) in zip(question_token_positions, tokenizer_offsets):
        if start == end:
            continue
        if any(start < span_end and span_start < end for span_start, span_end in spans):
            aligned.append(token_position)
    return aligned


def _collect_wh_neighbor_positions(
    question: str,
    tokenizer_offsets: list[tuple[int, int]],
    question_token_positions: list[int],
) -> set[int]:
    """Mark wh-words and their local neighbors as key question tokens."""
    lowered_question = question.lower()
    key_positions: set[int] = set()
    for index, (token_position, (start, end)) in enumerate(zip(question_token_positions, tokenizer_offsets)):
        token_text = lowered_question[start:end].strip(" \t\r\n.,!?;:'\"()[]{}")
        if token_text not in _WH_WORDS:
            continue
        window_start = max(0, index - _NEIGHBOR_WINDOW)
        window_end = min(len(question_token_positions), index + _NEIGHBOR_WINDOW + 1)
        key_positions.update(question_token_positions[window_start:window_end])
    return key_positions


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching spans."""
    if not spans:
        return []
    merged = [tuple(sorted(spans)[0])]
    for start, end in sorted(spans)[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged
