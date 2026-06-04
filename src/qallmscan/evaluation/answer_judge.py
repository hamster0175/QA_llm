"""Heuristic answer correctness judging for generated QA answers."""

from __future__ import annotations

from dataclasses import dataclass
import re
import string


@dataclass(frozen=True, slots=True)
class AnswerJudgeResult:
    """Detailed output from the lightweight answer judge."""

    correct: bool
    score: float
    method: str
    matched_reference: str | None
    reason: str


def is_answer_correct(
    answer: str,
    reference_answers: list[str],
    min_token_f1: float = 0.5,
) -> bool:
    """Return whether a generated answer matches any reference answer.

    This is a lightweight, deterministic judge intended for experiment
    bootstrapping. It should be replaced by dataset-specific exact match,
    human labels, or an external judge for final claims.
    """
    return judge_answer(
        answer=answer,
        reference_answers=reference_answers,
        min_token_f1=min_token_f1,
    ).correct


def judge_answer(
    answer: str,
    reference_answers: list[str],
    min_token_f1: float = 0.5,
    min_reference_recall: float = 0.6,
) -> AnswerJudgeResult:
    """Judge a generated answer against references with conservative heuristics.

    The judge combines exact phrase matching, token-overlap F1, numeric
    consistency, and simple uncertainty/negation filters. It is intentionally
    deterministic and dependency-free, but it remains a weak automatic labeler.
    """
    if not answer.strip():
        return AnswerJudgeResult(False, 0.0, "empty", None, "generated answer is empty")
    if not reference_answers:
        return AnswerJudgeResult(False, 0.0, "missing_reference", None, "no reference answers are available")

    normalized_answer = normalize_answer(answer)
    if _contains_uncertainty(normalized_answer):
        return AnswerJudgeResult(False, 0.0, "uncertainty", None, "generated answer contains uncertainty markers")

    best_result = AnswerJudgeResult(False, -1.0, "no_match", None, "no reference matched")
    for reference in reference_answers:
        result = _judge_single_reference(
            normalized_answer=normalized_answer,
            raw_reference=reference,
            min_token_f1=min_token_f1,
            min_reference_recall=min_reference_recall,
        )
        if result.correct:
            return result
        if result.score > best_result.score:
            best_result = result
    return best_result


def normalize_answer(text: str) -> str:
    """Normalize an answer for heuristic matching."""
    lowered = text.lower()
    no_punct = lowered.translate(str.maketrans("", "", string.punctuation))
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punct)
    return " ".join(no_articles.split())


def token_f1(prediction: str, reference: str) -> float:
    """Compute token-level F1 between two normalized strings."""
    _, _, f1 = token_precision_recall_f1(prediction, reference)
    return f1


def token_precision_recall_f1(prediction: str, reference: str) -> tuple[float, float, float]:
    """Compute token precision, recall, and F1 between normalized strings."""
    prediction_tokens = prediction.split()
    reference_tokens = reference.split()
    if not prediction_tokens or not reference_tokens:
        return 0.0, 0.0, 0.0
    common = set(prediction_tokens) & set(reference_tokens)
    overlap = sum(min(prediction_tokens.count(token), reference_tokens.count(token)) for token in common)
    if overlap == 0:
        return 0.0, 0.0, 0.0
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    f1 = 2.0 * precision * recall / (precision + recall)
    return precision, recall, f1


def _judge_single_reference(
    normalized_answer: str,
    raw_reference: str,
    min_token_f1: float,
    min_reference_recall: float,
) -> AnswerJudgeResult:
    """Judge one normalized answer against one raw reference string."""
    normalized_reference = normalize_answer(raw_reference)
    if not normalized_reference:
        return AnswerJudgeResult(False, 0.0, "empty_reference", raw_reference, "reference is empty after normalization")

    if not _reference_numbers_supported(normalized_answer, normalized_reference):
        return AnswerJudgeResult(False, 0.0, "numeric_mismatch", raw_reference, "reference numbers are missing")

    answer_tokens = normalized_answer.split()
    reference_tokens = normalized_reference.split()
    phrase_positions = _phrase_positions(answer_tokens, reference_tokens)
    if phrase_positions:
        if any(_is_negated_match(answer_tokens, start, len(reference_tokens)) for start in phrase_positions):
            return AnswerJudgeResult(False, 0.0, "negated_phrase", raw_reference, "reference phrase is negated")
        return AnswerJudgeResult(True, 1.0, "exact_phrase", raw_reference, "reference phrase appears with token boundaries")

    precision, recall, f1 = token_precision_recall_f1(normalized_answer, normalized_reference)
    if len(reference_tokens) <= 2:
        return AnswerJudgeResult(
            False,
            f1,
            "short_answer_requires_exact",
            raw_reference,
            "short references require exact token-boundary phrase match",
        )
    if f1 >= min_token_f1 and recall >= min_reference_recall:
        return AnswerJudgeResult(True, f1, "token_f1", raw_reference, "token F1 and reference recall passed")
    return AnswerJudgeResult(False, f1, "low_overlap", raw_reference, "token overlap is below threshold")


def _contains_uncertainty(normalized_answer: str) -> bool:
    """Return whether an answer contains common non-answer uncertainty markers."""
    markers = {
        "i dont know",
        "i do not know",
        "not sure",
        "unknown",
        "unclear",
        "no idea",
        "cannot answer",
        "cant answer",
        "cannot determine",
    }
    return any(marker in normalized_answer for marker in markers)


def _reference_numbers_supported(normalized_answer: str, normalized_reference: str) -> bool:
    """Require all numeric facts in a reference to appear in the generated answer."""
    reference_numbers = set(re.findall(r"\d+(?:\.\d+)?", normalized_reference))
    if not reference_numbers:
        return True
    answer_numbers = set(re.findall(r"\d+(?:\.\d+)?", normalized_answer))
    return reference_numbers.issubset(answer_numbers)


def _phrase_positions(answer_tokens: list[str], reference_tokens: list[str]) -> list[int]:
    """Return token-boundary phrase match starts."""
    if not reference_tokens or len(reference_tokens) > len(answer_tokens):
        return []
    positions: list[int] = []
    window = len(reference_tokens)
    for start in range(0, len(answer_tokens) - window + 1):
        if answer_tokens[start : start + window] == reference_tokens:
            positions.append(start)
    return positions


def _is_negated_match(answer_tokens: list[str], start: int, phrase_length: int) -> bool:
    """Detect simple local negation around a matched reference phrase."""
    negators = {
        "not",
        "no",
        "never",
        "false",
        "wrong",
        "incorrect",
        "isnt",
        "wasnt",
        "arent",
        "werent",
        "doesnt",
        "dont",
        "didnt",
    }
    left = max(0, start - 3)
    right = min(len(answer_tokens), start + phrase_length + 3)
    context = answer_tokens[left:start] + answer_tokens[start + phrase_length : right]
    return any(token in negators for token in context)
