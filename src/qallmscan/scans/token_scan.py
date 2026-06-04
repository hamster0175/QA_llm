"""Question-to-factual-answer token intervention scanning."""

from __future__ import annotations
from typing import Any

import numpy as np

from qallmscan.config import ExperimentConfig
from qallmscan.data.schema import QASample
from qallmscan.interventions.token_replace import replace_token_ids, resolve_replacement_token_id
from qallmscan.scoring import compute_answer_nll, teacher_forced_forward
from qallmscan.scans.common import prepare_scan_inputs, resolve_answer_mask_mode


def compute_question_support_effects(
    model: Any,
    tokenizer: Any,
    sample: QASample,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Compute question-token causal support for factual answer tokens.

    Each question token is replaced once and rescored under teacher forcing:
    ``CE_q_to_F[i] = NLL_factual_after_replacement_i - NLL_factual_original``.
    Positive values indicate that the replaced question token supported factual
    answer-token prediction.
    """
    batch, factual_mask, question_token_positions, question_key_mask = _prepare_token_scan_inputs(
        tokenizer=tokenizer,
        question=sample.question,
        answer=sample.answer,
        max_length=config.max_length,
        answer_mask_mode=resolve_answer_mask_mode(config),
    )

    original_nll = _compute_factual_nll(model=model, batch=batch, factual_mask=factual_mask)
    replacement_id = _resolve_scan_replacement_id(tokenizer=tokenizer, config=config)

    support_effects: list[float] = []
    for position in question_token_positions:
        replaced_input_ids = replace_token_ids(batch["input_ids"], int(position), replacement_id)
        replaced_batch = {
            "input_ids": replaced_input_ids,
            "attention_mask": batch["attention_mask"],
        }
        replaced_nll = _compute_factual_nll(model=model, batch=replaced_batch, factual_mask=factual_mask)
        support_effects.append(replaced_nll - original_nll)

    support_array = np.asarray(support_effects, dtype=np.float64)
    stats = _summarize_support_vector(
        support_effects=support_array,
        key_mask=question_key_mask,
        top_k=int(config.detector_config.get("question_support_top_k", 3)),
    )
    return {
        "sample_id": sample.id,
        "question_token_positions": list(question_token_positions),
        "question_support_effects": support_array,
        "original_nll": original_nll,
        "replacement_id": replacement_id,
        "key_question_token_mask": question_key_mask,
        **stats,
    }


def _prepare_token_scan_inputs(
    tokenizer: Any,
    question: str,
    answer: str,
    max_length: int,
    answer_mask_mode: str,
) -> tuple[dict[str, np.ndarray], np.ndarray, list[int], np.ndarray]:
    """Encode a QA sample and derive factual and key-question masks."""
    prepared = prepare_scan_inputs(
        tokenizer=tokenizer,
        question=question,
        answer=answer,
        max_length=max_length,
        answer_mask_mode=answer_mask_mode,
    )

    batch = {
        "input_ids": prepared["input_ids"][None, :],
        "attention_mask": prepared["attention_mask"][None, :],
    }
    return (
        batch,
        prepared["answer_target_mask"][None, :],
        list(prepared["question_token_positions"]),
        np.asarray(prepared["question_key_mask"], dtype=bool),
    )


def _compute_factual_nll(
    model: Any,
    batch: dict[str, np.ndarray],
    factual_mask: np.ndarray,
) -> float:
    """Run teacher forcing and compute factual-token mean NLL."""
    outputs = teacher_forced_forward(model=model, batch=batch)
    return compute_answer_nll(logits=outputs.logits, input_ids=batch["input_ids"], answer_token_mask=factual_mask)


def _resolve_scan_replacement_id(tokenizer: Any, config: ExperimentConfig) -> int:
    """Resolve the token-replacement strategy for question support scans."""
    strategy = str(config.detector_config.get("question_replacement_strategy", "-"))
    return resolve_replacement_token_id(tokenizer=tokenizer, strategy=strategy)


def _summarize_support_vector(
    support_effects: np.ndarray,
    key_mask: np.ndarray,
    top_k: int,
) -> dict[str, float]:
    """Compute summary statistics for a question-token support vector."""
    if support_effects.ndim != 1:
        raise ValueError("support_effects must be a 1D array")
    if key_mask.shape != support_effects.shape:
        raise ValueError("key_mask must align with support_effects")
    if support_effects.size == 0:
        raise ValueError("support_effects must not be empty")

    positive_support = np.clip(support_effects, a_min=0.0, a_max=None)
    sorted_positive = np.sort(positive_support)[::-1]
    top_count = max(1, min(int(top_k), positive_support.size))
    total_positive = float(positive_support.sum())
    if total_positive > 0.0:
        probabilities = positive_support / total_positive
        non_zero = probabilities[probabilities > 0.0]
        entropy = float(-(non_zero * np.log(non_zero)).sum())
    else:
        entropy = 0.0

    if total_positive > 0.0:
        key_positive = float(positive_support[key_mask].sum())
        key_support_ratio = key_positive / total_positive
    else:
        key_support_ratio = 0.0

    return {
        "mean": float(support_effects.mean()),
        "std": float(support_effects.std()),
        "max": float(support_effects.max()),
        "entropy": entropy,
        "topk_mean": float(sorted_positive[:top_count].mean()),
        "sparsity": float(np.mean(positive_support <= 0.0)),
        "key_support_ratio": float(key_support_ratio),
    }
