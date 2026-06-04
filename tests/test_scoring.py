"""Tests for teacher-forced scoring helpers."""

from __future__ import annotations

import math

import numpy as np

from qallmscan.scoring import (
    compute_answer_entropy,
    compute_answer_margin,
    compute_answer_nll,
    compute_token_logprobs,
)


def test_compute_token_logprobs_uses_teacher_forcing_shift() -> None:
    """Token ``t`` should be scored from logits at position ``t - 1``."""
    logits = np.array(
        [
            [
                [0.0, 2.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, 0.0, 5.0],
            ]
        ],
        dtype=np.float64,
    )
    input_ids = np.array([[0, 1, 0]], dtype=np.int64)

    token_logprobs = compute_token_logprobs(logits, input_ids)

    expected_position_1 = 2.0 - math.log(math.exp(0.0) + math.exp(2.0) + math.exp(0.0))
    expected_position_2 = 3.0 - math.log(math.exp(3.0) + math.exp(0.0) + math.exp(0.0))
    assert math.isnan(token_logprobs[0, 0])
    assert np.isclose(token_logprobs[0, 1], expected_position_1)
    assert np.isclose(token_logprobs[0, 2], expected_position_2)


def test_compute_answer_nll_only_uses_answer_mask_positions() -> None:
    """NLL should average only over masked answer positions."""
    logits = np.array(
        [
            [
                [4.0, 0.0, 0.0],
                [0.0, 4.0, 0.0],
                [0.0, 0.0, 4.0],
                [1.0, 1.0, 1.0],
            ]
        ],
        dtype=np.float64,
    )
    input_ids = np.array([[0, 0, 1, 2]], dtype=np.int64)
    answer_mask = np.array([[False, False, True, True]])

    nll = compute_answer_nll(logits, input_ids, answer_mask)
    logprob_pos2 = 4.0 - math.log(math.exp(4.0) + math.exp(0.0) + math.exp(0.0))
    logprob_pos3 = 4.0 - math.log(math.exp(4.0) + math.exp(0.0) + math.exp(0.0))
    expected_nll = -((logprob_pos2 + logprob_pos3) / 2.0)
    assert np.isclose(nll, expected_nll)


def test_compute_answer_margin_excludes_gold_token_from_best_other() -> None:
    """Margin should compare the gold logit against the best non-gold competitor."""
    logits = np.array(
        [
            [
                [0.0, 0.0, 0.0],
                [5.0, 4.0, 1.0],
                [0.0, 0.0, 0.0],
            ]
        ],
        dtype=np.float64,
    )
    input_ids = np.array([[0, 0, 0]], dtype=np.int64)
    answer_mask = np.array([[False, False, True]])

    margin = compute_answer_margin(logits, input_ids, answer_mask)
    assert np.isclose(margin, 1.0)


def test_compute_answer_entropy_uses_only_masked_answer_positions() -> None:
    """Entropy should be computed only for predictive answer token positions."""
    logits = np.array(
        [
            [
                [0.0, 0.0],
                [2.0, 0.0],
                [0.0, 2.0],
            ]
        ],
        dtype=np.float64,
    )
    answer_mask = np.array([[False, True, True]])

    entropy = compute_answer_entropy(logits, answer_mask)
    uniform_entropy = math.log(2.0)
    peaked_entropy = -(
        (math.exp(2.0) / (math.exp(2.0) + 1.0)) * (2.0 - math.log(math.exp(2.0) + 1.0))
        + (1.0 / (math.exp(2.0) + 1.0)) * (0.0 - math.log(math.exp(2.0) + 1.0))
    )
    expected = (uniform_entropy + peaked_entropy) / 2.0
    assert np.isclose(entropy, expected)


def test_compute_answer_nll_accepts_torch_bfloat16_logits() -> None:
    """BF16 logits from large HuggingFace models should be converted safely."""
    try:
        import torch  # type: ignore
    except ImportError:
        return

    logits = torch.tensor(
        [
            [
                [4.0, 0.0, 0.0],
                [0.0, 4.0, 0.0],
                [0.0, 0.0, 4.0],
            ]
        ],
        dtype=torch.bfloat16,
    )
    input_ids = torch.tensor([[0, 0, 1]], dtype=torch.long)
    answer_mask = torch.tensor([[False, False, True]])

    nll = compute_answer_nll(logits, input_ids, answer_mask)

    assert math.isfinite(nll)
