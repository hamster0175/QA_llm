"""Tests for generation-objective edge sensitivity features."""

from __future__ import annotations

import math

import numpy as np

from qallmscan.scans.edge_sensitivity import (
    _ATTENTION_GRAD_ERROR,
    _compute_attention_sensitivity,
    _summarize_q_to_f_sensitivity,
)


def test_compute_attention_sensitivity_matches_abs_attention_times_grad() -> None:
    """Edge sensitivity should equal ``abs(attention * grad)`` elementwise."""
    attention = np.array([[[[0.2, 0.5], [0.1, 0.2]]]], dtype=np.float64)
    grad = np.array([[[[2.0, -4.0], [0.0, 3.0]]]], dtype=np.float64)

    sensitivity = _compute_attention_sensitivity(attention, grad)

    expected = np.array([[[[0.4, 2.0], [0.0, 0.6]]]], dtype=np.float64)
    assert np.allclose(sensitivity, expected)


def test_compute_attention_sensitivity_accepts_torch_bfloat16() -> None:
    """Torch BF16 attention tensors should be converted safely before NumPy math."""
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is optional for this unit test
        return

    attention = torch.tensor([[[[0.5, 0.25]]]], dtype=torch.bfloat16)
    grad = torch.tensor([[[[2.0, -4.0]]]], dtype=torch.bfloat16)

    sensitivity = _compute_attention_sensitivity(attention, grad)

    expected = np.array([[[[1.0, 1.0]]]], dtype=np.float64)
    assert np.allclose(sensitivity, expected)


def test_summarize_q_to_f_sensitivity_returns_expected_statistics() -> None:
    """Summary features should respect key and irrelevant question-token mass."""
    sensitivity = np.array(
        [
            [
                [[1.0, 0.0, 3.0], [0.0, 2.0, 0.0]],
                [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0]],
            ]
        ],
        dtype=np.float64,
    )
    key_question_mask = np.array([True, False, True])

    stats = _summarize_q_to_f_sensitivity(sensitivity, key_question_mask)

    flattened = sensitivity.reshape(-1)
    total = float(flattened.sum())
    probabilities = flattened[flattened > 0.0] / total
    expected_entropy = float(-(probabilities * np.log(probabilities)).sum())
    expected_key_ratio = float(sensitivity[..., key_question_mask].sum() / total)
    expected_irrelevant_ratio = float(sensitivity[..., ~key_question_mask].sum() / total)

    assert np.isclose(stats["mean"], flattened.mean())
    assert np.isclose(stats["max"], flattened.max())
    assert np.isclose(stats["entropy"], expected_entropy)
    assert np.isclose(stats["sparsity"], np.mean(flattened <= 0.0))
    assert np.isclose(stats["key_q_to_f_ratio"], expected_key_ratio)
    assert np.isclose(stats["irrelevant_q_to_f_ratio"], expected_irrelevant_ratio)


def test_summarize_q_to_f_sensitivity_handles_zero_mass() -> None:
    """Zero sensitivity mass should produce zero entropy and zero ratios."""
    sensitivity = np.zeros((1, 1, 2, 2), dtype=np.float64)
    key_question_mask = np.array([True, False])

    stats = _summarize_q_to_f_sensitivity(sensitivity, key_question_mask)

    assert stats["entropy"] == 0.0
    assert stats["key_q_to_f_ratio"] == 0.0
    assert stats["irrelevant_q_to_f_ratio"] == 0.0
    assert stats["sparsity"] == 1.0


def test_attention_gradient_error_message_is_clear() -> None:
    """The runtime error message should guide users toward eager attention."""
    assert "Attention gradients unavailable." in _ATTENTION_GRAD_ERROR
    assert "attn_implementation='eager'" in _ATTENTION_GRAD_ERROR
