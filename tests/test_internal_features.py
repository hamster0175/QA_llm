"""Tests for hidden-state and logit-uncertainty feature helpers."""

from __future__ import annotations

import numpy as np

from qallmscan.features.hidden_state_features import compute_hidden_state_features
from qallmscan.features.logit_uncertainty import compute_logit_uncertainty_features


def test_compute_logit_uncertainty_features_summarizes_answer_tokens() -> None:
    """Uncertainty helper should return stable scalar summaries over answer tokens."""
    logits = np.array(
        [
            [
                [2.0, 0.0, -1.0],
                [0.0, 3.0, -1.0],
                [-1.0, 0.0, 4.0],
            ]
        ],
        dtype=np.float64,
    )
    input_ids = np.array([[0, 1, 2]], dtype=np.int64)
    answer_mask = np.array([[False, True, True]])

    features = compute_logit_uncertainty_features(logits=logits, input_ids=input_ids, answer_token_mask=answer_mask)

    assert features["answer_token_count"] == 2.0
    assert features["nll_max"] >= 0.0
    assert 0.0 <= features["gold_prob_min"] <= features["gold_prob_mean"] <= 1.0
    assert 0.0 <= features["top1_prob_min"] <= features["top1_prob_mean"] <= 1.0


def test_compute_hidden_state_features_uses_selected_decoder_layers() -> None:
    """Hidden helper should summarize layer+1 hidden states for decoder layer indices."""
    embedding = np.zeros((1, 4, 3), dtype=np.float64)
    layer0 = np.array([[[1, 0, 0], [0, 2, 0], [0, 0, 3], [1, 1, 1]]], dtype=np.float64)
    layer1 = np.array([[[2, 0, 0], [0, 3, 0], [0, 0, 4], [2, 2, 2]]], dtype=np.float64)
    answer_mask = np.array([[False, False, True, True]])

    features = compute_hidden_state_features(
        hidden_states=(embedding, layer0, layer1),
        answer_token_mask=answer_mask,
        question_token_positions=[0, 1],
        selected_layers=[0, 1],
    )

    assert features["selected_layers"] == [0, 1]
    assert features["answer_last_norm"].shape == (2,)
    assert np.isclose(features["answer_last_norm"][0], np.sqrt(3.0))
    assert features["answer_mean_drift"][0] == 0.0
    assert features["answer_mean_drift"][1] >= 0.0
