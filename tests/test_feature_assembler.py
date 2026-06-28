"""Tests for QA-LLMScan feature assembly."""

from __future__ import annotations

import numpy as np

from qallmscan.features.assembler import assemble_features


def _build_layer_result() -> dict[str, object]:
    """Create a stable mock layer-scan result."""
    return {
        "selected_layers": [2, 5],
        "ce_nll": np.array([0.1, 0.2], dtype=np.float64),
        "ce_margin": np.array([0.3, 0.4], dtype=np.float64),
        "ce_nll_mean": 0.15,
        "ce_nll_max": 0.2,
        "ce_margin_mean": 0.35,
        "ce_margin_max": 0.4,
    }


def _build_token_result() -> dict[str, float]:
    """Create a stable mock token-scan result."""
    return {
        "mean": 0.5,
        "std": 0.1,
        "max": 0.9,
        "entropy": 0.8,
        "topk_mean": 0.7,
        "sparsity": 0.25,
        "key_support_ratio": 0.6,
    }


def _build_scoring_result() -> dict[str, float]:
    """Create a stable mock scoring result."""
    return {
        "answer_nll": 1.2,
        "answer_entropy": 0.4,
        "answer_margin": 0.8,
        "answer_logprob_mean": -1.2,
    }


def _build_uncertainty_result() -> dict[str, float]:
    """Create a stable mock logit-uncertainty result."""
    return {
        "answer_token_count": 3.0,
        "nll_std": 0.2,
        "nll_max": 1.4,
        "entropy_std": 0.1,
        "entropy_max": 0.9,
        "gold_prob_mean": 0.6,
        "gold_prob_min": 0.3,
        "top1_prob_mean": 0.7,
        "top1_prob_min": 0.5,
        "top1_top2_margin_mean": 0.2,
        "top1_top2_margin_min": 0.1,
    }


def _build_hidden_result() -> dict[str, object]:
    """Create a stable mock hidden-state summary result."""
    return {
        "selected_layers": [2, 5],
        "answer_last_norm": np.array([1.0, 1.5], dtype=np.float64),
        "answer_mean_norm": np.array([2.0, 2.5], dtype=np.float64),
        "question_mean_norm": np.array([3.0, 3.5], dtype=np.float64),
        "answer_question_cosine": np.array([0.1, 0.2], dtype=np.float64),
        "answer_token_std": np.array([0.3, 0.4], dtype=np.float64),
        "answer_mean_drift": np.array([0.0, 0.6], dtype=np.float64),
    }


def test_feature_names_are_stable_across_calls() -> None:
    """Feature-name order should remain stable for repeated assembly."""
    first_vector, first_names = assemble_features(
        layer_scan_result=_build_layer_result(),
        token_scan_result=_build_token_result(),
        edge_result={
            "mean": 0.1,
            "max": 0.5,
            "entropy": 0.2,
            "sparsity": 0.3,
            "key_q_to_f_ratio": 0.6,
            "irrelevant_q_to_f_ratio": 0.4,
        },
        scoring_result=_build_scoring_result(),
    )
    second_vector, second_names = assemble_features(
        layer_scan_result=_build_layer_result(),
        token_scan_result=_build_token_result(),
        edge_result={
            "mean": 0.2,
            "max": 0.7,
            "entropy": 0.1,
            "sparsity": 0.4,
            "key_q_to_f_ratio": 0.7,
            "irrelevant_q_to_f_ratio": 0.3,
        },
        scoring_result=_build_scoring_result(),
    )

    assert first_names == second_names
    assert first_vector.shape == second_vector.shape


def test_missing_optional_edge_features_still_assemble() -> None:
    """Feature assembly should fill zero edge features when edge results are absent."""
    vector, names = assemble_features(
        layer_scan_result=_build_layer_result(),
        token_scan_result=_build_token_result(),
        edge_result=None,
        scoring_result=_build_scoring_result(),
    )

    edge_names = [name for name in names if name.startswith("edge.")]
    edge_values = vector[-len(edge_names):]
    assert edge_names == [
        "edge.mean",
        "edge.max",
        "edge.entropy",
        "edge.sparsity",
        "edge.key_q_to_f_ratio",
        "edge.irrelevant_q_to_f_ratio",
    ]
    assert np.allclose(edge_values, 0.0)


def test_layer_only_features_exclude_token_and_scoring_groups() -> None:
    """Layer-only ablations should assemble only layer causal-effect features."""
    vector, names = assemble_features(
        layer_scan_result=_build_layer_result(),
        token_scan_result=None,
        edge_result=None,
        scoring_result=None,
        feature_options={
            "include_scoring": False,
            "include_layer": True,
            "include_token": False,
            "include_edge": False,
            "include_margin": True,
        },
    )

    assert vector.shape[0] == len(names)
    assert names
    assert all(name.startswith("layer.") for name in names)


def test_token_only_features_exclude_layer_and_scoring_groups() -> None:
    """Token-only ablations should assemble only question-token CE statistics."""
    vector, names = assemble_features(
        layer_scan_result=None,
        token_scan_result=_build_token_result(),
        edge_result=None,
        scoring_result=None,
        feature_options={
            "include_scoring": False,
            "include_layer": False,
            "include_token": True,
            "include_edge": False,
            "include_margin": True,
        },
    )

    assert vector.shape[0] == len(names)
    assert names == [
        "token.mean",
        "token.std",
        "token.max",
        "token.entropy",
        "token.topk_mean",
        "token.sparsity",
        "token.key_support_ratio",
    ]


def test_layer_token_features_exclude_scoring_and_edge_groups() -> None:
    """Layer+token ablations should not include scoring or edge features."""
    _, names = assemble_features(
        layer_scan_result=_build_layer_result(),
        token_scan_result=_build_token_result(),
        edge_result=None,
        scoring_result=None,
        feature_options={
            "include_scoring": False,
            "include_layer": True,
            "include_token": True,
            "include_edge": False,
            "include_margin": True,
        },
    )

    assert any(name.startswith("layer.") for name in names)
    assert any(name.startswith("token.") for name in names)
    assert not any(name.startswith("scoring.") for name in names)
    assert not any(name.startswith("edge.") for name in names)


def test_nan_or_inf_features_raise_error() -> None:
    """Non-finite features should fail loudly during assembly."""
    bad_scoring_result = _build_scoring_result()
    bad_scoring_result["answer_entropy"] = float("nan")

    try:
        assemble_features(
            layer_scan_result=_build_layer_result(),
            token_scan_result=_build_token_result(),
            edge_result=None,
            scoring_result=bad_scoring_result,
        )
    except ValueError as exc:
        assert "NaN or infinite" in str(exc)
        return

    raise AssertionError("assemble_features should reject non-finite feature values")


def test_internal_feature_groups_assemble_with_stable_prefixes() -> None:
    """Hidden and uncertainty groups should be first-class assembly options."""
    vector, names = assemble_features(
        layer_scan_result=None,
        token_scan_result=None,
        edge_result=None,
        scoring_result=_build_scoring_result(),
        uncertainty_result=_build_uncertainty_result(),
        hidden_result=_build_hidden_result(),
        feature_options={
            "include_scoring": True,
            "include_uncertainty": True,
            "include_hidden": True,
            "include_layer": False,
            "include_token": False,
            "include_edge": False,
            "include_margin": True,
        },
    )

    assert vector.shape[0] == len(names)
    assert "uncertainty.nll_max" in names
    assert "hidden.answer_mean_norm.layer_2" in names
    assert "hidden.answer_mean_drift.layer_5" in names
