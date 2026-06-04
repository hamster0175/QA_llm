"""Tests for training-time feature selection from full feature caches."""

from __future__ import annotations

import numpy as np

from qallmscan.pipeline.feature_store import select_feature_groups


def _record() -> dict[str, object]:
    """Build one full-feature mock record."""
    return {
        "id": "s1",
        "label": 0,
        "dataset": "debug",
        "pair_id": None,
        "pair_label": None,
        "feature_names": [
            "scoring.answer_nll",
            "scoring.answer_margin",
            "layer.ce_nll_mean",
            "layer.ce_margin_mean",
            "layer.ce_nll.layer_0",
            "layer.ce_nll.layer_1",
            "layer.ce_margin.layer_0",
            "layer.ce_margin.layer_1",
            "token.mean",
            "edge.mean",
        ],
        "feature_vector": np.asarray([1.0, 2.0, 3.0, 4.0, 30.0, 31.0, 40.0, 41.0, 5.0, 6.0], dtype=np.float64),
        "diagnostics": {},
    }


def test_select_feature_groups_can_keep_only_layer_features() -> None:
    """Layer-only training should select only layer-prefixed feature names."""
    selected = select_feature_groups(
        [_record()],
        {"use_scoring": False, "use_layer": True, "use_token": False, "use_edge": False, "use_margin": True},
    )

    assert selected[0]["feature_names"] == [
        "layer.ce_nll_mean",
        "layer.ce_margin_mean",
        "layer.ce_nll.layer_0",
        "layer.ce_nll.layer_1",
        "layer.ce_margin.layer_0",
        "layer.ce_margin.layer_1",
    ]
    assert np.allclose(selected[0]["feature_vector"], [3.0, 4.0, 30.0, 31.0, 40.0, 41.0])


def test_select_feature_groups_can_keep_layer_and_token_without_margin() -> None:
    """Margin filtering should remove margin features after group selection."""
    selected = select_feature_groups(
        [_record()],
        {"use_scoring": False, "use_layer": True, "use_token": True, "use_edge": False, "use_margin": False},
    )

    assert selected[0]["feature_names"] == ["layer.ce_nll_mean", "layer.ce_nll.layer_0", "layer.ce_nll.layer_1", "token.mean"]
    assert np.allclose(selected[0]["feature_vector"], [3.0, 30.0, 31.0, 5.0])


def test_select_feature_groups_can_keep_specific_layer_indices() -> None:
    """Training can select only requested per-layer CE features."""
    selected = select_feature_groups(
        [_record()],
        {
            "use_scoring": False,
            "use_layer": True,
            "use_token": False,
            "use_edge": False,
            "use_margin": True,
            "layer_indices": [1],
            "include_layer_aggregates": False,
        },
    )

    assert selected[0]["feature_names"] == ["layer.ce_nll.layer_1", "layer.ce_margin.layer_1"]
    assert np.allclose(selected[0]["feature_vector"], [31.0, 41.0])


def test_select_feature_groups_can_keep_specific_layer_metric_type() -> None:
    """Training can choose CE NLL or CE margin layer families independently."""
    selected = select_feature_groups(
        [_record()],
        {
            "use_scoring": False,
            "use_layer": True,
            "use_token": False,
            "use_edge": False,
            "use_margin": True,
            "layer_feature_types": ["ce_margin"],
        },
    )

    assert selected[0]["feature_names"] == [
        "layer.ce_margin_mean",
        "layer.ce_margin.layer_0",
        "layer.ce_margin.layer_1",
    ]
    assert np.allclose(selected[0]["feature_vector"], [4.0, 40.0, 41.0])
