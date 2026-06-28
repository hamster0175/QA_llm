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
            "hidden.answer_mean_norm.layer_0",
            "hidden.answer_mean_norm.layer_1",
            "hidden.answer_question_cosine.layer_0",
            "uncertainty.nll_max",
            "direction.global_projection",
            "online.step_index",
            "online.last_token_nll",
            "online.traj.nll_slope",
        ],
        "feature_vector": np.asarray(
            [
                1.0,
                2.0,
                3.0,
                4.0,
                30.0,
                31.0,
                40.0,
                41.0,
                5.0,
                6.0,
                70.0,
                71.0,
                72.0,
                80.0,
                90.0,
                101.0,
                102.0,
                103.0,
            ],
            dtype=np.float64,
        ),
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


def test_select_feature_groups_can_keep_internal_feature_groups() -> None:
    """Training selection should handle hidden, uncertainty, and direction groups."""
    selected = select_feature_groups(
        [_record()],
        {
            "use_scoring": False,
            "use_layer": False,
            "use_token": False,
            "use_edge": False,
            "use_hidden": True,
            "use_uncertainty": True,
            "use_direction": True,
            "hidden_layer_indices": [1],
            "hidden_feature_types": ["answer_mean_norm"],
        },
    )

    assert selected[0]["feature_names"] == [
        "hidden.answer_mean_norm.layer_1",
        "uncertainty.nll_max",
        "direction.global_projection",
    ]
    assert np.allclose(selected[0]["feature_vector"], [71.0, 80.0, 90.0])


def test_select_feature_groups_can_keep_and_exclude_exact_feature_names() -> None:
    """Exact feature-name filters should apply after group selection."""
    selected = select_feature_groups(
        [_record()],
        {
            "use_scoring": False,
            "use_layer": False,
            "use_token": False,
            "use_edge": False,
            "use_online": True,
            "online_feature_groups": ["scalar", "trajectory"],
            "exclude_feature_names": ["online.step_index"],
        },
    )

    assert selected[0]["feature_names"] == ["online.last_token_nll", "online.traj.nll_slope"]
    assert np.allclose(selected[0]["feature_vector"], [102.0, 103.0])


def test_select_feature_groups_can_keep_online_trajectory_group() -> None:
    """Trajectory features should be selectable independently from scalar online features."""
    selected = select_feature_groups(
        [_record()],
        {
            "use_scoring": False,
            "use_layer": False,
            "use_token": False,
            "use_edge": False,
            "use_online": True,
            "online_feature_groups": ["trajectory"],
        },
    )

    assert selected[0]["feature_names"] == ["online.traj.nll_slope"]
    assert np.allclose(selected[0]["feature_vector"], [103.0])
