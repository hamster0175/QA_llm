"""Tests for incremental layer feature replacement helpers."""

from __future__ import annotations

import numpy as np

from qallmscan.pipeline.update_layer_features import build_layer_feature_values, replace_feature_group


def test_build_layer_feature_values_uses_all_selected_layers() -> None:
    """Layer feature blocks should include aggregate, CE_nll, and CE_margin values."""
    values, names = build_layer_feature_values(
        {
            "selected_layers": [0, 1, 2],
            "ce_nll": np.asarray([0.1, 0.2, 0.3]),
            "ce_margin": np.asarray([0.4, 0.5, 0.6]),
            "ce_nll_mean": 0.2,
            "ce_nll_max": 0.3,
            "ce_margin_mean": 0.5,
            "ce_margin_max": 0.6,
        }
    )

    assert names == [
        "layer.ce_nll_mean",
        "layer.ce_nll_max",
        "layer.ce_margin_mean",
        "layer.ce_margin_max",
        "layer.ce_nll.layer_0",
        "layer.ce_nll.layer_1",
        "layer.ce_nll.layer_2",
        "layer.ce_margin.layer_0",
        "layer.ce_margin.layer_1",
        "layer.ce_margin.layer_2",
    ]
    assert values.shape == (10,)


def test_replace_feature_group_preserves_non_layer_features() -> None:
    """Refreshing layer features should keep scoring and token features intact."""
    original_names = [
        "scoring.answer_nll",
        "layer.ce_nll.layer_0",
        "layer.ce_margin.layer_0",
        "token.mean",
    ]
    original_values = np.asarray([1.0, 2.0, 3.0, 4.0])

    updated_values, updated_names = replace_feature_group(
        feature_vector=original_values,
        feature_names=original_names,
        group_prefix="layer.",
        new_values=np.asarray([10.0, 11.0, 12.0]),
        new_names=["layer.ce_nll.layer_0", "layer.ce_nll.layer_1", "layer.ce_margin.layer_0"],
        insert_after_prefix="scoring.",
    )

    assert updated_names == [
        "scoring.answer_nll",
        "layer.ce_nll.layer_0",
        "layer.ce_nll.layer_1",
        "layer.ce_margin.layer_0",
        "token.mean",
    ]
    assert np.allclose(updated_values, [1.0, 10.0, 11.0, 12.0, 4.0])
