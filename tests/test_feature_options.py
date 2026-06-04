"""Tests for feature extraction ablation options."""

from __future__ import annotations

from qallmscan.pipeline.extract_features import resolve_scan_feature_options


def test_layer_only_feature_set_enables_only_layer_features() -> None:
    """The layer_only preset should disable scoring, token, and edge features."""
    options = resolve_scan_feature_options({"feature_set": "layer_only", "enable_edge_sensitivity": True})

    assert options == {
        "include_scoring": False,
        "include_layer": True,
        "include_token": False,
        "include_edge": False,
        "include_margin": True,
    }


def test_token_only_feature_set_enables_only_token_features() -> None:
    """The token_only preset should disable layer, scoring, and edge features."""
    options = resolve_scan_feature_options({"feature_set": "token_only"})

    assert options["include_token"] is True
    assert options["include_layer"] is False
    assert options["include_scoring"] is False
    assert options["include_edge"] is False


def test_feature_group_overrides_can_build_layer_token_ablation() -> None:
    """Feature group overrides should support layer+token without scoring."""
    options = resolve_scan_feature_options(
        {
            "feature_set": "full",
            "enable_edge_sensitivity": True,
            "feature_groups": {
                "include_scoring": False,
                "include_layer": True,
                "include_token": True,
                "include_edge": False,
            },
        }
    )

    assert options["include_scoring"] is False
    assert options["include_layer"] is True
    assert options["include_token"] is True
    assert options["include_edge"] is False
