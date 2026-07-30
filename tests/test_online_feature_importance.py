"""Tests for online feature-importance helpers."""

from __future__ import annotations

from qallmscan.analysis.online_feature_importance import online_feature_group


def test_online_feature_group_maps_trajectory_families() -> None:
    assert online_feature_group("online.traj.nll_slope") == "nll_trajectory"
    assert online_feature_group("online.traj.entropy_spike_count") == "entropy_trajectory"
    assert online_feature_group("online.traj.margin_collapse") == "margin_confidence_trajectory"
    assert online_feature_group("online.traj.early25_nll_mean") == "early_aggregates"


def test_online_feature_group_separates_length_from_uncertainty() -> None:
    assert online_feature_group("online.prefix_fraction") == "length_progress"
    assert online_feature_group("online.generated_token_count") == "length_progress"
    assert online_feature_group("online.last_token_entropy") == "current_uncertainty"


def test_online_feature_group_identifies_hidden_state_summaries() -> None:
    assert online_feature_group("online.hidden_l12_last_norm") == "hidden_state_summary"
    assert online_feature_group("online.hidden_l12_prompt_cosine") == "hidden_state_summary"
