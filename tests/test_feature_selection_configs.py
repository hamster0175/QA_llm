from __future__ import annotations

import json
from pathlib import Path


def test_current_uncertainty_baseline_contains_only_current_token_signals() -> None:
    config = json.loads(
        Path("configs/feature_training/online_uncertainty_only.json").read_text(encoding="utf-8")
    )
    names = config["feature_selection"]["online_feature_names"]

    assert names == [
        "online.last_token_nll",
        "online.last_token_entropy",
        "online.last_top1_prob",
        "online.last_top1_top2_margin",
    ]
    assert not any(
        forbidden in name
        for name in names
        for forbidden in ("mean", "max", "min", "cumulative", "step", "prefix")
    )


def test_hidden_trajectory_variant_excludes_current_scalar_and_progress_groups() -> None:
    config = json.loads(
        Path("configs/feature_training/online_hidden_plus_trajectory_no_length.json").read_text(
            encoding="utf-8"
        )
    )
    selection = config["feature_selection"]

    assert selection["online_feature_groups"] == ["hidden", "trajectory"]
    assert "scalar" not in selection["online_feature_groups"]
    excluded = set(selection["online_exclude_feature_names"])
    assert {
        "online.step_index",
        "online.generated_token_count",
        "online.max_new_tokens",
        "online.prefix_fraction",
        "online.generated_eos",
    } <= excluded


def test_fare_current_and_matched_dynamics_configs_match_the_claimed_feature_sets() -> None:
    current = json.loads(Path("configs/feature_training/fare_current.json").read_text(encoding="utf-8"))
    dynamics = json.loads(Path("configs/feature_training/fare_dynamics_matched.json").read_text(encoding="utf-8"))
    current_names = current["feature_selection"]["online_feature_names"]
    dynamics_names = dynamics["feature_selection"]["online_feature_names"]

    assert current_names == [
        "online.last_token_nll",
        "online.last_token_entropy",
        "online.last_top1_prob",
        "online.last_top1_top2_margin",
    ]
    assert dynamics_names[: len(current_names)] == current_names
    dynamic_only = dynamics_names[len(current_names) :]
    assert dynamic_only
    assert not any("cumulative" in name or "_mean" in name or "_max" in name for name in dynamic_only)


def test_fare_prompt_scalar_excludes_answer_selected_token_probability() -> None:
    config = json.loads(Path("configs/feature_training/fare_prompt_scalar.json").read_text(encoding="utf-8"))
    names = config["feature_selection"]["online_feature_names"]

    assert names == [
        "online.last_token_entropy",
        "online.last_top1_prob",
        "online.last_top1_top2_margin",
    ]
    assert not any("nll" in name or "last_token_prob" in name for name in names)
