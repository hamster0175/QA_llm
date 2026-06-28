"""Tests for counterfactual wrongness direction features."""

from __future__ import annotations

import numpy as np

from qallmscan.features.truth_direction import augment_with_counterfactual_direction


def _record(sample_id: str, label: int, pair_id: str | None, values: list[float]) -> dict[str, object]:
    return {
        "id": sample_id,
        "label": label,
        "dataset": "debug",
        "pair_id": pair_id,
        "pair_label": label,
        "feature_names": ["hidden.answer_mean_norm.layer_0", "uncertainty.nll_max", "layer.ce_nll.layer_0"],
        "feature_vector": np.asarray(values, dtype=np.float64),
        "diagnostics": {},
    }


def test_counterfactual_direction_uses_paired_wrong_minus_correct() -> None:
    """Wrong samples should project higher than correct samples along the learned direction."""
    train = [
        _record("p1-c", 0, "p1", [0.0, 0.0, 0.0]),
        _record("p1-w", 1, "p1", [2.0, 2.0, 2.0]),
        _record("p2-c", 0, "p2", [0.5, 0.0, 0.0]),
        _record("p2-w", 1, "p2", [2.5, 2.0, 2.0]),
    ]
    target = [_record("t-c", 0, None, [0.0, 0.0, 0.0]), _record("t-w", 1, None, [3.0, 3.0, 3.0])]

    augmented_train, augmented_target = augment_with_counterfactual_direction(train, target)
    names = augmented_train[0]["feature_names"]
    projection_index = names.index("direction.global_projection")

    assert "direction.hidden_projection" in names
    assert "direction.uncertainty_projection" in names
    assert augmented_train[1]["feature_vector"][projection_index] > augmented_train[0]["feature_vector"][projection_index]
    assert augmented_target[1]["feature_vector"][projection_index] > augmented_target[0]["feature_vector"][projection_index]


def test_counterfactual_direction_can_use_exact_source_feature_names() -> None:
    """Direction estimation can be restricted to an exact feature subset."""
    train = [
        _record("p1-c", 0, "p1", [0.0, 0.0, 0.0]),
        _record("p1-w", 1, "p1", [0.0, 0.0, 3.0]),
        _record("p2-c", 0, "p2", [4.0, 4.0, 0.0]),
        _record("p2-w", 1, "p2", [4.0, 4.0, 3.0]),
    ]
    target = [_record("t-c", 0, None, [9.0, 9.0, 0.0]), _record("t-w", 1, None, [9.0, 9.0, 4.0])]

    augmented_train, augmented_target = augment_with_counterfactual_direction(
        train,
        target,
        config={
            "source_feature_names": ["layer.ce_nll.layer_0"],
            "group_prefixes": ["layer"],
        },
    )
    names = augmented_train[0]["feature_names"]
    assert names[-4:] == [
        "direction.global_projection",
        "direction.global_cosine",
        "direction.layer_projection",
        "direction.layer_cosine",
    ]
    projection_index = names.index("direction.global_projection")
    assert augmented_target[1]["feature_vector"][projection_index] > augmented_target[0]["feature_vector"][projection_index]
