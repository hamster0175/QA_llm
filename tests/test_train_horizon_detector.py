"""Tests for horizon-aware online detector training."""

from __future__ import annotations

import numpy as np

from qallmscan.pipeline.feature_store import save_feature_records
from qallmscan.pipeline.train_horizon_detector import (
    _build_token_loss_plan,
    _token_checkpoint_answer_loss,
    group_online_answer_records,
    run_horizon_training,
)


def _online_records() -> list[dict[str, object]]:
    """Build a tiny balanced online feature fixture with four generated answers."""
    records: list[dict[str, object]] = []
    feature_names = ["online.last_token_nll", "online.token_entropy", "online.prefix_fraction"]
    answers = [("a0", 0), ("a1", 1), ("a2", 0), ("a3", 1)]
    for answer_index, (answer_id, label) in enumerate(answers):
        for step_index, prefix_fraction in enumerate([0.25, 0.5, 0.75, 1.0], start=1):
            base = 0.2 if label == 0 else 1.2
            records.append(
                {
                    "id": f"{answer_id}-step-{step_index}",
                    "label": label,
                    "dataset": "debug-online",
                    "pair_id": None,
                    "pair_label": None,
                    "feature_names": feature_names,
                    "feature_vector": np.asarray(
                        [base + 0.05 * step_index, base + 0.03 * answer_index, prefix_fraction],
                        dtype=np.float64,
                    ),
                    "diagnostics": {
                        "online_generation": {
                            "source_sample_id": answer_id,
                            "step_index": step_index,
                            "scalars": {"prefix_fraction": prefix_fraction},
                        }
                    },
                }
            )
    return records


def _detector_config(path) -> None:
    path.write_text(
        """model_name: detector-only
max_length: 1
selected_layers:
  - 0
feature_output_path: outputs/checkpoints/test.pt
detector_config:
  detector_type: logistic_regression
  feature_scaler:
    standardize: true
  logistic_regression:
    lr: 0.05
    epochs: 3
    class_weight: 1.0
  horizon_training:
    class_weight: auto
seed: 7
""",
        encoding="utf-8",
    )


def test_group_online_answer_records_sorts_steps_and_keeps_answer_labels() -> None:
    """Prefix rows should be grouped by generated answer, then sorted by generation step."""
    records = list(reversed(_online_records()))

    groups = group_online_answer_records(records)

    assert [group.group_id for group in groups] == ["a0", "a1", "a2", "a3"]
    assert [group.label for group in groups] == [0, 1, 0, 1]
    assert groups[0].prefix_fractions == [0.25, 0.5, 0.75, 1.0]
    assert groups[0].step_indices == [1, 2, 3, 4]
    assert [records[index]["id"] for index in groups[0].indices] == [
        "a0-step-1",
        "a0-step-2",
        "a0-step-3",
        "a0-step-4",
    ]


def test_run_horizon_training_saves_compatible_checkpoint() -> None:
    """Horizon training should produce a normal detector checkpoint plus horizon metadata."""
    import tempfile
    from pathlib import Path

    import torch
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        train_path = tmp_path / "train.npz"
        dev_path = tmp_path / "dev.npz"
        config_path = tmp_path / "detector.yaml"
        out_path = tmp_path / "horizon_detector.pt"
        save_feature_records(_online_records(), train_path)
        save_feature_records(_online_records(), dev_path)
        _detector_config(config_path)

        metrics = run_horizon_training(
            config_path=config_path,
            train_features_path=train_path,
            dev_features_path=dev_path,
            out_path=out_path,
            requested_device="cpu",
            horizons=[0.25, 0.5, 1.0],
            aggregator="topk_mean",
            top_k=2,
            monotonic_weight=0.1,
            step_loss_weight=0.05,
        )

        checkpoint = torch.load(out_path, map_location="cpu")
        assert out_path.exists()
        assert checkpoint["detector_type"] == "logistic_regression"
        assert checkpoint["feature_names"] == ["online.last_token_nll", "online.token_entropy", "online.prefix_fraction"]
        assert checkpoint["config"]["horizon_training"]["horizons"] == [0.25, 0.5, 1.0]
        assert checkpoint["config"]["horizon_training"]["class_weight"] == "auto"
        assert checkpoint["config"]["horizon_training"]["resolved_class_weight"] == 1.0
        assert checkpoint["feature_scaler"]["standardize"] is True
        assert len(checkpoint["feature_scaler"]["mean"]) == 3
        assert set(metrics["answer_level_horizons"]) == {"0.25", "0.50", "1.00"}
        assert "score_diagnostics" in metrics
        assert metrics["num_answers"] == 4
        assert metrics["num_step_rows"] == 16


def test_token_checkpoint_training_reports_strict_unfinished_coverage() -> None:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        train_path = tmp_path / "train.npz"
        dev_path = tmp_path / "dev.npz"
        config_path = tmp_path / "detector.yaml"
        out_path = tmp_path / "token_detector.pt"
        save_feature_records(_online_records(), train_path)
        save_feature_records(_online_records(), dev_path)
        _detector_config(config_path)

        metrics = run_horizon_training(
            config_path=config_path,
            train_features_path=train_path,
            dev_features_path=dev_path,
            out_path=out_path,
            requested_device="cpu",
            token_checkpoints=[1, 2],
            checkpoint_weights=[4.0, 2.0, 1.0],
            aggregator="topk_mean",
            top_k=2,
        )

        assert set(metrics["answer_level_token_checkpoints"]) == {"1", "2"}
        assert metrics["answer_level_token_checkpoints"]["1"]["eligible_answers"] == 4
        assert metrics["answer_level_token_checkpoints"]["2"]["coverage"] == 1.0


def test_batched_token_loss_matches_reference_group_loop() -> None:
    import torch

    groups = group_online_answer_records(_online_records())
    scores = torch.sigmoid(torch.linspace(-1.0, 1.0, steps=16))
    labels = torch.tensor([record["label"] for record in _online_records()], dtype=torch.float32)
    common = {
        "scores": scores,
        "labels": labels,
        "groups": groups,
        "token_checkpoints": [1, 2],
        "checkpoint_weights": [4.0, 2.0, 1.0],
        "aggregator": "topk_mean",
        "top_k": 2,
        "monotonic_weight": 0.1,
        "step_loss_weight": 0.2,
        "alert_ranking_weight": 0.1,
        "alert_ranking_margin": 0.05,
        "alert_negative_fraction": 0.5,
        "alert_aggregator": "max",
        "class_weight": 1.0,
        "torch": torch,
    }

    reference = _token_checkpoint_answer_loss(**common)
    plan = _build_token_loss_plan(groups=groups, token_checkpoints=[1, 2], device="cpu", torch=torch)
    batched = _token_checkpoint_answer_loss(**common, token_loss_plan=plan)

    assert torch.allclose(reference, batched, atol=1e-7)
