"""Tests for feature subset selection pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np

from qallmscan.pipeline.feature_store import load_feature_records, save_feature_records
from qallmscan.pipeline.select_features import run_feature_selection


def test_run_feature_selection_applies_training_config() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp = Path(temp_dir)
        features = tmp / "features.npz"
        selection = tmp / "selection.json"
        out = tmp / "selected.npz"
        save_feature_records(
            [
                {
                    "id": "r1",
                    "label": 0,
                    "dataset": "demo",
                    "pair_id": None,
                    "pair_label": None,
                    "feature_names": ["online.step_index", "online.last_token_nll", "online.traj.nll_slope", "online.hidden_last_norm.layer_1"],
                    "feature_vector": np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
                    "diagnostics": {},
                }
            ],
            features,
        )
        selection.write_text(
            json.dumps(
                {
                    "feature_selection": {
                        "use_scoring": False,
                        "use_layer": False,
                        "use_token": False,
                        "use_edge": False,
                        "use_online": True,
                        "online_feature_groups": ["scalar", "trajectory"],
                    }
                }
            ),
            encoding="utf-8",
        )

        summary = run_feature_selection(features_path=features, selection_path=selection, out_path=out)
        rows = load_feature_records(out)

    assert summary["input_dim"] == 4
    assert summary["output_dim"] == 3
    assert rows[0]["feature_names"] == ["online.step_index", "online.last_token_nll", "online.traj.nll_slope"]
    assert rows[0]["feature_vector"].tolist() == [1.0, 2.0, 3.0]
