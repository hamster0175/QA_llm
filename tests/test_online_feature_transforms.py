"""Tests for offline transforms over online generation features."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from qallmscan.pipeline.feature_store import load_feature_records, save_feature_records
from qallmscan.pipeline.online_feature_transforms import (
    run_online_diagnostics_compaction,
    run_online_effective_time_alignment,
    run_online_feature_merge,
    run_online_generation_text_filter,
    run_online_group_label_shuffle,
    run_online_group_split,
    run_online_prefix_feature_freeze,
    run_online_trajectory_feature_augmentation,
)


def _effective_time_record(sample_id: str, step: int, prefix_text: str) -> dict[str, object]:
    record = _record(sample_id, step, 1, 1.0, 0.2, 0.5)
    names = list(record["feature_names"])
    vector = np.asarray(record["feature_vector"], dtype=np.float64)
    names.insert(0, "online.step_index")
    vector = np.concatenate([[float(step)], vector])
    record["feature_names"] = names
    record["feature_vector"] = vector
    online = record["diagnostics"]["online_generation"]
    online["prefix_text"] = prefix_text
    online["final_generated_answer"] = "alpha beta"
    return record


def test_effective_time_alignment_trims_post_answer_rows_and_rebases_progress() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        source = tmp_path / "source.npz"
        generations = tmp_path / "generations.jsonl"
        out = tmp_path / "effective.npz"
        save_feature_records(
            [
                _effective_time_record("a", 1, "alpha"),
                _effective_time_record("a", 2, "alpha beta"),
                _effective_time_record("a", 3, "alpha beta"),
            ],
            source,
        )
        generations.write_text(json.dumps({"id": "a", "generated_answer": "alpha beta"}) + "\n", encoding="utf-8")

        summary = run_online_effective_time_alignment(
            features_path=source,
            generations_path=generations,
            out_path=out,
            require_all=True,
        )
        aligned = load_feature_records(out)

        assert summary["post_answer_rows_removed"] == 1
        assert len(aligned) == 2
        prefix_index = aligned[0]["feature_names"].index("online.prefix_fraction")
        assert [row["feature_vector"][prefix_index] for row in aligned] == [0.5, 1.0]
        effective = aligned[0]["diagnostics"]["online_generation"]["effective_time"]
        assert effective["effective_answer_tokens"] == 2
        assert effective["lead_tokens"] == 1
        assert effective["alignment_status"] == "exact_visible_text"


def test_effective_time_alignment_excludes_empty_answers_without_fallback_rows() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        source = tmp_path / "source.npz"
        generations = tmp_path / "generations.jsonl"
        out = tmp_path / "effective.npz"
        save_feature_records(
            [
                _effective_time_record("empty", 1, ""),
                _effective_time_record("valid", 1, "alpha"),
                _effective_time_record("valid", 2, "alpha beta"),
            ],
            source,
        )
        generations.write_text(
            "\n".join(
                [
                    json.dumps({"id": "empty", "generated_answer": ""}),
                    json.dumps({"id": "valid", "generated_answer": "alpha beta"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        summary = run_online_effective_time_alignment(
            features_path=source,
            generations_path=generations,
            out_path=out,
            require_all=True,
        )
        aligned = load_feature_records(out)

        assert summary["alignment_status_counts"] == {"excluded_empty_answer": 1, "exact_visible_text": 1}
        assert {row["diagnostics"]["online_generation"]["source_sample_id"] for row in aligned} == {"valid"}


def _record(sample_id: str, step: int, label: int, nll: float, entropy: float, margin: float) -> dict[str, object]:
    names = [
        "online.prefix_fraction",
        "online.last_token_nll",
        "online.last_token_entropy",
        "online.last_top1_prob",
        "online.last_top1_top2_margin",
        "online.mean_token_nll",
        "online.generated_token_count",
    ]
    prefix = step / 4
    return {
        "id": f"{sample_id}-step-{step}",
        "label": label,
        "dataset": "debug",
        "pair_id": None,
        "pair_label": None,
        "feature_names": names,
        "feature_vector": np.asarray([prefix, nll, entropy, 0.8 - 0.1 * step, margin, nll / 2, step], dtype=np.float64),
        "diagnostics": {
            "online_generation": {
                "source_sample_id": sample_id,
                "step_index": step,
                "scalars": {"prefix_fraction": prefix},
            }
        },
    }


def test_online_trajectory_feature_augmentation_appends_causal_features() -> None:
    """Trajectory features should use only the current answer prefix history."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        records = [
            _record("a", 1, 1, 1.0, 0.2, 0.5),
            _record("a", 2, 1, 3.0, 0.4, 0.2),
            _record("b", 1, 0, 2.0, 0.3, 0.4),
        ]
        source = tmp_path / "source.npz"
        out = tmp_path / "traj.npz"
        save_feature_records(records, source)

        summary = run_online_trajectory_feature_augmentation(features_path=source, out_path=out, recent_window=2)
        augmented = load_feature_records(out)

        assert summary["added_features"] > 0
        names = augmented[1]["feature_names"]
        assert "online.traj.nll_slope" in names
        assert "online.traj.cumulative_mean_nll" in names
        slope = augmented[1]["feature_vector"][names.index("online.traj.nll_slope")]
        cumulative = augmented[1]["feature_vector"][names.index("online.traj.cumulative_mean_nll")]
        assert slope > 0
        assert cumulative == 3.0


def test_step_axis_trajectory_uses_causal_token_windows() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        source = tmp_path / "source.npz"
        out = tmp_path / "traj_v3.npz"
        save_feature_records(
            [
                _record("a", 1, 1, 1.0, 0.2, 0.5),
                _record("a", 2, 1, 3.0, 0.4, 0.2),
            ],
            source,
        )

        summary = run_online_trajectory_feature_augmentation(
            features_path=source,
            out_path=out,
            recent_window=2,
            time_axis="step",
            early_token_checkpoints=[1, 2],
        )
        augmented = load_feature_records(out)
        names = augmented[-1]["feature_names"]

        assert summary["time_axis"] == "step"
        assert "online.traj.nll_slope_per_token" in names
        assert "online.traj.first1_nll_mean" in names
        assert "online.traj.first2_margin_min" in names


def test_online_group_label_shuffle_preserves_group_consistency() -> None:
    """Shuffled labels should remain consistent for all prefixes of the same answer."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        records = [
            _record("a", 1, 1, 1.0, 0.2, 0.5),
            _record("a", 2, 1, 3.0, 0.4, 0.2),
            _record("b", 1, 0, 2.0, 0.3, 0.4),
            _record("b", 2, 0, 2.5, 0.4, 0.3),
        ]
        source = tmp_path / "source.npz"
        out = tmp_path / "shuffled.npz"
        save_feature_records(records, source)

        run_online_group_label_shuffle(features_path=source, out_path=out, seed=0)
        shuffled = load_feature_records(out)

        by_answer = {}
        for record in shuffled:
            sample_id = record["diagnostics"]["online_generation"]["source_sample_id"]
            by_answer.setdefault(sample_id, set()).add(int(record["label"]))
        assert all(len(labels) == 1 for labels in by_answer.values())
        assert sum(int(record["label"]) for record in shuffled) == 2


def _with_question(record: dict[str, object], question_id: str) -> dict[str, object]:
    diagnostics = dict(record["diagnostics"])
    online = dict(diagnostics["online_generation"])
    online["source_question_id"] = question_id
    diagnostics["online_generation"] = online
    record = dict(record)
    record["diagnostics"] = diagnostics
    return record


def test_online_group_split_keeps_question_groups_disjoint() -> None:
    """Train/dev splitting should not split prefixes from the same source question."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        records = [
            _with_question(_record("a", 1, 1, 1.0, 0.2, 0.5), "q1"),
            _with_question(_record("a", 2, 1, 3.0, 0.4, 0.2), "q1"),
            _with_question(_record("b", 1, 0, 2.0, 0.3, 0.4), "q2"),
            _with_question(_record("b", 2, 0, 2.5, 0.4, 0.3), "q2"),
            _with_question(_record("c", 1, 0, 1.5, 0.2, 0.6), "q3"),
        ]
        source = tmp_path / "source.npz"
        train_out = tmp_path / "train.npz"
        dev_out = tmp_path / "dev.npz"
        save_feature_records(records, source)

        summary = run_online_group_split(
            features_path=source,
            train_out_path=train_out,
            dev_out_path=dev_out,
            dev_fraction=0.5,
            group_by="question",
            seed=1,
        )
        train = load_feature_records(train_out)
        dev = load_feature_records(dev_out)
        train_questions = {record["diagnostics"]["online_generation"]["source_question_id"] for record in train}
        dev_questions = {record["diagnostics"]["online_generation"]["source_question_id"] for record in dev}

        assert summary["dev_units"] > 0
        assert train_questions.isdisjoint(dev_questions)
        assert len(train) + len(dev) == len(records)


def test_online_diagnostics_compaction_preserves_grouping_but_drops_bulk() -> None:
    """Compaction should keep source ids and prefix fraction while removing bulky diagnostics."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        record = _with_question(_record("a", 1, 1, 1.0, 0.2, 0.5), "q1")
        diagnostics = dict(record["diagnostics"])
        diagnostics["raw_generation_debug"] = "x" * 100
        record["diagnostics"] = diagnostics
        source = tmp_path / "source.npz"
        out = tmp_path / "compact.npz"
        save_feature_records([record], source)

        run_online_diagnostics_compaction(features_path=source, out_path=out)
        compacted = load_feature_records(out)[0]
        online = compacted["diagnostics"]["online_generation"]

        assert online["source_sample_id"] == "a"
        assert online["source_question_id"] == "q1"
        assert online["scalars"]["prefix_fraction"] == 0.25
        assert "raw_generation_debug" not in compacted["diagnostics"]
        assert compacted["feature_names"] == record["feature_names"]


def test_online_feature_merge_prefixes_answer_and_question_ids() -> None:
    """Merged pooled features should keep feature schema and avoid cross-dataset id collisions."""
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        left_records = [
            _with_question(_record("same", 1, 1, 1.0, 0.2, 0.5), "q"),
            _with_question(_record("same", 2, 1, 1.5, 0.3, 0.4), "q"),
        ]
        right_records = [
            _with_question(_record("same", 1, 0, 2.0, 0.4, 0.3), "q"),
            _with_question(_record("same", 2, 0, 2.5, 0.5, 0.2), "q"),
        ]
        left = tmp_path / "left.npz"
        right = tmp_path / "right.npz"
        out = tmp_path / "merged.npz"
        save_feature_records(left_records, left)
        save_feature_records(right_records, right)

        summary = run_online_feature_merge(
            labeled_inputs=[("truthfulqa", left), ("halueval", right)],
            out_path=out,
        )
        merged = load_feature_records(out)

        assert summary["rows"] == 4
        assert {record["dataset"] for record in merged} == {"truthfulqa", "halueval"}
        assert all(record["feature_names"] == left_records[0]["feature_names"] for record in merged)
        answer_ids = {record["diagnostics"]["online_generation"]["source_sample_id"] for record in merged}
        question_ids = {record["diagnostics"]["online_generation"]["source_question_id"] for record in merged}
        assert answer_ids == {"truthfulqa::same", "halueval::same"}
        assert question_ids == {"truthfulqa::q", "halueval::q"}
        assert all("pooled_source_dataset" in record["diagnostics"] for record in merged)


def test_online_generation_text_filter_keeps_complete_non_empty_groups() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        records = [
            _record("empty", 1, 1, 1.0, 0.2, 0.5),
            _record("empty", 2, 1, 2.0, 0.3, 0.4),
            _record("answer", 1, 0, 1.0, 0.2, 0.5),
            _record("answer", 2, 0, 2.0, 0.3, 0.4),
        ]
        source = tmp_path / "source.npz"
        generations = tmp_path / "generations.jsonl"
        out = tmp_path / "filtered.npz"
        save_feature_records(records, source)
        generations.write_text(
            "\n".join([
                json.dumps({"id": "empty", "generated_answer": ""}),
                json.dumps({"id": "answer", "generated_answer": "real answer"}),
            ]) + "\n",
            encoding="utf-8",
        )

        summary = run_online_generation_text_filter(
            features_path=source,
            generations_path=generations,
            out_path=out,
            min_answer_words=1,
            require_all=True,
        )
        filtered = load_feature_records(out)

        assert summary["input_answers"] == 2
        assert summary["output_answers"] == 1
        assert len(filtered) == 2
        assert {record["diagnostics"]["online_generation"]["source_sample_id"] for record in filtered} == {"answer"}


def test_online_prefix_feature_freeze_reuses_only_the_requested_visible_step() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        source = tmp_path / "source.npz"
        out = tmp_path / "frozen.npz"
        records = [
            _record("a", 1, 1, 1.0, 0.2, 0.5),
            _record("a", 2, 1, 3.0, 0.4, 0.2),
            _record("b", 1, 0, 2.0, 0.3, 0.4),
            _record("b", 2, 0, 4.0, 0.5, 0.1),
        ]
        save_feature_records(records, source)

        summary = run_online_prefix_feature_freeze(features_path=source, out_path=out, source_step=1)
        frozen = load_feature_records(out)

        assert summary["answers"] == 2
        by_answer: dict[str, list[np.ndarray]] = {}
        for record in frozen:
            answer_id = record["diagnostics"]["online_generation"]["source_sample_id"]
            by_answer.setdefault(answer_id, []).append(np.asarray(record["feature_vector"]))
            assert record["diagnostics"]["online_prefix_freeze"]["source_step"] == 1
        assert np.array_equal(by_answer["a"][0], by_answer["a"][1])
        assert np.array_equal(by_answer["b"][0], by_answer["b"][1])
        assert not np.array_equal(by_answer["a"][0], by_answer["b"][0])
