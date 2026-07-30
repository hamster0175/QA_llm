"""Tests for online interpretability table helpers."""

from __future__ import annotations

from qallmscan.analysis.online_interpretability import (
    _case_studies,
    _fixed_token_curve_rows,
    _horizon_rows,
    _trajectory_curve_rows,
)


def _step(score: float, prefix: float, nll: float) -> dict[str, object]:
    return {
        "score": score,
        "step_index": int(prefix * 100),
        "prefix_fraction": prefix,
        "feature_values": {
            "nll": nll,
            "entropy": nll / 2,
            "top1_prob": 1.0 - nll / 10,
            "margin": 0.5,
        },
    }


def test_trajectory_curve_rows_separate_correct_and_error_labels() -> None:
    groups = {
        "good": {"label": 0, "steps": [_step(0.1, 0.25, 1.0)]},
        "bad": {"label": 1, "steps": [_step(0.8, 0.25, 3.0)]},
    }

    rows = _trajectory_curve_rows(groups, curve_bins=4)

    by_label = {row["label"]: row for row in rows}
    assert by_label[0]["risk_mean"] == 0.1
    assert by_label[1]["risk_mean"] == 0.8
    assert by_label[1]["nll_mean"] == 3.0


def test_horizon_rows_report_label_level_answer_counts() -> None:
    groups = {
        "good": {"label": 0, "steps": [_step(0.1, 0.25, 1.0), _step(0.2, 1.0, 2.0)]},
        "bad": {"label": 1, "steps": [_step(0.8, 0.25, 3.0), _step(0.9, 1.0, 4.0)]},
    }

    rows = _horizon_rows(groups, horizons=[0.25])

    assert {row["label"] for row in rows} == {0, 1}
    assert all(row["num_answers"] == 1 for row in rows)


def test_case_studies_exports_successful_early_warning() -> None:
    groups = {
        "bad": {
            "label": 1,
            "question_group_id": "q1",
            "steps": [_step(0.9, 0.25, 3.0), _step(0.95, 1.0, 4.0)],
        }
    }
    generations = {"bad": {"question": "Q?", "generated_answer": "wrong", "reference_answers": ["right"]}}

    rows = _case_studies(groups, generations=generations, threshold=0.5, horizon=0.25, num_cases=5)

    assert rows[0]["case_type"] == "successful_early_warning"
    assert rows[0]["case_stratum"] == "short_1_2_words"
    assert rows[0]["question"] == "Q?"
    assert rows[0]["risk_trajectory"][0]["score"] == 0.9


def test_fixed_token_curves_exclude_answers_completed_at_checkpoint() -> None:
    long_good = [_step(0.1, 0.01, 1.0), _step(0.2, 0.02, 2.0), _step(0.3, 0.03, 3.0)]
    short_bad = [_step(0.8, 0.01, 4.0)]
    groups = {
        "long-good": {"label": 0, "steps": long_good},
        "short-bad": {"label": 1, "steps": short_bad},
    }

    rows = _fixed_token_curve_rows(groups, token_checkpoints=[1])

    by_label = {row["label"]: row for row in rows}
    assert by_label[0]["eligible_answers"] == 1
    assert by_label[0]["lead_tokens_mean"] == 2.0
    assert by_label[1]["eligible_answers"] == 0
