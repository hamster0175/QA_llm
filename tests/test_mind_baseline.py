"""Tests for the exact MIND hidden-vector baseline."""

from __future__ import annotations


def test_mind_classifier_matches_released_architecture() -> None:
    import torch

    from qallmscan.baselines.mind import build_mind_classifier

    model = build_mind_classifier(16)
    output = model(torch.zeros((3, 16)))

    assert output.shape == (3, 2)
    assert [module.out_features for module in model if isinstance(module, torch.nn.Linear)] == [256, 128, 64, 2]


def test_mind_prefix_vectors_concatenate_layer_mean_and_generated_mean() -> None:
    import torch

    from qallmscan.baselines.mind import mind_prefix_vectors

    # Embedding plus two decoder layers, one batch, four sequence positions, hidden dim two.
    states = [
        torch.zeros((1, 4, 2)),
        torch.tensor([[[0.0, 0.0], [2.0, 4.0], [4.0, 8.0], [0.0, 0.0]]]),
        torch.tensor([[[0.0, 0.0], [6.0, 8.0], [10.0, 12.0], [0.0, 0.0]]]),
    ]

    vectors = mind_prefix_vectors(states, batch_index=0, answer_positions=[1, 2])

    assert vectors.shape == (2, 4)
    assert torch.allclose(vectors[0], torch.tensor([4.0, 6.0, 6.0, 8.0]))
    assert torch.allclose(vectors[1], torch.tensor([7.0, 10.0, 8.0, 10.0]))


def test_mind_training_and_score_analysis_write_compatible_artifacts() -> None:
    import json
    import tempfile
    from pathlib import Path

    import numpy as np

    from qallmscan.pipeline.mind_baseline import run_mind_score_analysis, run_mind_training

    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        train = tmp_path / "train.npz"
        valid = tmp_path / "valid.npz"
        checkpoint = tmp_path / "mind.pt"
        x = np.asarray([[-1.0] * 8, [1.0] * 8, [-0.8] * 8, [0.8] * 8], dtype=np.float16)
        y = np.asarray([0, 1, 0, 1], dtype=np.int64)
        for path in (train, valid):
            np.savez_compressed(path, features=x, labels=y, variant=np.asarray("official_layer_mean_last_token"))
        run_mind_training(
            train_path=train,
            valid_path=valid,
            out_path=checkpoint,
            requested_device="cpu",
            epochs=1,
            batch_size=2,
        )
        assert checkpoint.exists()

        def write_scores(path, rows):
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

        rows = [
        {
            "id": "negative",
            "source_question_id": "q0",
            "label": 0,
            "effective_answer_tokens": 3,
            "steps": [{"step_index": i, "score": 0.1 * i, "lead_tokens": 3 - i} for i in (1, 2, 3)],
        },
        {
            "id": "positive",
            "source_question_id": "q1",
            "label": 1,
            "effective_answer_tokens": 3,
            "steps": [{"step_index": i, "score": 0.7 + 0.1 * i, "lead_tokens": 3 - i} for i in (1, 2, 3)],
        },
        ]
        scores = tmp_path / "scores.jsonl"
        calibration = tmp_path / "calibration.jsonl"
        result = tmp_path / "result.json"
        write_scores(scores, rows)
        write_scores(calibration, rows)

        summary = run_mind_score_analysis(
            scores_path=scores,
            calibration_scores_path=calibration,
            out_path=result,
            token_checkpoints=[1, 2],
            fixed_fprs=[0.1],
        )

        assert summary["token_checkpoint_metrics"]["1"]["top3_mean"]["auroc"] == 1.0
        assert summary["fixed_token_alerts"]["1"]["0.10"]["avg_lead_tokens"] == 2.0


def test_mind_entity_spans_skip_title_and_duplicate_starts() -> None:
    from types import SimpleNamespace

    from qallmscan.pipeline.mind_pseudo_data import _unique_entity_spans

    document = SimpleNamespace(
        ents=[
            SimpleNamespace(text="Title", start_char=1, end_char=6),
            SimpleNamespace(text="Paris", start_char=10, end_char=15),
            SimpleNamespace(text="France", start_char=10, end_char=16),
        ]
    )

    assert _unique_entity_spans(document, title="Title") == [("Paris", 10, 15)]


def test_mind_resume_starts_from_latest_saved_article() -> None:
    from qallmscan.pipeline.mind_pseudo_data import _resume_article_index

    rows = [
        {"id": "mind-wiki_train-00012-001"},
        {"id": "mind-wiki_train-00803-004"},
        {"id": "unrelated"},
    ]

    assert _resume_article_index(rows, wiki_stem="wiki_train") == 803


def test_mind_exact_replay_keeps_generated_token_ids_unchanged() -> None:
    from types import SimpleNamespace

    from qallmscan.pipeline.mind_baseline import _prepare_prompt_token_ids

    class Tokenizer:
        eos_token_id = 2

        def __call__(self, text, add_special_tokens=True):
            return SimpleNamespace(input_ids=[10, 11])

    prepared = _prepare_prompt_token_ids("prompt", [91, 92, 93], Tokenizer())

    assert prepared["prompt_len"] == 2
    assert prepared["answer_ids"] == [91, 92, 93]
    assert prepared["full_ids"] == [10, 11, 91, 92, 93]


def test_mind_score_groups_can_select_an_individual_seed() -> None:
    from qallmscan.pipeline.mind_baseline import _mind_score_groups

    rows = [
        {
            "id": "a",
            "label": 1,
            "effective_answer_tokens": 2,
            "steps": [
                {"step_index": 1, "score": 0.5, "scores_by_checkpoint": {"seed_13": 0.2}},
                {"step_index": 2, "score": 0.6, "scores_by_checkpoint": {"seed_13": 0.3}},
            ],
        }
    ]

    groups = _mind_score_groups(rows, score_key="seed_13")

    assert [step["score"] for step in groups["a"]["steps"]] == [0.2, 0.3]
