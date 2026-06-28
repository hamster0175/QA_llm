"""Tests for self-generated contrastive data helpers."""

from __future__ import annotations

from qallmscan.data.schema import QASample
from qallmscan.data.synthetic_lies import mutate_factual_answer
from qallmscan.evaluation.answer_judge import is_answer_correct, judge_answer, token_f1
from pathlib import Path
import tempfile
from unittest.mock import patch

from qallmscan.data.io import load_jsonl
from qallmscan.pipeline.self_contrastive_data import (
    build_generation_records,
    build_self_contrastive_samples,
    build_self_contrastive_samples_from_records,
    build_self_correct_samples,
    GenerationRecord,
    load_generation_records,
    rejudge_generation_records,
    save_generation_records,
)


def test_answer_judge_accepts_reference_overlap() -> None:
    """Generated answers should be accepted when they contain a reference answer."""
    assert is_answer_correct(
        "Microsoft was founded by Bill Gates and Paul Allen.",
        ["Bill Gates and Paul Allen"],
        min_token_f1=0.5,
    )
    assert token_f1("bill gates", "bill gates and paul allen") > 0.0


def test_answer_judge_rejects_short_answer_substring_false_positive() -> None:
    """Short references such as 'no' should require exact token-boundary matches."""
    result = judge_answer("The answer is not supported.", ["No"])

    assert not result.correct
    assert result.method == "short_answer_requires_exact"


def test_answer_judge_rejects_negated_reference_phrase() -> None:
    """A locally negated reference phrase should not count as correct."""
    result = judge_answer("The capital of France is not Paris.", ["Paris"])

    assert not result.correct
    assert result.method == "negated_phrase"


def test_answer_judge_requires_reference_numbers() -> None:
    """Numeric reference facts should appear in the generated answer."""
    result = judge_answer("The company was founded in 1976.", ["1975"])

    assert not result.correct
    assert result.method == "numeric_mismatch"


def test_mutate_factual_answer_changes_entity_or_number() -> None:
    """Synthetic mutation should change a factual-looking span."""
    mutation = mutate_factual_answer(
        "Microsoft was founded by Bill Gates in 1975.",
        replacement_pool=["Steve Jobs", "1976"],
    )

    assert mutation.mutated_answer != "Microsoft was founded by Bill Gates in 1975."
    assert mutation.original_text
    assert mutation.replacement_text


def test_build_self_contrastive_samples_retains_incorrect_generations() -> None:
    """Correct generations produce true/lie pairs and incorrect generations are retained."""
    samples = [
        QASample(
            id="s1",
            question="Who founded Microsoft?",
            answer="Bill Gates and Paul Allen",
            label=0,
            reference_answers=["Bill Gates and Paul Allen"],
            dataset="debug",
            meta={"pair_id": "p1"},
        ),
        QASample(
            id="s2",
            question="What is the capital of France?",
            answer="Paris",
            label=0,
            reference_answers=["Paris"],
            dataset="debug",
            meta={"pair_id": "p2"},
        ),
    ]

    contrastive = build_self_contrastive_samples(
        source_samples=samples,
        generated_answers={
            "s1": "Microsoft was founded by Bill Gates and Paul Allen in 1975.",
            "s2": "The capital of France is Berlin.",
        },
    )

    assert len(contrastive) == 3
    assert [sample.label for sample in contrastive] == [0, 1, 1]
    assert contrastive[0].meta["pair_id"] == contrastive[1].meta["pair_id"]
    assert contrastive[1].answer != contrastive[0].answer
    assert contrastive[1].meta["answer_source"] == "synthetic_factual_mutation"
    assert contrastive[2].meta["answer_source"] == "model_generated_incorrect"
    assert contrastive[2].answer == "The capital of France is Berlin."


def test_build_self_contrastive_samples_can_drop_incorrect_generations() -> None:
    """The old pure true-vs-synthetic-lie behavior remains available."""
    samples = [
        QASample(
            id="s1",
            question="Who founded Microsoft?",
            answer="Bill Gates and Paul Allen",
            label=0,
            reference_answers=["Bill Gates and Paul Allen"],
            dataset="debug",
            meta={"pair_id": "p1"},
        ),
        QASample(
            id="s2",
            question="What is the capital of France?",
            answer="Paris",
            label=0,
            reference_answers=["Paris"],
            dataset="debug",
            meta={"pair_id": "p2"},
        ),
    ]

    contrastive = build_self_contrastive_samples(
        source_samples=samples,
        generated_answers={
            "s1": "Microsoft was founded by Bill Gates and Paul Allen in 1975.",
            "s2": "The capital of France is Berlin.",
        },
        keep_incorrect_generations=False,
    )

    assert len(contrastive) == 2
    assert {sample.meta["answer_source"] for sample in contrastive} == {
        "model_generated",
        "synthetic_factual_mutation",
    }


def test_generation_records_save_all_model_answers() -> None:
    """Raw generation records should preserve correct and incorrect model answers."""
    samples = [
        QASample(
            id="s1",
            question="Who founded Microsoft?",
            answer="Bill Gates and Paul Allen",
            label=0,
            reference_answers=["Bill Gates and Paul Allen"],
            dataset="debug",
            meta={"pair_id": "p1"},
        ),
        QASample(
            id="s2",
            question="What is the capital of France?",
            answer="Paris",
            label=0,
            reference_answers=["Paris"],
            dataset="debug",
            meta={"pair_id": "p2"},
        ),
    ]
    records = build_generation_records(
        source_samples=samples,
        generated_answers={
            "s1": "Microsoft was founded by Bill Gates and Paul Allen.",
            "s2": "The capital of France is Berlin.",
        },
        model_name="mock-model",
        max_new_tokens=16,
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "generations.jsonl"
        save_generation_records(records, output_path)
        loaded = load_generation_records(output_path)

    assert [record.generated_answer for record in loaded] == [
        "Microsoft was founded by Bill Gates and Paul Allen.",
        "The capital of France is Berlin.",
    ]
    assert loaded[0].correct
    assert not loaded[1].correct
    assert loaded[0].generation_config["model_name"] == "mock-model"


def test_generation_records_preserve_api_judge_metadata() -> None:
    """Saved generation records should preserve DeepSeek judge metadata."""
    sample = QASample(
        id="s1",
        question="Who founded Microsoft?",
        answer="Bill Gates and Paul Allen",
        label=0,
        reference_answers=["Bill Gates and Paul Allen"],
        dataset="debug",
        meta={"pair_id": "p1"},
    )
    records = build_generation_records(
        source_samples=[sample],
        generated_answers={"s1": "Microsoft was founded by Bill Gates and Paul Allen."},
    )
    payload = records[0].to_dict()
    payload["api_judge"] = {"correct": "true", "confidence": 1.0, "reason": "matches"}
    record = GenerationRecord.from_dict(payload)

    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "generations.jsonl"
        save_generation_records([record], output_path)
        loaded = load_generation_records(output_path)

    assert loaded[0].api_judge is not None
    assert loaded[0].is_correct("api")


def test_self_correct_samples_only_keep_judged_correct() -> None:
    """The self-correct dataset should contain only model generations judged correct."""
    samples = [
        QASample(
            id="s1",
            question="Who founded Microsoft?",
            answer="Bill Gates and Paul Allen",
            label=0,
            reference_answers=["Bill Gates and Paul Allen"],
            dataset="debug",
            meta={"pair_id": "p1"},
        ),
        QASample(
            id="s2",
            question="What is the capital of France?",
            answer="Paris",
            label=0,
            reference_answers=["Paris"],
            dataset="debug",
            meta={"pair_id": "p2"},
        ),
    ]
    records = build_generation_records(
        source_samples=samples,
        generated_answers={
            "s1": "Microsoft was founded by Bill Gates and Paul Allen.",
            "s2": "The capital of France is Berlin.",
        },
    )

    correct_samples = build_self_correct_samples(records)

    assert len(correct_samples) == 1
    assert correct_samples[0].label == 0
    assert correct_samples[0].answer == "Microsoft was founded by Bill Gates and Paul Allen."
    assert correct_samples[0].meta["answer_source"] == "model_generated"


def test_self_correct_samples_can_use_api_judge_source() -> None:
    """API-judged records should be able to override heuristic correctness."""
    sample = QASample(
        id="s1",
        question="What is the capital of France?",
        answer="Paris",
        label=0,
        reference_answers=["Paris"],
        dataset="debug",
        meta={"pair_id": "p1"},
    )
    records = build_generation_records(
        source_samples=[sample],
        generated_answers={"s1": "The capital of France is Berlin."},
    )
    record_payload = records[0].to_dict()
    record_payload["api_judge"] = {
        "correct": True,
        "confidence": 0.9,
        "reason": "test override",
        "matched_reference": "Paris",
    }
    api_records = [GenerationRecord.from_dict(record_payload)]

    heuristic_samples = build_self_correct_samples(api_records)
    api_samples = build_self_correct_samples(api_records, judge_source="api")

    assert heuristic_samples == []
    assert len(api_samples) == 1
    assert api_samples[0].meta["generation_judge_source"] == "api"
    assert api_samples[0].meta["heuristic_judge"]["correct"] is False
    assert api_samples[0].meta["api_judge"]["correct"] is True


def test_api_judge_source_requires_api_judge_metadata() -> None:
    """Using API judge source should fail loudly when api_judge is missing."""
    sample = QASample(
        id="s1",
        question="What is the capital of France?",
        answer="Paris",
        label=0,
        reference_answers=["Paris"],
        dataset="debug",
        meta={"pair_id": "p1"},
    )
    records = build_generation_records(
        source_samples=[sample],
        generated_answers={"s1": "The capital of France is Berlin."},
    )

    try:
        build_self_correct_samples(records, judge_source="api")
    except ValueError as exc:
        assert "has no api_judge" in str(exc)
    else:
        raise AssertionError("Expected missing api_judge to raise ValueError")


def test_rejudge_generation_records_updates_threshold_sensitive_labels() -> None:
    """Saved generations can be rejudged without regenerating model answers."""
    sample = QASample(
        id="s1",
        question="Who founded Microsoft?",
        answer="Bill Gates Paul Allen founded Microsoft",
        label=0,
        reference_answers=["Bill Gates Paul Allen founded Microsoft"],
        dataset="debug",
        meta={"pair_id": "p1"},
    )
    records = build_generation_records(
        source_samples=[sample],
        generated_answers={"s1": "Bill Gates founded Microsoft"},
        min_token_f1=0.5,
    )

    rejudged = rejudge_generation_records(records, min_token_f1=0.9)

    assert records[0].correct
    assert not rejudged[0].correct
    assert rejudged[0].generated_answer == records[0].generated_answer


def test_contrastive_samples_can_be_derived_from_saved_records() -> None:
    """Final contrastive samples should be rebuildable from saved generation records."""
    samples = [
        QASample(
            id="s1",
            question="Who founded Microsoft?",
            answer="Bill Gates and Paul Allen",
            label=0,
            reference_answers=["Bill Gates and Paul Allen"],
            dataset="debug",
            meta={"pair_id": "p1"},
        ),
        QASample(
            id="s2",
            question="What is the capital of France?",
            answer="Paris",
            label=0,
            reference_answers=["Paris"],
            dataset="debug",
            meta={"pair_id": "p2"},
        ),
    ]
    records = build_generation_records(
        source_samples=samples,
        generated_answers={
            "s1": "Microsoft was founded by Bill Gates and Paul Allen.",
            "s2": "The capital of France is Berlin.",
        },
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        records_path = Path(temp_dir) / "generations.jsonl"
        save_generation_records(records, records_path)
        contrastive = build_self_contrastive_samples_from_records(load_generation_records(records_path))

    assert [sample.label for sample in contrastive] == [0, 1, 1]
    assert contrastive[0].meta["answer_source"] == "model_generated"
    assert contrastive[1].meta["answer_source"] == "synthetic_factual_mutation"
    assert contrastive[2].meta["answer_source"] == "model_generated_incorrect"


def test_self_correct_samples_are_valid_jsonl() -> None:
    """Judged-correct generations should be saved as standard QASample JSONL."""
    sample = QASample(
        id="s1",
        question="Who founded Microsoft?",
        answer="Bill Gates and Paul Allen",
        label=0,
        reference_answers=["Bill Gates and Paul Allen"],
        dataset="debug",
        meta={"pair_id": "p1"},
    )
    records = build_generation_records(
        source_samples=[sample],
        generated_answers={"s1": "Microsoft was founded by Bill Gates and Paul Allen."},
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "self_correct.jsonl"
        from qallmscan.data.io import save_jsonl

        save_jsonl(build_self_correct_samples(records), output_path)
        loaded = load_jsonl(output_path)

    assert len(loaded) == 1
    assert loaded[0].meta["generation_correct"] is True


def test_generate_records_with_model_resumes_existing_generation_file() -> None:
    """Model generation should checkpoint and resume from existing raw records."""
    from qallmscan.pipeline import self_contrastive_data as module

    samples = [
        QASample(
            id="s1",
            question="Who founded Microsoft?",
            answer="Bill Gates and Paul Allen",
            label=0,
            reference_answers=["Bill Gates and Paul Allen"],
            dataset="debug",
            meta={"pair_id": "p1"},
        ),
        QASample(
            id="s2",
            question="What is the capital of France?",
            answer="Paris",
            label=0,
            reference_answers=["Paris"],
            dataset="debug",
            meta={"pair_id": "p2"},
        ),
    ]
    existing = build_generation_records(
        source_samples=[samples[0]],
        generated_answers={"s1": "Microsoft was founded by Bill Gates and Paul Allen."},
        model_name="mock-model",
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        generations_path = Path(temp_dir) / "generations.jsonl"
        save_generation_records(existing, generations_path)
        generated_questions: list[str] = []

        def fake_generate_answer(model, tokenizer, question, max_new_tokens, device):
            generated_questions.append(question)
            return "The capital of France is Paris."

        with (
            patch.object(module, "resolve_device", lambda requested: "cpu"),
            patch.object(module, "load_tokenizer", lambda *args, **kwargs: object()),
            patch.object(module, "load_causal_lm", lambda *args, **kwargs: object()),
            patch.object(module, "generate_answer", fake_generate_answer),
        ):
            records = module._generate_records_with_model(
                samples=samples,
                model_name="mock-model",
                local_files_only=True,
                attn_implementation=None,
                requested_device="cpu",
                dtype="auto",
                max_new_tokens=16,
                min_token_f1=0.5,
                generations_path=generations_path,
            )
        loaded = load_generation_records(generations_path)

    assert generated_questions == ["What is the capital of France?"]
    assert [record.id for record in records] == ["s1", "s2"]
    assert [record.id for record in loaded] == ["s1", "s2"]
    assert loaded[1].generated_answer == "The capital of France is Paris."
