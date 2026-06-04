"""Data schema tests for QA-LLMScan."""

from __future__ import annotations

from qallmscan.data.schema import QASample, validate_sample


def test_validate_sample_accepts_valid_label() -> None:
    """A well-formed sample should validate successfully."""
    sample = QASample(
        id="sample-1",
        question="Who wrote Hamlet?",
        answer="William Shakespeare wrote Hamlet.",
        label=0,
        reference_answers=["William Shakespeare"],
        dataset="debug",
        meta={"source_split": "train"},
    )

    validate_sample(sample)


def test_validate_sample_rejects_invalid_label() -> None:
    """Invalid labels should be rejected."""
    try:
        QASample(
            id="sample-2",
            question="Where is the Eiffel Tower?",
            answer="It is in Paris.",
            label=2,
            reference_answers=["Paris"],
            dataset="debug",
            meta={},
        )
    except ValueError:
        return

    raise AssertionError("QASample should reject labels outside {0, 1}")
