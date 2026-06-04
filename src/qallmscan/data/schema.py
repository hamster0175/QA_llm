"""Typed dataset schema definitions for QA-LLMScan."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class QASample:
    """A single QA sample used for hallucination detection experiments."""

    id: str
    question: str
    answer: str
    label: int
    reference_answers: list[str] = field(default_factory=list)
    dataset: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the sample immediately after initialization."""
        validate_sample(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QASample":
        """Build a sample from a dictionary payload."""
        return cls(
            id=str(data["id"]),
            question=str(data["question"]),
            answer=str(data["answer"]),
            label=int(data["label"]),
            reference_answers=[str(item) for item in data.get("reference_answers", [])],
            dataset=str(data.get("dataset", "")),
            meta=_coerce_meta_dict(data.get("meta", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the sample into a JSON-serializable dictionary."""
        return {
            "id": self.id,
            "question": self.question,
            "answer": self.answer,
            "label": self.label,
            "reference_answers": list(self.reference_answers),
            "dataset": self.dataset,
            "meta": dict(self.meta),
        }


def validate_sample(sample: QASample) -> None:
    """Validate required fields and label values for one sample."""
    if sample.label not in (0, 1):
        raise ValueError("label must be 0 or 1")
    if not sample.id:
        raise ValueError("id must not be empty")
    if not sample.question:
        raise ValueError("question must not be empty")
    if not sample.answer:
        raise ValueError("answer must not be empty")
    if not isinstance(sample.reference_answers, list):
        raise ValueError("reference_answers must be a list of strings")
    if any(not isinstance(item, str) for item in sample.reference_answers):
        raise ValueError("reference_answers must contain only strings")
    if not isinstance(sample.meta, dict):
        raise ValueError("meta must be a dictionary")


def _coerce_meta_dict(value: Any) -> dict[str, Any]:
    """Normalize metadata into a plain dictionary."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("meta must be a dictionary")
    return dict(value)
