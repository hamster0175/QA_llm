"""Tests for feature extraction output path organization."""

from __future__ import annotations

from pathlib import Path

from qallmscan.data.schema import QASample
from qallmscan.pipeline.extract_features import resolve_feature_output_path


def _sample(dataset: str) -> QASample:
    """Create a minimal QA sample for output path tests."""
    return QASample(
        id="s1",
        question="Who founded Microsoft?",
        answer="Bill Gates founded Microsoft.",
        label=0,
        reference_answers=["Bill Gates"],
        dataset=dataset,
        meta={},
    )


def test_file_output_path_is_preserved() -> None:
    """A concrete .npz path should keep the exact user-provided location."""
    out_path = resolve_feature_output_path(
        out_path=Path("outputs/features/debug.npz"),
        model_name="meta-llama/Llama-3.2-3B-Instruct",
        samples=[_sample("halueval")],
    )

    assert out_path == Path("outputs/features/debug.npz")


def test_directory_output_path_is_grouped_by_model_and_dataset() -> None:
    """A directory output should become <root>/<model>/<dataset>/features.npz."""
    out_path = resolve_feature_output_path(
        out_path=Path("outputs/features"),
        model_name="meta-llama/Llama-3.2-3B-Instruct",
        samples=[_sample("halueval")],
    )

    assert out_path == Path("outputs/features/llama-3.2-3b/halueval/features.npz")


def test_final_group_directory_is_not_nested_twice() -> None:
    """Passing the final grouped directory should only append the output file name."""
    out_path = resolve_feature_output_path(
        out_path=Path("outputs/features/llama-3.2-3b/halueval"),
        model_name="meta-llama/Llama-3.2-3B-Instruct",
        samples=[_sample("halueval")],
    )

    assert out_path == Path("outputs/features/llama-3.2-3b/halueval/features.npz")


def test_mixed_dataset_output_uses_mixed_slug() -> None:
    """Multiple dataset names should use a stable mixed-dataset folder."""
    out_path = resolve_feature_output_path(
        out_path=Path("outputs/features"),
        model_name="sshleifer/tiny-gpt2",
        samples=[_sample("debug-a"), _sample("debug-b")],
    )

    assert out_path == Path("outputs/features/tiny-gpt2/mixed/features.npz")
