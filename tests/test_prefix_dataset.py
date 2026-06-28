from __future__ import annotations

from qallmscan.data.io import load_jsonl, save_jsonl
from qallmscan.data.schema import QASample
from qallmscan.pipeline.prefix_dataset import build_prefix_samples, run_prefix_dataset_build


def test_build_prefix_samples_preserves_label_and_marks_prefix_metadata() -> None:
    sample = QASample(
        id="s1",
        question="Question?",
        answer="alpha beta gamma delta",
        label=1,
        reference_answers=["ref"],
        dataset="truthfulqa_deepseek_labeled",
        meta={"source": "natural_generation"},
    )

    prefixes = build_prefix_samples([sample], max_prefixes=3)

    assert [item.answer for item in prefixes] == ["alpha", "alpha beta gamma", "alpha beta gamma delta"]
    assert [item.label for item in prefixes] == [1, 1, 1]
    assert prefixes[0].dataset == "truthfulqa_deepseek_labeled_prefix"
    assert prefixes[-1].meta["online_prefix"]["is_full_answer"] is True
    assert prefixes[0].meta["online_prefix"]["source_id"] == "s1"


def test_run_prefix_dataset_build_writes_valid_jsonl() -> None:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        data_path = tmp_path / "input.jsonl"
        out_path = tmp_path / "prefix.jsonl"
        save_jsonl(
            [
                QASample(id="s1", question="Q?", answer="one two three", label=0, dataset="demo"),
                QASample(id="s2", question="Q?", answer="four five six", label=1, dataset="demo"),
            ],
            data_path,
        )

        count = run_prefix_dataset_build(
            data_path=data_path,
            out_path=out_path,
            max_prefixes=2,
            dataset_name="demo_prefix",
        )

        assert count == 4
        loaded = load_jsonl(out_path)
        assert len(loaded) == 4
        assert {sample.dataset for sample in loaded} == {"demo_prefix"}
