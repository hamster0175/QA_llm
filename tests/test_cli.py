"""CLI tests for QA-LLMScan."""

from __future__ import annotations

from qallmscan.cli import main


def test_cli_help_like_invocation_returns_zero() -> None:
    """Running the CLI without subcommands should succeed."""
    assert main([]) == 0


def test_cli_spec_command_returns_zero() -> None:
    """The spec subcommand should succeed."""
    assert main(["spec"]) == 0




def test_cli_select_features_parser_is_registered() -> None:
    """The select-features subcommand should parse cleanly."""
    from qallmscan.cli import build_parser

    args = build_parser().parse_args([
        "select-features",
        "--features",
        "outputs/features/train.npz",
        "--selection",
        "configs/feature_training/online_scalar_trajectory_v2.json",
        "--out",
        "outputs/features/selected/train.npz",
    ])

    assert args.command == "select-features"
    assert args.selection == "configs/feature_training/online_scalar_trajectory_v2.json"

def test_cli_judged_generation_data_limit_zero_returns_zero(tmp_path=None) -> None:
    """The judged-generation-data subcommand should be wired into the main CLI."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        generations = temp_path / "generations.jsonl"
        out = temp_path / "out.jsonl"
        generations.write_text("", encoding="utf-8")
        assert main([
            "judged-generation-data",
            "--generations",
            str(generations),
            "--out",
            str(out),
            "--limit",
            "0",
        ]) == 0
        assert out.exists()


def test_cli_prefix_dataset_returns_zero() -> None:
    """The prefix-dataset subcommand should be wired into the main CLI."""
    import tempfile
    from pathlib import Path

    from qallmscan.data.io import save_jsonl
    from qallmscan.data.schema import QASample

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        data = temp_path / "data.jsonl"
        out = temp_path / "prefix.jsonl"
        save_jsonl([QASample(id="s1", question="Q?", answer="one two", label=0)], data)
        assert main([
            "prefix-dataset",
            "--data",
            str(data),
            "--out",
            str(out),
            "--max-prefixes",
            "2",
        ]) == 0
        assert out.exists()


def test_cli_online_generation_features_parser_is_registered() -> None:
    """The online-generation-features subcommand should parse without loading a model."""
    from qallmscan.cli import build_parser

    args = build_parser().parse_args([
        "online-generation-features",
        "--config",
        "configs/llama2_7b.yaml",
        "--data",
        "data/demo.jsonl",
        "--out",
        "outputs/demo.npz",
        "--max-new-tokens",
        "4",
        "--num-generations",
        "5",
        "--temperature",
        "0.8",
        "--top-p",
        "0.95",
        "--top-k",
        "40",
        "--sampling-seed",
        "123",
    ])

    assert args.command == "online-generation-features"
    assert args.max_new_tokens == 4
    assert args.num_generations == 5
    assert args.temperature == 0.8
    assert args.top_p == 0.95
    assert args.top_k == 40
    assert args.sampling_seed == 123




def test_cli_halueval_online_questions_parser_is_registered() -> None:
    """The HaluEval online question builder should parse cleanly."""
    from qallmscan.cli import build_parser

    args = build_parser().parse_args([
        "halueval-online-questions",
        "--data",
        "data/halueval_qa/train.jsonl",
        "--out",
        "data/halueval_qa_online/train_questions.jsonl",
        "--limit",
        "20",
    ])

    assert args.command == "halueval-online-questions"
    assert args.limit == 20
    assert args.dataset_name == "halueval_qa_online"




def test_cli_sciq_online_questions_parser_is_registered() -> None:
    """The SciQ online question builder should parse cleanly."""
    from qallmscan.cli import build_parser

    args = build_parser().parse_args([
        "sciq-online-questions",
        "--raw-out-dir",
        "data/sciq_raw",
        "--out-dir",
        "data/sciq_online",
        "--train-limit",
        "2000",
        "--seed",
        "42",
    ])

    assert args.command == "sciq-online-questions"
    assert args.train_limit == 2000
    assert args.seed == 42

def test_cli_train_horizon_detector_parser_is_registered() -> None:
    """The horizon-aware detector training subcommand should parse cleanly."""
    from qallmscan.cli import build_parser

    args = build_parser().parse_args([
        "train-horizon-detector",
        "--config",
        "configs/detector_logreg.yaml",
        "--features",
        "outputs/features/train.npz",
        "--dev",
        "outputs/features/dev.npz",
        "--out",
        "outputs/checkpoints/horizon.pt",
        "--horizons",
        "0.25",
        "0.5",
        "1.0",
        "--monotonic-weight",
        "0.2",
    ])

    assert args.command == "train-horizon-detector"
    assert args.horizons == [0.25, 0.5, 1.0]
    assert args.monotonic_weight == 0.2


def test_cli_online_feature_split_parser_is_registered() -> None:
    """The online feature split transform should parse cleanly."""
    from qallmscan.cli import build_parser

    args = build_parser().parse_args([
        "online-feature-transforms",
        "split",
        "--features",
        "outputs/features/train.npz",
        "--train-out",
        "outputs/features/train_core.npz",
        "--dev-out",
        "outputs/features/dev.npz",
        "--group-by",
        "question",
    ])

    assert args.command == "online-feature-transforms"
    assert args.transform_command == "split"
    assert args.group_by == "question"


def test_cli_online_feature_compact_parser_is_registered() -> None:
    """The online feature diagnostics compaction transform should parse cleanly."""
    from qallmscan.cli import build_parser

    args = build_parser().parse_args([
        "online-feature-transforms",
        "compact-diagnostics",
        "--features",
        "outputs/features/test.npz",
        "--out",
        "outputs/features/test_compact.npz",
    ])

    assert args.command == "online-feature-transforms"
    assert args.transform_command == "compact-diagnostics"
