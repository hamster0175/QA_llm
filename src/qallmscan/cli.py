"""Command-line interface for QA-LLMScan."""

from __future__ import annotations

import argparse
from pathlib import Path

from qallmscan.experiments.runner import run_experiment
from qallmscan.pipeline.judge_generations import run_generation_api_judging, format_judge_comparison
from qallmscan.pipeline.self_contrastive_data import run_self_contrastive_generation


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="qallmscan",
        description="Research scaffold for non-leading QA hallucination detection.",
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("spec", help="Print the path to the project spec.")
    run_parser = subparsers.add_parser("run-experiment", help="Run a JSON-configured experiment.")
    run_parser.add_argument("--config", required=True, help="Path to an experiment JSON config.")
    self_parser = subparsers.add_parser("self-contrastive-data", help="Generate self-contrastive QA data.")
    self_parser.add_argument("--config", required=True, help="Path to a model YAML config.")
    self_parser.add_argument("--data", required=True, help="Input QA JSONL.")
    self_parser.add_argument("--out", required=True, help="Output self-contrastive JSONL.")
    self_parser.add_argument("--generations-out", default=None, help="Output JSONL for raw model generations.")
    self_parser.add_argument("--self-correct-out", default=None, help="Output JSONL for judged-correct generations.")
    self_parser.add_argument("--use-existing-generations", action="store_true")
    self_parser.add_argument("--device", default="auto")
    self_parser.add_argument("--dtype", default="auto")
    self_parser.add_argument("--max-new-tokens", type=int, default=64)
    self_parser.add_argument("--min-token-f1", type=float, default=0.5)
    self_parser.add_argument("--judge-source", default="heuristic", choices=["heuristic", "api"])
    self_parser.add_argument("--limit", type=int, default=None)
    self_parser.add_argument("--drop-incorrect-generations", action="store_true")
    judge_parser = subparsers.add_parser("judge-generations", help="API-judge saved model generations.")
    judge_parser.add_argument("--generations", required=True, help="Input generation JSONL.")
    judge_parser.add_argument("--out", required=True, help="Output API-judged generation JSONL.")
    judge_parser.add_argument("--provider", default="deepseek", choices=["deepseek"])
    judge_parser.add_argument("--model", default="deepseek-chat")
    judge_parser.add_argument("--base-url", default="https://api.deepseek.com")
    judge_parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    judge_parser.add_argument("--timeout-seconds", type=float, default=60.0)
    judge_parser.add_argument("--max-retries", type=int, default=2)
    judge_parser.add_argument("--limit", type=int, default=None)
    judge_parser.add_argument("--show-disagreements", type=int, default=5)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the QA-LLMScan CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "spec":
        print(Path("PROJECT_SPEC.md").resolve())
        return 0
    if args.command == "run-experiment":
        run_experiment(Path(args.config))
        return 0
    if args.command == "self-contrastive-data":
        run_self_contrastive_generation(
            config_path=Path(args.config),
            data_path=Path(args.data),
            out_path=Path(args.out),
            generations_out_path=Path(args.generations_out) if args.generations_out else None,
            self_correct_out_path=Path(args.self_correct_out) if args.self_correct_out else None,
            use_existing_generations=args.use_existing_generations,
            requested_device=args.device,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            min_token_f1=args.min_token_f1,
            judge_source=args.judge_source,
            limit=args.limit,
            keep_incorrect_generations=not args.drop_incorrect_generations,
        )
        return 0
    if args.command == "judge-generations":
        summary = run_generation_api_judging(
            generations_path=Path(args.generations),
            out_path=Path(args.out),
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            timeout_seconds=args.timeout_seconds,
            max_retries=args.max_retries,
            limit=args.limit,
            show_disagreements=args.show_disagreements,
        )
        print(format_judge_comparison(summary))
        return 0

    parser.print_help()
    return 0
