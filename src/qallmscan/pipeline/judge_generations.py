"""Judge saved model generations with an external LLM API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from qallmscan.evaluation.api_judge import ApiJudgeResult, DeepSeekJudgeClient
from qallmscan.pipeline.self_contrastive_data import GenerationRecord, load_generation_records
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)
JudgeFn = Callable[[GenerationRecord], ApiJudgeResult]


def build_parser() -> argparse.ArgumentParser:
    """Build the generation judging CLI parser."""
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.judge_generations",
        description="Use DeepSeek API to judge saved model generations and compare with heuristic judge.",
    )
    parser.add_argument("--generations", required=True, help="Input JSONL from self_contrastive_data --generations-out.")
    parser.add_argument("--out", required=True, help="Output JSONL with added api_judge metadata.")
    parser.add_argument("--provider", default="deepseek", choices=["deepseek"])
    parser.add_argument("--model", default="deepseek-chat", help="DeepSeek model name.")
    parser.add_argument("--base-url", default="https://api.deepseek.com", help="DeepSeek OpenAI-compatible base URL.")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY", help="Environment variable containing API key.")
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--show-disagreements", type=int, default=5)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run API judging from the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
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


def run_generation_api_judging(
    generations_path: Path,
    out_path: Path,
    provider: str = "deepseek",
    model: str = "deepseek-chat",
    base_url: str = "https://api.deepseek.com",
    api_key_env: str = "DEEPSEEK_API_KEY",
    timeout_seconds: float = 60.0,
    max_retries: int = 2,
    limit: int | None = None,
    show_disagreements: int = 5,
    judge_fn: JudgeFn | None = None,
) -> dict[str, Any]:
    """Judge generation records, save augmented records, and return comparison metrics."""
    records = load_generation_records(generations_path)
    if limit is not None:
        records = records[:limit]
    if provider != "deepseek":
        raise ValueError(f"Unsupported API judge provider: {provider}")
    if judge_fn is None:
        client = DeepSeekJudgeClient(
            api_key_env=api_key_env,
            model=model,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
        judge_fn = lambda record: client.judge_answer(  # noqa: E731 - keeps construction local and testable.
            question=record.question,
            answer=record.generated_answer,
            reference_answers=record.reference_answers,
        )

    augmented_rows = _load_augmented_generation_rows(out_path) if out_path.exists() else []
    rows_by_id = {str(row.get("id")): row for row in augmented_rows if isinstance(row.get("api_judge"), dict)}
    comparisons: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        existing_row = rows_by_id.get(record.id)
        if existing_row is not None:
            api_result = _api_result_from_row(existing_row, provider=provider, model=model)
            LOGGER.info("Skipping already API-judged generation %d/%d: %s", index, len(records), record.id)
        else:
            LOGGER.info("API judging generation %d/%d: %s", index, len(records), record.id)
            api_result = judge_fn(record)
            row = record.to_dict()
            row["api_judge"] = api_result.to_dict()
            rows_by_id[record.id] = row
            _save_augmented_generation_rows([rows_by_id[record.id] for record in records if record.id in rows_by_id], out_path)
        comparisons.append(_comparison_row(record, api_result))

    augmented_rows = [rows_by_id[record.id] for record in records if record.id in rows_by_id]
    _save_augmented_generation_rows(augmented_rows, out_path)
    summary = summarize_judge_comparison(comparisons, show_disagreements=show_disagreements)
    summary["input_path"] = str(generations_path)
    summary["output_path"] = str(out_path)
    summary["provider"] = provider
    summary["model"] = model
    return summary


def summarize_judge_comparison(
    comparisons: list[dict[str, Any]],
    show_disagreements: int = 5,
) -> dict[str, Any]:
    """Summarize agreement between heuristic and API judges."""
    total = len(comparisons)
    heuristic_correct = sum(1 for item in comparisons if item["heuristic_correct"])
    api_correct = sum(1 for item in comparisons if item["api_correct"])
    agree = sum(1 for item in comparisons if item["heuristic_correct"] == item["api_correct"])
    confusion = {
        "heuristic_true_api_true": sum(
            1 for item in comparisons if item["heuristic_correct"] and item["api_correct"]
        ),
        "heuristic_true_api_false": sum(
            1 for item in comparisons if item["heuristic_correct"] and not item["api_correct"]
        ),
        "heuristic_false_api_true": sum(
            1 for item in comparisons if not item["heuristic_correct"] and item["api_correct"]
        ),
        "heuristic_false_api_false": sum(
            1 for item in comparisons if not item["heuristic_correct"] and not item["api_correct"]
        ),
    }
    disagreements = [
        item for item in comparisons if item["heuristic_correct"] != item["api_correct"]
    ][: max(0, show_disagreements)]
    return {
        "total": total,
        "heuristic_correct": heuristic_correct,
        "api_correct": api_correct,
        "agreement": agree,
        "agreement_rate": agree / total if total else 0.0,
        "confusion": confusion,
        "disagreements": disagreements,
    }


def format_judge_comparison(summary: dict[str, Any]) -> str:
    """Format judge comparison metrics for command-line output."""
    confusion = summary["confusion"]
    lines = [
        "API judge comparison",
        f"input: {summary.get('input_path', '')}",
        f"output: {summary.get('output_path', '')}",
        f"provider/model: {summary.get('provider', '')}/{summary.get('model', '')}",
        f"total: {summary['total']}",
        f"heuristic correct: {summary['heuristic_correct']}",
        f"api correct: {summary['api_correct']}",
        f"agreement: {summary['agreement']} ({summary['agreement_rate']:.2%})",
        "confusion matrix:",
        f"  heuristic=true,  api=true:  {confusion['heuristic_true_api_true']}",
        f"  heuristic=true,  api=false: {confusion['heuristic_true_api_false']}",
        f"  heuristic=false, api=true:  {confusion['heuristic_false_api_true']}",
        f"  heuristic=false, api=false: {confusion['heuristic_false_api_false']}",
    ]
    disagreements = summary.get("disagreements", [])
    if disagreements:
        lines.append("sample disagreements:")
        for item in disagreements:
            lines.append(
                "  "
                f"{item['id']}: heuristic={item['heuristic_correct']} api={item['api_correct']} "
                f"confidence={item['api_confidence']:.2f} reason={item['api_reason']}"
            )
    return "\n".join(lines)


def _comparison_row(record: GenerationRecord, api_result: ApiJudgeResult) -> dict[str, Any]:
    """Create one comparison row for summary statistics."""
    return {
        "id": record.id,
        "question": record.question,
        "generated_answer": record.generated_answer,
        "heuristic_correct": bool(record.judge.get("correct", False)),
        "heuristic_method": str(record.judge.get("method", "")),
        "api_correct": api_result.correct,
        "api_confidence": api_result.confidence,
        "api_reason": api_result.reason,
    }


def _api_result_from_row(row: dict[str, Any], provider: str, model: str) -> ApiJudgeResult:
    """Rebuild an ApiJudgeResult from a saved augmented generation row."""
    payload = dict(row.get("api_judge", {}))
    return ApiJudgeResult(
        correct=bool(payload.get("correct", False)),
        confidence=float(payload.get("confidence", 0.0)),
        reason=str(payload.get("reason", "")),
        matched_reference=(
            str(payload["matched_reference"]) if payload.get("matched_reference") is not None else None
        ),
        provider=str(payload.get("provider", provider)),
        model=str(payload.get("model", model)),
        raw_response=str(payload.get("raw_response", "")),
    )


def _load_augmented_generation_rows(path: Path) -> list[dict[str, Any]]:
    """Load existing API-judged generation rows, skipping blank lines."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid API-judged generation row on line {line_number} in {path}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"API-judged generation row on line {line_number} must be an object")
            rows.append(payload)
    return rows


def _save_augmented_generation_rows(rows: list[dict[str, Any]], path: Path) -> None:
    """Save API-judged generation rows to JSONL using an atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp")
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
    temp_path.replace(path)
