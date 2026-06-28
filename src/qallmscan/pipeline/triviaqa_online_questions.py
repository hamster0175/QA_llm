"""Build closed-book TriviaQA online-generation question rows."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from qallmscan.data.io import save_jsonl
from qallmscan.data.schema import QASample
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)

HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
DEFAULT_DATASET_CANDIDATES = ("trivia_qa", "mandarjoshi/trivia_qa")
DEFAULT_CONFIG_NAME = "rc.nocontext"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.triviaqa_online_questions",
        description="Download TriviaQA no-context splits and build closed-book online-generation QASample rows.",
    )
    parser.add_argument("--dataset", default="trivia_qa")
    parser.add_argument("--fallback-dataset", default="mandarjoshi/trivia_qa")
    parser.add_argument("--config-name", default=DEFAULT_CONFIG_NAME)
    parser.add_argument("--raw-out-dir", default="data/triviaqa_raw")
    parser.add_argument("--out-dir", default="data/triviaqa_online")
    parser.add_argument("--train-limit", type=int, default=2000)
    parser.add_argument("--dev-limit", type=int, default=1000)
    parser.add_argument("--test-limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--request-sleep-seconds", type=float, default=1.0)
    parser.add_argument("--max-download-retries", type=int, default=8)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    summary = run_triviaqa_online_question_build(
        dataset=args.dataset,
        fallback_dataset=args.fallback_dataset,
        config_name=args.config_name,
        raw_out_dir=Path(args.raw_out_dir),
        out_dir=Path(args.out_dir),
        train_limit=args.train_limit,
        dev_limit=args.dev_limit,
        test_limit=args.test_limit,
        seed=args.seed,
        page_size=args.page_size,
        timeout_seconds=args.timeout_seconds,
        request_sleep_seconds=args.request_sleep_seconds,
        max_download_retries=args.max_download_retries,
        force_download=args.force_download,
    )
    LOGGER.info("Built TriviaQA online question files: %s", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def run_triviaqa_online_question_build(
    *,
    dataset: str = "trivia_qa",
    fallback_dataset: str | None = "mandarjoshi/trivia_qa",
    config_name: str = DEFAULT_CONFIG_NAME,
    raw_out_dir: Path = Path("data/triviaqa_raw"),
    out_dir: Path = Path("data/triviaqa_online"),
    train_limit: int | None = 2000,
    dev_limit: int | None = 1000,
    test_limit: int | None = 1000,
    seed: int = 42,
    page_size: int = 100,
    timeout_seconds: float = 60.0,
    request_sleep_seconds: float = 1.0,
    max_download_retries: int = 8,
    force_download: bool = False,
) -> dict[str, Any]:
    """Download TriviaQA raw splits and write closed-book online-generation inputs."""
    raw_out_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_candidates = _dataset_candidates(dataset, fallback_dataset)
    summary: dict[str, Any] = {
        "dataset_candidates": dataset_candidates,
        "config_name": config_name,
        "raw_out_dir": str(raw_out_dir),
        "out_dir": str(out_dir),
        "seed": int(seed),
        "splits": {},
    }

    train_rows, train_dataset = _load_or_download_split(
        dataset_candidates=dataset_candidates,
        config_name=config_name,
        hf_split="train",
        raw_path=raw_out_dir / "train.jsonl",
        page_size=page_size,
        timeout_seconds=timeout_seconds,
        request_sleep_seconds=request_sleep_seconds,
        max_download_retries=max_download_retries,
        force_download=force_download,
        target_rows=train_limit,
        sample_seed=seed,
    )
    validation_target = _sum_positive_limits(dev_limit, test_limit)
    validation_rows, validation_dataset = _load_or_download_split(
        dataset_candidates=dataset_candidates,
        config_name=config_name,
        hf_split="validation",
        raw_path=raw_out_dir / "validation.jsonl",
        page_size=page_size,
        timeout_seconds=timeout_seconds,
        request_sleep_seconds=request_sleep_seconds,
        max_download_retries=max_download_retries,
        force_download=force_download,
        target_rows=validation_target,
        sample_seed=seed + 1009,
    )

    train_samples = build_triviaqa_online_samples(
        rows=train_rows,
        output_split="train",
        hf_split="train",
        dataset=train_dataset,
        config_name=config_name,
        indices=_sample_indices(len(_validate_triviaqa_rows(train_rows)), limit=train_limit, seed=seed),
    )
    dev_indices, test_indices = _split_validation_indices(
        len(_validate_triviaqa_rows(validation_rows)),
        dev_limit=dev_limit,
        test_limit=test_limit,
        seed=seed,
    )
    dev_samples = build_triviaqa_online_samples(
        rows=validation_rows,
        output_split="dev",
        hf_split="validation",
        dataset=validation_dataset,
        config_name=config_name,
        indices=dev_indices,
    )
    test_samples = build_triviaqa_online_samples(
        rows=validation_rows,
        output_split="test",
        hf_split="validation",
        dataset=validation_dataset,
        config_name=config_name,
        indices=test_indices,
    )

    for split, samples, hf_split, actual_dataset, raw_path in [
        ("train", train_samples, "train", train_dataset, raw_out_dir / "train.jsonl"),
        ("dev", dev_samples, "validation", validation_dataset, raw_out_dir / "validation.jsonl"),
        ("test", test_samples, "validation", validation_dataset, raw_out_dir / "validation.jsonl"),
    ]:
        out_path = out_dir / f"{split}_questions.jsonl"
        save_jsonl(samples, out_path)
        summary["splits"][split] = {
            "dataset": actual_dataset,
            "hf_split": hf_split,
            "raw_rows": len(train_rows) if split == "train" else len(validation_rows),
            "output_rows": len(samples),
            "path": str(out_path),
            "raw_path": str(raw_path),
        }
    summary["dev_test_overlap"] = len(
        {sample.meta["source_question_id"] for sample in dev_samples}
        & {sample.meta["source_question_id"] for sample in test_samples}
    )
    if summary["dev_test_overlap"]:
        raise ValueError("TriviaQA dev/test split produced overlapping source_question_id values")
    return summary


def build_triviaqa_online_samples(
    *,
    rows: list[dict[str, Any]],
    output_split: str,
    hf_split: str,
    dataset: str,
    config_name: str,
    indices: list[int],
) -> list[QASample]:
    """Convert selected TriviaQA rows into closed-book QASample rows."""
    valid_rows = _validate_triviaqa_rows(rows)
    samples: list[QASample] = []
    seen_ids: set[str] = set()
    for sample_rank, row_index in enumerate(indices):
        if row_index < 0 or row_index >= len(valid_rows):
            raise IndexError(f"TriviaQA row index out of bounds for {hf_split}: {row_index}")
        row = valid_rows[row_index]
        question = str(row["question"]).strip()
        answer_payload = row.get("answer", {}) if isinstance(row.get("answer"), dict) else {}
        references = _reference_answers(answer_payload)
        answer = str(answer_payload.get("value") or references[0]).strip()
        original_row_index = int(row.get("_hf_row_index", row_index))
        question_id = str(row.get("question_id") or row.get("qid") or original_row_index).strip()
        source_question_id = _source_question_id(hf_split=hf_split, question_id=question_id, row_index=original_row_index)
        if source_question_id in seen_ids:
            source_question_id = f"{source_question_id}-{row_index:05d}"
        seen_ids.add(source_question_id)
        samples.append(
            QASample(
                id=f"{source_question_id}-question",
                question=question,
                answer=answer,
                label=0,
                reference_answers=references,
                dataset="triviaqa_online",
                meta={
                    "source": dataset,
                    "hf_dataset": dataset,
                    "hf_config": config_name,
                    "hf_split": hf_split,
                    "split": output_split,
                    "source_question_id": source_question_id,
                    "question_id": question_id,
                    "question_source": str(row.get("question_source", "")),
                    "source_row_index": original_row_index,
                    "sample_rank": sample_rank,
                    "online_protocol": "closed_book_question_only",
                    "closed_book": True,
                    "answer_aliases": _string_list(answer_payload.get("aliases", [])),
                    "normalized_aliases": _string_list(answer_payload.get("normalized_aliases", [])),
                    "normalized_value": str(answer_payload.get("normalized_value", "")),
                },
            )
        )
    if not samples:
        raise ValueError(f"No usable TriviaQA rows were produced for split '{output_split}'")
    return samples


def _load_or_download_split(
    *,
    dataset_candidates: list[str],
    config_name: str,
    hf_split: str,
    raw_path: Path,
    page_size: int,
    timeout_seconds: float,
    request_sleep_seconds: float,
    max_download_retries: int,
    force_download: bool,
    target_rows: int | None = None,
    sample_seed: int = 42,
) -> tuple[list[dict[str, Any]], str]:
    if raw_path.exists() and not force_download:
        LOGGER.info("Loading existing TriviaQA raw split from %s", raw_path)
        return _load_raw_jsonl(raw_path), "existing_raw"
    last_error: Exception | None = None
    for dataset in dataset_candidates:
        try:
            LOGGER.info("Downloading TriviaQA split %s/%s/%s", dataset, config_name, hf_split)
            rows = _download_hf_rows(
                dataset=dataset,
                config_name=config_name,
                split=hf_split,
                page_size=page_size,
                timeout_seconds=timeout_seconds,
                request_sleep_seconds=request_sleep_seconds,
                max_retries=max_download_retries,
                target_rows=target_rows,
                sample_seed=sample_seed,
            )
            _write_raw_jsonl(rows, raw_path)
            return rows, dataset
        except Exception as exc:  # pragma: no cover - depends on remote HF availability.
            last_error = exc
            LOGGER.warning("Failed to download TriviaQA from %s: %s", dataset, exc)
    raise RuntimeError(f"Failed to fetch TriviaQA split={hf_split} from {dataset_candidates}: {last_error}")


def _download_hf_rows(
    *,
    dataset: str,
    config_name: str,
    split: str,
    page_size: int,
    timeout_seconds: float,
    request_sleep_seconds: float,
    max_retries: int,
    target_rows: int | None = None,
    sample_seed: int = 42,
) -> list[dict[str, Any]]:
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    first_payload = _request_rows_page(
        dataset=dataset,
        config_name=config_name,
        split=split,
        offset=0,
        page_size=page_size,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )
    total = int(first_payload.get("num_rows_total") or first_payload.get("num_rows") or 0)
    first_rows = _rows_from_payload(first_payload, offset=0)
    if total <= 0 and first_rows:
        total = len(first_rows)
    if not first_rows:
        raise ValueError(f"Hugging Face returned no rows for {dataset}/{config_name}/{split}")
    selected_indices = _selected_download_indices(total, target_rows=target_rows, seed=sample_seed)
    page_offsets = sorted({(index // page_size) * page_size for index in selected_indices})
    rows_by_index: dict[int, dict[str, Any]] = {}
    if 0 in page_offsets:
        rows_by_index.update({int(row["_hf_row_index"]): row for row in first_rows})
    for page_offset in page_offsets:
        if page_offset == 0:
            continue
        payload = _request_rows_page(
            dataset=dataset,
            config_name=config_name,
            split=split,
            offset=page_offset,
            page_size=page_size,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
        rows_by_index.update({int(row["_hf_row_index"]): row for row in _rows_from_payload(payload, offset=page_offset)})
        LOGGER.info("Downloaded TriviaQA %s selected pages: %d/%d", split, len(rows_by_index), len(selected_indices))
        if request_sleep_seconds > 0:
            time.sleep(request_sleep_seconds)
    rows = [rows_by_index[index] for index in selected_indices if index in rows_by_index]
    if len(rows) != len(selected_indices):
        missing = len(selected_indices) - len(rows)
        raise ValueError(f"Missing {missing} selected TriviaQA rows for {dataset}/{config_name}/{split}")
    LOGGER.info("Downloaded TriviaQA %s selected rows: %d/%d total", split, len(rows), total)
    return rows



def _rows_from_payload(payload: dict[str, Any], *, offset: int) -> list[dict[str, Any]]:
    rows = []
    for item_index, item in enumerate(payload.get("rows", [])):
        if isinstance(item, dict) and isinstance(item.get("row"), dict):
            row = dict(item["row"])
            row["_hf_row_index"] = int(item.get("row_idx", offset + item_index))
            rows.append(row)
    return rows


def _selected_download_indices(total: int, *, target_rows: int | None, seed: int) -> list[int]:
    if target_rows is None or target_rows <= 0 or target_rows >= total:
        return list(range(total))
    start = random.Random(seed).randint(0, total - target_rows)
    return list(range(start, start + target_rows))


def _sum_positive_limits(*limits: int | None) -> int | None:
    total = 0
    for limit in limits:
        if limit is None or limit <= 0:
            return None
        total += int(limit)
    return total

def _request_rows_page(
    *,
    dataset: str,
    config_name: str,
    split: str,
    offset: int,
    page_size: int,
    timeout_seconds: float,
    max_retries: int,
) -> dict[str, Any]:
    import subprocess
    from urllib.parse import urlencode

    params = {
        "dataset": dataset,
        "config": config_name,
        "split": split,
        "offset": offset,
        "length": page_size,
    }
    url = f"{HF_ROWS_ENDPOINT}?{urlencode(params)}"
    command = [
        "curl",
        "-L",
        "--fail",
        "--silent",
        "--show-error",
        "--retry",
        str(max(0, max_retries)),
        "--retry-all-errors",
        "--retry-delay",
        "2",
        "--max-time",
        str(int(timeout_seconds)),
        "--user-agent",
        "qallmscan-triviaqa-builder/1.0",
        url,
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        raise RuntimeError(f"curl failed for TriviaQA split={split} offset={offset}: {stderr or completed.returncode}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Hugging Face rows API returned invalid JSON for {split} offset={offset}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Hugging Face rows API response must be a JSON object")
    return payload

def _validate_triviaqa_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid_rows = []
    for row in rows:
        answer_payload = row.get("answer")
        if not isinstance(answer_payload, dict):
            continue
        if str(row.get("question", "")).strip() and _reference_answers(answer_payload):
            valid_rows.append(dict(row))
    if not valid_rows:
        raise ValueError("TriviaQA rows must include non-empty question and answer fields")
    return valid_rows


def _sample_indices(row_count: int, *, limit: int | None, seed: int) -> list[int]:
    indices = list(range(row_count))
    if limit is None or limit <= 0 or limit >= row_count:
        return indices
    shuffled = list(indices)
    random.Random(seed).shuffle(shuffled)
    return sorted(shuffled[:limit])


def _split_validation_indices(
    row_count: int,
    *,
    dev_limit: int | None,
    test_limit: int | None,
    seed: int,
) -> tuple[list[int], list[int]]:
    indices = list(range(row_count))
    random.Random(seed).shuffle(indices)
    dev_count = _resolved_limit(dev_limit, row_count)
    remaining = max(0, row_count - dev_count)
    test_count = _resolved_limit(test_limit, remaining)
    if dev_count + test_count > row_count:
        raise ValueError(
            f"TriviaQA validation split has {row_count} usable rows, fewer than requested dev+test={dev_count + test_count}"
        )
    return sorted(indices[:dev_count]), sorted(indices[dev_count : dev_count + test_count])


def _resolved_limit(limit: int | None, available: int) -> int:
    if limit is None or limit <= 0 or limit >= available:
        return available
    return limit


def _reference_answers(answer_payload: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    for key in ["value", "normalized_value"]:
        value = str(answer_payload.get(key, "")).strip()
        if value:
            candidates.append(value)
    for key in ["aliases", "normalized_aliases"]:
        candidates.extend(_string_list(answer_payload.get(key, [])))
    deduped: list[str] = []
    seen = set()
    for item in candidates:
        normalized = item.strip()
        if not normalized:
            continue
        marker = normalized.casefold()
        if marker in seen:
            continue
        seen.add(marker)
        deduped.append(normalized)
    return deduped


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, tuple):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _source_question_id(*, hf_split: str, question_id: str, row_index: int) -> str:
    safe_question_id = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in question_id).strip("_")
    if not safe_question_id:
        safe_question_id = f"row_{row_index:05d}"
    return f"triviaqa-{hf_split}-{safe_question_id}"


def _dataset_candidates(dataset: str, fallback_dataset: str | None) -> list[str]:
    candidates = [dataset]
    if fallback_dataset and fallback_dataset not in candidates:
        candidates.append(fallback_dataset)
    return candidates


def _load_raw_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if not isinstance(payload, dict):
                raise ValueError(f"TriviaQA raw row on line {line_number} in {path} must be a JSON object")
            rows.append(payload)
    return _validate_triviaqa_rows(rows)


def _write_raw_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
