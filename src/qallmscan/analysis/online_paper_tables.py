"""Build compact paper tables from selected online answer-level result files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from qallmscan.analysis.online_result_table import _flatten_result
from qallmscan.utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qallmscan.online_paper_tables",
        description="Collect named online answer-level JSON files into one compact paper table.",
    )
    parser.add_argument(
        "--result",
        action="append",
        required=True,
        help="Named result in the form LABEL=PATH. Repeat for each row.",
    )
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    rows = build_online_paper_table(
        named_results=_parse_named_results(args.result),
        out_json_path=Path(args.out_json),
        out_csv_path=Path(args.out_csv) if args.out_csv else None,
    )
    LOGGER.info("Wrote %d paper-table rows", len(rows))
    return 0


def build_online_paper_table(
    *,
    named_results: list[tuple[str, Path]],
    out_json_path: Path,
    out_csv_path: Path | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, path in named_results:
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = _flatten_result(method=label, payload=payload)
        row["result_path"] = str(path)
        rows.append(row)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if out_csv_path is not None:
        _write_csv(rows, out_csv_path)
    return rows


def _parse_named_results(values: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Result must use LABEL=PATH format: {value}")
        label, path = value.split("=", 1)
        label = label.strip()
        if not label:
            raise ValueError(f"Result has an empty label: {value}")
        parsed.append((label, Path(path)))
    return parsed


def _write_csv(rows: list[dict[str, Any]], out_csv_path: Path) -> None:
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with out_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
