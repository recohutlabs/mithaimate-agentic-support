"""Small threshold-calibration helper.

Input JSONL records should contain:
    {"score": 0.82, "safe_for_autonomy": true}

The utility reports autonomous precision/recall for candidate thresholds. In a
real deployment, use a reviewed production dataset and optimize primarily for
high autonomous precision rather than maximum automation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

DEFAULT_THRESHOLDS = [0.70, 0.75, 0.80, 0.84, 0.86, 0.88, 0.90, 0.92, 0.95]


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            score = float(record["score"])
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"Line {line_number}: score must be between 0 and 1")
            records.append(
                {
                    "score": score,
                    "safe_for_autonomy": bool(record["safe_for_autonomy"]),
                }
            )
    return records


def metrics(records: Iterable[dict], threshold: float) -> dict:
    rows = list(records)
    auto = [row for row in rows if row["score"] >= threshold]
    true_auto = [row for row in auto if row["safe_for_autonomy"]]
    all_safe = [row for row in rows if row["safe_for_autonomy"]]

    precision = len(true_auto) / len(auto) if auto else 1.0
    recall = len(true_auto) / len(all_safe) if all_safe else 1.0
    automation_rate = len(auto) / len(rows) if rows else 0.0
    false_autonomous = len(auto) - len(true_auto)
    return {
        "threshold": threshold,
        "autonomous_precision": round(precision, 4),
        "autonomous_recall": round(recall, 4),
        "automation_rate": round(automation_rate, 4),
        "false_autonomous_cases": false_autonomous,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--thresholds",
        nargs="*",
        type=float,
        default=DEFAULT_THRESHOLDS,
    )
    args = parser.parse_args()
    records = load_records(args.dataset)
    for threshold in args.thresholds:
        print(json.dumps(metrics(records, threshold), ensure_ascii=False))


if __name__ == "__main__":
    main()
