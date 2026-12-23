#!/usr/bin/env python3
"""Summarize LOTUSDIS ASR results by microphone and overlapping speech."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from scoring import score_rows
from compare import validated_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace an existing analysis output")
    return parser.parse_args()


def is_overlap(row: dict[str, Any]) -> bool:
    return "&" in str(row.get("speaker_id", ""))


def summarize(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    metrics = score_rows(rows)
    return {
        "samples": len(rows),
        "audio_seconds": metrics.pop("total_audio_seconds"),
        **{key: value for key, value in metrics.items() if key != "total_request_seconds"},
    }


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"Output exists: {args.output}; choose a new path or --overwrite")
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    try:
        summary, rows = validated_rows(payload)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if summary["dataset"] != "nectec/LOTUSDIS":
        raise SystemExit("This analysis requires a nectec/LOTUSDIS result")
    if any("mic" not in row or "speaker_id" not in row for row in rows):
        raise SystemExit("Every LOTUSDIS row needs mic and speaker_id metadata")
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {
        "by_mic": defaultdict(list),
        "by_overlap": defaultdict(list),
        "by_mic_and_overlap": defaultdict(list),
    }
    for row in rows:
        overlap = "overlap" if is_overlap(row) else "single_speaker"
        mic = str(row.get("mic", "unknown"))
        groups["by_mic"][mic].append(row)
        groups["by_overlap"][overlap].append(row)
        groups["by_mic_and_overlap"][f"{mic}/{overlap}"].append(row)

    output = {
        "source": str(args.input),
        "model": payload["summary"]["model"],
        "overall": summarize(rows),
        **{
            name: {key: summarize(value) for key, value in sorted(group.items())}
            for name, group in groups.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
