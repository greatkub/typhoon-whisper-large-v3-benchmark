#!/usr/bin/env python3
"""Compare complete, matching saved ASR runs; standard library only."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

from scoring import NORMALIZATION, edit_distance, normalize_thai, percentile, score_rows


def effective_language(summary: dict[str, Any]) -> str | None:
    """Infer the legacy Thai language while validating explicit new metadata."""
    language = summary.get("language")
    if "language" in summary and language not in ("th", "en"):
        raise ValueError("Result language must be th or en when present")
    expected = {
        ("google/fleurs", "th_th"): "th", ("google/fleurs", "en_us"): "en",
        ("typhoon-ai/TVSpeech", None): "th", ("nectec/LOTUSDIS", None): "th",
    }.get((summary.get("dataset"), summary.get("dataset_config")))
    if expected is not None and language is not None and language != expected:
        raise ValueError("Result language does not match its dataset/configuration")
    return expected or language


def validated_rows(payload: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary, rows = payload.get("summary"), payload.get("samples")
    if not isinstance(summary, dict) or not isinstance(rows, list) or not rows:
        raise ValueError("Result needs a summary and nonempty samples list")
    if not isinstance(summary.get("model"), str) or not summary["model"]:
        raise ValueError("Result summary needs a model")
    for key in ("dataset", "dataset_split", "seed"):
        if summary.get(key) is None:
            raise ValueError(f"Result summary needs {key}")
    if type(summary["seed"]) is not int:
        raise ValueError("Result seed must be an integer")
    if summary.get("normalization") != NORMALIZATION:
        raise ValueError("Result normalization is missing or differs from the shared scorer")
    effective_language(summary)
    if any(not isinstance(row, dict) or "error" in row for row in rows):
        raise ValueError("Failed or malformed samples cannot enter a paired comparison")
    for key, expected in (("requested_samples", len(rows)), ("successful_samples", len(rows)), ("failed_samples", 0)):
        if type(summary.get(key)) is not int or summary[key] != expected:
            raise ValueError(f"Result {key} does not match its complete sample rows")
    indices = [row.get("dataset_index") for row in rows]
    if any(type(index) is not int or index < 0 for index in indices):
        raise ValueError("Every sample needs a nonnegative integer dataset_index")
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate dataset_index values are not allowed")
    # Recompute accuracy AND timing; supplied summary metrics are not trusted.
    return {**summary, **score_rows(rows)}, rows


def compare_payloads(candidate_payload: dict[str, Any], baseline_payload: dict[str, Any],
                     *, bootstrap_iterations: int = 10_000, seed: int = 20260816) -> dict[str, Any]:
    if type(bootstrap_iterations) is not int or bootstrap_iterations < 1:
        raise ValueError("bootstrap_iterations must be positive")
    candidate_summary, candidate_rows = validated_rows(candidate_payload)
    baseline_summary, baseline_rows = validated_rows(baseline_payload)
    if effective_language(candidate_summary) != effective_language(baseline_summary):
        raise ValueError("Candidate and baseline language differ")
    for key in ("dataset", "dataset_config", "dataset_split", "dataset_revision", "seed", "normalization"):
        if candidate_summary.get(key) != baseline_summary.get(key):
            raise ValueError(f"Candidate and baseline {key} differ")
    if [r["dataset_index"] for r in candidate_rows] != [r["dataset_index"] for r in baseline_rows]:
        raise ValueError("Candidate and baseline must contain exactly the same indices in the same order")
    wins = ties = losses = 0
    pairs: list[tuple[int, int, int]] = []
    # Keep historical bootstrap ordering to reproduce the archived CI exactly.
    baseline_by_index = {row["dataset_index"]: row for row in baseline_rows}
    for candidate in sorted(candidate_rows, key=lambda row: row["dataset_index"]):
        index = candidate["dataset_index"]
        baseline = baseline_by_index[index]
        if candidate["reference"] != baseline["reference"]:
            raise ValueError(f"Reference mismatch at dataset index {index}")
        if not math.isclose(candidate["duration_seconds"], baseline["duration_seconds"], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Audio duration mismatch at dataset index {index}")
        reference = normalize_thai(candidate["reference"])
        if not reference:
            raise ValueError(f"Reference normalizes to empty at dataset index {index}")
        candidate_edits = edit_distance(reference, normalize_thai(candidate["hypothesis"]))
        baseline_edits = edit_distance(reference, normalize_thai(baseline["hypothesis"]))
        wins += candidate_edits < baseline_edits
        ties += candidate_edits == baseline_edits
        losses += candidate_edits > baseline_edits
        pairs.append((len(reference), candidate_edits, baseline_edits))
    candidate_cer, baseline_cer = candidate_summary["normalized_cer"], baseline_summary["normalized_cer"]
    delta = baseline_cer - candidate_cer
    rng = random.Random(seed)
    bootstrap_deltas = []
    for _ in range(bootstrap_iterations):
        sampled = rng.choices(pairs, k=len(pairs))
        bootstrap_deltas.append(sum(b - c for n, c, b in sampled) / sum(n for n, c, b in sampled))
    return {
        "candidate": candidate_summary["model"], "baseline": baseline_summary["model"],
        "paired_samples": len(pairs),
        "candidate_raw_cer": candidate_summary["raw_cer"], "baseline_raw_cer": baseline_summary["raw_cer"],
        "candidate_normalized_cer": candidate_cer, "baseline_normalized_cer": baseline_cer,
        "normalized_cer_absolute_reduction": delta,
        "normalized_cer_relative_reduction": delta / baseline_cer if baseline_cer else None,
        "normalized_cer_reduction_bootstrap_95_ci": [percentile(bootstrap_deltas, 0.025), percentile(bootstrap_deltas, 0.975)],
        "candidate_wins": wins, "ties": ties, "candidate_losses": losses,
        "candidate_real_time_factor": candidate_summary["real_time_factor"],
        "baseline_real_time_factor": baseline_summary["real_time_factor"],
        "candidate_speed_change": candidate_summary["audio_seconds_per_wall_second"] / baseline_summary["audio_seconds_per_wall_second"] - 1,
        "bootstrap_iterations": bootstrap_iterations, "bootstrap_seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace an existing comparison output")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"Output exists: {args.output}; choose a new path or --overwrite")
    try:
        output = compare_payloads(json.loads(args.candidate.read_text(encoding="utf-8")),
                                  json.loads(args.baseline.read_text(encoding="utf-8")),
                                  bootstrap_iterations=args.bootstrap_iterations, seed=args.seed)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise SystemExit(str(error)) from error
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
