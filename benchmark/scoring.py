"""Original corpus CER and request-timing metrics; standard library only."""

from __future__ import annotations

import math
import statistics
import unicodedata
from typing import Any

NORMALIZATION = "NFKC, lowercase; normalized CER also removes spaces and punctuation"


def normalize_raw(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def normalize_thai(text: str) -> str:
    return "".join(char for char in normalize_raw(text)
                   if unicodedata.category(char)[0] in {"L", "M", "N"})


def edit_distance(reference: str, hypothesis: str) -> int:
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for row, ref_char in enumerate(reference, start=1):
        current = [row]
        for column, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (ref_char != hyp_char)))
        previous = current
    return previous[-1]


def percentile(values: list[float], fraction: float) -> float:
    if not values or not 0 <= fraction <= 1:
        raise ValueError("Percentile needs values and a fraction from 0 to 1")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def positive_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be a finite positive number")
    return number


def score_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Score all supplied rows; never silently discard failures."""
    if not rows:
        raise ValueError("At least one successful sample is required")
    raw_edits = raw_chars = normalized_edits = normalized_chars = 0
    latencies: list[float] = []
    total_audio = 0.0
    for row in rows:
        if "error" in row:
            raise ValueError("Failed samples must be resolved before scoring/comparing")
        for key in ("reference", "hypothesis"):
            if not isinstance(row.get(key), str):
                raise ValueError(f"Each sample needs a string {key}")
        raw_reference, raw_hypothesis = normalize_raw(row["reference"]), normalize_raw(row["hypothesis"])
        reference, hypothesis = normalize_thai(row["reference"]), normalize_thai(row["hypothesis"])
        raw_edits += edit_distance(raw_reference, raw_hypothesis)
        raw_chars += len(raw_reference)
        normalized_edits += edit_distance(reference, hypothesis)
        normalized_chars += len(reference)
        latencies.append(positive_number(row.get("latency_seconds"), "latency_seconds"))
        total_audio += positive_number(row.get("duration_seconds"), "duration_seconds")
    if not raw_chars or not normalized_chars:
        raise ValueError("References must contain characters after normalization")
    total_latency = sum(latencies)
    return {
        "total_audio_seconds": total_audio, "total_request_seconds": total_latency,
        "raw_cer": raw_edits / raw_chars,
        "normalized_cer": normalized_edits / normalized_chars,
        "latency_p50_seconds": statistics.median(latencies),
        "latency_p95_seconds": percentile(latencies, 0.95),
        "real_time_factor": total_latency / total_audio,
        "audio_seconds_per_wall_second": total_audio / total_latency,
    }
