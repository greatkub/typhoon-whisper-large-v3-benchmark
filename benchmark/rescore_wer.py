#!/usr/bin/env python3
"""Recompute WER from saved text without inference or modifying raw results."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from scoring import NORMALIZATION, percentile, positive_number
from word_scoring import WordTokenizer, aggregate_word_counts, align_words, make_tokenizer, profile_sha256

ROOT = Path(__file__).resolve().parents[1]
OPENTHAI_MODEL_ID = "iapp/OpenThai2.1-ASR-Offline-20261212"
MODEL_SLUGS = {
    "typhoon-ai/typhoon-whisper-large-v3": "typhoon-whisper-large-v3",
    "openai/whisper-large-v3": "openai-whisper-large-v3",
    OPENTHAI_MODEL_ID: "openthai-2.1-asr-offline",
}
DEFAULT_INPUTS = [ROOT / "data/results" / dataset / f"{model}.json"
                  for dataset, models in (
                      ("fleurs-th", ("typhoon-whisper-large-v3", "openai-whisper-large-v3")),
                      ("tvspeech", ("typhoon-whisper-large-v3",)),
                      ("lotusdis-1000", ("typhoon-whisper-large-v3", "openai-whisper-large-v3")),
                  ) for model in models]


def effective_language(summary: dict[str, Any]) -> str:
    dataset, config = summary.get("dataset"), summary.get("dataset_config")
    if dataset == "google/fleurs" and config in {"th_th", "en_us"}:
        language = "th" if config == "th_th" else "en"
    elif dataset in {"typhoon-ai/TVSpeech", "nectec/LOTUSDIS"}:
        language = "th"
    else:
        raise ValueError(f"No declared WER language profile for dataset/config {dataset!r}/{config!r}")
    if summary.get("language") is not None and summary["language"] != language:
        raise ValueError("Explicit source language conflicts with its dataset/config")
    return language


def validate_source(payload: dict[str, Any], language: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Same complete-run safeguards as compare.py, without recomputing CER."""
    if not isinstance(payload, dict):
        raise ValueError("Source must be a JSON object")
    summary, rows = payload.get("summary"), payload.get("samples")
    if not isinstance(summary, dict) or not isinstance(rows, list) or not rows:
        raise ValueError("Source needs a summary and nonempty samples list")
    if not isinstance(summary.get("model"), str) or not summary["model"]:
        raise ValueError("Source model is missing")
    if type(summary.get("seed")) is not int or not summary.get("dataset_split"):
        raise ValueError("Source needs integer seed and dataset_split")
    if summary.get("normalization") != NORMALIZATION:
        raise ValueError("Source does not identify the archived CER scorer")
    if effective_language(summary) != language:
        raise ValueError(f"Cannot score this dataset with the {language} profile")
    for key, expected in (("requested_samples", len(rows)), ("successful_samples", len(rows)), ("failed_samples", 0)):
        if type(summary.get(key)) is not int or summary[key] != expected:
            raise ValueError(f"Source {key} does not match a complete successful run")
    indices = []
    for row in rows:
        if not isinstance(row, dict) or "error" in row:
            raise ValueError("Failed/malformed source samples are rejected, never dropped")
        if type(row.get("dataset_index")) is not int or row["dataset_index"] < 0:
            raise ValueError("Each sample needs a nonnegative integer dataset_index")
        indices.append(row["dataset_index"])
        if any(not isinstance(row.get(key), str) for key in ("reference", "hypothesis")):
            raise ValueError("Each sample needs reference and hypothesis text")
        positive_number(row.get("duration_seconds"), "duration_seconds")
        positive_number(row.get("latency_seconds"), "latency_seconds")
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate dataset indices are rejected")
    return summary, rows


def score_payload(payload: dict[str, Any], tokenizer: WordTokenizer,
                  *, source_path: str = "", source_sha256: str = "") -> dict[str, Any]:
    summary, rows = validate_source(payload, tokenizer.language)
    scored = []
    for row in rows:
        reference = tokenizer.tokenize(row["reference"])
        hypothesis = tokenizer.tokenize(row["hypothesis"])
        item = {key: row[key] for key in ("dataset_index", "duration_seconds", "mic", "speaker_id") if key in row}
        item.update(reference_sha256=hashlib.sha256(row["reference"].encode("utf-8")).hexdigest(),
                    reference_tokens=reference, hypothesis_tokens=hypothesis, **align_words(reference, hypothesis))
        scored.append(item)
    output: dict[str, Any] = {
        "schema_version": 1, "artifact_type": "word-error-rescore",
        "source_path": source_path, "source_sha256": source_sha256,
        "scoring_profile": tokenizer.metadata, "scoring_profile_sha256": profile_sha256(tokenizer),
        "summary": {key: summary[key] for key in ("dataset", "dataset_config", "dataset_split", "dataset_revision", "model", "seed") if key in summary},
        "samples": scored,
    }
    output["summary"].update(language=tokenizer.language, **aggregate_word_counts(scored))
    if summary["dataset"] == "nectec/LOTUSDIS":
        groups: dict[str, dict[str, list[dict[str, Any]]]] = {
            "by_mic": defaultdict(list), "by_overlap": defaultdict(list),
            "by_mic_and_overlap": defaultdict(list),
        }
        for item in scored:
            if "mic" not in item or "speaker_id" not in item:
                raise ValueError("LOTUSDIS subgroup reporting requires mic and speaker_id for every sample")
            mic = str(item["mic"])
            overlap = "overlap" if "&" in str(item["speaker_id"]) else "single_speaker"
            groups["by_mic"][mic].append(item)
            groups["by_overlap"][overlap].append(item)
            groups["by_mic_and_overlap"][f"{mic}/{overlap}"].append(item)
        output.update({name: {key: aggregate_word_counts(items) for key, items in sorted(group.items())}
                       for name, group in groups.items()})
    return output


def compare_wer(candidate: dict[str, Any], baseline: dict[str, Any],
                *, bootstrap_iterations: int = 10_000, seed: int = 20260816) -> dict[str, Any]:
    if type(bootstrap_iterations) is not int or bootstrap_iterations < 1:
        raise ValueError("bootstrap_iterations must be a positive integer")
    for key in ("dataset", "dataset_config", "dataset_split", "dataset_revision", "seed", "language"):
        if candidate["summary"].get(key) != baseline["summary"].get(key):
            raise ValueError(f"Paired WER sources differ in {key}")
    if candidate["scoring_profile"] != baseline["scoring_profile"] or candidate["scoring_profile_sha256"] != baseline["scoring_profile_sha256"]:
        raise ValueError("Paired WER requires exactly the same tokenizer/normalizer profile")
    candidate_rows, baseline_rows = candidate["samples"], baseline["samples"]
    indices = [row["dataset_index"] for row in candidate_rows]
    if indices != [row["dataset_index"] for row in baseline_rows] or len(set(indices)) != len(indices):
        raise ValueError("Paired WER requires exactly the same unique indices and ordering")
    if not indices:
        raise ValueError("Paired WER requires nonempty samples")
    paired = []
    wins = ties = losses = 0
    for left, right in zip(candidate_rows, baseline_rows):
        if left["reference_sha256"] != right["reference_sha256"] or left["reference_tokens"] != right["reference_tokens"]:
            raise ValueError(f"Reference mismatch at dataset index {left['dataset_index']}")
        if not math.isclose(left["duration_seconds"], right["duration_seconds"], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("Paired audio durations differ")
        for key in ("mic", "speaker_id"):
            if left.get(key) != right.get(key):
                raise ValueError(f"Paired subgroup metadata differ: {key}")
        for row in (left, right):
            expected = align_words(row["reference_tokens"], row["hypothesis_tokens"])
            if any(row.get(key) != value for key, value in expected.items()):
                raise ValueError("Derived word counts do not match token alignment")
        n = left["reference_words"]
        paired.append((left["dataset_index"], n, left["errors"], right["errors"]))
        wins += left["errors"] < right["errors"]
        ties += left["errors"] == right["errors"]
        losses += left["errors"] > right["errors"]
    left_total, right_total = aggregate_word_counts(candidate_rows), aggregate_word_counts(baseline_rows)
    left_wer, right_wer = left_total["wer"], right_total["wer"]
    delta = right_wer - left_wer if left_wer is not None and right_wer is not None else None
    paired.sort()
    rng = random.Random(seed)
    deltas = []
    undefined = 0
    for _ in range(bootstrap_iterations):
        draw = rng.choices(paired, k=len(paired))
        denominator = sum(n for _, n, _, _ in draw)
        if denominator:
            deltas.append(sum(b - c for _, n, c, b in draw) / denominator)
        else:
            undefined += 1
    # Do not silently drop undefined bootstrap draws or empty-reference clips.
    ci = [percentile(deltas, 0.025), percentile(deltas, 0.975)] if not undefined else None
    return {
        "schema_version": 1, "artifact_type": "paired-word-error-comparison",
        "dataset": candidate["summary"]["dataset"], "dataset_config": candidate["summary"].get("dataset_config"),
        "dataset_split": candidate["summary"]["dataset_split"], "language": candidate["summary"]["language"],
        "candidate": candidate["summary"]["model"], "baseline": baseline["summary"]["model"],
        "candidate_source_sha256": candidate["source_sha256"], "baseline_source_sha256": baseline["source_sha256"],
        "paired_samples": len(paired), "reference_words": left_total["reference_words"],
        "candidate_wer": left_wer, "baseline_wer": right_wer,
        "wer_absolute_reduction": delta,
        "wer_relative_reduction": delta / right_wer if delta is not None and right_wer else None,
        "wer_reduction_bootstrap_95_ci": ci,
        "candidate_wins": wins, "ties": ties, "candidate_losses": losses,
        "bootstrap_iterations": bootstrap_iterations, "bootstrap_seed": seed,
        "bootstrap_unit": "paired utterance; not speaker/session-cluster bootstrap",
        "bootstrap_undefined_draws": undefined,
        "bootstrap_empty_reference_policy": "If any resample has zero reference words, the CI is null; no clips/draws are silently excluded",
        "scoring_profile": candidate["scoring_profile"], "scoring_profile_sha256": candidate["scoring_profile_sha256"],
    }


def artifact_name(summary: dict[str, Any]) -> str:
    dataset = summary["dataset"]
    if dataset == "google/fleurs":
        dataset_key = "fleurs-th" if summary["dataset_config"] == "th_th" else "fleurs-en"
    elif dataset == "typhoon-ai/TVSpeech":
        dataset_key = "tvspeech"
    elif dataset == "nectec/LOTUSDIS":
        dataset_key = "lotusdis-1000"
    else:
        raise ValueError("Unsupported dataset")
    model = MODEL_SLUGS.get(summary["model"])
    if model is None:
        raise ValueError("Exporter requires a registered Typhoon, OpenAI Whisper, or OpenThai model ID")
    return f"{dataset_key}-{model}.json"


def generate_artifacts(inputs: list[Path], tokenizer: WordTokenizer,
                       *, bootstrap_iterations: int = 10_000, seed: int = 20260816) -> dict[str, Any]:
    outputs: dict[str, Any] = {}
    groups: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    result_index = []
    for path in inputs:
        content = path.read_bytes()
        try:
            source_path = str(path.resolve().relative_to(ROOT))
        except ValueError:
            source_path = str(path.resolve())
        result = score_payload(json.loads(content), tokenizer, source_path=source_path,
                               source_sha256=hashlib.sha256(content).hexdigest())
        summary = result["summary"]
        name = artifact_name(summary)
        if name in outputs:
            raise ValueError(f"Duplicate source for output {name}")
        outputs[name] = result
        key = tuple(summary.get(k) for k in ("dataset", "dataset_config", "dataset_split"))
        groups[key][summary["model"]] = result
        result_index.append({"file": name, "source_path": source_path, "source_sha256": result["source_sha256"], **summary})
    comparison_index = []
    for models in groups.values():
        plans = [
            ("typhoon-ai/typhoon-whisper-large-v3", "openai/whisper-large-v3", "comparison"),
            (OPENTHAI_MODEL_ID, "typhoon-ai/typhoon-whisper-large-v3", "openthai-vs-typhoon-wer"),
            (OPENTHAI_MODEL_ID, "openai/whisper-large-v3", "openthai-vs-openai-wer"),
        ]
        for candidate_id, baseline_id, suffix in plans:
            candidate, baseline = models.get(candidate_id), models.get(baseline_id)
            if candidate is None or baseline is None:
                continue
            comparison = compare_wer(candidate, baseline, bootstrap_iterations=bootstrap_iterations, seed=seed)
            prefix = artifact_name(candidate["summary"]).removesuffix(f"-{MODEL_SLUGS[candidate_id]}.json")
            name = f"{prefix}-{suffix}.json"
            outputs[name] = comparison
            entry = {"file": name, **{k: comparison[k] for k in (
                "dataset", "dataset_config", "language", "paired_samples", "reference_words", "candidate_wer", "baseline_wer",
                "wer_absolute_reduction", "wer_relative_reduction", "wer_reduction_bootstrap_95_ci")}}
            if candidate_id == OPENTHAI_MODEL_ID:
                entry.update(metric="wer", candidate=candidate_id, baseline=baseline_id)
            comparison_index.append(entry)
    outputs["summary.json"] = {
        "schema_version": 1, "artifact_type": "word-error-rescore-index",
        "scoring_profile": tokenizer.metadata, "scoring_profile_sha256": profile_sha256(tokenizer),
        "results": result_index, "comparisons": comparison_index,
        "note": "Derived from saved text. No new inference, CER-to-WER conversion, or invented baseline.",
    }
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", help="Default: all five archived Thai result files")
    parser.add_argument("--language", choices=("th", "en"), default="th")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/derived/wer-thai")
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check", action="store_true", help="Recompute existing outputs and write nothing")
    args = parser.parse_args()
    inputs = args.input or DEFAULT_INPUTS
    if not args.input and args.language != "th":
        parser.error("English scoring requires --input English result files")
    forbidden = [ROOT / "data/results", ROOT / "data/manifests"]
    if any(args.output_dir.resolve().is_relative_to(path.resolve()) for path in forbidden):
        parser.error("Write derived WER outside raw data/results and data/manifests")
    try:
        tokenizer = make_tokenizer(args.language)
        outputs = generate_artifacts(inputs, tokenizer, bootstrap_iterations=args.bootstrap_iterations, seed=args.seed)
        encoded = {name: json.dumps(value, ensure_ascii=False, indent=2) + "\n" for name, value in outputs.items()}
        targets = [args.output_dir / name for name in encoded]
        if any(target.resolve() in {source.resolve() for source in inputs} for target in targets):
            raise ValueError("A derived output cannot replace a source input")
        if args.check:
            for name, text in encoded.items():
                if (args.output_dir / name).read_text(encoding="utf-8") != text:
                    raise ValueError(f"Derived WER output differs: {name}")
            print(f"Verified {len(encoded)} derived WER artifacts against source text")
        else:
            if not args.overwrite and any(target.exists() for target in targets):
                raise ValueError("Derived output exists; use a new directory, --check, or --overwrite")
            args.output_dir.mkdir(parents=True, exist_ok=True)
            for name, text in encoded.items():
                (args.output_dir / name).write_text(text, encoding="utf-8")
            print(f"Wrote {len(encoded)} derived WER artifacts to {args.output_dir}")
        for comparison in outputs["summary.json"]["comparisons"]:
            print(json.dumps(comparison, ensure_ascii=False))
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
