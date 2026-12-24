#!/usr/bin/env python3
"""Benchmark an existing OpenAI-compatible transcription endpoint."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import time
import wave
from pathlib import Path
from typing import Any

from manifests import DATASETS, load_manifest, resolve_language, validate_references
from scoring import NORMALIZATION, edit_distance, normalize_raw, normalize_thai, percentile, score_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", choices=DATASETS, default="fleurs")
    parser.add_argument("--manifest", type=Path, help="Exact saved selection; recommended for comparable runs")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--samples", type=int, help="Defaults to manifest count, or 100 without a manifest")
    selection.add_argument("--all-samples", action="store_true", help="Use the complete test split; with a manifest, require that it covers the full split")
    parser.add_argument("--language", choices=("th", "en"), help="Defaults to the selected dataset's language; conflicting hints are rejected")
    parser.add_argument("--seed", type=int, help="Defaults to manifest seed, or 20260816")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--dataset-revision", help="Defaults to the manifest revision; cannot override it with a different value")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace an existing output")
    return parser.parse_args()


def audio_payload(item: dict[str, Any]) -> tuple[str, bytes]:
    audio = item["audio"]
    path, payload = audio.get("path"), audio.get("bytes")
    if payload is None:
        if not path:
            raise ValueError("Audio has neither bytes nor a path")
        payload = Path(path).read_bytes()
    return Path(path or "audio.wav").name, payload


def wav_duration_seconds(item: dict[str, Any]) -> float:
    _, payload = audio_payload(item)
    with wave.open(io.BytesIO(payload), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def transcribe(session: Any, api_base: str, model: str, item: dict[str, Any],
               timeout: float, *, language: str = "th") -> tuple[str, float]:
    filename, payload = audio_payload(item)
    start = time.perf_counter()
    response = session.post(
        f"{api_base.rstrip('/')}/audio/transcriptions",
        files={"file": (filename, payload, "application/octet-stream")},
        data={"model": model, "language": language, "response_format": "json", "temperature": "0"},
        timeout=timeout,
    )
    latency = time.perf_counter() - start
    response.raise_for_status()
    text = response.json()["text"]
    if not isinstance(text, str):
        raise ValueError("Transcription response text must be a string")
    return text, latency


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"Output exists: {args.output}; choose a new path or --overwrite")
    if args.warmup < 0 or not math.isfinite(args.timeout) or args.timeout <= 0 or (args.samples is not None and args.samples < 1):
        raise SystemExit("--warmup must be nonnegative; --timeout and --samples must be positive")
    try:
        language = resolve_language(args.dataset, args.language)
        manifest = load_manifest(args.manifest, args.dataset, samples=args.samples, seed=args.seed) if args.manifest else None
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    manifest_revision = manifest.get("dataset_revision") if manifest else None
    if args.dataset_revision and manifest_revision and args.dataset_revision != manifest_revision:
        raise SystemExit("--dataset-revision must match the manifest revision")
    revision = args.dataset_revision or manifest_revision
    # Download dependencies are imported only for inference, not offline scoring.
    import requests
    from datasets import Audio, load_dataset

    dataset_id, dataset_config, dataset_split = DATASETS[args.dataset]
    kwargs: dict[str, Any] = {"split": dataset_split}
    if revision:
        kwargs["revision"] = revision
    dataset = load_dataset(dataset_id, dataset_config, **kwargs).cast_column("audio", Audio(decode=False))
    is_fleurs = dataset_id == "google/fleurs"
    reference_key = "transcription" if is_fleurs else "sentence"
    if manifest:
        try:
            load_manifest(args.manifest, args.dataset, dataset_size=len(dataset))
            validate_references(dataset, manifest, reference_key)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if args.all_samples and len(manifest["indices"]) != len(dataset):
            raise SystemExit("--all-samples requires a manifest covering the complete test split")
        indices, seed = manifest["indices"], manifest["seed"]
    else:
        seed = args.seed if args.seed is not None else 20260816
        samples = len(dataset) if args.all_samples else args.samples if args.samples is not None else 100
        if samples > len(dataset):
            raise SystemExit(f"Requested {samples} rows but {dataset_id} has {len(dataset)}")
        indices = list(range(len(dataset)))
        random.Random(seed).shuffle(indices)
        indices = indices[:samples]
    session = requests.Session()
    if os.environ.get("OPENAI_API_KEY"):
        session.headers["Authorization"] = f"Bearer {os.environ['OPENAI_API_KEY']}"
    # These warm-up requests are excluded from the recorded request time.
    for index in indices[:args.warmup]:
        transcribe(session, args.api_base, args.model, dataset[index], args.timeout, language=language)
    rows: list[dict[str, Any]] = []
    for position, index in enumerate(indices, start=1):
        item = dataset[index]
        duration = (float(item["num_samples"]) / 16000 if is_fleurs
                    else float(item["duration"]) if args.dataset == "lotusdis"
                    else wav_duration_seconds(item))
        row: dict[str, Any] = {
            "position": position, "dataset_index": index, "duration_seconds": duration,
            "reference": item[reference_key],
        }
        if args.dataset == "lotusdis":
            row.update(speaker_id=item["speaker_id"], mic=item["mic"])
        try:
            hypothesis, latency = transcribe(session, args.api_base, args.model, item, args.timeout, language=language)
            row.update(hypothesis=hypothesis, latency_seconds=latency)
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
        rows.append(row)
        print(f"[{position}/{len(indices)}] index={index} error={'error' in row}", flush=True)
    successful = [row for row in rows if "error" not in row]
    summary: dict[str, Any] = {
        "dataset": dataset_id, "dataset_config": dataset_config, "dataset_split": dataset_split,
        "model": args.model, "seed": seed, "requested_samples": len(indices),
        "successful_samples": len(successful), "failed_samples": len(rows) - len(successful),
        "normalization": NORMALIZATION,
        "language": language,
    }
    if successful:
        summary.update(score_rows(successful))
    if revision:
        summary["dataset_revision"] = revision
    if args.dataset == "lotusdis":
        summary["evaluation"] = "Utterance-level ASR; speaker_id is retained for analysis, not supplied to the model."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "samples": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if len(successful) != len(rows):
        raise SystemExit("Some requests failed; partial output was saved, but paired comparison will reject it")


if __name__ == "__main__":
    main()
