#!/usr/bin/env python3
"""Prepare a pinned dataset selection and reference hashes before ASR inference."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
from manifests import DATASETS, load_manifest, resolve_language


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--dataset-revision", required=True, help="Explicit immutable 40-character Hugging Face commit SHA")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all-samples", action="store_true", help="Include the complete test split")
    selection.add_argument("--samples", type=int, help="Select a reproducible shuffled subset")
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.dataset_revision):
        parser.error("--dataset-revision must be an immutable 40-character commit SHA")
    if args.samples is not None and args.samples < 1:
        parser.error("--samples must be positive")
    if args.output.exists() and not args.overwrite:
        parser.error(f"Refusing to overwrite {args.output}; choose a new path or --overwrite")
    from datasets import Audio, load_dataset

    dataset_id, config, split = DATASETS[args.dataset]
    revision = args.dataset_revision.lower()
    dataset = load_dataset(dataset_id, config, split=split, revision=revision).cast_column("audio", Audio(decode=False))
    samples = len(dataset) if args.all_samples else args.samples
    if samples > len(dataset) or not samples:
        parser.error(f"Requested {samples} rows but {dataset_id}/{config}/{split} has {len(dataset)}")
    indices = list(range(len(dataset)))
    random.Random(args.seed).shuffle(indices)
    indices = indices[:samples]
    reference_key = "transcription" if dataset_id == "google/fleurs" else "sentence"
    hashes = []
    for index in indices:
        reference = dataset[index][reference_key]
        if not isinstance(reference, str):
            parser.error(f"Reference at index {index} is not text")
        hashes.append(hashlib.sha256(reference.encode("utf-8")).hexdigest())
    manifest = {
        "dataset": dataset_id, "dataset_config": config, "dataset_split": split,
        "language": resolve_language(args.dataset), "seed": args.seed,
        "sample_count": len(indices), "indices": indices,
        "dataset_revision": revision, "revision_source": "explicit_prepare_manifest_argument",
        "reference_sha256": hashes,
        "note": "Prepared from the explicitly pinned upstream revision before inference; reference hashes use original UTF-8 text.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    load_manifest(args.output, args.dataset, dataset_size=len(dataset))
    print(f"Prepared {len(indices)} {args.dataset} rows at {revision}: {args.output}")


if __name__ == "__main__":
    main()
