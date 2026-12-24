"""Validate exact saved sample selections before dataset access."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

DATASETS = {
    "fleurs": ("google/fleurs", "th_th", "test"),
    "fleurs-en": ("google/fleurs", "en_us", "test"),
    "tvspeech": ("typhoon-ai/TVSpeech", None, "test"),
    "lotusdis": ("nectec/LOTUSDIS", None, "test"),
}
DATASET_LANGUAGES = {"fleurs": "th", "fleurs-en": "en", "tvspeech": "th", "lotusdis": "th"}


def resolve_language(dataset: str, requested: str | None = None) -> str:
    """Use the selection's language and reject a conflicting decoding hint."""
    expected = DATASET_LANGUAGES[dataset]
    if requested is not None and requested != expected:
        raise ValueError(f"Language {requested!r} does not match {dataset} ({expected!r})")
    return expected


def load_manifest(path: Path, dataset: str, *, samples: int | None = None,
                  seed: int | None = None, dataset_size: int | None = None) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object")
    expected = DATASETS[dataset]
    actual = tuple(manifest.get(k) for k in ("dataset", "dataset_config", "dataset_split"))
    if actual != expected:
        raise ValueError(f"Manifest dataset/config/split {actual!r} does not match {expected!r}")
    if "language" in manifest and manifest["language"] != DATASET_LANGUAGES[dataset]:
        raise ValueError("Manifest language does not match its dataset/configuration")
    indices = manifest.get("indices")
    if not isinstance(indices, list) or not indices:
        raise ValueError("Manifest indices must be a nonempty list")
    if any(type(i) is not int or i < 0 for i in indices):
        raise ValueError("Manifest indices must be nonnegative integers")
    if len(set(indices)) != len(indices):
        raise ValueError("Manifest indices must be unique")
    if type(manifest.get("sample_count")) is not int or manifest["sample_count"] != len(indices):
        raise ValueError("Manifest sample_count must match the number of indices")
    if type(manifest.get("seed")) is not int:
        raise ValueError("Manifest seed must be an integer")
    if samples is not None and samples != len(indices):
        raise ValueError("--samples must equal the manifest sample_count; do not truncate a saved selection")
    if seed is not None and seed != manifest["seed"]:
        raise ValueError("--seed must match the manifest seed")
    if dataset_size is not None and any(i >= dataset_size for i in indices):
        raise ValueError("A manifest index is out of range for the loaded dataset")
    if manifest.get("dataset_revision") is not None and not isinstance(manifest["dataset_revision"], str):
        raise ValueError("Manifest dataset_revision must be a string")
    hashes = manifest.get("reference_sha256")
    if hashes is not None:
        if not isinstance(hashes, list) or len(hashes) != len(indices):
            raise ValueError("reference_sha256 must align with indices")
        if any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes):
            raise ValueError("reference_sha256 entries must be lowercase SHA256 strings")
    return manifest


def validate_references(dataset: Any, manifest: dict[str, Any], reference_key: str) -> None:
    """Preflight every selected reference before sending even a warm-up request."""
    hashes = manifest.get("reference_sha256")
    if hashes is None:
        return
    for index, expected in zip(manifest["indices"], hashes):
        reference = dataset[index][reference_key]
        if not isinstance(reference, str):
            raise ValueError(f"Dataset reference is not text at index {index}")
        actual = hashlib.sha256(reference.encode("utf-8")).hexdigest()
        if actual != expected:
            raise ValueError(f"Reference checksum mismatch at dataset index {index}; stop before inference")
