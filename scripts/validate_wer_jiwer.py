#!/usr/bin/env python3
"""Independently validate declared word-token edit distances with JiWER."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = {"jiwer": "4.0.0", "rapidfuzz": "4.0.1"}
THAI_FILES = {
    "fleurs-th-typhoon-whisper-large-v3.json": 1021,
    "fleurs-th-openai-whisper-large-v3.json": 1021,
    "tvspeech-typhoon-whisper-large-v3.json": 570,
    "lotusdis-1000-typhoon-whisper-large-v3.json": 1000,
    "lotusdis-1000-openai-whisper-large-v3.json": 1000,
}
ENGLISH_FILES = {
    "fleurs-en-typhoon-whisper-large-v3.json": 100,
    "fleurs-en-openai-whisper-large-v3.json": 100,
}
OPENTHAI_THAI_FILES = {
    'fleurs-th-openthai-2.1-asr-offline.json': 1021,
    'tvspeech-openthai-2.1-asr-offline.json': 570,
    'lotusdis-1000-openthai-2.1-asr-offline.json': 1000,
}
OPENTHAI_ENGLISH_FILES = {'fleurs-en-openthai-2.1-asr-offline.json': 100}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def joined_tokens(value: Any, label: str) -> str:
    require(isinstance(value, list), f"{label}: tokens must be a list")
    require(all(isinstance(token, str) and token and not any(c.isspace() for c in token)
                for token in value), f"{label}: words must be nonempty strings without whitespace")
    return " ".join(value)


def validate_file(path: Path, language: str, count: int, process_words: Any) -> dict[str, Any]:
    content = path.read_bytes()
    payload = json.loads(content)
    require(payload.get("artifact_type") == "word-error-rescore", f"{path.name}: wrong artifact type")
    summary, rows = payload["summary"], payload["samples"]
    if path.name.endswith('-openthai-2.1-asr-offline.json'):
        require(summary['model'] == 'iapp/OpenThai2.1-ASR-Offline-20261212', f'{path.name}: wrong OpenThai model ID')
    require(summary["language"] == language and payload["scoring_profile"]["language"] == language,
            f"{path.name}: language/profile mismatch")
    require(len(rows) == count == summary["samples"], f"{path.name}: expected {count} complete samples")
    refs, hyps = [], []
    errors = reference_words = hypothesis_words = 0
    for row in rows:
        index = row["dataset_index"]
        ref = joined_tokens(row["reference_tokens"], f"{path.name}[{index}] reference")
        hyp = joined_tokens(row["hypothesis_tokens"], f"{path.name}[{index}] hypothesis")
        independent = process_words(ref, hyp)
        distance = independent.substitutions + independent.deletions + independent.insertions
        require(type(row["errors"]) is int and row["errors"] >= 0, f"{path.name}[{index}]: invalid errors")
        require(distance == row["errors"], f"{path.name}[{index}]: JiWER edit distance differs")
        require(row["reference_words"] == len(row["reference_tokens"]), f"{path.name}[{index}]: reference word count differs")
        require(row["hypothesis_words"] == len(row["hypothesis_tokens"]), f"{path.name}[{index}]: hypothesis word count differs")
        refs.append(ref)
        hyps.append(hyp)
        errors += distance
        reference_words += len(row["reference_tokens"])
        hypothesis_words += len(row["hypothesis_tokens"])
    require(reference_words > 0, f"{path.name}: corpus WER is undefined with zero reference words")
    corpus = process_words(refs, hyps)
    corpus_errors = corpus.substitutions + corpus.deletions + corpus.insertions
    corpus_reference_words = corpus.hits + corpus.substitutions + corpus.deletions
    require(corpus_errors == errors == summary["errors"], f"{path.name}: corpus errors differ")
    require(corpus_reference_words == reference_words == summary["reference_words"], f"{path.name}: corpus reference words differ")
    require(hypothesis_words == summary["hypothesis_words"], f"{path.name}: corpus hypothesis words differ")
    require(math.isclose(corpus.wer, errors / reference_words, rel_tol=1e-12, abs_tol=1e-12), f"{path.name}: independent WER formula differs")
    require(math.isclose(corpus.wer, summary["wer"], rel_tol=1e-12, abs_tol=1e-12), f"{path.name}: recorded WER differs")
    return {
        "file": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(content).hexdigest(),
        "model": summary["model"], "language": language, "samples": len(rows),
        "reference_words": reference_words, "hypothesis_words": hypothesis_words,
        "errors": errors, "wer": corpus.wer,
        "scoring_profile_sha256": payload["scoring_profile_sha256"],
        "row_distance_checks": len(rows), "corpus_distance_check": "passed",
    }


def generate_report(*, require_english: bool = False, require_openthai: bool = False) -> dict[str, Any]:
    for package, expected in VERSIONS.items():
        actual = importlib.metadata.version(package)
        require(actual == expected, f"Independent validation requires {package}=={expected}; installed {actual}")
    import jiwer

    thai = ROOT / "data/derived/wer-thai"
    english = ROOT / "data/derived/wer-english"
    thai_found = {path.name for path in thai.glob("*-whisper-large-v3.json")}
    require(thai_found == set(THAI_FILES), "Independent validation requires all five declared Thai WER artifacts")
    english_found = {path.name for path in english.glob("*-whisper-large-v3.json")}
    if require_english or english_found:
        require(english_found == set(ENGLISH_FILES), "Independent validation requires both English WER artifacts")
    files = [validate_file(thai / name, "th", THAI_FILES[name], jiwer.process_words) for name in sorted(THAI_FILES)]
    if english_found:
        files.extend(validate_file(english / name, "en", ENGLISH_FILES[name], jiwer.process_words) for name in sorted(ENGLISH_FILES))
    openthai_thai = ROOT / 'data/derived/wer-openthai-thai'
    openthai_english = ROOT / 'data/derived/wer-openthai-english'
    openthai_thai_found = {path.name for path in openthai_thai.glob('*-openthai-2.1-asr-offline.json')}
    openthai_english_found = {path.name for path in openthai_english.glob('*-openthai-2.1-asr-offline.json')}
    if require_openthai or openthai_thai_found or openthai_english_found:
        require(openthai_thai_found == set(OPENTHAI_THAI_FILES), 'Independent validation requires all three OpenThai Thai selections')
        require(openthai_english_found == set(OPENTHAI_ENGLISH_FILES), 'Independent validation requires the OpenThai English selection')
        files.extend(validate_file(openthai_thai / name, 'th', OPENTHAI_THAI_FILES[name], jiwer.process_words)
                     for name in sorted(OPENTHAI_THAI_FILES))
        files.extend(validate_file(openthai_english / name, 'en', OPENTHAI_ENGLISH_FILES[name], jiwer.process_words)
                     for name in sorted(OPENTHAI_ENGLISH_FILES))
    report = {
        "schema_version": 1, "artifact_type": "independent-word-edit-distance-validation",
        "libraries": VERSIONS, "numeric_tolerance": {"relative": 1e-12, "absolute": 1e-12},
        "scope": "JiWER checks edit distances AFTER the declared tokenizer has produced reference/hypothesis words; this is not independent linguistic validation of Thai word boundaries.",
        "comparison_policy": "Compare total word edit distance (S+D+I), reference word counts, and corpus WER. Equally optimal alignments may have different S/D/I decompositions because tie-breaking differs.",
        "empty_reference_policy": "Per-row checks compare edit counts, not zero-reference WER conventions; every insertion contributes to corpus errors.",
        "corpus_policy": "JiWER processes a list of per-utterance strings; word alignment never crosses utterance boundaries.",
        "files": files, "validated_files": len(files),
        "validated_rows": sum(item["samples"] for item in files),
        "english_included": bool(english_found), "status": "passed",
    }
    if openthai_thai_found or openthai_english_found:
        report['openthai_included'] = True
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-english", action="store_true", help="Require both complete English WER rescores")
    parser.add_argument('--require-openthai', action='store_true', help='Require all four complete OpenThai WER selections')
    parser.add_argument("--check", action="store_true", help="Regenerate and compare the existing JSON without writing")
    parser.add_argument("--output", type=Path, default=ROOT / "data/derived/wer-validation.json")
    args = parser.parse_args()
    try:
        report = generate_report(require_english=args.require_english, require_openthai=args.require_openthai)
        if args.check:
            require(json.loads(args.output.read_text(encoding="utf-8")) == report,
                    "Independent WER validation artifact differs; regenerate it")
        else:
            source_paths = {(ROOT / item["file"]).resolve() for item in report["files"]}
            require(args.output.resolve() not in source_paths, "Validation output cannot replace a source WER artifact")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        action = "Verified" if args.check else "Saved"
        print(f"{action}: independent JiWER validation passed for {report['validated_files']} files / {report['validated_rows']} rows")
    except (ValueError, OSError, KeyError, TypeError, importlib.metadata.PackageNotFoundError) as error:
        raise SystemExit(f"Independent WER validation failed: {error}") from error


if __name__ == "__main__":
    main()
