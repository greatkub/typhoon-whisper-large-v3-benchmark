"""Word error scoring from text, with an explicit reproducible tokenizer.

Thai uses fixed PyThaiNLP newmm; English uses normalized whitespace. Neither
profile equates digits with spoken numbers, expands abbreviations, or
transliterates names. A CER scalar cannot be converted into WER.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Sequence

PYTHAINLP_VERSION = "5.3.5"
NORMALIZATION_PROFILE = "nfkc-lower-punctuation-symbols-to-space-v1"


def normalize_word_text(text: str) -> str:
    """Punctuation/symbols become spaces, preserving word boundaries."""
    if not isinstance(text, str):
        raise ValueError("WER text must be a string")
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join("".join(char if unicodedata.category(char)[0] in {"L", "M", "N"}
                            else " " for char in text).split())


@dataclass(frozen=True)
class WordTokenizer:
    language: str
    metadata: dict[str, Any]
    segmenter: Callable[[str], Sequence[str]] | None = None

    def tokenize(self, text: str) -> list[str]:
        chunks = normalize_word_text(text).split()
        if self.language == "en":
            return chunks
        if self.language != "th" or self.segmenter is None:
            raise ValueError("A Thai segmenter or English whitespace profile is required")
        tokens: list[str] = []
        for chunk in chunks:
            segmented = list(self.segmenter(chunk))
            if any(not isinstance(t, str) or not t or any(c.isspace() for c in t) for t in segmented):
                raise ValueError("Tokenizer returned an invalid word")
            if "".join(segmented) != chunk:
                raise ValueError("Tokenizer changed or dropped characters")
            tokens.extend(segmented)
        return tokens


def make_tokenizer(language: str) -> WordTokenizer:
    metadata: dict[str, Any] = {
        "profile_id": f"wer-{language}-v1", "language": language,
        "normalization_profile": NORMALIZATION_PROFILE,
        "unicode_version": unicodedata.unidata_version,
        "normalization": "NFKC, lowercase; retain L/M/N characters, replace everything else with spaces, collapse whitespace",
        "number_policy": "Digits and spoken numbers remain different; punctuation inside numerals creates a boundary",
        "alignment": "unit-cost word Levenshtein; backtrace tie priority match, substitution, deletion, insertion",
        "aggregation": "corpus sum(S+D+I) / sum(reference words)",
        "empty_reference_policy": "Per-clip WER null if reference_words=0; insertions still enter corpus totals; corpus WER null if total reference_words=0",
        "failure_policy": "Reject failed/incomplete input runs; never silently remove a sample",
    }
    if language == "en":
        metadata.update(engine="normalized-whitespace", engine_version="1", dictionary_sha256=None,
                        dictionary_word_count=None, word_boundaries="Normalized whitespace")
        return WordTokenizer(language, metadata)
    if language != "th":
        raise ValueError("Supported WER languages are th and en")
    try:
        version = importlib.metadata.version("pythainlp")
    except importlib.metadata.PackageNotFoundError as error:
        raise ValueError("Thai WER requires `python -m pip install -r requirements-wer.txt`") from error
    if version != PYTHAINLP_VERSION:
        raise ValueError(f"Thai profile requires pythainlp=={PYTHAINLP_VERSION}; installed {version}")
    # The packaged dictionary is sufficient; disable downloads and user-data
    # directory writes before importing the library.
    os.environ["PYTHAINLP_OFFLINE"] = "1"
    os.environ["PYTHAINLP_READ_ONLY"] = "1"
    from pythainlp.corpus import thai_words
    from pythainlp.tokenize import word_tokenize
    from pythainlp.util import Trie

    words = sorted(thai_words())
    dictionary_bytes = ("\n".join(words) + "\n").encode("utf-8")
    dictionary = Trie(words)
    metadata.update(engine="pythainlp.newmm", engine_version=version,
                    dictionary_source="Pinned pythainlp.corpus.thai_words; explicit custom Trie",
                    dictionary_sha256=hashlib.sha256(dictionary_bytes).hexdigest(),
                    dictionary_hash_encoding="Sorted Unicode words joined by LF, final LF, UTF-8",
                    dictionary_word_count=len(words), keep_whitespace=False, join_broken_num=True,
                    pythainlp_offline=True, pythainlp_read_only=True,
                    word_boundaries="Preserve normalized whitespace; newmm segments each non-whitespace chunk independently")
    return WordTokenizer(language, metadata, lambda chunk: word_tokenize(
        chunk, engine="newmm", custom_dict=dictionary, keep_whitespace=False, join_broken_num=True))


def profile_sha256(tokenizer: WordTokenizer) -> str:
    encoded = json.dumps(tokenizer.metadata, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def align_words(reference: Sequence[str], hypothesis: Sequence[str]) -> dict[str, Any]:
    """Exact S/D/I counts with deterministic minimum-edit backtrace."""
    if any(not isinstance(t, str) or not t for t in list(reference) + list(hypothesis)):
        raise ValueError("Alignment tokens must be nonempty strings")
    n, m = len(reference), len(hypothesis)
    distance = [list(range(m + 1))]
    for i, ref in enumerate(reference, start=1):
        row = [i]
        for j, hyp in enumerate(hypothesis, start=1):
            row.append(min(distance[i - 1][j - 1] + (ref != hyp),
                           distance[i - 1][j] + 1, row[j - 1] + 1))
        distance.append(row)
    i, j = n, m
    substitutions = deletions = insertions = hits = 0
    while i or j:
        if i and j and reference[i - 1] == hypothesis[j - 1] and distance[i][j] == distance[i - 1][j - 1]:
            hits += 1
            i -= 1
            j -= 1
        elif i and j and distance[i][j] == distance[i - 1][j - 1] + 1:
            substitutions += 1
            i -= 1
            j -= 1
        elif i and distance[i][j] == distance[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1
    errors = substitutions + deletions + insertions
    assert errors == distance[n][m]
    assert hits + substitutions + deletions == n
    assert hits + substitutions + insertions == m
    return {"reference_words": n, "hypothesis_words": m, "substitutions": substitutions,
            "deletions": deletions, "insertions": insertions, "hits": hits,
            "errors": errors, "wer": errors / n if n else None}


def aggregate_word_counts(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("At least one WER row is required")
    keys = ("reference_words", "hypothesis_words", "substitutions", "deletions", "insertions", "hits", "errors")
    totals = {key: sum(row[key] for row in rows) for key in keys}
    totals.update(samples=len(rows),
                  wer=totals["errors"] / totals["reference_words"] if totals["reference_words"] else None,
                  empty_reference_samples=sum(row["reference_words"] == 0 for row in rows))
    return totals
