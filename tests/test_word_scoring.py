"""WER unit checks do not require optional PyThaiNLP."""
import copy
import importlib.metadata
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
from rescore_wer import compare_wer, score_payload, validate_source
from scoring import NORMALIZATION
from word_scoring import (PYTHAINLP_VERSION, WordTokenizer, aggregate_word_counts,
                          align_words, make_tokenizer, normalize_word_text)


def source(model="typhoon-ai/typhoon-whisper-large-v3", config="en_us"):
    return {"summary": {"dataset": "google/fleurs", "dataset_config": config, "dataset_split": "test",
                        "model": model, "seed": 20260816, "requested_samples": 2, "successful_samples": 2,
                        "failed_samples": 0, "normalization": NORMALIZATION},
            "samples": [{"dataset_index": 1, "reference": "one two three four", "hypothesis": "one two three four",
                         "duration_seconds": 2, "latency_seconds": 1},
                        {"dataset_index": 0, "reference": "five", "hypothesis": "six",
                         "duration_seconds": 1, "latency_seconds": 0.5}]}


class WordAlignmentTests(unittest.TestCase):
    def test_counts_and_corpus_weighting(self):
        counts = align_words(["a", "b", "c"], ["a", "x", "c", "d"])
        self.assertEqual((counts["substitutions"], counts["deletions"], counts["insertions"], counts["hits"]), (1, 0, 1, 2))
        aggregate = aggregate_word_counts([align_words(["a"] * 4, ["a"] * 4), align_words(["b"], ["c"])])
        self.assertEqual(aggregate["wer"], 0.2)

    def test_tie_policy_and_deletion(self):
        counts = align_words(["a", "b"], ["b", "a"])
        self.assertEqual((counts["substitutions"], counts["deletions"], counts["insertions"]), (2, 0, 0))
        self.assertEqual(align_words(["a", "b"], ["a"])["deletions"], 1)

    def test_empty_reference_insertions_are_counted(self):
        empty = align_words([], ["extra"])
        self.assertIsNone(empty["wer"])
        self.assertEqual(empty["insertions"], 1)
        self.assertIsNone(align_words([], [])["wer"])
        aggregate = aggregate_word_counts([empty, align_words(["a"] * 4, ["a"] * 4)])
        self.assertEqual(aggregate["wer"], 0.25)
        self.assertEqual(aggregate["empty_reference_samples"], 1)

    def test_wer_can_exceed_one(self):
        self.assertEqual(align_words(["a"], ["b", "c", "d"])["wer"], 3)


class TokenizerTests(unittest.TestCase):
    def test_normalization_keeps_boundaries_and_does_not_spell_numbers(self):
        self.assertEqual(normalize_word_text("ＦＯＯ-bar 12.5 don't + กี่"), "foo bar 12 5 don t กี่")
        tokenizer = make_tokenizer("en")
        self.assertEqual(tokenizer.tokenize("Hello—WORLD!"), ["hello", "world"])
        self.assertNotEqual(tokenizer.tokenize("12"), tokenizer.tokenize("twelve"))

    def test_mock_thai_segments_each_whitespace_chunk(self):
        calls = []
        def segment(text):
            calls.append(text)
            return list(text)
        tokenizer = WordTokenizer("th", {"profile_id": "mock-only", "language": "th"}, segment)
        self.assertEqual(tokenizer.tokenize("กข-ค ง"), ["ก", "ข", "ค", "ง"])
        self.assertEqual(calls, ["กข", "ค", "ง"])
        broken = WordTokenizer("th", {}, lambda text: ["wrong"])
        with self.assertRaises(ValueError):
            broken.tokenize("กข")


class RescoreTests(unittest.TestCase):
    def test_rescore_recomputes_words_not_cer_scalar(self):
        payload = source()
        payload["summary"]["normalized_cer"] = 0.999
        scored = score_payload(payload, make_tokenizer("en"))
        self.assertEqual(scored["summary"]["wer"], 0.2)
        self.assertEqual(scored["summary"]["reference_words"], 5)
        self.assertEqual(scored["summary"]["substitutions"], 1)

    def test_failure_subset_duplicate_and_language_conflict_rejected(self):
        mutations = [lambda d: d["samples"][0].update(error="timeout"),
                     lambda d: d["samples"].pop(),
                     lambda d: d["samples"][0].update(dataset_index=0),
                     lambda d: d["summary"].update(language="th")]
        for mutate in mutations:
            payload = source()
            mutate(payload)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                score_payload(payload, make_tokenizer("en"))
        with self.assertRaises(ValueError):
            validate_source(source(config="th_th"), "en")

    def test_paired_bootstrap_and_fairness(self):
        candidate, baseline = source(), source("openai/whisper-large-v3")
        candidate["samples"][1]["hypothesis"] = "five"
        left, right = score_payload(candidate, make_tokenizer("en")), score_payload(baseline, make_tokenizer("en"))
        comparison = compare_wer(left, right, bootstrap_iterations=100)
        self.assertEqual(comparison, compare_wer(left, right, bootstrap_iterations=100))
        self.assertEqual(comparison["wer_absolute_reduction"], 0.2)
        self.assertEqual((comparison["candidate_wins"], comparison["ties"], comparison["candidate_losses"]), (1, 1, 0))
        for mutate in (lambda d: d["samples"].reverse(),
                       lambda d: d["samples"][0].update(reference_sha256="changed"),
                       lambda d: d["summary"].update(seed=2),
                       lambda d: d["scoring_profile"].update(engine_version="other")):
            changed = copy.deepcopy(right)
            mutate(changed)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                compare_wer(left, changed, bootstrap_iterations=1)

    def test_empty_reference_bootstrap_is_explicit(self):
        payload = source()
        payload["samples"][0].update(reference="", hypothesis="insertion")
        scored = score_payload(payload, make_tokenizer("en"))
        comparison = compare_wer(scored, scored, bootstrap_iterations=100)
        self.assertGreater(comparison["bootstrap_undefined_draws"], 0)
        self.assertIsNone(comparison["wer_reduction_bootstrap_95_ci"])

    def test_lotusdis_groups_include_all_rows(self):
        payload = source()
        payload["summary"].update(dataset="nectec/LOTUSDIS", dataset_config=None)
        for index, row in enumerate(payload["samples"]):
            row.update(mic="lav123", speaker_id="a&b" if index else "a")
        tokenizer = WordTokenizer("th", {"profile_id": "mock-only", "language": "th"}, list)
        scored = score_payload(payload, tokenizer)
        self.assertEqual(scored["by_mic"]["lav123"]["samples"], 2)
        self.assertEqual(scored["by_overlap"]["overlap"]["samples"], 1)


class ActualThaiTokenizerTests(unittest.TestCase):
    def test_pinned_dictionary_and_actual_newmm_boundaries(self):
        try:
            version = importlib.metadata.version("pythainlp")
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("Optional PyThaiNLP is not installed")
        if version != PYTHAINLP_VERSION:
            self.skipTest("Optional PyThaiNLP does not match the pinned profile")
        tokenizer = make_tokenizer("th")
        self.assertEqual(tokenizer.metadata["dictionary_word_count"], 62101)
        self.assertEqual(tokenizer.metadata["dictionary_sha256"], "8352c25d3434dee36924c9eeddad948b102635aabe55c9295112a52d73cae339")
        self.assertEqual(tokenizer.tokenize("สวัสดีประเทศไทย 12.5 hello-world"),
                         ["สวัสดี", "ประเทศ", "ไทย", "12", "5", "hello", "world"])


if __name__ == "__main__":
    unittest.main()
