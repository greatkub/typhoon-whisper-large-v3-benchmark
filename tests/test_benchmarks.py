"""Offline checks for metrics, exact selections, and paired comparison fairness."""

import hashlib
import io
import json
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare import compare_payloads, validated_rows
from manifests import load_manifest, validate_references
from scoring import NORMALIZATION, edit_distance, normalize_raw, normalize_thai, percentile, score_rows
from run import main as run_main
from prepare_manifest import main as prepare_manifest_main


def result(model="candidate"):
    rows = [
        {"dataset_index": 3, "reference": "abcd", "hypothesis": "abxd", "duration_seconds": 4.0, "latency_seconds": 1.0},
        {"dataset_index": 1, "reference": "xy", "hypothesis": "xy", "duration_seconds": 2.0, "latency_seconds": 0.5},
    ]
    return {
        "summary": {"dataset": "google/fleurs", "dataset_config": "th_th", "dataset_split": "test", "model": model,
                    "seed": 20260816, "requested_samples": 2, "successful_samples": 2, "failed_samples": 0,
                    "normalization": NORMALIZATION, **score_rows(rows)},
        "samples": rows,
    }


class ScoringTests(unittest.TestCase):
    def test_original_normalization_preserves_thai_marks(self):
        self.assertEqual(normalize_raw("  Ａ,\tไทย\n "), "a, ไทย")
        self.assertEqual(normalize_thai("  Ａ, ไทย! ๒.๕%"), "aไทย๒๕")
        self.assertEqual(normalize_thai("กี่"), "กี่")
        self.assertNotEqual(normalize_thai("12"), normalize_thai("สิบสอง"))

    def test_corpus_weighting_and_request_timing(self):
        rows = result()["samples"]
        metrics = score_rows(rows)
        self.assertAlmostEqual(metrics["normalized_cer"], 1 / 6)
        self.assertEqual(metrics["total_audio_seconds"], 6)
        self.assertEqual(metrics["total_request_seconds"], 1.5)
        self.assertEqual(metrics["real_time_factor"], 0.25)
        self.assertEqual(metrics["audio_seconds_per_wall_second"], 4)
        self.assertEqual(metrics["latency_p50_seconds"], 0.75)
        self.assertAlmostEqual(metrics["latency_p95_seconds"], 0.975)

    def test_edit_distance_and_unbounded_cer(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("", "abc"), 3)
        rows = [{"reference": "a", "hypothesis": "bbbb", "duration_seconds": 1, "latency_seconds": 1}]
        self.assertEqual(score_rows(rows)["normalized_cer"], 4)

    def test_bad_timing_or_failures_rejected(self):
        for value in (0, -1, float("nan"), float("inf"), True, "1"):
            rows = result()["samples"]
            rows[0]["latency_seconds"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                score_rows(rows)
        rows = result()["samples"]
        rows[0]["error"] = "timeout"
        with self.assertRaises(ValueError):
            score_rows(rows)


class ComparisonTests(unittest.TestCase):
    def test_recomputes_stale_summary_and_bootstrap_is_deterministic(self):
        candidate, baseline = result(), result("baseline")
        candidate["samples"][0]["hypothesis"] = "abcd"
        candidate["summary"]["normalized_cer"] = 0.99
        first = compare_payloads(candidate, baseline, bootstrap_iterations=100)
        self.assertEqual(first, compare_payloads(candidate, baseline, bootstrap_iterations=100))
        self.assertEqual(first["candidate_normalized_cer"], 0)
        self.assertAlmostEqual(first["normalized_cer_absolute_reduction"], 1 / 6)
        self.assertEqual((first["candidate_wins"], first["ties"], first["candidate_losses"]), (1, 1, 0))

    def test_rejects_different_dataset_metadata(self):
        for key, value in (("dataset", "other"), ("dataset_config", "en_us"), ("dataset_split", "train"),
                           ("seed", 7), ("dataset_revision", "new"), ("normalization", "different")):
            candidate = result()
            candidate["summary"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_payloads(candidate, result("baseline"), bootstrap_iterations=1)

    def test_language_metadata_respects_configuration_and_legacy_thai(self):
        candidate = result()
        candidate["summary"]["language"] = "th"
        compare_payloads(candidate, result("baseline"), bootstrap_iterations=1)
        for language in ("en", "unknown", None):
            candidate["summary"]["language"] = language
            with self.subTest(language=language), self.assertRaises(ValueError):
                compare_payloads(candidate, result("baseline"), bootstrap_iterations=1)
        english, baseline = result(), result("baseline")
        for payload in (english, baseline):
            payload["summary"].update(dataset_config="en_us", language="en")
        compare_payloads(english, baseline, bootstrap_iterations=1)
        baseline["summary"]["language"] = "th"
        with self.assertRaises(ValueError):
            compare_payloads(english, baseline, bootstrap_iterations=1)

    def test_rejects_subset_order_duplicates_reference_duration_and_failures(self):
        mutations = [
            lambda x: x["samples"].pop(),
            lambda x: x["samples"].reverse(),
            lambda x: x["samples"][0].update(dataset_index=1),
            lambda x: x["samples"][0].update(reference="different"),
            lambda x: x["samples"][0].update(duration_seconds=5),
            lambda x: x["samples"][0].update(error="timeout"),
            lambda x: x["summary"].update(failed_samples=1),
        ]
        for mutate in mutations:
            candidate = result()
            mutate(candidate)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                compare_payloads(candidate, result("baseline"), bootstrap_iterations=1)

    def test_zero_baseline_relative_reduction_is_undefined(self):
        candidate = result()
        candidate["samples"][0]["hypothesis"] = "abcd"
        comparison = compare_payloads(candidate, candidate, bootstrap_iterations=1)
        self.assertIsNone(comparison["normalized_cer_relative_reduction"])


class ManifestTests(unittest.TestCase):
    def manifest(self):
        return {"dataset": "google/fleurs", "dataset_config": "th_th", "dataset_split": "test", "seed": 20260816,
                "sample_count": 2, "indices": [3, 1], "dataset_revision": "revision",
                "reference_sha256": [hashlib.sha256(s.encode()).hexdigest() for s in ("first", "second")]}

    def load(self, data, dataset="fleurs", **kwargs):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return load_manifest(path, dataset, **kwargs)

    def test_valid_selection_preserves_order(self):
        self.assertEqual(self.load(self.manifest(), samples=2, seed=20260816, dataset_size=4)["indices"], [3, 1])

    def test_invalid_manifest_or_conflicting_options_rejected(self):
        mutations = [lambda d: d.update(dataset="other"), lambda d: d.update(indices=[1, 1]),
                     lambda d: d.update(indices=[True, 1]), lambda d: d.update(indices=[-1, 1]),
                     lambda d: d.update(sample_count=3), lambda d: d.update(reference_sha256=["bad"])]
        for mutate in mutations:
            data = self.manifest()
            mutate(data)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                self.load(data)
        for kwargs in ({"dataset_size": 3}, {"samples": 1}, {"seed": 7}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.load(self.manifest(), **kwargs)

    def test_every_reference_is_checked(self):
        data = [{"text": "unused"}, {"text": "second"}, {"text": "unused"}, {"text": "first"}]
        validate_references(data, self.manifest(), "text")
        data[1]["text"] = "changed upstream"
        with self.assertRaisesRegex(ValueError, "index 1"):
            validate_references(data, self.manifest(), "text")

    def test_english_manifest_has_distinct_configuration_and_language(self):
        manifest = self.manifest()
        manifest.update(dataset_config="en_us", language="en")
        self.assertEqual(self.load(manifest, dataset="fleurs-en")["language"], "en")
        with self.assertRaises(ValueError):
            self.load(manifest, dataset="fleurs")
        for language in ("th", None, "unknown"):
            manifest["language"] = language
            with self.subTest(language=language), self.assertRaises(ValueError):
                self.load(manifest, dataset="fleurs-en")


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\0\0" * 16000)
        self.items = [
            {"audio": {"bytes": buffer.getvalue(), "path": None}, "sentence": reference,
             "transcription": reference, "num_samples": 32000, "duration": 2.5,
             "speaker_id": "speaker1", "mic": "lav123"}
            for reference in ("unused", "second", "unused", "first")
        ]
        self.calls = []
        self.loads = []
        self.sessions = []
        case = self

        class FakeDataset(list):
            def cast_column(self, name, feature):
                return self

        class FakeSession:
            def __init__(self):
                self.headers = {}
                case.sessions.append(self)

            def post(self, url, **kwargs):
                case.calls.append((url, kwargs))
                return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"text": "first"})

        def load_dataset(*args, **kwargs):
            self.loads.append((args, kwargs))
            return FakeDataset(self.items)

        self.modules = {
            "requests": types.SimpleNamespace(Session=FakeSession),
            "datasets": types.SimpleNamespace(Audio=lambda **kwargs: None, load_dataset=load_dataset),
        }

    def invoke(self, dataset="fleurs", *, extra_args=(), manifest=None):
        manifest = ManifestTests().manifest() if manifest is None else manifest
        identities = {"fleurs": ("google/fleurs", "th_th"), "tvspeech": ("typhoon-ai/TVSpeech", None),
                      "lotusdis": ("nectec/LOTUSDIS", None), "fleurs-en": ("google/fleurs", "en_us")}
        manifest["dataset"], manifest["dataset_config"] = identities[dataset]
        path = self.root / "manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        output = self.root / (dataset + ".json")
        argv = ["run.py", "--dataset", dataset, "--manifest", str(path), "--model", "candidate", "--output", str(output), *extra_args]
        with patch.dict(sys.modules, self.modules), patch.object(sys, "argv", argv), patch("sys.stdout", io.StringIO()), patch("run.time.perf_counter", side_effect=range(100)):
            run_main()
        return json.loads(output.read_text())

    def test_all_three_dataset_runners_exclude_warmups_and_pin_revision(self):
        for dataset in ("fleurs", "tvspeech", "lotusdis"):
            with self.subTest(dataset=dataset):
                self.calls.clear()
                payload = self.invoke(dataset)
                summary = payload["summary"]
                self.assertEqual([row["dataset_index"] for row in payload["samples"]], [3, 1])
                self.assertEqual(len(self.calls), 4)
                self.assertEqual(summary["total_request_seconds"], 2)
                self.assertEqual(summary["successful_samples"], 2)
                self.assertEqual(summary["dataset_revision"], "revision")
                self.assertEqual(summary["language"], "th")
                self.assertEqual(self.loads[-1][1]["revision"], "revision")
                self.assertEqual(self.calls[-1][1]["data"]["language"], "th")
                self.assertEqual(self.calls[-1][1]["data"]["temperature"], "0")
                if dataset == "lotusdis":
                    self.assertEqual(payload["samples"][0]["mic"], "lav123")

    def test_changed_second_reference_stops_before_any_request(self):
        self.items[1]["transcription"] = "different"
        with self.assertRaisesRegex(SystemExit, "checksum mismatch"):
            self.invoke()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.sessions, [])

    def test_english_full_manifest_selects_en_us_and_sends_english_hint(self):
        manifest = ManifestTests().manifest()
        manifest.update(language="en", sample_count=4, indices=[3, 1, 0, 2],
                        reference_sha256=[hashlib.sha256(text.encode()).hexdigest()
                                          for text in ("first", "second", "unused", "unused")])
        payload = self.invoke("fleurs-en", extra_args=("--language", "en", "--all-samples"), manifest=manifest)
        summary = payload["summary"]
        self.assertEqual(self.loads[-1][0], ("google/fleurs", "en_us"))
        self.assertEqual(summary["language"], "en")
        self.assertEqual(summary["successful_samples"], 4)
        self.assertEqual(summary["total_audio_seconds"], 8)
        self.assertEqual(summary["normalization"], NORMALIZATION)
        self.assertEqual(len(self.calls), 6)
        self.assertTrue(all(call[1]["data"]["language"] == "en" for call in self.calls))

    def test_english_language_is_inferred_without_explicit_hint(self):
        payload = self.invoke("fleurs-en")
        self.assertEqual(payload["summary"]["language"], "en")
        self.assertEqual(self.calls[-1][1]["data"]["language"], "en")

    def test_conflicting_language_or_partial_all_samples_stops_requests(self):
        for dataset, extra in (("fleurs", ("--language", "en")),
                               ("fleurs-en", ("--language", "th")),
                               ("fleurs-en", ("--all-samples",))):
            with self.subTest(dataset=dataset, extra=extra), self.assertRaises(SystemExit):
                self.invoke(dataset, extra_args=extra)
        self.assertEqual(self.calls, [])

    def test_existing_output_is_never_silently_replaced(self):
        self.invoke("fleurs-en")
        calls_before = len(self.calls)
        with self.assertRaisesRegex(SystemExit, "Output exists"):
            self.invoke("fleurs-en")
        self.assertEqual(len(self.calls), calls_before)


class PrepareManifestTests(unittest.TestCase):
    def test_prepares_pinned_full_english_split_and_refuses_output_collision(self):
        class FakeDataset(list):
            def cast_column(self, *args):
                return self

        references = ["A first sentence.", "Another sentence."]
        loads = []

        def load_dataset(*args, **kwargs):
            loads.append((args, kwargs))
            return FakeDataset([{"transcription": text} for text in references])

        module = types.SimpleNamespace(Audio=lambda **kwargs: None, load_dataset=load_dataset)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "english.json"
            argv = ["prepare_manifest.py", "--dataset", "fleurs-en", "--dataset-revision", "a" * 40,
                    "--all-samples", "--output", str(path)]
            with patch.dict(sys.modules, {"datasets": module}), patch.object(sys, "argv", argv), patch("sys.stdout", io.StringIO()):
                prepare_manifest_main()
                manifest = load_manifest(path, "fleurs-en", dataset_size=2)
                self.assertEqual(manifest["sample_count"], 2)
                self.assertEqual(set(manifest["indices"]), {0, 1})
                self.assertEqual(manifest["language"], "en")
                self.assertEqual(loads[0], (("google/fleurs", "en_us"), {"split": "test", "revision": "a" * 40}))
                self.assertEqual(manifest["reference_sha256"], [hashlib.sha256(references[i].encode()).hexdigest()
                                                               for i in manifest["indices"]])
                with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                    prepare_manifest_main()
                self.assertEqual(len(loads), 1)


if __name__ == "__main__":
    unittest.main()
