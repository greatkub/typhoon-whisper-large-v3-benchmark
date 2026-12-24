"""Safety checks for a third model paired with immutable historical results."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'benchmark'))
from openthai_archive import (MODEL_REVISION, SELECTIONS, manifest_for, reconcile_revisions,
                              validate_run, verify_environment)
from rescore_wer import (OPENTHAI_MODEL_ID, artifact_name, generate_artifacts,
                         compare_wer, score_payload)
from scoring import NORMALIZATION, score_rows
from word_scoring import WordTokenizer, make_tokenizer

TYPHOON = 'typhoon-ai/typhoon-whisper-large-v3'
OPENAI = 'openai/whisper-large-v3'


def result(model=OPENTHAI_MODEL_ID, *, revision='revision'):
    rows = [
        {'position': 1, 'dataset_index': 1, 'reference': 'one two', 'hypothesis': 'one two',
         'duration_seconds': 2, 'latency_seconds': 1},
        {'position': 2, 'dataset_index': 0, 'reference': 'three', 'hypothesis': 'four',
         'duration_seconds': 1, 'latency_seconds': 0.5},
    ]
    summary = {'dataset': 'google/fleurs', 'dataset_config': 'en_us', 'dataset_split': 'test',
               'model': model, 'language': 'en', 'seed': 20260816, 'requested_samples': 2,
               'successful_samples': 2, 'failed_samples': 0, 'normalization': NORMALIZATION,
               **score_rows(rows)}
    if revision is not None:
        summary['dataset_revision'] = revision
    return {'summary': summary, 'samples': rows}


def manifest():
    payload = result()
    return {'dataset': 'google/fleurs', 'dataset_config': 'en_us', 'dataset_split': 'test',
            'seed': 20260816, 'sample_count': 2, 'indices': [1, 0], 'dataset_revision': 'revision',
            'reference_sha256': [hashlib.sha256(r['reference'].encode()).hexdigest() for r in payload['samples']]}


class ThirdModelExportTests(unittest.TestCase):
    def export(self, payloads, tokenizer):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for index, payload in enumerate(payloads):
                path = Path(folder) / f'{index}.json'
                path.write_text(json.dumps(payload), encoding='utf-8')
                paths.append(path)
            return generate_artifacts(paths, tokenizer, bootstrap_iterations=10)

    def test_registry_and_all_three_pairs_keep_legacy_name_schema(self):
        tokenizer = make_tokenizer('en')
        candidates = [result(TYPHOON), result(OPENAI), result()]
        exported = self.export(candidates, tokenizer)
        self.assertIn('fleurs-en-openthai-2.1-asr-offline.json', exported)
        self.assertIn('fleurs-en-openthai-vs-typhoon-wer.json', exported)
        self.assertIn('fleurs-en-openthai-vs-openai-wer.json', exported)
        self.assertIn('fleurs-en-comparison.json', exported)
        legacy = exported['summary.json']['comparisons'][0]
        self.assertNotIn('candidate', legacy)
        self.assertNotIn('metric', legacy)
        self.assertEqual(len(exported['summary.json']['comparisons']), 3)
        legacy_expected = compare_wer(score_payload(candidates[0], tokenizer), score_payload(candidates[1], tokenizer), bootstrap_iterations=10)
        # Exported comparisons carry their source hashes; metrics/schema remain the same.
        self.assertEqual(exported['fleurs-en-comparison.json']['candidate_wer'], legacy_expected['candidate_wer'])
        self.assertEqual(set(exported['fleurs-en-comparison.json']), set(legacy_expected))

    def test_missing_tvspeech_openai_is_never_invented(self):
        candidates = [result(TYPHOON), result()]
        for payload in candidates:
            payload['summary'].update(dataset='typhoon-ai/TVSpeech', dataset_config=None, language='th')
        tokenizer = WordTokenizer('th', {'profile_id': 'mock-only', 'language': 'th'}, list)
        exported = self.export(candidates, tokenizer)
        self.assertIn('tvspeech-openthai-vs-typhoon-wer.json', exported)
        self.assertFalse(any('openai' in name for name in exported))
        self.assertEqual(len(exported['summary.json']['comparisons']), 1)


class HistoricalPairingTests(unittest.TestCase):
    def test_reconciliation_is_explicit_and_does_not_modify_sources(self):
        candidate, baseline = result(), result(OPENAI, revision=None)
        before = copy.deepcopy(baseline)
        left, right, note = reconcile_revisions(candidate, baseline, manifest())
        self.assertEqual(baseline, before)
        self.assertNotIn('dataset_revision', baseline['summary'])
        self.assertEqual(right['summary']['dataset_revision'], 'revision')
        self.assertTrue(note['historical_baseline_revision_unknown'])
        self.assertFalse(note['audio_byte_identity_verified'])

    def test_conflicting_revision_reference_order_duration_are_rejected(self):
        mutations = [lambda d: d['summary'].update(dataset_revision='other'),
                     lambda d: d['samples'][0].update(reference='different'),
                     lambda d: d['samples'].reverse(),
                     lambda d: d['samples'][0].update(duration_seconds=9)]
        for mutate in mutations:
            baseline = result(OPENAI, revision=None)
            mutate(baseline)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                reconcile_revisions(result(), baseline, manifest())

    def test_new_run_requires_revision_exact_selection_and_explicit_language(self):
        validate_run(result(), manifest(), OPENTHAI_MODEL_ID, 'en', require_revision=True)
        mutations = [lambda d: d['summary'].pop('dataset_revision'),
                     lambda d: d['summary'].pop('language'),
                     lambda d: d['samples'][0].update(reference='different'),
                     lambda d: d['samples'][0].update(position=2)]
        for mutate in mutations:
            payload = result()
            mutate(payload)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                validate_run(payload, manifest(), OPENTHAI_MODEL_ID, 'en', require_revision=True)


class EnvironmentProtocolTests(unittest.TestCase):
    def environment(self):
        return {
            'run_date_bangkok': '2026-12-24', 'model': OPENTHAI_MODEL_ID, 'model_revision': MODEL_REVISION,
            'decoding': {'strategy': 'greedy', 'beam_size': 1, 'temperature': 0,
                         'generation_config': 'auto', 'language_hints': {'thai': 'th', 'english': 'en'}},
            'warmup_requests_per_selection': 2,
            'serving': {'image_id': 'sha256:' + 'b' * 64, 'python': '3.12', 'torch': '2.12', 'cuda': '13.2',
                        'vllm': '0.21', 'dtype': 'bfloat16', 'max_num_seqs': 1,
                        'max_num_batched_tokens': 2048, 'gpu_memory_utilization': 0.08,
                        'audio_chunking': {'allow_audio_chunking': True, 'max_audio_clip_seconds': 30, 'overlap_seconds': 1}},
            'scorer_source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                    for name in ['benchmark/scoring.py', 'benchmark/word_scoring.py']},
            'selections': [{'key': item['key'], 'manifest': f"data/manifests/{item['key']}.json", 'count': item['count']}
                           for item in SELECTIONS],
        }

    def test_greedy_auto_protocol_complete_status_and_four_selections(self):
        environment = self.environment()
        status = {'stage': 'all-model-selections-complete', 'successful_requests': 2691, 'completed_selections': 4}
        with patch('openthai_archive.read_json', side_effect=[(environment, 'hash'), (status, 'hash')]):
            self.assertEqual(verify_environment(), environment)
        for mutate in (lambda d: d['decoding'].update(beam_size=5),
                       lambda d: d['decoding'].update(generation_config='vllm'),
                       lambda d: d['decoding'].update(language_hints={'thai': 'en', 'english': 'en'}),
                       lambda d: d['selections'].pop()):
            changed = self.environment()
            mutate(changed)
            with self.subTest(mutation=mutate), patch('openthai_archive.read_json', side_effect=[(changed, 'hash'), (status, 'hash')]), self.assertRaises(ValueError):
                verify_environment()
        incomplete = {**status, 'stage': 'running'}
        with patch('openthai_archive.read_json', side_effect=[(environment, 'hash'), (incomplete, 'hash')]), self.assertRaises(ValueError):
            verify_environment()


class ComparisonArchiveTests(unittest.TestCase):
    def test_four_selections_produce_exactly_seven_pairs_without_source_mutation(self):
        import compare_openthai
        manifests, candidates, baselines, original_bytes = {}, {}, {}, {}
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            folder = Path(folder)
            for selection in SELECTIONS:
                key = selection['key']
                identities = {
                    'fleurs-th': ('google/fleurs', 'th_th'), 'tvspeech': ('typhoon-ai/TVSpeech', None),
                    'lotusdis-1000': ('nectec/LOTUSDIS', None), 'fleurs-en-us': ('google/fleurs', 'en_us'),
                }
                tokenizer = make_tokenizer('en') if selection['language'] == 'en' else WordTokenizer(
                    'th', {'profile_id': 'mock-only', 'language': 'th'}, list)
                ids = [OPENTHAI_MODEL_ID, TYPHOON] + ([] if key == 'tvspeech' else [OPENAI])
                for index, model in enumerate(ids):
                    payload = result(model, revision='revision' if model == OPENTHAI_MODEL_ID or selection['language'] == 'en' else None)
                    payload['summary'].update(dataset=identities[key][0], dataset_config=identities[key][1], language=selection['language'])
                    if key == 'lotusdis-1000':
                        for row in payload['samples']:
                            row.update(mic='lav123', speaker_id='speaker1')
                    raw_path = folder / f'{key}-{index}-raw.json'
                    wer_path = folder / f'{key}-{index}-wer.json'
                    raw_bytes = (json.dumps(payload) + '\n').encode()
                    raw_path.write_bytes(raw_bytes)
                    original_bytes[raw_path] = raw_bytes
                    raw_hash = hashlib.sha256(raw_bytes).hexdigest()
                    wer = score_payload(payload, tokenizer, source_path=str(raw_path.relative_to(ROOT)), source_sha256=raw_hash)
                    wer_path.write_text(json.dumps(wer), encoding='utf-8')
                    if model == OPENTHAI_MODEL_ID:
                        candidates[key] = (raw_path, wer_path)
                        manifests[key] = {**manifest(), 'dataset': identities[key][0], 'dataset_config': identities[key][1]}
                    else:
                        baselines[(key, model)] = (raw_path, wer_path)
            with patch('compare_openthai.verify_environment', return_value={'model_revision': 'a' * 40}), \
                 patch('compare_openthai.manifest_for', side_effect=lambda selection: manifests[selection['key']]), \
                 patch('compare_openthai.openthai_paths', side_effect=lambda selection: candidates[selection['key']]), \
                 patch('compare_openthai.baseline_paths', side_effect=lambda selection, model: baselines[(selection['key'], model)]):
                outputs = compare_openthai.generate_artifacts(bootstrap_iterations=10)
            index = outputs['summary.json']['comparisons']
            self.assertEqual(len(index), 14)
            self.assertEqual(sum(row['metric'] == 'wer' for row in index), 7)
            self.assertTrue(all(row['candidate'] == OPENTHAI_MODEL_ID for row in index))
            self.assertFalse(any('tvspeech-openthai-vs-openai' in name for name in outputs))
            self.assertTrue(outputs['fleurs-th-openthai-vs-openai-wer.json']['revision_reconciliation']['historical_baseline_revision_unknown'])
            for path, content in original_bytes.items():
                self.assertEqual(path.read_bytes(), content)


if __name__ == '__main__':
    unittest.main()
