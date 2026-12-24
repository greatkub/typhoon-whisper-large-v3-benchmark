"""Fixed OpenThai selections and strict archive checks; no inference."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
import compare
from manifests import load_manifest
from rescore_wer import OPENTHAI_MODEL_ID, artifact_name

RUN_FOLDER = ROOT / 'data/runs/2026-12-24/openthai-2.1'
MODEL_REVISION = 'dc71e78f9f5b7e216bae785a13dab3f11266dda7'
SELECTIONS = [
    {'key': 'fleurs-th', 'dataset_key': 'fleurs', 'count': 1021, 'language': 'th'},
    {'key': 'tvspeech', 'dataset_key': 'tvspeech', 'count': 570, 'language': 'th'},
    {'key': 'lotusdis-1000', 'dataset_key': 'lotusdis', 'count': 1000, 'language': 'th'},
    {'key': 'fleurs-en-us', 'dataset_key': 'fleurs-en', 'count': 100, 'language': 'en'},
]
METRICS = ['total_audio_seconds', 'total_request_seconds', 'raw_cer', 'normalized_cer',
           'latency_p50_seconds', 'latency_p95_seconds', 'real_time_factor', 'audio_seconds_per_wall_second']


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def numeric_equal(actual: Any, expected: Any, label: str) -> None:
    require(not isinstance(actual, bool) and isinstance(actual, (int, float)) and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), f'{label}: metric differs')


def manifest_for(selection: dict[str, Any]) -> dict[str, Any]:
    manifest = load_manifest(ROOT / 'data/manifests' / f"{selection['key']}.json", selection['dataset_key'])
    require(manifest['sample_count'] == selection['count'], f"{selection['key']}: manifest count differs")
    require(manifest['seed'] == 20260816, f"{selection['key']}: seed differs")
    return manifest


def validate_run(payload: dict[str, Any], manifest: dict[str, Any], model: str,
                 language: str, *, require_revision: bool) -> None:
    summary, rows = compare.validated_rows(payload)
    require(summary['model'] == model, 'Unexpected model in a paired source')
    for key in ['dataset', 'dataset_config', 'dataset_split', 'seed']:
        require(summary.get(key) == manifest.get(key), f'Run {key} differs from manifest')
    require(compare.effective_language(summary) == language, 'Run language differs from selection')
    require(len(rows) == manifest['sample_count'], 'Run is not the complete declared selection')
    require([r['dataset_index'] for r in rows] == manifest['indices'], 'Run indices/order differ from manifest')
    require([r['position'] for r in rows] == list(range(1, len(rows) + 1)), 'Run positions differ')
    require([hashlib.sha256(r['reference'].encode('utf-8')).hexdigest() for r in rows]
            == manifest['reference_sha256'], 'Run references differ from manifest checksums')
    if require_revision or summary.get('dataset_revision') is not None:
        require(summary.get('dataset_revision') == manifest['dataset_revision'], 'Run dataset revision differs from manifest')
    if require_revision:
        require(summary.get('language') == language, 'New OpenThai run must record explicit language')
    original = payload['summary']
    for key in METRICS:
        numeric_equal(original.get(key), summary[key], f'{model} {key}')


def read_json(path: Path) -> tuple[dict[str, Any], str]:
    content = path.read_bytes()
    return json.loads(content), hashlib.sha256(content).hexdigest()


def baseline_paths(selection: dict[str, Any], model: str) -> tuple[Path, Path]:
    require(model in ('typhoon-ai/typhoon-whisper-large-v3', 'openai/whisper-large-v3'), 'Unknown baseline model')
    model_file = 'typhoon-whisper-large-v3' if model.startswith('typhoon-ai/') else 'openai-whisper-large-v3'
    if selection['language'] == 'en':
        raw = ROOT / 'data/runs/2026-12-24/fleurs-en-us' / f'{model_file}.json'
        wer = ROOT / 'data/derived/wer-english' / f'fleurs-en-{model_file}.json'
    else:
        raw = ROOT / 'data/results' / selection['key'] / f'{model_file}.json'
        wer = ROOT / 'data/derived/wer-thai' / f"{selection['key']}-{model_file}.json"
    return raw, wer


def openthai_paths(selection: dict[str, Any]) -> tuple[Path, Path]:
    raw = RUN_FOLDER / f"{selection['key']}.json"
    name = artifact_name({'dataset': 'google/fleurs', 'dataset_config': 'en_us', 'model': OPENTHAI_MODEL_ID}) if selection['language'] == 'en' else f"{selection['key']}-openthai-2.1-asr-offline.json"
    folder = 'wer-openthai-english' if selection['language'] == 'en' else 'wer-openthai-thai'
    return raw, ROOT / 'data/derived' / folder / name


def reconcile_revisions(candidate: dict[str, Any], baseline: dict[str, Any],
                         manifest: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Only comparison copies get a common revision marker; sources stay intact."""
    revision = manifest['dataset_revision']
    candidate_revision = candidate['summary'].get('dataset_revision')
    baseline_revision = baseline['summary'].get('dataset_revision')
    require(candidate_revision == revision, 'OpenThai dataset revision must match the pinned manifest')
    require(baseline_revision in (None, revision), 'Recorded baseline dataset revision conflicts with manifest')
    for key in ['dataset', 'dataset_config', 'dataset_split', 'seed']:
        require(candidate['summary'].get(key) == baseline['summary'].get(key) == manifest.get(key),
                f'Paired source {key} differs')
    require(compare.effective_language(candidate['summary']) == compare.effective_language(baseline['summary']),
            'Paired source languages differ')
    left, right = candidate['samples'], baseline['samples']
    require([r['dataset_index'] for r in left] == [r['dataset_index'] for r in right] == manifest['indices'],
            'Paired indices/order differ')
    for a, b in zip(left, right):
        require(a['reference'] == b['reference'], 'Paired references differ')
        numeric_equal(a['duration_seconds'], b['duration_seconds'], 'Paired audio duration')
    copied = []
    for payload in [candidate, baseline]:
        copied.append({**payload, 'summary': {**payload['summary'], 'dataset_revision': revision}})
    note = {
        'manifest_revision': revision, 'candidate_recorded_revision': candidate_revision,
        'baseline_recorded_revision': baseline_revision,
        'historical_baseline_revision_unknown': baseline_revision is None,
        'method': 'Use manifest revision only in temporary comparison copies after exact selection/reference and duration checks; original results are unchanged.',
        'audio_byte_identity_verified': False,
        'limitation': 'Matching references, indices and durations do not prove historical audio-byte identity or retrospectively pin an unrecorded historical revision.',
    }
    return copied[0], copied[1], note


def validate_wer_source(payload: dict[str, Any], source_path: Path, source_hash: str,
                        manifest: dict[str, Any], model: str, language: str) -> None:
    require(payload.get('artifact_type') == 'word-error-rescore', 'Unexpected WER artifact type')
    require(payload.get('source_sha256') == source_hash, 'WER source checksum differs from its raw result')
    require(payload.get('source_path') == str(source_path.relative_to(ROOT)), 'WER source path differs')
    summary = payload['summary']
    require(summary['model'] == model and summary['language'] == language, 'WER source model/language differs')
    for key in ['dataset', 'dataset_config', 'dataset_split', 'seed']:
        require(summary.get(key) == manifest.get(key), f'WER source {key} differs')
    require(summary['samples'] == manifest['sample_count'], 'WER source is incomplete')
    require([r['dataset_index'] for r in payload['samples']] == manifest['indices'], 'WER source selection/order differs')


def verify_environment() -> dict[str, Any]:
    environment, _ = read_json(RUN_FOLDER / 'environment.json')
    require(environment.get('run_date_bangkok') == '2026-12-24', 'OpenThai environment run date differs')
    require(environment.get('model') == OPENTHAI_MODEL_ID, 'OpenThai environment model differs')
    require(environment.get('model_revision') == MODEL_REVISION, 'OpenThai model revision differs from the pinned benchmark checkpoint')
    decoding = environment['decoding']
    for key, expected in [('strategy', 'greedy'), ('beam_size', 1), ('temperature', 0), ('generation_config', 'auto')]:
        require(decoding.get(key) == expected, f'OpenThai decoding {key} differs from the declared greedy protocol')
    require(decoding.get('language_hints') == {'thai': 'th', 'english': 'en'}, 'OpenThai language hints differ')
    require(environment.get('warmup_requests_per_selection') == 2, 'OpenThai warm-up count differs')
    serving = environment['serving']
    for key, expected in [('dtype', 'bfloat16'), ('max_num_seqs', 1), ('max_num_batched_tokens', 2048)]:
        require(serving.get(key) == expected, f'OpenThai serving {key} differs')
    for key in ['image_id', 'python', 'torch', 'cuda', 'vllm']:
        require(isinstance(serving.get(key), str) and serving[key], f'OpenThai serving {key} missing')
    numeric_equal(serving.get('gpu_memory_utilization'), 0.08, 'OpenThai GPU memory setting')
    geometry = serving.get('audio_chunking', {})
    for key, expected in [('allow_audio_chunking', True), ('max_audio_clip_seconds', 30), ('overlap_seconds', 1)]:
        require(geometry.get(key) == expected, f'OpenThai audio chunking {key} differs')
    for name in ['benchmark/scoring.py', 'benchmark/word_scoring.py']:
        actual_hash = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        require(environment.get('scorer_source_sha256', {}).get(name) == actual_hash,
                f'OpenThai scorer source checksum differs: {name}')
    entries = environment.get('selections')
    require(isinstance(entries, list) and len(entries) == 4, 'OpenThai environment needs all four selections')
    expected = {item['key']: (f"data/manifests/{item['key']}.json", item['count']) for item in SELECTIONS}
    require({item['key']: (item['manifest'], item['count']) for item in entries} == expected,
            'OpenThai environment selections differ from fixed manifests')
    status, _ = read_json(RUN_FOLDER / 'execution-status.json')
    require(status.get('stage') == 'all-model-selections-complete', 'OpenThai benchmark is incomplete')
    require(status.get('successful_requests') == 2691 and status.get('completed_selections') == 4,
            'OpenThai execution totals differ')
    return environment
