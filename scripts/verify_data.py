#!/usr/bin/env python3
"""Verify the archived selections, metrics, paired statistics, and artifact hashes."""
from __future__ import annotations
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
import scoring
import compare
import analyze_lotusdis
from manifests import load_manifest
from summarize import render
from openthai_archive import (OPENTHAI_MODEL_ID, SELECTIONS, baseline_paths, manifest_for,
                              openthai_paths, read_json, validate_run,
                              validate_wer_source, verify_environment)

# Reuse exact edit-distance answers when validating summaries and paired CIs.
# This changes neither the scorer nor the recorded values.
distance = lru_cache(maxsize=30000)(scoring.edit_distance)
scoring.edit_distance = distance
compare.edit_distance = distance


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def same(actual, expected, label: str) -> None:
    if isinstance(expected, dict):
        check(isinstance(actual, dict) and set(actual) == set(expected), f'{label}: object fields differ')
        for key in expected:
            same(actual[key], expected[key], f'{label}.{key}')
    elif isinstance(expected, float):
        check(isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), f'{label}: {actual} != {expected}')
    elif isinstance(expected, list):
        check(isinstance(actual, list) and len(actual) == len(expected), f'{label}: list mismatch')
        for i, (a, b) in enumerate(zip(actual, expected)):
            same(a, b, f'{label}[{i}]')
    else:
        check(actual == expected, f'{label}: {actual!r} != {expected!r}')


def verify_hashes() -> None:
    recorded = set()
    for line in (ROOT / 'data/ARTIFACTS.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        path = ROOT / name
        check(path.is_file(), f'Missing artifact: {name}')
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f'Artifact checksum mismatch: {name}')
        recorded.add(name)
    actual = {str(path.relative_to(ROOT)) for path in (ROOT / 'data').rglob('*')
              if path.is_file() and path.name != 'ARTIFACTS.sha256'}
    check(recorded == actual, 'Data file inventory differs from ARTIFACTS.sha256')


def verify_links() -> None:
    for source in [*ROOT.glob('*.md'), *(ROOT / 'docs').rglob('*.md')]:
        for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)', source.read_text(encoding='utf-8')):
            url = urlsplit(target)
            if url.scheme or url.netloc:
                continue
            destination = (source.parent / unquote(url.path)).resolve() if url.path else source
            check(destination.exists(), f'Broken link in {source.relative_to(ROOT)}: {target}')
            if url.fragment and destination.suffix == '.md':
                headings = re.findall(r'^#{1,6}\s+(.+)$', destination.read_text(encoding='utf-8'), flags=re.M)
                anchors = {re.sub(r'[^\w\- ]', '', h.lower()).replace(' ', '-') for h in headings}
                check(unquote(url.fragment) in anchors, f'Broken heading link in {source.relative_to(ROOT)}: {target}')


def verify_english() -> tuple[int, int]:
    """Validate the light English selection independently of Thai history."""
    folder = ROOT / 'data/runs/2026-12-24/fleurs-en-us'
    manifest = load_manifest(ROOT / 'data/manifests/fleurs-en-us.json', 'fleurs-en', dataset_size=647)
    same(manifest['sample_count'], 100, 'English manifest count')
    same(manifest['seed'], 20260816, 'English selection seed')
    expected_indices = list(range(647))
    random.Random(manifest['seed']).shuffle(expected_indices)
    same(manifest['indices'], expected_indices[:100], 'English exact seeded random 100-clip prefix')
    same(manifest.get('language'), 'en', 'English manifest language')
    same(manifest.get('dataset_revision'), '70bb2e84b976b7e960aa89f1c648e09c59f894dd', 'English pinned dataset revision')
    environment = json.loads((folder / 'environment.json').read_text(encoding='utf-8'))
    for key in ['dataset', 'dataset_config', 'dataset_split', 'dataset_revision', 'language']:
        same(environment.get(key), manifest.get(key), f'English environment {key}')
    same(environment.get('run_date_bangkok'), '2026-12-24', 'English run date')
    same(environment.get('selected_samples'), 100, 'English environment selection count')
    same(environment.get('upstream_test_samples'), 647, 'English upstream test split size')
    same(environment.get('selection_manifest'), 'data/manifests/fleurs-en-us.json', 'English environment manifest')
    same(environment.get('temperature'), 0, 'English decoding temperature')
    same(environment.get('response_format'), 'json', 'English response format')
    same(environment.get('warmup_requests_per_model'), 2, 'English warm-up count')
    expected_revisions = {
        'typhoon-ai/typhoon-whisper-large-v3': '748e8a418697d5920e62bced10590072dce90da5',
        'openai/whisper-large-v3': '06f233fe06e710322aca913c1bc4249a0d71fce1',
    }
    model_entries = environment.get('models')
    check(isinstance(model_entries, list) and len(model_entries) == 2, 'English environment needs both model revisions')
    same({entry['model']: entry['revision'] for entry in model_entries}, expected_revisions, 'English model revisions')
    same(environment['hardware'].get('gpu'), 'NVIDIA GB10', 'English hardware')
    same(environment['serving'].get('dtype'), 'bfloat16', 'English serving dtype')
    for key in ['image_id', 'python', 'torch', 'cuda', 'vllm']:
        check(isinstance(environment['serving'].get(key), str) and environment['serving'][key], f'English serving {key} missing')
    same(environment['wer_scoring'].get('python'), '3.12.3', 'English WER Python provenance')
    same(environment['wer_scoring'].get('unicode'), '15.0.0', 'English WER Unicode provenance')
    same(environment['wer_scoring'].get('pythainlp'), '5.3.5', 'English WER dependency provenance')
    status = json.loads((folder / 'execution-status.json').read_text(encoding='utf-8'))
    same(status.get('stage'), 'both-models-complete', 'English execution status')
    check((folder / 'client-requirements.lock.txt').is_file(), 'English client dependency lock is missing')
    runs = {}
    for filename, model in [('typhoon-whisper-large-v3.json', 'typhoon-ai/typhoon-whisper-large-v3'),
                            ('openai-whisper-large-v3.json', 'openai/whisper-large-v3')]:
        print(f'Checking English light selection/{filename} ...', flush=True)
        payload = json.loads((folder / filename).read_text(encoding='utf-8'))
        summary, rows = payload['summary'], payload['samples']
        same(summary['model'], model, f'English {filename} model')
        for key in ['dataset', 'dataset_config', 'dataset_split', 'dataset_revision', 'seed', 'language']:
            same(summary.get(key), manifest.get(key), f'English {filename} {key}')
        for key, expected in [('requested_samples', 100), ('successful_samples', 100), ('failed_samples', 0)]:
            same(summary.get(key), expected, f'English {filename} {key}')
        same([row['dataset_index'] for row in rows], manifest['indices'], f'English {filename} exact ordering')
        same([row['position'] for row in rows], list(range(1, 101)), f'English {filename} positions')
        same([hashlib.sha256(row['reference'].encode('utf-8')).hexdigest() for row in rows],
             manifest['reference_sha256'], f'English {filename} references')
        computed, _ = compare.validated_rows(payload)
        for key in ['total_audio_seconds', 'total_request_seconds', 'raw_cer', 'normalized_cer',
                    'latency_p50_seconds', 'latency_p95_seconds', 'real_time_factor', 'audio_seconds_per_wall_second']:
            same(computed[key], summary[key], f'English {filename} {key}')
        runs[model] = payload
        if model == 'typhoon-ai/typhoon-whisper-large-v3':
            provenance = payload.get('selection_provenance', {})
            same(provenance.get('method'), 'first_100_rows_of_completed_647_row_run', 'Typhoon English selection provenance')
            same(provenance.get('parent_samples'), 647, 'Typhoon English parent sample count')
            check(isinstance(provenance.get('parent_result_sha256'), str)
                  and re.fullmatch(r'[0-9a-f]{64}', provenance['parent_result_sha256']) is not None,
                  'Typhoon English parent hash is missing or malformed')
    print('Checking English paired CER statistics (10,000 bootstrap iterations) ...', flush=True)
    saved = json.loads((folder / 'comparison.json').read_text(encoding='utf-8'))
    same(saved.get('bootstrap_iterations'), 10000, 'English bootstrap iterations')
    same(saved.get('bootstrap_seed'), 20260816, 'English bootstrap seed')
    computed = compare.compare_payloads(runs['typhoon-ai/typhoon-whisper-large-v3'], runs['openai/whisper-large-v3'],
                                        bootstrap_iterations=10000, seed=20260816)
    same(computed, saved, 'English paired CER comparison')
    return manifest['sample_count'], sum(run['summary']['successful_samples'] for run in runs.values())


def verify_openthai() -> int:
    """Check every new prediction against the same published selection/profile."""
    verify_environment()
    predictions = 0
    for selection in SELECTIONS:
        print(f"Checking OpenThai/{selection['key']} ...", flush=True)
        manifest = manifest_for(selection)
        raw_path, wer_path = openthai_paths(selection)
        payload, raw_hash = read_json(raw_path)
        validate_run(payload, manifest, OPENTHAI_MODEL_ID, selection['language'], require_revision=True)
        wer, _ = read_json(wer_path)
        validate_wer_source(wer, raw_path, raw_hash, manifest, OPENTHAI_MODEL_ID, selection['language'])
        same(wer['summary'].get('dataset_revision'), manifest['dataset_revision'], f"OpenThai {selection['key']} WER revision")
        same([row['reference_sha256'] for row in wer['samples']], manifest['reference_sha256'],
             f"OpenThai {selection['key']} WER references")
        _, baseline_wer_path = baseline_paths(selection, 'typhoon-ai/typhoon-whisper-large-v3')
        baseline_wer, _ = read_json(baseline_wer_path)
        same(wer['scoring_profile'], baseline_wer['scoring_profile'], f"OpenThai {selection['key']} exact WER profile")
        same(wer['scoring_profile_sha256'], baseline_wer['scoring_profile_sha256'], f"OpenThai {selection['key']} WER profile checksum")
        for scored, raw in zip(wer['samples'], payload['samples']):
            same(scored['duration_seconds'], raw['duration_seconds'], f"OpenThai {selection['key']} WER duration")
        predictions += len(payload['samples'])
    same(predictions, 2691, 'OpenThai represented model predictions')
    return predictions


def main() -> None:
    verify_hashes()
    requests = rows_total = 0
    for dataset, slug, count in [('fleurs', 'fleurs-th', 1021), ('tvspeech', 'tvspeech', 570), ('lotusdis', 'lotusdis-1000', 1000)]:
        manifest = load_manifest(ROOT / 'data/manifests' / f'{slug}.json', dataset)
        same(manifest['sample_count'], count, f'{slug} manifest count')
        rows_total += count
        runs = {}
        folder = ROOT / 'data/results' / slug
        for filename, model in [('typhoon-whisper-large-v3.json', 'typhoon-ai/typhoon-whisper-large-v3'), ('openai-whisper-large-v3.json', 'openai/whisper-large-v3')]:
            path = folder / filename
            if not path.exists():
                check(slug == 'tvspeech' and filename.startswith('openai'), f'Missing run: {path}')
                continue
            print(f'Checking {slug}/{filename} ...', flush=True)
            payload = json.loads(path.read_text(encoding='utf-8'))
            s, rows = payload['summary'], payload['samples']
            same(s['model'], model, f'{slug} model')
            for key in ['dataset', 'dataset_config', 'dataset_split', 'seed']:
                same(s.get(key), manifest.get(key), f'{slug} {key}')
            same(s['requested_samples'], count, f'{slug} requested')
            same(s['successful_samples'], count, f'{slug} successful')
            same(s['failed_samples'], 0, f'{slug} failures')
            same([r['dataset_index'] for r in rows], manifest['indices'], f'{slug} exact selection')
            same([r['position'] for r in rows], list(range(1, count + 1)), f'{slug} positions')
            same([hashlib.sha256(r['reference'].encode()).hexdigest() for r in rows], manifest['reference_sha256'], f'{slug} references')
            computed, _ = compare.validated_rows(payload)
            for key in ['total_audio_seconds', 'total_request_seconds', 'raw_cer', 'normalized_cer', 'latency_p50_seconds', 'latency_p95_seconds', 'real_time_factor', 'audio_seconds_per_wall_second']:
                same(computed[key], s[key], f'{slug}/{filename} {key}')
            if slug == 'lotusdis-1000':
                analysis_name = 'typhoon-analysis.json' if filename.startswith('typhoon') else 'openai-analysis.json'
                analysis = json.loads((folder / analysis_name).read_text())
                same(analyze_lotusdis.summarize(rows), analysis['overall'], f'{analysis_name} overall')
                for field in ['by_mic', 'by_overlap', 'by_mic_and_overlap']:
                    groups = {}
                    for row in rows:
                        overlap = 'overlap' if analyze_lotusdis.is_overlap(row) else 'single_speaker'
                        group = row['mic'] if field == 'by_mic' else overlap if field == 'by_overlap' else f"{row['mic']}/{overlap}"
                        groups.setdefault(group, []).append(row)
                    same({group: analyze_lotusdis.summarize(items) for group, items in groups.items()}, analysis[field], f'{analysis_name} {field}')
            requests += count
            runs[model] = payload
        if len(runs) == 2:
            print(f'Checking {slug} paired statistics (10,000 bootstrap iterations) ...', flush=True)
            saved = json.loads((folder / 'comparison.json').read_text())
            computed = compare.compare_payloads(runs['typhoon-ai/typhoon-whisper-large-v3'], runs['openai/whisper-large-v3'], bootstrap_iterations=saved['bootstrap_iterations'], seed=saved['bootstrap_seed'])
            same(set(computed), set(saved), f'{slug} comparison fields')
            for key in saved:
                same(computed[key], saved[key], f'{slug} comparison {key}')
    same(rows_total, 2591, 'Selected rows')
    same(requests, 4612, 'Measured requests')
    english_rows, english_predictions = verify_english()
    same(rows_total + english_rows, 2691, 'All selected dataset/language rows')
    same(requests + english_predictions, 4812, 'All represented model predictions')
    openthai_predictions = verify_openthai()
    same(requests + english_predictions + openthai_predictions, 7503, 'All three models represented predictions')
    check((ROOT / 'docs/results.md').read_text(encoding='utf-8') == render(), 'docs/results.md differs from archived JSON; regenerate it')
    verify_links()
    print('Verified: 3 source datasets / 4 dataset-language selections, 2,691 selected rows, 11 model runs / 7,503 represented predictions, paired CER statistics, pinned English/OpenThai provenance, exact WER profiles, data hashes, and documentation links.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f'Verification failed: {error}') from error
