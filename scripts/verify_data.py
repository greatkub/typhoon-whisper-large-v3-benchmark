#!/usr/bin/env python3
"""Verify the archived selections, metrics, paired statistics, and artifact hashes."""
from __future__ import annotations
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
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
        check(isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), f'{label}: {actual} != {expected}')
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
    actual = {str(path.relative_to(ROOT)) for path in (ROOT / 'data').rglob('*.json')}
    check(recorded == actual, 'Data JSON inventory differs from ARTIFACTS.sha256')


def verify_links() -> None:
    for source in ROOT.rglob('*.md'):
        if '.git' in source.parts:
            continue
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
    check((ROOT / 'docs/results.md').read_text(encoding='utf-8') == render(), 'docs/results.md differs from archived JSON; regenerate it')
    verify_links()
    print('Verified: 3 datasets, 2,591 rows, 5 model runs, 4,612 requests, 2 paired comparisons, data hashes, and documentation links.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f'Verification failed: {error}') from error
