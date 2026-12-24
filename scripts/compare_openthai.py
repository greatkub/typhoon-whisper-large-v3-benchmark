#!/usr/bin/env python3
"""Generate seven paired OpenThai comparisons from saved predictions only."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

from openthai_archive import (ROOT, SELECTIONS, OPENTHAI_MODEL_ID, baseline_paths,
                              manifest_for, openthai_paths, read_json,
                              reconcile_revisions, require, validate_run,
                              validate_wer_source, verify_environment)
import compare
import scoring
from rescore_wer import compare_wer

TYPHOON = 'typhoon-ai/typhoon-whisper-large-v3'
OPENAI = 'openai/whisper-large-v3'


def generate_artifacts(*, bootstrap_iterations: int = 10000, seed: int = 20260816) -> dict[str, Any]:
    environment = verify_environment()
    outputs: dict[str, Any] = {}
    index = []
    for selection in SELECTIONS:
        manifest = manifest_for(selection)
        candidate_path, candidate_wer_path = openthai_paths(selection)
        candidate, candidate_hash = read_json(candidate_path)
        candidate_wer, _ = read_json(candidate_wer_path)
        validate_run(candidate, manifest, OPENTHAI_MODEL_ID, selection['language'], require_revision=True)
        validate_wer_source(candidate_wer, candidate_path, candidate_hash, manifest, OPENTHAI_MODEL_ID, selection['language'])
        baselines = [TYPHOON] if selection['key'] == 'tvspeech' else [TYPHOON, OPENAI]
        for baseline_id in baselines:
            baseline_path, baseline_wer_path = baseline_paths(selection, baseline_id)
            baseline, baseline_hash = read_json(baseline_path)
            baseline_wer, _ = read_json(baseline_wer_path)
            validate_run(baseline, manifest, baseline_id, selection['language'], require_revision=False)
            validate_wer_source(baseline_wer, baseline_path, baseline_hash, manifest, baseline_id, selection['language'])
            left, right, reconciliation = reconcile_revisions(candidate, baseline, manifest)
            cer = compare.compare_payloads(left, right, bootstrap_iterations=bootstrap_iterations, seed=seed)
            left_wer = {**candidate_wer, 'summary': {**candidate_wer['summary'], 'dataset_revision': manifest['dataset_revision']}}
            right_wer = {**baseline_wer, 'summary': {**baseline_wer['summary'], 'dataset_revision': manifest['dataset_revision']}}
            wer = compare_wer(left_wer, right_wer, bootstrap_iterations=bootstrap_iterations, seed=seed)
            common = {
                'dataset': manifest['dataset'], 'dataset_config': manifest.get('dataset_config'),
                'dataset_split': manifest['dataset_split'], 'language': selection['language'],
                'candidate': OPENTHAI_MODEL_ID, 'baseline': baseline_id,
                'candidate_model_revision': environment['model_revision'],
                'candidate_result_path': str(candidate_path.relative_to(ROOT)), 'candidate_result_sha256': candidate_hash,
                'baseline_result_path': str(baseline_path.relative_to(ROOT)), 'baseline_result_sha256': baseline_hash,
                'revision_reconciliation': reconciliation,
                'timing_note': 'Separate recorded runs and dates/background loads; timing is observational rather than a controlled model-only capacity comparison.',
            }
            dataset_slug = 'fleurs-en' if selection['language'] == 'en' else selection['key']
            baseline_slug = 'typhoon' if baseline_id == TYPHOON else 'openai'
            for metric, result in [('cer', cer), ('wer', wer)]:
                name = f'{dataset_slug}-openthai-vs-{baseline_slug}-{metric}.json'
                outputs[name] = {**result, **common, 'metric': metric}
                if metric == 'cer':
                    outputs[name].update(schema_version=1, artifact_type='paired-character-error-comparison')
                fields = ['paired_samples', 'candidate_wer', 'baseline_wer', 'wer_absolute_reduction',
                          'wer_relative_reduction', 'wer_reduction_bootstrap_95_ci'] if metric == 'wer' else [
                          'paired_samples', 'candidate_normalized_cer', 'baseline_normalized_cer',
                          'normalized_cer_absolute_reduction', 'normalized_cer_relative_reduction',
                          'normalized_cer_reduction_bootstrap_95_ci']
                index.append({'file': name, 'metric': metric,
                              **{key: common[key] for key in ['dataset', 'dataset_config', 'language', 'candidate', 'baseline']},
                              **{key: result[key] for key in fields}})
    outputs['summary.json'] = {
        'schema_version': 1, 'artifact_type': 'openthai-paired-comparison-index',
        'model': OPENTHAI_MODEL_ID, 'pair_count': len(index) // 2,
        'comparisons': index,
        'note': 'OpenThai is the candidate. Positive baseline-minus-candidate reductions favor OpenThai. TVSpeech has only the saved Typhoon baseline; no OpenAI result is invented.',
        'historical_revision_note': 'Unknown historical Thai dataset revisions are reconciled only in temporary comparison copies after exact selection/reference and duration checks; audio-byte identity is not claimed.',
    }
    require(len(index) == 14, 'Expected seven paired CER/WER comparisons')
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/derived/openthai-comparisons')
    parser.add_argument('--check', action='store_true', help='Recompute existing comparisons and write nothing')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if any(args.output_dir.resolve().is_relative_to((ROOT / 'data' / name).resolve())
           for name in ['results', 'runs', 'manifests']):
        parser.error('Comparison outputs must not replace raw data or manifests')
    # Identical edit-distance memoization saves repeated historical rescoring;
    # scores, normalization and bootstrap ordering are unchanged.
    distance = lru_cache(maxsize=30000)(scoring.edit_distance)
    scoring.edit_distance = distance
    compare.edit_distance = distance
    try:
        outputs = generate_artifacts()
        texts = {name: json.dumps(value, ensure_ascii=False, indent=2) + '\n' for name, value in outputs.items()}
        if args.check:
            for name, text in texts.items():
                require((args.output_dir / name).read_text(encoding='utf-8') == text,
                        f'OpenThai comparison differs: {name}')
            print('Verified 7 OpenThai paired comparisons (CER and WER; 10,000 bootstrap iterations each)')
        else:
            require(args.overwrite or not any((args.output_dir / name).exists() for name in texts),
                    'OpenThai comparisons exist; choose --check, a new directory, or --overwrite')
            args.output_dir.mkdir(parents=True, exist_ok=True)
            for name, text in texts.items():
                (args.output_dir / name).write_text(text, encoding='utf-8')
            print(f'Wrote 14 paired CER/WER artifacts and comparison index to {args.output_dir}')
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f'OpenThai comparison failed: {error}') from error


if __name__ == '__main__':
    main()
