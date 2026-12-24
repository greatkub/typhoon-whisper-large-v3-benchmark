#!/usr/bin/env python3
"""Render the measured WER report and README table; standard library only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('typhoon-ai/typhoon-whisper-large-v3', 'openai/whisper-large-v3',
          'iapp/OpenThai2.1-ASR-Offline-20261212')
NAMES = dict(zip(MODELS, ('Typhoon', 'OpenAI', 'OpenThai 2.1')))
INDEXES = [('wer-thai', 'th', 5), ('wer-english', 'en', 2),
           ('wer-openthai-thai', 'th', 3), ('wer-openthai-english', 'en', 1)]
CASES = [('FLEURS Thai', 'google/fleurs', 'th_th', 'fleurs-th'),
         ('TVSpeech', 'typhoon-ai/TVSpeech', None, 'tvspeech'),
         ('LOTUSDIS 1,000', 'nectec/LOTUSDIS', None, 'lotusdis-1000'),
         ('FLEURS English · 100-clip smoke test', 'google/fleurs', 'en_us', 'fleurs-en-us')]
START, END = '<!-- WER-SUMMARY:START -->', '<!-- WER-SUMMARY:END -->'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def has_thai_letters(text):
    return any('\u0e00' <= ch <= '\u0e7f' and unicodedata.category(ch).startswith('L') for ch in text)


def generate():
    indexes = [read(ROOT / f'data/derived/{folder}/summary.json') for folder, language, count in INDEXES]
    rows = []
    for index, (folder, language, count) in zip(indexes, INDEXES):
        if index['scoring_profile']['language'] != language:
            raise ValueError('WER profile language differs from its source directory')
        if len(index['results']) != count:
            raise ValueError(f'{folder} needs {count} complete model results')
        reference_profile = indexes[0 if language == 'th' else 1]
        if index['scoring_profile'] != reference_profile['scoring_profile']:
            raise ValueError('OpenThai must retain the frozen WER profile for its language')
        for result in index['results']:
            source = (ROOT / result['source_path']).resolve()
            if not source.is_relative_to(ROOT):
                raise ValueError('Report source must be inside the repository')
            content = source.read_bytes()
            if hashlib.sha256(content).hexdigest() != result['source_sha256']:
                raise ValueError(f'Changed source: {result["source_path"]}')
            payload = json.loads(content)
            if payload['summary']['failed_samples'] or payload['summary']['successful_samples'] != result['samples']:
                raise ValueError('A WER report requires complete successful source predictions')
            rows.append((result, payload))
    table = ['| Test selection | Clips | Typhoon WER ↓ | OpenAI WER ↓ | OpenThai 2.1 WER ↓ |', '|---|---:|---:|---:|---:|']
    ordered = []
    manifests = []
    for name, dataset, config, slug in CASES:
        manifest = read(ROOT / f'data/manifests/{slug}.json')
        manifests.append(manifest)
        selected = [(r, p) for r, p in rows if (r['dataset'], r.get('dataset_config')) == (dataset, config)]
        expected_models = (MODELS[0], MODELS[2]) if slug == 'tvspeech' else MODELS
        if {r['model'] for r, p in selected} != set(expected_models):
            raise ValueError(f'Missing or unexpected model for {name}')
        by_model = {}
        for result, payload in selected:
            if [r['dataset_index'] for r in payload['samples']] != manifest['indices']:
                raise ValueError(f'Source selection differs from {slug} manifest')
            if result['samples'] != manifest['sample_count']:
                raise ValueError('Selection count mismatch')
            by_model[result['model']] = (result, payload)
        for model in expected_models:
            ordered.append((name, *by_model[model]))
        values = {model: f"{r['wer'] * 100:.3f}%" for model, (r, p) in by_model.items()}
        table.append(f"| {name} | {manifest['sample_count']:,} | {values[MODELS[0]]} | {values.get(MODELS[1], 'Not available')} | {values[MODELS[2]]} |")
    if manifests[-1]['sample_count'] != 100:
        raise ValueError('The published English smoke benchmark must contain exactly 100 rows')
    english = [(r, p) for r, p in rows if r['language'] == 'en']
    language_counts = {r['model']: (sum(has_thai_letters(x['hypothesis']) for x in p['samples']),
                                      sum(has_thai_letters(x['reference']) for x in p['samples'])) for r, p in english}
    n_english = manifests[-1]['sample_count']
    ref_thai = language_counts[MODELS[0]][1]
    observation = 'In the English sample, predictions containing Thai letters: ' + '; '.join(
        f"**{NAMES[model]} {language_counts[model][0]}/{n_english}**" for model in MODELS)
    observation += f"; references {ref_thai}/{n_english}. These are observations for the pinned checkpoint/backend configurations, not blanket claims about every runtime or English use case."
    main = '\n'.join(table) + '\n\n' + observation
    profile = indexes[0]['scoring_profile']
    report = ['# WER benchmark results', '', main, '',
        f"The published collection contains **{len({m['dataset'] for m in manifests})} dataset sources, {len(manifests)} test selections, two languages, and {sum(m['sample_count'] for m in manifests):,} selected rows**. {len(rows)} represented model runs contain {sum(r['samples'] for r,p in rows):,} scored predictions. These counts exclude warm-up and do not count rows as independent meetings or speakers.", '',
        'Legacy Thai WER is a rescore of five saved Typhoon/OpenAI inference files. OpenThai adds four new inference runs on the same selections: three Thai and one English. English remains one lightweight 100-clip FLEURS check, selected with seed `20260816`; the full upstream English test split has 647 rows.', '',
        'The published Typhoon English file contains the unchanged first 100 predictions/timings from a completed 647-row run. Its top-level `selection_provenance` records the parent hash and selection method. OpenAI was run afresh on exactly those same 100 manifest rows. The larger Typhoon parent remains outside the published collection.', '',
        '## What WER means', '',
        '`WER = sum(substitutions + deletions + insertions) / sum(reference words)`', '',
        'WER is computed from reference/prediction text, not converted from CER. Lower means fewer word edits. It is corpus-weighted, not the average of clip percentages, and can exceed 100% when predictions add many words.', '',
        f"Thai uses **PyThaiNLP {profile['engine_version']} / {profile['engine']}**, a pinned {profile['dictionary_word_count']:,}-word dictionary, and Unicode {profile['unicode_version']} in Python 3.12. English uses normalized whitespace tokens. Both apply the declared NFKC/lowercase/character-boundary profile. Digit spellings remain distinct from spoken numbers.", '',
        f"Thai dictionary SHA-256: `{profile['dictionary_sha256']}`", '',
        'Original CER is retained in [the historical CER report](results.md). The observed FLEURS ranking can differ between CER and this WER profile; they count different units and apply different boundary rules. JiWER checks word-edit counts after the declared tokenization, not the linguistic validity of Thai word boundaries.', '',
        'OpenThai uses the matched greedy decoding policy, `temperature=0`, and the selected language hint. This differs from its publisher-recommended beam-5 settings. Its official CER figures use another evaluation protocol and are not substituted for measurements here. [OpenThai protocol and source](openthai-benchmark.md).', '',
        '## Word counts and errors', '',
        '| Selection / model | Reference words | S | D | I | WER |', '|---|---:|---:|---:|---:|---:|']
    for name, result, payload in ordered:
        model = NAMES[result['model']]
        report.append(f"| {name} / {model} | {result['reference_words']:,} | {result['substitutions']:,} | {result['deletions']:,} | {result['insertions']:,} | {result['wer']*100:.3f}% |")
    report += ['', '## Paired uncertainty', '',
        'Reduction = baseline WER − candidate WER for the pair named below. Positive values favor the candidate; negative values favor the baseline. Intervals resample matching clips and report percentage points.', '',
        '| Paired selection | Candidate / baseline | WER reduction (points) | 95% bootstrap interval (points) | Interpretation on this profile |', '|---|---|---:|---:|---|']
    comparison_rows = []
    for index in indexes[:2]:
        comparison_rows.extend({**comparison, 'candidate': MODELS[0], 'baseline': MODELS[1]} for comparison in index['comparisons'])
    openthai_comparisons = read(ROOT / 'data/derived/openthai-comparisons/summary.json')
    new_pairs = [comparison for comparison in openthai_comparisons['comparisons'] if comparison['metric'] == 'wer']
    if len(new_pairs) != 7:
        raise ValueError('OpenThai needs all seven completed WER pairs')
    comparison_rows.extend(new_pairs)
    for comparison in comparison_rows:
        name = next(name for name, ds, cfg, slug in CASES if (ds, cfg) == (comparison['dataset'], comparison.get('dataset_config')))
        low, high = comparison['wer_reduction_bootstrap_95_ci']
        candidate, baseline = NAMES[comparison['candidate']], NAMES[comparison['baseline']]
        meaning = candidate + ' lower' if low > 0 else baseline + ' lower' if high < 0 else 'Difference inconclusive'
        report.append(f"| {name} | {candidate} / {baseline} | {comparison['wer_absolute_reduction']*100:+.3f} | [{low*100:+.3f}, {high*100:+.3f}] | {meaning} |")
    report += ['', 'The scorer uses 10,000 paired-bootstrap draws with seed `20260816`. Related microphones, speakers, and sessions can make clip samples correlated; this is not a session-cluster interval or proof of future performance. The English sample is small and covers read speech. The Thai WER profile is a retrospective scoring choice.', '',
        '## English output-language observation', '', observation, '',
        'Requests used `language=en`. The original Typhoon/OpenAI pipeline audit checked the English decoder prefix and found no forced Thai language token. Output-language counts are calculated independently from each actual model result, including OpenThai.', '',
        '## Character error rates using the original scorer', '',
        '| Selection / model | Raw CER | Normalized CER |', '|---|---:|---:|']
    for name, result, payload in ordered:
        s = payload['summary']
        report.append(f"| {name} / {NAMES[result['model']]} | {s['raw_cer']*100:.3f}% | {s['normalized_cer']*100:.3f}% |")
    report += ['', 'These use the existing scorer without an added canonical normalizer. New comparisons verify matching references, order, and durations. Historical Thai sources lacking a model/dataset pin are not retrospectively claimed to have recorded one; the comparison metadata documents that reconciliation.', '',
        '## Observed request timing', '',
        '| Selection / model | Median seconds | p95 seconds | Real-time factor ↓ |', '|---|---:|---:|---:|']
    for name, result, payload in ordered:
        model = NAMES[result['model']]
        s = payload['summary']
        report.append(f"| {name} / {model} | {s['latency_p50_seconds']:.3f} | {s['latency_p95_seconds']:.3f} | {s['real_time_factor']:.4f} |")
    report += ['', 'Timings are sequential request measurements after warm-up. The new English and all OpenThai runs used a shared GB10/DGX Spark host. Historical baselines ran on different dates and background loads; these observations do not establish isolated capacity, concurrent-user throughput, or streaming latency.', '',
        '## Inspect and reproduce the evidence', '',
        '- [Thai WER index and profiles](../data/derived/wer-thai/summary.json)',
        '- [English WER index and profiles](../data/derived/wer-english/summary.json)',
        '- [OpenThai Thai WER](../data/derived/wer-openthai-thai/summary.json) and [English WER](../data/derived/wer-openthai-english/summary.json)',
        '- [OpenThai paired WER/CER comparisons](../data/derived/openthai-comparisons/summary.json) and [its run environment](../data/runs/2026-12-24/openthai-2.1/environment.json)',
        '- [JiWER validation](../data/derived/wer-validation.json)',
        '- [English selection](../data/manifests/fleurs-en-us.json) and [recorded environment](../data/runs/2026-12-24/fleurs-en-us/environment.json)',
        '- [Artifact hashes](../data/ARTIFACTS.sha256), [reproduction commands](reproduce.md), and [data provenance](data-provenance.md)', '',
        'Raw prediction sources used by this report:', '']
    for name, result, payload in ordered:
        report.append(f"- [{name} / {result['model']}](../{result['source_path']}) — SHA-256 `{result['source_sha256']}`")
    report.append('')
    readme = (ROOT/'README.md').read_text(encoding='utf-8')
    if readme.count(START) != 1 or readme.count(END) != 1:
        raise ValueError('README needs exactly one WER summary marker pair')
    readme = re.sub(re.escape(START) + r'.*?' + re.escape(END), START+'\n'+main+'\n'+END, readme, flags=re.S)
    return '\n'.join(report), readme


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify deterministic report and README; write nothing')
    args = parser.parse_args()
    try:
        report, readme = generate()
        for path, text in [(ROOT/'docs/wer-results.md', report), (ROOT/'README.md', readme)]:
            if args.check:
                if path.read_text(encoding='utf-8') != text:
                    raise ValueError(f'{path.name} differs from measured WER; regenerate it')
            else:
                path.write_text(text, encoding='utf-8')
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(str(error)) from error
    print('WER report and README verified.' if args.check else 'Rendered WER report and README from measured JSON.')


if __name__ == '__main__':
    main()
