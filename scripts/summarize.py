#!/usr/bin/env python3
"""Print a report from archived JSON, without dependencies or inference."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/results'
NAMES = [('fleurs-th', 'FLEURS Thai'), ('tvspeech', 'TVSpeech'), ('lotusdis-1000', 'LOTUSDIS sample')]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def render() -> str:
    lines = ['# Archived Thai CER benchmark results', '',
        'The new Thai/English WER evidence is in [the WER report](wer-results.md). This page preserves the original five-run Thai CER archive separately.', '',
        'Generated from archived JSON with `python3 scripts/summarize.py --output docs/results.md`. No inference is run.', '',
        '**3 datasets, 2,591 selected rows, 5 model runs, 4,612 successful measured requests.** Rows are not necessarily independent sentences, speakers, or conversations.', '',
        'CER and latency are better when lower; processing speed is better when higher. The original normalized CER uses NFKC/lowercase and retains Unicode letters, marks, and numbers. It does not canonicalize number spelling.', '',
        'The direct paired runs were recorded on 16 August 2026 with locally served models, vLLM BF16 on NVIDIA GB10 / DGX Spark, `language=th`, and `temperature=0`. The original FLEURS report identifies vLLM 0.21.0 NVIDIA build and FlashAttention 2.', '']
    metrics = [
        ('Raw CER ↓', 'raw_cer', lambda x: f'{x*100:.3f}%'),
        ('Normalized CER ↓', 'normalized_cer', lambda x: f'{x*100:.3f}%'),
        ('Median request latency ↓', 'latency_p50_seconds', lambda x: f'{x:.3f} s'),
        ('p95 request latency ↓', 'latency_p95_seconds', lambda x: f'{x:.3f} s'),
        ('Real-time factor ↓', 'real_time_factor', lambda x: f'{x:.5f}'),
        ('Processing speed ↑', 'audio_seconds_per_wall_second', lambda x: f'{x:.3f}× real time'),
        ('Total timed requests ↓', 'total_request_seconds', lambda x: f'{x:.3f} s')]
    for slug, title in NAMES:
        a = load(DATA / slug / 'typhoon-whisper-large-v3.json')['summary']
        baseline = DATA / slug / 'openai-whisper-large-v3.json'
        b = load(baseline)['summary'] if baseline.exists() else None
        lines += [f'## {title}', '', f"{a['successful_samples']:,} selected rows, {a['total_audio_seconds']:,.3f} seconds of audio.", '',
            '| Metric | Typhoon Whisper large-v3 | OpenAI Whisper large-v3 |', '|---|---:|---:|']
        for label, key, fmt in metrics:
            other = fmt(b[key]) if b else 'Not evaluated'
            lines.append(f'| {label} | {fmt(a[key])} | {other} |')
        other = f"{b['successful_samples']:,}/{b['requested_samples']:,}" if b else 'Not evaluated'
        lines += [f"| Successful / requested | {a['successful_samples']:,}/{a['requested_samples']:,} | {other} |", '',
            f'Source: [Typhoon predictions and timings](../data/results/{slug}/typhoon-whisper-large-v3.json)' +
            (f', [OpenAI predictions and timings](../data/results/{slug}/openai-whisper-large-v3.json).' if b else '. There is no saved OpenAI baseline for this dataset.'), '']
    lines += ['## Paired accuracy uncertainty', '',
        'Reduction means **OpenAI CER − Typhoon CER**. Positive favors Typhoon. Each interval uses 10,000 paired clip-bootstrap resamples, seed `20260816`.', '',
        '| Dataset | Typhoon CER reduction | Relative reduction | 95% interval | Typhoon wins / ties / losses |', '|---|---:|---:|---:|---:|']
    for slug, title in (NAMES[0], NAMES[2]):
        d = load(DATA / slug / 'comparison.json')
        low, high = d['normalized_cer_reduction_bootstrap_95_ci']
        lines.append(f"| {title} | {d['normalized_cer_absolute_reduction']*100:+.3f} pp | {d['normalized_cer_relative_reduction']*100:+.3f}% | [{low*100:+.3f}, {high*100:+.3f}] pp | {d['candidate_wins']} / {d['ties']} / {d['candidate_losses']} |")
    lines += ['', 'FLEURS crosses zero: the run does not establish a clear accuracy winner at 95% confidence. LOTUSDIS supports lower Typhoon CER on this sample. Clip-level resampling does not model independent meetings or correlated microphone recordings.', '',
        'Sources: [FLEURS comparison](../data/results/fleurs-th/comparison.json), [LOTUSDIS comparison](../data/results/lotusdis-1000/comparison.json).', '',
        '## LOTUSDIS microphones and overlapping speech', '',
        'All values below are normalized CER. Microphone and speaker groups are separate partitions of the same 1,000 selected rows.', '',
        '| Group | Clips | Typhoon CER ↓ | OpenAI CER ↓ |', '|---|---:|---:|---:|']
    a = load(DATA / 'lotusdis-1000/typhoon-analysis.json')
    b = load(DATA / 'lotusdis-1000/openai-analysis.json')
    groups = [('by_mic', 'lav123', 'Lavalier (`lav123`)'), ('by_mic', 'con123', 'Condenser (`con123`)'),
        ('by_mic', 'jbl', 'JBL (`jbl`)'), ('by_mic', 'bt10m', 'Bluetooth 10 m (`bt10m`)'),
        ('by_mic', 'bt3m', 'Bluetooth 3 m (`bt3m`)'), ('by_overlap', 'single_speaker', 'Single speaker'),
        ('by_overlap', 'overlap', 'Overlapping speech')]
    for field, key, label in groups:
        x, y = a[field][key], b[field][key]
        lines.append(f"| {label} | {x['samples']} | {x['normalized_cer']*100:.2f}% | {y['normalized_cer']*100:.2f}% |")
    lines += ['', 'Both models still make many errors on distant microphones and overlapping speech. These are clip transcription scores, not speaker separation or diarization scores.', '',
        'The [Typhoon analysis](../data/results/lotusdis-1000/typhoon-analysis.json) and [OpenAI analysis](../data/results/lotusdis-1000/openai-analysis.json) also contain raw CER, latency, RTF, and microphone-by-overlap subgroups.', '',
        '## Scope and interpretation', '',
        '- LOTUSDIS covers 1,000 of 27,580 test rows, evaluated clip by clip.',
        '- Timing covers sequential complete-clip requests after warm-up, excluding dataset downloads, model loading, scoring, and between-request client work.',
        '- The 100-clip FLEURS pilot is a subset of the full test split and is not duplicated in this archive.',
        '- Later experimental Typhoon-like rescoring omitted OpenAI. These paired results keep the original shared scorer.',
        '- Historical model revisions, an immutable image digest, and a full dependency lock were not recorded. New inference is a new measurement.', '',
        'Read [what each benchmark is for](benchmarks-explained.md), [how the metrics work](metrics-and-methodology.md), or [how to reproduce the tests](reproduce.md).', '']
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    content = render()
    if args.check:
        if (ROOT / 'docs/results.md').read_text(encoding='utf-8') != content:
            raise SystemExit('docs/results.md is out of date; regenerate with --output docs/results.md')
        print('docs/results.md matches the archived JSON.')
    elif args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding='utf-8')
        print(f'Wrote {args.output}')
    else:
        print(content, end='')


if __name__ == '__main__':
    main()
