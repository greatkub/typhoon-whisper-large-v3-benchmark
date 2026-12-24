# Archived Thai CER benchmark results

The new Thai/English WER evidence is in [the WER report](wer-results.md). This page preserves the original five-run Thai CER archive separately.

Generated from archived JSON with `python3 scripts/summarize.py --output docs/results.md`. No inference is run.

**3 datasets, 2,591 selected rows, 5 model runs, 4,612 successful measured requests.** Rows are not necessarily independent sentences, speakers, or conversations.

CER and latency are better when lower; processing speed is better when higher. The original normalized CER uses NFKC/lowercase and retains Unicode letters, marks, and numbers. It does not canonicalize number spelling.

The direct paired runs were recorded on 16 August 2026 with locally served models, vLLM BF16 on NVIDIA GB10 / DGX Spark, `language=th`, and `temperature=0`. The original FLEURS report identifies vLLM 0.21.0 NVIDIA build and FlashAttention 2.

## FLEURS Thai

1,021 selected rows, 12,318.480 seconds of audio.

| Metric | Typhoon Whisper large-v3 | OpenAI Whisper large-v3 |
|---|---:|---:|
| Raw CER ↓ | 10.087% | 10.080% |
| Normalized CER ↓ | 9.201% | 8.684% |
| Median request latency ↓ | 1.367 s | 1.314 s |
| p95 request latency ↓ | 2.435 s | 2.301 s |
| Real-time factor ↓ | 0.11924 | 0.11426 |
| Processing speed ↑ | 8.386× real time | 8.752× real time |
| Total timed requests ↓ | 1468.880 s | 1407.498 s |
| Successful / requested | 1,021/1,021 | 1,021/1,021 |

Source: [Typhoon predictions and timings](../data/results/fleurs-th/typhoon-whisper-large-v3.json), [OpenAI predictions and timings](../data/results/fleurs-th/openai-whisper-large-v3.json).

## TVSpeech

570 selected rows, 13,514.976 seconds of audio.

| Metric | Typhoon Whisper large-v3 | OpenAI Whisper large-v3 |
|---|---:|---:|
| Raw CER ↓ | 8.707% | Not evaluated |
| Normalized CER ↓ | 5.797% | Not evaluated |
| Median request latency ↓ | 2.677 s | Not evaluated |
| p95 request latency ↓ | 3.919 s | Not evaluated |
| Real-time factor ↓ | 0.10778 | Not evaluated |
| Processing speed ↑ | 9.278× real time | Not evaluated |
| Total timed requests ↓ | 1456.644 s | Not evaluated |
| Successful / requested | 570/570 | Not evaluated |

Source: [Typhoon predictions and timings](../data/results/tvspeech/typhoon-whisper-large-v3.json). There is no saved OpenAI baseline for this dataset.

## LOTUSDIS sample

1,000 selected rows, 1,714.210 seconds of audio.

| Metric | Typhoon Whisper large-v3 | OpenAI Whisper large-v3 |
|---|---:|---:|
| Raw CER ↓ | 50.807% | 62.862% |
| Normalized CER ↓ | 49.223% | 60.745% |
| Median request latency ↓ | 0.300 s | 0.288 s |
| p95 request latency ↓ | 0.598 s | 0.580 s |
| Real-time factor ↓ | 0.19947 | 0.20214 |
| Processing speed ↑ | 5.013× real time | 4.947× real time |
| Total timed requests ↓ | 341.932 s | 346.514 s |
| Successful / requested | 1,000/1,000 | 1,000/1,000 |

Source: [Typhoon predictions and timings](../data/results/lotusdis-1000/typhoon-whisper-large-v3.json), [OpenAI predictions and timings](../data/results/lotusdis-1000/openai-whisper-large-v3.json).

## Paired accuracy uncertainty

Reduction means **OpenAI CER − Typhoon CER**. Positive favors Typhoon. Each interval uses 10,000 paired clip-bootstrap resamples, seed `20260816`.

| Dataset | Typhoon CER reduction | Relative reduction | 95% interval | Typhoon wins / ties / losses |
|---|---:|---:|---:|---:|
| FLEURS Thai | -0.517 pp | -5.948% | [-1.095, +0.040] pp | 517 / 146 / 358 |
| LOTUSDIS sample | +11.521 pp | +18.967% | [+1.280, +21.870] pp | 498 / 250 / 252 |

FLEURS crosses zero: the run does not establish a clear accuracy winner at 95% confidence. LOTUSDIS supports lower Typhoon CER on this sample. Clip-level resampling does not model independent meetings or correlated microphone recordings.

Sources: [FLEURS comparison](../data/results/fleurs-th/comparison.json), [LOTUSDIS comparison](../data/results/lotusdis-1000/comparison.json).

## LOTUSDIS microphones and overlapping speech

All values below are normalized CER. Microphone and speaker groups are separate partitions of the same 1,000 selected rows.

| Group | Clips | Typhoon CER ↓ | OpenAI CER ↓ |
|---|---:|---:|---:|
| Lavalier (`lav123`) | 197 | 23.10% | 31.75% |
| Condenser (`con123`) | 206 | 33.95% | 31.74% |
| JBL (`jbl`) | 204 | 31.27% | 65.97% |
| Bluetooth 10 m (`bt10m`) | 197 | 77.47% | 87.62% |
| Bluetooth 3 m (`bt3m`) | 196 | 81.64% | 88.87% |
| Single speaker | 728 | 42.95% | 53.28% |
| Overlapping speech | 272 | 64.79% | 79.28% |

Both models still make many errors on distant microphones and overlapping speech. These are clip transcription scores, not speaker separation or diarization scores.

The [Typhoon analysis](../data/results/lotusdis-1000/typhoon-analysis.json) and [OpenAI analysis](../data/results/lotusdis-1000/openai-analysis.json) also contain raw CER, latency, RTF, and microphone-by-overlap subgroups.

## Scope and interpretation

- LOTUSDIS covers 1,000 of 27,580 test rows, evaluated clip by clip.
- Timing covers sequential complete-clip requests after warm-up, excluding dataset downloads, model loading, scoring, and between-request client work.
- The 100-clip FLEURS pilot is a subset of the full test split and is not duplicated in this archive.
- Later experimental Typhoon-like rescoring omitted OpenAI. These paired results keep the original shared scorer.
- Historical model revisions, an immutable image digest, and a full dependency lock were not recorded. New inference is a new measurement.

Read [what each benchmark is for](benchmarks-explained.md), [how the metrics work](metrics-and-methodology.md), or [how to reproduce the tests](reproduce.md).
