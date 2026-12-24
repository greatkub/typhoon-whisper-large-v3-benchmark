# WER benchmark results

| Test selection | Clips | Typhoon WER ↓ | OpenAI WER ↓ | OpenThai 2.1 WER ↓ |
|---|---:|---:|---:|---:|
| FLEURS Thai | 1,021 | 16.620% | 23.971% | 16.053% |
| TVSpeech | 570 | 10.907% | Not available | 12.978% |
| LOTUSDIS 1,000 | 1,000 | 59.735% | 78.778% | 41.667% |
| FLEURS English · 100-clip smoke test | 100 | 94.562% | 4.000% | 10.067% |

In the English sample, predictions containing Thai letters: **Typhoon 94/100**; **OpenAI 0/100**; **OpenThai 2.1 0/100**; references 0/100. These are observations for the pinned checkpoint/backend configurations, not blanket claims about every runtime or English use case.

The published collection contains **3 dataset sources, 4 test selections, two languages, and 2,691 selected rows**. 11 represented model runs contain 7,503 scored predictions. These counts exclude warm-up and do not count rows as independent meetings or speakers.

Legacy Thai WER is a rescore of five saved Typhoon/OpenAI inference files. OpenThai adds four new inference runs on the same selections: three Thai and one English. English remains one lightweight 100-clip FLEURS check, selected with seed `20260816`; the full upstream English test split has 647 rows.

The published Typhoon English file contains the unchanged first 100 predictions/timings from a completed 647-row run. Its top-level `selection_provenance` records the parent hash and selection method. OpenAI was run afresh on exactly those same 100 manifest rows. The larger Typhoon parent remains outside the published collection.

## What WER means

`WER = sum(substitutions + deletions + insertions) / sum(reference words)`

WER is computed from reference/prediction text, not converted from CER. Lower means fewer word edits. It is corpus-weighted, not the average of clip percentages, and can exceed 100% when predictions add many words.

Thai uses **PyThaiNLP 5.3.5 / pythainlp.newmm**, a pinned 62,101-word dictionary, and Unicode 15.0.0 in Python 3.12. English uses normalized whitespace tokens. Both apply the declared NFKC/lowercase/character-boundary profile. Digit spellings remain distinct from spoken numbers.

Thai dictionary SHA-256: `8352c25d3434dee36924c9eeddad948b102635aabe55c9295112a52d73cae339`

Original CER is retained in [the historical CER report](results.md). The observed FLEURS ranking can differ between CER and this WER profile; they count different units and apply different boundary rules. JiWER checks word-edit counts after the declared tokenization, not the linguistic validity of Thai word boundaries.

OpenThai uses the matched greedy decoding policy, `temperature=0`, and the selected language hint. This differs from its publisher-recommended beam-5 settings. Its official CER figures use another evaluation protocol and are not substituted for measurements here. [OpenThai protocol and source](openthai-benchmark.md).

## Word counts and errors

| Selection / model | Reference words | S | D | I | WER |
|---|---:|---:|---:|---:|---:|
| FLEURS Thai / Typhoon | 26,624 | 2,372 | 278 | 1,775 | 16.620% |
| FLEURS Thai / OpenAI | 26,624 | 3,403 | 538 | 2,441 | 23.971% |
| FLEURS Thai / OpenThai 2.1 | 26,624 | 2,182 | 553 | 1,539 | 16.053% |
| TVSpeech / Typhoon | 36,563 | 2,281 | 589 | 1,118 | 10.907% |
| TVSpeech / OpenThai 2.1 | 36,563 | 2,764 | 868 | 1,113 | 12.978% |
| LOTUSDIS 1,000 / Typhoon | 6,564 | 2,038 | 1,272 | 611 | 59.735% |
| LOTUSDIS 1,000 / OpenAI | 6,564 | 2,528 | 1,375 | 1,268 | 78.778% |
| LOTUSDIS 1,000 / OpenThai 2.1 | 6,564 | 1,407 | 427 | 901 | 41.667% |
| FLEURS English · 100-clip smoke test / Typhoon | 2,225 | 538 | 1,371 | 195 | 94.562% |
| FLEURS English · 100-clip smoke test / OpenAI | 2,225 | 60 | 20 | 9 | 4.000% |
| FLEURS English · 100-clip smoke test / OpenThai 2.1 | 2,225 | 140 | 17 | 67 | 10.067% |

## Paired uncertainty

Reduction = baseline WER − candidate WER for the pair named below. Positive values favor the candidate; negative values favor the baseline. Intervals resample matching clips and report percentage points.

| Paired selection | Candidate / baseline | WER reduction (points) | 95% bootstrap interval (points) | Interpretation on this profile |
|---|---|---:|---:|---|
| FLEURS Thai | Typhoon / OpenAI | +7.351 | [+6.305, +8.406] | Typhoon lower |
| LOTUSDIS 1,000 | Typhoon / OpenAI | +19.043 | [+5.590, +34.172] | Typhoon lower |
| FLEURS English · 100-clip smoke test | Typhoon / OpenAI | -90.562 | [-101.750, -80.896] | OpenAI lower |
| FLEURS Thai | OpenThai 2.1 / Typhoon | +0.567 | [-0.083, +1.226] | Difference inconclusive |
| FLEURS Thai | OpenThai 2.1 / OpenAI | +7.918 | [+6.949, +8.899] | OpenThai 2.1 lower |
| TVSpeech | OpenThai 2.1 / Typhoon | -2.070 | [-2.902, -1.153] | Typhoon lower |
| LOTUSDIS 1,000 | OpenThai 2.1 / Typhoon | +18.068 | [+5.998, +29.800] | OpenThai 2.1 lower |
| LOTUSDIS 1,000 | OpenThai 2.1 / OpenAI | +37.112 | [+21.974, +53.221] | OpenThai 2.1 lower |
| FLEURS English · 100-clip smoke test | OpenThai 2.1 / Typhoon | +84.494 | [+74.755, +95.840] | OpenThai 2.1 lower |
| FLEURS English · 100-clip smoke test | OpenThai 2.1 / OpenAI | -6.067 | [-8.514, -3.960] | OpenAI lower |

The scorer uses 10,000 paired-bootstrap draws with seed `20260816`. Related microphones, speakers, and sessions can make clip samples correlated; this is not a session-cluster interval or proof of future performance. The English sample is small and covers read speech. The Thai WER profile is a retrospective scoring choice.

## English output-language observation

In the English sample, predictions containing Thai letters: **Typhoon 94/100**; **OpenAI 0/100**; **OpenThai 2.1 0/100**; references 0/100. These are observations for the pinned checkpoint/backend configurations, not blanket claims about every runtime or English use case.

Requests used `language=en`. The original Typhoon/OpenAI pipeline audit checked the English decoder prefix and found no forced Thai language token. Output-language counts are calculated independently from each actual model result, including OpenThai.

## Character error rates using the original scorer

| Selection / model | Raw CER | Normalized CER |
|---|---:|---:|
| FLEURS Thai / Typhoon | 10.087% | 9.201% |
| FLEURS Thai / OpenAI | 10.080% | 8.684% |
| FLEURS Thai / OpenThai 2.1 | 9.538% | 7.965% |
| TVSpeech / Typhoon | 8.707% | 5.797% |
| TVSpeech / OpenThai 2.1 | 10.784% | 7.200% |
| LOTUSDIS 1,000 / Typhoon | 50.807% | 49.223% |
| LOTUSDIS 1,000 / OpenAI | 62.862% | 60.745% |
| LOTUSDIS 1,000 / OpenThai 2.1 | 32.218% | 32.182% |
| FLEURS English · 100-clip smoke test / Typhoon | 101.800% | 111.534% |
| FLEURS English · 100-clip smoke test / OpenAI | 3.991% | 2.098% |
| FLEURS English · 100-clip smoke test / OpenThai 2.1 | 5.669% | 5.735% |

These use the existing scorer without an added canonical normalizer. New comparisons verify matching references, order, and durations. Historical Thai sources lacking a model/dataset pin are not retrospectively claimed to have recorded one; the comparison metadata documents that reconciliation.

## Observed request timing

| Selection / model | Median seconds | p95 seconds | Real-time factor ↓ |
|---|---:|---:|---:|
| FLEURS Thai / Typhoon | 1.367 | 2.435 | 0.1192 |
| FLEURS Thai / OpenAI | 1.314 | 2.301 | 0.1143 |
| FLEURS Thai / OpenThai 2.1 | 0.362 | 0.615 | 0.0320 |
| TVSpeech / Typhoon | 2.677 | 3.919 | 0.1078 |
| TVSpeech / OpenThai 2.1 | 0.630 | 0.889 | 0.0258 |
| LOTUSDIS 1,000 / Typhoon | 0.300 | 0.598 | 0.1995 |
| LOTUSDIS 1,000 / OpenAI | 0.288 | 0.580 | 0.2021 |
| LOTUSDIS 1,000 / OpenThai 2.1 | 0.141 | 0.206 | 0.0873 |
| FLEURS English · 100-clip smoke test / Typhoon | 1.036 | 5.174 | 0.1405 |
| FLEURS English · 100-clip smoke test / OpenAI | 0.427 | 0.627 | 0.0446 |
| FLEURS English · 100-clip smoke test / OpenThai 2.1 | 0.185 | 0.228 | 0.0188 |

Timings are sequential request measurements after warm-up. The new English and all OpenThai runs used a shared GB10/DGX Spark host. Historical baselines ran on different dates and background loads; these observations do not establish isolated capacity, concurrent-user throughput, or streaming latency.

## Inspect and reproduce the evidence

- [Thai WER index and profiles](../data/derived/wer-thai/summary.json)
- [English WER index and profiles](../data/derived/wer-english/summary.json)
- [OpenThai Thai WER](../data/derived/wer-openthai-thai/summary.json) and [English WER](../data/derived/wer-openthai-english/summary.json)
- [OpenThai paired WER/CER comparisons](../data/derived/openthai-comparisons/summary.json) and [its run environment](../data/runs/2026-12-24/openthai-2.1/environment.json)
- [JiWER validation](../data/derived/wer-validation.json)
- [English selection](../data/manifests/fleurs-en-us.json) and [recorded environment](../data/runs/2026-12-24/fleurs-en-us/environment.json)
- [Artifact hashes](../data/ARTIFACTS.sha256), [reproduction commands](reproduce.md), and [data provenance](data-provenance.md)

Raw prediction sources used by this report:

- [FLEURS Thai / typhoon-ai/typhoon-whisper-large-v3](../data/results/fleurs-th/typhoon-whisper-large-v3.json) — SHA-256 `1d7c46a7400638d5c40dc46e05a3b085293f61e708cdb7cf1c542cc402348858`
- [FLEURS Thai / openai/whisper-large-v3](../data/results/fleurs-th/openai-whisper-large-v3.json) — SHA-256 `33a90bfba0fbd7757bc9410d17a84ea631c749a0e4ea5d9875e129a604b2b31c`
- [FLEURS Thai / iapp/OpenThai2.1-ASR-Offline-20261212](../data/runs/2026-12-24/openthai-2.1/fleurs-th.json) — SHA-256 `f399b21d77c4c203c514b65a4e92f6ea292ddbaa5f9e25fb300e276dbddd8198`
- [TVSpeech / typhoon-ai/typhoon-whisper-large-v3](../data/results/tvspeech/typhoon-whisper-large-v3.json) — SHA-256 `ec2f636629640c8a9a9ad6e076e2817ad31a181ce22e1da3f83fcd0f3513c3ed`
- [TVSpeech / iapp/OpenThai2.1-ASR-Offline-20261212](../data/runs/2026-12-24/openthai-2.1/tvspeech.json) — SHA-256 `494173b7aebadd7b3d9843f27270fd8c5563d3cb903371e1a632931ff46909f1`
- [LOTUSDIS 1,000 / typhoon-ai/typhoon-whisper-large-v3](../data/results/lotusdis-1000/typhoon-whisper-large-v3.json) — SHA-256 `e676036333f2f84117d52ebf77faf05be060c8a858d79c98b0859624ce022ab7`
- [LOTUSDIS 1,000 / openai/whisper-large-v3](../data/results/lotusdis-1000/openai-whisper-large-v3.json) — SHA-256 `a69ff3b3dfc5ce79ae57f9ecfe9c9eb1b3ab66ba6d6aff51841981d88c38234c`
- [LOTUSDIS 1,000 / iapp/OpenThai2.1-ASR-Offline-20261212](../data/runs/2026-12-24/openthai-2.1/lotusdis-1000.json) — SHA-256 `70fef6b4d5f125702df4c7edea195af2ff0f1598286b6df2cb785594e5cd9adc`
- [FLEURS English · 100-clip smoke test / typhoon-ai/typhoon-whisper-large-v3](../data/runs/2026-12-24/fleurs-en-us/typhoon-whisper-large-v3.json) — SHA-256 `41fa49b0c6ebe73cc86c7b6bb2f0802f4147660eb08ee10bc6a7e889a44dcadf`
- [FLEURS English · 100-clip smoke test / openai/whisper-large-v3](../data/runs/2026-12-24/fleurs-en-us/openai-whisper-large-v3.json) — SHA-256 `1b97fc0e04c5fe453c0d014da10987fefb474670a105edb3d90c32bd8f8ea745`
- [FLEURS English · 100-clip smoke test / iapp/OpenThai2.1-ASR-Offline-20261212](../data/runs/2026-12-24/openthai-2.1/fleurs-en-us.json) — SHA-256 `eafb6be6eecd097e6b4fe11aa15bc9a137f5281538cd3541e951ce90413d7e90`
