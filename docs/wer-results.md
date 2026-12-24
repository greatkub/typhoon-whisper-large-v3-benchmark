# WER benchmark results

| Test selection | Clips | Typhoon WER ↓ | OpenAI WER ↓ |
|---|---:|---:|---:|
| FLEURS Thai | 1,021 | 16.620% | 23.971% |
| TVSpeech | 570 | 10.907% | Not available |
| LOTUSDIS 1,000 | 1,000 | 59.735% | 78.778% |
| FLEURS English · 100-clip smoke test | 100 | 94.562% | 4.000% |

In the 100 English clips, **94/100 Typhoon predictions contain Thai letters**, compared with 0/100 OpenAI predictions and 0/100 references. This describes the pinned checkpoint/backend in this run; it is not a blanket claim about every runtime or English use case.

The published collection contains **3 dataset sources, 4 test selections, two languages, and 2,691 selected rows**. Seven represented model runs contain 4,812 scored predictions. These counts exclude warm-up and do not count rows as independent meetings or speakers.

Thai WER is a rescore of five saved inference files. No new Thai inference was run to obtain it. English is one lightweight 100-clip FLEURS check, selected by the fixed shuffled order with seed `20260816`; the full upstream English test split has 647 rows.

The published Typhoon English file contains the unchanged first 100 predictions/timings from a completed 647-row run. Its top-level `selection_provenance` records the parent hash and selection method. OpenAI was run afresh on exactly those same 100 manifest rows. The larger Typhoon parent remains outside the published collection.

## What WER means

`WER = sum(substitutions + deletions + insertions) / sum(reference words)`

WER is computed from reference/prediction text, not converted from CER. Lower means fewer word edits. It is corpus-weighted, not the average of clip percentages, and can exceed 100% when predictions add many words.

Thai uses **PyThaiNLP 5.3.5 / pythainlp.newmm**, a pinned 62,101-word dictionary, and Unicode 15.0.0 in Python 3.12. English uses normalized whitespace tokens. Both apply the declared NFKC/lowercase/character-boundary profile. Digit spellings remain distinct from spoken numbers.

Thai dictionary SHA-256: `8352c25d3434dee36924c9eeddad948b102635aabe55c9295112a52d73cae339`

Original CER is retained in [the historical CER report](results.md). The observed FLEURS ranking can differ between CER and this WER profile; they count different units and apply different boundary rules. JiWER checks word-edit counts after the declared tokenization, not the linguistic validity of Thai word boundaries.

## Word counts and errors

| Selection / model | Reference words | S | D | I | WER |
|---|---:|---:|---:|---:|---:|
| FLEURS Thai / Typhoon | 26,624 | 2,372 | 278 | 1,775 | 16.620% |
| FLEURS Thai / OpenAI | 26,624 | 3,403 | 538 | 2,441 | 23.971% |
| TVSpeech / Typhoon | 36,563 | 2,281 | 589 | 1,118 | 10.907% |
| LOTUSDIS 1,000 / Typhoon | 6,564 | 2,038 | 1,272 | 611 | 59.735% |
| LOTUSDIS 1,000 / OpenAI | 6,564 | 2,528 | 1,375 | 1,268 | 78.778% |
| FLEURS English · 100-clip smoke test / Typhoon | 2,225 | 538 | 1,371 | 195 | 94.562% |
| FLEURS English · 100-clip smoke test / OpenAI | 2,225 | 60 | 20 | 9 | 4.000% |

## Paired uncertainty

Reduction = OpenAI WER − Typhoon WER. Positive values favor Typhoon; negative values favor OpenAI. Intervals below resample matching clips and report percentage points.

| Paired selection | WER reduction (points) | 95% bootstrap interval (points) | Interpretation on this profile |
|---|---:|---:|---|
| FLEURS Thai | +7.351 | [+6.305, +8.406] | Typhoon lower |
| LOTUSDIS 1,000 | +19.043 | [+5.590, +34.172] | Typhoon lower |
| FLEURS English · 100-clip smoke test | -90.562 | [-101.750, -80.896] | OpenAI lower |

The scorer uses 10,000 paired-bootstrap draws with seed `20260816`. Related microphones, speakers, and sessions can make clip samples correlated; this is not a session-cluster interval or proof of future performance. The English sample is small and covers read speech. The Thai WER profile is a retrospective scoring choice.

## English output-language observation

In the 100 English clips, **94/100 Typhoon predictions contain Thai letters**, compared with 0/100 OpenAI predictions and 0/100 references. This describes the pinned checkpoint/backend in this run; it is not a blanket claim about every runtime or English use case.

The request used `language=en`. The pipeline audit checked the English decoder prefix and found no forced Thai language token. The observed Thai-letter output therefore remains a result for this pinned checkpoint/backend configuration; alternate runtimes and configurations were not evaluated here.

## Observed request timing

| Selection / model | Median seconds | p95 seconds | Real-time factor ↓ |
|---|---:|---:|---:|
| FLEURS Thai / Typhoon | 1.367 | 2.435 | 0.1192 |
| FLEURS Thai / OpenAI | 1.314 | 2.301 | 0.1143 |
| TVSpeech / Typhoon | 2.677 | 3.919 | 0.1078 |
| LOTUSDIS 1,000 / Typhoon | 0.300 | 0.598 | 0.1995 |
| LOTUSDIS 1,000 / OpenAI | 0.288 | 0.580 | 0.2021 |
| FLEURS English · 100-clip smoke test / Typhoon | 1.036 | 5.174 | 0.1405 |
| FLEURS English · 100-clip smoke test / OpenAI | 0.427 | 0.627 | 0.0446 |

Timings are sequential request measurements after warm-up. The new English runs used a shared GB10/DGX Spark host; these observations do not establish isolated capacity, concurrent-user throughput, or streaming latency.

## Inspect and reproduce the evidence

- [Thai WER index and profiles](../data/derived/wer-thai/summary.json)
- [English WER index and profiles](../data/derived/wer-english/summary.json)
- [JiWER validation](../data/derived/wer-validation.json)
- [English selection](../data/manifests/fleurs-en-us.json) and [recorded environment](../data/runs/2026-12-24/fleurs-en-us/environment.json)
- [Artifact hashes](../data/ARTIFACTS.sha256), [reproduction commands](reproduce.md), and [data provenance](data-provenance.md)

Raw prediction sources used by this report:

- [FLEURS Thai / typhoon-ai/typhoon-whisper-large-v3](../data/results/fleurs-th/typhoon-whisper-large-v3.json) — SHA-256 `1d7c46a7400638d5c40dc46e05a3b085293f61e708cdb7cf1c542cc402348858`
- [FLEURS Thai / openai/whisper-large-v3](../data/results/fleurs-th/openai-whisper-large-v3.json) — SHA-256 `33a90bfba0fbd7757bc9410d17a84ea631c749a0e4ea5d9875e129a604b2b31c`
- [TVSpeech / typhoon-ai/typhoon-whisper-large-v3](../data/results/tvspeech/typhoon-whisper-large-v3.json) — SHA-256 `ec2f636629640c8a9a9ad6e076e2817ad31a181ce22e1da3f83fcd0f3513c3ed`
- [LOTUSDIS 1,000 / typhoon-ai/typhoon-whisper-large-v3](../data/results/lotusdis-1000/typhoon-whisper-large-v3.json) — SHA-256 `e676036333f2f84117d52ebf77faf05be060c8a858d79c98b0859624ce022ab7`
- [LOTUSDIS 1,000 / openai/whisper-large-v3](../data/results/lotusdis-1000/openai-whisper-large-v3.json) — SHA-256 `a69ff3b3dfc5ce79ae57f9ecfe9c9eb1b3ab66ba6d6aff51841981d88c38234c`
- [FLEURS English · 100-clip smoke test / typhoon-ai/typhoon-whisper-large-v3](../data/runs/2026-12-24/fleurs-en-us/typhoon-whisper-large-v3.json) — SHA-256 `41fa49b0c6ebe73cc86c7b6bb2f0802f4147660eb08ee10bc6a7e889a44dcadf`
- [FLEURS English · 100-clip smoke test / openai/whisper-large-v3](../data/runs/2026-12-24/fleurs-en-us/openai-whisper-large-v3.json) — SHA-256 `1b97fc0e04c5fe453c0d014da10987fefb474670a105edb3d90c32bd8f8ea745`
