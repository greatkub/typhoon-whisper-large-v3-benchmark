# Where the data and results came from

## WER and the small English extension: 24 December 2026

The original five Thai inference files remain unchanged. WER was calculated from their reference/prediction text, not converted from CER percentages, and no new Thai inference was required.

The added English smoke benchmark contains **100 of 647 FLEURS `en_us/test` rows**: the first 100 indices in the fixed shuffled order with seed `20260816`. Its [manifest](../data/manifests/fleurs-en-us.json) pins dataset revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd` and hashes the selected references.

The published Typhoon English file is the unchanged first 100 predictions/timings from an already completed 647-row run. Its `selection_provenance` records the parent result SHA-256 and method. The larger parent remains local outside the published collection. OpenAI was run afresh on the identical 100-row manifest. The reduced sample is therefore a lightweight, fixed-prefix check rather than a new full-split experiment.

| English model | Pinned revision |
|---|---|
| `typhoon-ai/typhoon-whisper-large-v3` | `748e8a418697d5920e62bced10590072dce90da5` |
| `openai/whisper-large-v3` | `06f233fe06e710322aca913c1bc4249a0d71fce1` |

[The new run directory](../data/runs/2026-12-24/fleurs-en-us/) records the environment, model/dataset revisions, actual serving/client versions, image ID, request settings, dependency lock, and selection provenance. Both models used `language=en`, `temperature=0`, and two excluded warm-up requests, run sequentially. Existing services remained running, so timing is observational on a shared host. The pipeline audit checked the English decoder prefix and found no forced Thai language token; observed output-language counts belong to this checkpoint/backend configuration.

The published collection now represents **4 selections from 3 source datasets, 2 languages, and 2,691 selected rows**. Eleven represented model runs contain **7,503 scored predictions**: the original 4,612 Thai predictions, 200 Typhoon/OpenAI English predictions, and 2,691 new OpenThai predictions. These are published-selection counts, not a claim about all development/full/aborted requests. Related microphone recordings also mean rows are not necessarily independent utterances.

Thai WER uses PyThaiNLP 5.3.5 `newmm`, its explicit dictionary/flags, and Python 3.12 / Unicode 15.0.0. English uses normalized whitespace. [Derived artifacts](../data/derived/) preserve tokens, S/D/I, source hashes, profiles, bootstrap intervals, and JiWER validation. JiWER checks counting after tokenization, not independent Thai linguistic segmentation. FLEURS English references retain the same CC BY 4.0 terms as Thai FLEURS.

See [the WER report](wer-results.md), [small English protocol](english-benchmark-protocol.md), and [reproduction commands](reproduce.md). No source audio or model weights are bundled. The following sections describe the original Thai archive separately.

## OpenThai extension on the existing selections

`iapp/OpenThai2.1-ASR-Offline-20261212` adds four actual inference runs: FLEURS Thai 1,021, TVSpeech 570, LOTUSDIS 1,000, and the same 100-row FLEURS English selection. [Its run directory](../data/runs/2026-12-24/openthai-2.1/) records the environment and execution metadata. The model revision and actual serving settings belong to those new records; they do not retroactively pin historical runs.

OpenThai follows the matched greedy/temperature-zero policy and language hints. The frozen CER and WER rules are retained. Separate OpenThai derived directories and [paired comparison metadata](../data/derived/openthai-comparisons/summary.json) identify new sources without modifying the legacy artifacts. Missing historical dataset-revision fields are reconciled only after matching reference/order/duration checks and are documented rather than rewritten as historical evidence.

The publisher is iApp Technology; [the official model card](https://huggingface.co/iapp/OpenThai2.1-ASR-Offline-20261212) declares OpenThai Community License 1.1. Benchmark/testing use is permitted under that license. Model weights are downloaded separately and are not covered by this repository's MIT software license. See [the OpenThai protocol](openthai-benchmark.md) for decoding differences and limits.

## Three datasets, five original Thai model runs

| Dataset source | Selection | Selected audio duration | Saved model runs |
|---|---|---:|---|
| [Google FLEURS](https://huggingface.co/datasets/google/fleurs), configuration `th_th`, split `test` | All 1,021 test rows | 12,318.480 s | Typhoon and OpenAI Whisper Large v3 |
| [Typhoon TVSpeech](https://huggingface.co/datasets/typhoon-ai/TVSpeech), split `test` | All 570 test rows | 13,514.976 s | Typhoon Whisper Large v3 |
| [NECTEC LOTUSDIS](https://huggingface.co/datasets/nectec/LOTUSDIS), split `test` | 1,000 of 27,580 test rows; seed `20260816` | 1,714.210 s | Typhoon and OpenAI Whisper Large v3 |

The selections contain **2,591 dataset rows**, representing **27,547.666 seconds, or about 7.65 hours**, across three datasets. Different microphone recordings can capture related speech, so these are not necessarily independent utterances. The five model runs contain **4,612 successful measured requests**; repeated processing by two models increases the request count, not the dataset count. Warm-up requests are excluded.

The FLEURS and LOTUSDIS paired reports are dated **16 August 2026**. The saved TVSpeech result does not record a precise execution timestamp. Its inclusion in the historical collection is not a claim that it ran on that same day.

The earlier FLEURS pilot, later normalization experiments, and the LOTUSDIS S010 diarization experiment are outside this main archive. They reuse a dataset or existing predictions and do not add a fourth dataset. TVSpeech has no saved OpenAI result in this collection.

## What was preserved

The following five full run files and two paired comparison files were copied **byte for byte**. Paths were reorganized for this standalone repository. Original filenames below are relative to the source project's `benchmark/results/` directory; archived paths are relative to this repository's root.

| Original filename | Archived path |
|---|---|
| `typhoon-whisper-large-v3-full.json` | `data/results/fleurs-th/typhoon-whisper-large-v3.json` |
| `openai-whisper-large-v3-full.json` | `data/results/fleurs-th/openai-whisper-large-v3.json` |
| `comparison-full.json` | `data/results/fleurs-th/comparison.json` |
| `tvspeech-typhoon-whisper-large-v3-full.json` | `data/results/tvspeech/typhoon-whisper-large-v3.json` |
| `lotusdis-typhoon-1000.json` | `data/results/lotusdis-1000/typhoon-whisper-large-v3.json` |
| `lotusdis-openai-whisper-large-v3-1000.json` | `data/results/lotusdis-1000/openai-whisper-large-v3.json` |
| `lotusdis-comparison-1000.json` | `data/results/lotusdis-1000/comparison.json` |

The two LOTUSDIS analysis files preserve their existing measurements; only their `source` paths were updated to the new locations. Each full run contains per-clip references, predictions, durations, request timings, and an aggregate summary. **Audio files and model weights are not bundled.**

[ARTIFACTS.sha256](../data/ARTIFACTS.sha256) records hashes of the distributed benchmark data. The offline verifier checks archive integrity and recorded metrics. Hashes detect changed files; they do not independently verify the historical experiment's origin.

## How a manifest identifies the selected clips

Each file in [data/manifests](../data/manifests/) contains the dataset ID, configuration, split, original seed, sample count, and row indices in their original request order. Its `reference_sha256` list aligns with those indices and hashes each saved reference string as UTF-8, before scoring normalization.

The runner checks every selected reference before sending even a warm-up request. A changed reference fails the check. These hashes verify text identity; they are **not audio checksums** and cannot establish that audio bytes are unchanged.

The following dataset revisions were recovered from the original machine's local Hugging Face cache:

| Dataset | Recovered revision |
|---|---|
| FLEURS | `70bb2e84b976b7e960aa89f1c648e09c59f894dd` |
| TVSpeech | `b5cca17eb2933e96badabb96531545ed1f1bc318` |
| LOTUSDIS | `45145d7ca2286498a31958b35628ab3c1969f808` |

The manifests label these as `recovered_local_cache; not recorded in historical result JSON`. They provide a concrete snapshot for new runs. They are **not proof that the historical runner pinned those revisions**. The archive also lacks original audio checksums, immutable model revisions, an immutable container image digest, and a complete environment lock. New inference results can therefore differ even when the selection and scorer match.

## Attribution and dataset terms

Dataset reference text retains its upstream terms. The repository's MIT software license does not replace them. [Third-party notices](../THIRD_PARTY_NOTICES.md) identify the applicable terms and model sources.

- **FLEURS:** Google; Alexis Conneau and coauthors, *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech* (2022). The [dataset card](https://huggingface.co/datasets/google/fleurs) declares **CC BY 4.0**. [Paper and full author list](https://arxiv.org/abs/2205.12446).
- **TVSpeech:** Typhoon Team / SCB 10X; Warit Sirichotedumrong and coauthors, *Typhoon ASR Real-time: FastConformer-Transducer for Thai Automatic Speech Recognition* (2026). The [dataset card](https://huggingface.co/datasets/typhoon-ai/TVSpeech) declares **CC BY without specifying a version**; this repository does not assign one. [Requested technical-report citation](https://arxiv.org/abs/2601.13044).
- **LOTUSDIS:** NECTEC; Pattara Tipaksorn, Sumonmas Thatphithakkul, Vataya Chunwijitra, and Kwanchiva Thangthai, *LOTUSDIS: A Thai far-field meeting corpus for robust conversational ASR* (2025). The [dataset card](https://huggingface.co/datasets/nectec/LOTUSDIS) and [paper](https://arxiv.org/abs/2509.18722) declare **CC BY-SA 4.0**. LOTUSDIS reference adaptations retain those share-alike terms.

Reference strings in the full run JSON files were retained as recorded. Subsetting, file reorganization, generated predictions, timing measurements, and scoring summaries are the benchmark's additions. Normalization is applied for scoring; the original reference field remains available for inspection.
