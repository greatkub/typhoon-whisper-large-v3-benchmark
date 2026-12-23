# Where the data and results came from

This repository was assembled on **24 December 2026** from saved benchmark files in the original project. It preserves historical measurements; assembling the repository did not run new model inference.

## Three datasets, five model runs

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
