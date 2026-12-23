# What does each benchmark tell us?

We used **three datasets** to ask three different questions about Thai speech recognition. Together they contain **2,591 evaluated dataset rows**: 1,021 FLEURS rows, 570 TVSpeech rows, and 1,000 sampled LOTUSDIS rows.

A dataset row is one audio clip and its reference transcript. It is not necessarily a unique speaker or an independent conversation. LOTUSDIS includes different microphone recordings of conversation, so row counts should not be read as counts of unique spoken sentences.

| Benchmark | Clips used | Audio represented | Plain-language question | Saved models |
|---|---:|---:|---|---|
| FLEURS Thai | 1,021; full Thai test split | 3.42 hours | Can the model transcribe read Thai speech across a broad set of sentences? | Typhoon and OpenAI Whisper Large v3 |
| TVSpeech | 570; full test split | 3.75 hours | How does the model handle Thai public-video speech, including names and technical terms? | Typhoon Whisper Large v3 |
| LOTUSDIS | 1,000 sampled test rows | 28.57 minutes | What happens with conversational speech, different microphones, distance, and people talking at once? | Typhoon and OpenAI Whisper Large v3 |

The two direct Typhoon–OpenAI comparisons are **FLEURS and LOTUSDIS**. TVSpeech adds a third domain for Typhoon, but the saved results do not contain an OpenAI TVSpeech run.

## FLEURS: a broad check of Thai transcription

FLEURS is a useful starting point because both models hear the same read-speech clips and are scored against the same references. The Thai configuration is `th_th`, and this benchmark covers all **1,021 rows of its test split**.

Think of it as a controlled reading exercise. It helps reveal differences in recognition, vocabulary, names, and output formatting. It does not reproduce the acoustics or interruptions of a long meeting.

The saved normalized character error rates are **9.201% for Typhoon** and **8.684% for OpenAI**. OpenAI has the lower observed error rate, but the uncertainty interval crosses zero. This run does not establish a clear accuracy winner at the 95% confidence level.

Use this benchmark when you want a common baseline for Thai transcription. For a meeting product, read it alongside LOTUSDIS and test recordings from your own environment.

Evidence: [Typhoon result](../data/results/fleurs-th/typhoon-whisper-large-v3.json), [OpenAI result](../data/results/fleurs-th/openai-whisper-large-v3.json), [paired comparison](../data/results/fleurs-th/comparison.json), and [exact clip selection](../data/manifests/fleurs-th.json).

## TVSpeech: names and technical terms in public videos

[TVSpeech](https://huggingface.co/datasets/typhoon-ai/TVSpeech) supplies **570 test clips**, representing about **3.75 hours** of audio. Its source is public YouTube media, including finance, technology, and variety vlogs. The dataset was manually curated to include proper names and technical terms.

Think of this as a check on speech found outside a controlled reading exercise. It helps you inspect recognition of names and specialist vocabulary in public-video material. It does not cover every video genre or every recording condition.

Typhoon achieved **5.80% normalized character error rate** on this set. That is a result for Typhoon on TVSpeech; it cannot tell us whether Typhoon beats OpenAI here because there is no saved OpenAI TVSpeech baseline.

The lower error rate than on FLEURS also does not prove the model improved. The audio, vocabulary, references, and clip lengths differ between datasets. Compare models within the same benchmark before comparing scores across domains.

Evidence: [Typhoon result](../data/results/tvspeech/typhoon-whisper-large-v3.json) and [exact clip selection](../data/manifests/tvspeech.json).

## LOTUSDIS: a harder check for conversational audio

LOTUSDIS is useful for understanding meeting-like difficulties. The saved sample contains **1,000 of 27,580 test rows**, selected with seed `20260816`. It includes several microphone conditions and clips with overlapping speech.

| Condition | What it helps us inspect | Typhoon normalized CER | OpenAI normalized CER |
|---|---|---:|---:|
| Lavalier (`lav123`) | Close microphone recordings | 23.10% | 31.75% |
| Condenser (`con123`) | Another microphone recording condition | 33.95% | 31.74% |
| JBL (`jbl`) | The dataset's JBL recording condition | 31.27% | 65.97% |
| Bluetooth, 10 m (`bt10m`) | Distant microphone recordings | 77.47% | 87.62% |
| Bluetooth, 3 m (`bt3m`) | Another distant recording condition | 81.64% | 88.87% |
| Single speaker | Speech without overlapping speakers | 42.95% | 53.28% |
| Overlapping speech | People speaking at the same time | 64.79% | 79.28% |

The microphone rows and speaker rows are separate ways of grouping the same 1,000 clips. They are not seven additional datasets. Their percentages describe these sampled groups; they are not controlled measurements of distance alone.

Across the whole sample, Typhoon's normalized error rate was **49.22%**, compared with **60.74% for OpenAI**. The paired uncertainty interval supports an improvement for Typhoon on this sample. Both models still made many errors, especially on distant and overlapping audio.

These are short-clip transcription results. Speaker IDs and microphone labels were retained for analysis and were not supplied to either model. This benchmark does not measure who spoke when, speaker-attributed transcription, or an entire meeting pipeline.

Evidence: [Typhoon result](../data/results/lotusdis-1000/typhoon-whisper-large-v3.json), [OpenAI result](../data/results/lotusdis-1000/openai-whisper-large-v3.json), [paired comparison](../data/results/lotusdis-1000/comparison.json), and [exact clip selection](../data/manifests/lotusdis-1000.json).

## Why the dataset count is three

The earlier 100-clip FLEURS pilot uses clips from the full FLEURS test set. It is a smaller run of the same dataset. A normalization rescore reuses existing predictions with different text-processing rules. It is a scoring experiment, not new audio. The separate S010 diarization experiment also comes from LOTUSDIS; it tests an additional pipeline capability on one session.

For the main benchmark collection, count **three datasets**, **2,591 selected rows**, and **two datasets with paired Typhoon–OpenAI results**. Keep each dataset's result separate so its strengths and limitations remain visible.

Continue with [metrics and methodology](metrics-and-methodology.md), or return to the [repository guide](../README.md) for commands and results.
