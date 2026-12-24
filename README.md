# Typhoon Whisper Large v3 Benchmark

Compare **Typhoon Whisper Large v3**, **OpenAI Whisper Large v3**, and **iApp OpenThai 2.1 ASR Offline** using the same saved selections and frozen word/character scoring rules. The collection combines historical Thai results, **one lightweight 100-clip English selection**, and a new OpenThai run on all four selections.

**Coverage: 3 dataset sources, 4 test selections, 2 languages, and 2,691 selected rows.** Eleven represented model runs contain **7,503 scored predictions**. TVSpeech compares Typhoon with OpenThai; there is no saved OpenAI TVSpeech run. This is the published selection count, not the total number of requests made during development.

## What is each benchmark for?

| Selection | Clips | What it checks |
|---|---:|---|
| FLEURS Thai `th_th/test` | 1,021; full split | People reading Thai sentences: a general recognition baseline |
| TVSpeech `test` | 570; full split | Thai public-video speech, names, and specialized vocabulary |
| LOTUSDIS `test` sample | 1,000 | Conversation, overlapping voices, and different microphone conditions |
| FLEURS English `en_us/test` sample | **100** | A quick English read-speech check; the upstream test split has 647 rows |

English adds a selection from FLEURS, not a fourth dataset source. Rows are not necessarily independent sentences, speakers, or meetings. [Learn what each benchmark measures](docs/benchmarks-explained.md).

## WER results

**Lower WER means fewer word edits.** It counts substituted, deleted, and inserted words against the total reference words. It is not the percentage of completely correct sentences and can exceed 100% when many extra words appear.

<!-- WER-SUMMARY:START -->
| Test selection | Clips | Typhoon WER ↓ | OpenAI WER ↓ | OpenThai 2.1 WER ↓ |
|---|---:|---:|---:|---:|
| FLEURS Thai | 1,021 | 16.620% | 23.971% | 16.053% |
| TVSpeech | 570 | 10.907% | Not available | 12.978% |
| LOTUSDIS 1,000 | 1,000 | 59.735% | 78.778% | 41.667% |
| FLEURS English · 100-clip smoke test | 100 | 94.562% | 4.000% | 10.067% |

In the English sample, predictions containing Thai letters: **Typhoon 94/100**; **OpenAI 0/100**; **OpenThai 2.1 0/100**; references 0/100. These are observations for the pinned checkpoint/backend configurations, not blanket claims about every runtime or English use case.
<!-- WER-SUMMARY:END -->

[Read the full WER comparison](docs/wer-results.md) for S/D/I counts, confidence intervals, timing, and the English output-language observation.

Legacy Typhoon/OpenAI Thai WER was calculated from saved reference/prediction text without rerunning those checkpoints. OpenThai adds four new inference runs on the same manifests. **WER is calculated from text, not converted from CER percentages.** The [original CER results](docs/results.md) remain available. Rankings can differ because word and character scores count different errors.

The scoring profile fixes **PyThaiNLP 5.3.5 / `newmm`**, its 62,101-word dictionary and hash, and Python 3.12 / Unicode 15.0.0 for Thai. English uses normalized whitespace tokens. Both use the same declared text normalization for references and predictions. JiWER cross-checks edit counts after this tokenization; it does not independently validate Thai linguistic boundaries. [How scoring works](docs/metrics-and-methodology.md).

## Verify the evidence without a GPU

```bash
git clone https://github.com/greatkub/typhoon-whisper-large-v3-benchmark.git
cd typhoon-whisper-large-v3-benchmark
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-wer.txt -r requirements-validation.txt
make verify PYTHON=.venv/bin/python
```

The checks read local files: hashes, selections, reference text, metrics, paired comparisons, WER profiles, and JiWER agreement. They do not call a transcription service.

To regenerate the human-readable WER tables:

```bash
python3 scripts/summarize_wer.py
python3 scripts/summarize_wer.py --check
```

See [reproduction commands](docs/reproduce.md) to recalculate WER from existing predictions.

## Run the small English benchmark

Install the inference client dependencies and use a ready OpenAI-compatible transcription endpoint:

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python benchmark/run.py \
  --dataset fleurs-en --language en \
  --manifest data/manifests/fleurs-en-us.json --samples 100 \
  --model typhoon-ai/typhoon-whisper-large-v3 \
  --api-base http://127.0.0.1:8000/v1 \
  --output outputs/english/typhoon-whisper-large-v3.json
```

Run OpenAI separately on the same manifest, changing `--model` to `openai/whisper-large-v3` and choosing a new output filename. [The English protocol](docs/english-benchmark-protocol.md) explains this 100-clip selection and its provenance. The saved Typhoon subset comes from an earlier completed larger run; its predictions and timings were retained unchanged. OpenAI was run on the same 100 selected clips.

## Where are the files?

```text
data/results/       Original five Thai inference runs and CER comparisons
data/runs/          English and OpenThai inference with environment records
data/manifests/     Exact row selections, revisions, and reference hashes
data/derived/       WER tokens, S/D/I, paired statistics, and validation
benchmark/          Inference and scoring tools
docs/               Results, explanations, reproduction, and provenance
```

New experiments go in `outputs/`. The [OpenThai benchmark protocol](docs/openthai-benchmark.md) explains matched greedy decoding and its four new runs. No audio or model weights are bundled; inference downloads audio from the original dataset sources. [Data provenance](docs/data-provenance.md) records the original Thai archive, the English subset, and pinned revisions.

OpenThai is evaluated with the matched greedy policy rather than its publisher-recommended beam-5 configuration; official CER values use another protocol. The English test is a small read-speech check, not a broad English meeting evaluation. LOTUSDIS here measures clip transcription, not full-meeting diarization. Timing on a shared host is observational rather than a concurrent-load or streaming benchmark. Related clips and the retrospective Thai WER profile also limit how broadly the results apply.

## Sources and licenses

Code and prose use [MIT](LICENSE). OpenThai weights have the separate **OpenThai Community License 1.1**; they are not redistributed here. Dataset material keeps its upstream terms: FLEURS **CC BY 4.0**, LOTUSDIS **CC BY-SA 4.0**, and TVSpeech **CC BY, version unspecified by its source card**. See [third-party notices](THIRD_PARTY_NOTICES.md) and [dataset attribution](docs/data-provenance.md).
