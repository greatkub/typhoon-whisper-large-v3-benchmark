# Typhoon Whisper Large v3 Benchmark

Understand how **`typhoon-ai/typhoon-whisper-large-v3`** performs on Thai speech, using our saved benchmark results and the exact clip selections needed to run the tests again.

**We used 3 datasets and 2,591 selected clip rows.** OpenAI Whisper large-v3 was evaluated on two of those datasets. TVSpeech has a saved Typhoon result only.

This repository includes the benchmark code, reference text, model predictions, timings, clip manifests, and beginner-friendly explanations. Audio and model weights are downloaded from their original sources when you run inference.

## What is each benchmark for?

| Dataset | Clips used | In everyday language | What it helps you check |
|---|---:|---|---|
| [FLEURS Thai](docs/benchmarks-explained.md#fleurs-a-broad-check-of-thai-transcription) | 1,021 — full Thai test split | People reading sentences aloud | General Thai recognition on relatively controlled read speech |
| [TVSpeech](docs/benchmarks-explained.md#tvspeech-names-and-technical-terms-in-public-videos) | 570 — full test split | Thai speech from public YouTube videos, including finance, technology, and variety content | Real media speech, names, and specialized vocabulary |
| [LOTUSDIS](docs/benchmarks-explained.md#lotusdis-a-harder-check-for-conversational-audio) | 1,000 sampled test clips | People talking in a meeting, recorded with different microphones and distances | Conversational speech, overlapping speakers, and difficult microphone conditions |
| **Total** | **2,591** | Three different listening situations | A broader picture than one benchmark alone |

These are **selected dataset rows**, not necessarily independent sentences, speakers, or conversations. LOTUSDIS includes different microphone recordings of speech. The earlier 100-clip FLEURS pilot and the LOTUSDIS diarization experiment do not add new datasets to this count.

Start with [the plain-language benchmark guide](docs/benchmarks-explained.md), then [learn how to read the metrics](docs/metrics-and-methodology.md).

## What did we find?

The table uses the **original shared normalized character error rate (CER)**. Lower means fewer character errors. For example, 10% CER is roughly 10 character edits per 100 reference characters; it is not a word-accuracy or meaning-understanding score.

| Dataset | Typhoon Whisper large-v3 CER ↓ | OpenAI Whisper large-v3 CER ↓ | Interpretation |
|---|---:|---:|---|
| FLEURS Thai | 9.201% | 8.684% | OpenAI's point estimate is lower; the accuracy difference is inconclusive at 95% confidence |
| TVSpeech | 5.797% | Not evaluated in our saved runs | Typhoon result only; no paired comparison |
| LOTUSDIS, 1,000 clips | 49.223% | 60.745% | Typhoon has 18.97% lower relative CER on this sample; both still make many errors |

The paired runs were recorded on **16 August 2026**, on **NVIDIA GB10 / DGX Spark**, served with **vLLM BF16**, using `language=th` and `temperature=0`. All **4,612 measured requests** across the five archived model runs succeeded. Warm-up requests are excluded from that count.

See [all saved accuracy, speed, confidence intervals, and microphone results](docs/results.md). There is no single winner across all speech conditions.

## Explore the results without a GPU

You only need Python 3.10 or newer to inspect and verify the archived data:

```bash
git clone https://github.com/greatkub/typhoon-whisper-large-v3-benchmark.git
cd typhoon-whisper-large-v3-benchmark

python3 scripts/summarize.py
python3 scripts/verify_data.py
python3 -m unittest discover -s tests -v
```

The verifier checks the saved artifacts, sample selections, reference hashes, paired comparisons, and recorded metrics. It does not download audio or call an ASR service.

## Run a benchmark yourself

Install the client dependencies and point the runner at an OpenAI-compatible transcription endpoint:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python benchmark/run.py \
  --dataset fleurs \
  --manifest data/manifests/fleurs-th.json \
  --model typhoon-ai/typhoon-whisper-large-v3 \
  --api-base http://127.0.0.1:8000/v1 \
  --output outputs/fleurs-th/typhoon-whisper-large-v3.json
```

Use `--dataset tvspeech --manifest data/manifests/tvspeech.json` for TVSpeech, or `--dataset lotusdis --manifest data/manifests/lotusdis-1000.json` for LOTUSDIS.

To run all three selections against one model:

```bash
.venv/bin/python scripts/run_suite.py \
  --model typhoon-ai/typhoon-whisper-large-v3 \
  --output-dir outputs/typhoon
```

See [the complete reproduction guide](docs/reproduce.md) for optional local Docker serving, switching to OpenAI Whisper large-v3, and making a fair paired comparison. New runs go into `outputs/`; the archived measurements remain available for reference.

## What is included?

```text
benchmark/              Runners, the shared scorer, and paired comparison tools
data/manifests/         Exact dataset row order, recovered revisions, reference hashes
data/results/           Five saved model runs, paired comparisons, LOTUSDIS breakdowns
docs/                   Dataset explanations, full results, methodology, provenance
scripts/                Summarize, verify, or run the three-dataset suite
tests/                  Offline checks for scoring and valid comparisons
```

Full predictions and references are in each result file's `samples` array. Its `summary` contains the original aggregate measurements. The archived full result files are copied unchanged from the original project; only filenames and directory organization changed. LOTUSDIS analysis files have their `source` paths updated to this repository.

## Read the results fairly

- CER measures text differences. Number formatting can affect it even when spoken meaning is similar.
- Speed measurements are sequential request timings after warm-up. They do not establish concurrent throughput or live streaming latency.
- LOTUSDIS here is a sample of 1,000 out of 27,580 test rows, evaluated clip by clip. It does not establish full-meeting speaker attribution quality.
- A later experimental normalizer produced a different Typhoon FLEURS score. It had no paired OpenAI result and is not used in the comparison above.
- Historical result files did not record model revisions or a complete environment lock. Dataset revisions were recovered from the local cache; reference hashes help detect a different dataset snapshot. New runs may differ from the archived numbers.

## Sources and licenses

The benchmark code and documentation use the [MIT License](LICENSE). Dataset-derived material retains its original terms: FLEURS **CC BY 4.0**, LOTUSDIS **CC BY-SA 4.0**, and TVSpeech **CC BY, with version unspecified by its source card**. These terms are not replaced by the software license.

See [data provenance and citations](docs/data-provenance.md) and [third-party notices](THIRD_PARTY_NOTICES.md). This is an independent benchmark repository; the linked upstream projects maintain the models and source datasets.
