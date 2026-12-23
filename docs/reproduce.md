# Reproduce the benchmark

You can read the archived results without a GPU. Running new transcription requests needs a ready ASR endpoint; running the model locally also needs compatible NVIDIA hardware and a working serving runtime.

## 1. Verify the saved measurements first

From the repository root:

```bash
python3 scripts/summarize.py
python3 scripts/verify_data.py
python3 -m unittest discover -s tests -v
```

These commands are offline and use only the Python standard library. The saved data covers three datasets, five model runs, and two full paired comparisons.

## 2. Install the benchmark client

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The client downloads each dataset from Hugging Face when needed. It sends the selected audio clips to the endpoint you choose and saves text predictions and per-request timing. Audio is cached locally and is not committed to this repository.

## 3. Start one model

If you already have an OpenAI-compatible transcription endpoint, use its `/v1` URL with `--api-base` and skip the Docker commands. The runner expects the model ID in its `--model` argument to match the model served there.

An optional standalone serving configuration is included:

```bash
docker compose up -d --build whisper
docker compose logs -f whisper
```

Wait for the server to finish loading, then check:

```bash
curl --fail http://127.0.0.1:8000/v1/models
```

This defaults to `typhoon-ai/typhoon-whisper-large-v3`. It uses the NVIDIA vLLM image tag from the source project and BF16. Its convenient single-request configuration is provided for new runs; it is not proof of the exact historical runtime. The archive lacks immutable model/image revisions and a complete dependency lock. GPU compatibility, memory requirements, and container startup must be checked on your machine. We do not claim this repository's Docker configuration has been validated by a new GPU inference run.

## 4. Run the same selections

For all three datasets:

```bash
.venv/bin/python scripts/run_suite.py \
  --model typhoon-ai/typhoon-whisper-large-v3 \
  --api-base http://127.0.0.1:8000/v1 \
  --output-dir outputs/typhoon
```

For a single dataset:

```bash
.venv/bin/python benchmark/run.py \
  --dataset fleurs \
  --manifest data/manifests/fleurs-th.json \
  --model typhoon-ai/typhoon-whisper-large-v3 \
  --output outputs/fleurs-th/typhoon.json
```

| Selection | `--dataset` | `--manifest` | Requests measured |
|---|---|---|---:|
| FLEURS Thai full test | `fleurs` | `data/manifests/fleurs-th.json` | 1,021 |
| TVSpeech full test | `tvspeech` | `data/manifests/tvspeech.json` | 570 |
| LOTUSDIS sample | `lotusdis` | `data/manifests/lotusdis-1000.json` | 1,000 |

Each manifest preserves the original row indices and request order. It also identifies a recovered cached dataset revision and hashes of the original reference texts. The runner checks the references before sending audio; a mismatch should be investigated rather than silently replaced by another clip. The revision was recovered later and was not recorded by the original runner.

Requests are sequential, use `language=th` and `temperature=0`, and have two warm-up requests by default. Warm-up timings are excluded. Choose a fresh output location for a new run.

## 5. Run OpenAI Whisper large-v3 separately

Stop the first model so the two benchmarks do not compete for the GPU:

```bash
docker compose down
MODEL_ID=openai/whisper-large-v3 docker compose up -d whisper
```

Wait until `/v1/models` reports the new model, then run:

```bash
.venv/bin/python scripts/run_suite.py \
  --model openai/whisper-large-v3 \
  --output-dir outputs/openai
```

This creates a **new** OpenAI TVSpeech result as well as the other two. The historical archive has no OpenAI TVSpeech run; do not present your new measurement as an original August result.

Compare each matching pair:

```bash
.venv/bin/python benchmark/compare.py \
  --candidate outputs/typhoon/fleurs-th/result.json \
  --baseline outputs/openai/fleurs-th/result.json \
  --output outputs/comparison-fleurs-th.json
```

Repeat using the matching `tvspeech` or `lotusdis-1000` paths. Pair validation rejects different selections, references, durations, dataset identities, and failed requests. A valid pair can still have different hardware/runtime settings; keep those identical yourself and record them with your new results.

The comparison reports corpus CER, clip wins/ties/losses, speed change, and a paired-bootstrap confidence interval. Read [the methodology guide](metrics-and-methodology.md) before declaring an accuracy winner.

## 6. Inspect meeting conditions

```bash
.venv/bin/python benchmark/analyze_lotusdis.py \
  --input outputs/typhoon/lotusdis-1000/result.json \
  --output outputs/typhoon/lotusdis-1000/analysis.json
```

This groups the same clip results by microphone and by whether the source speaker label indicates overlapping speech. It does not perform speaker diarization or separate voices.

## What reproducing means here

The repository preserves the original **selection and scoring protocol** and the actual saved outputs. A new model/runtime/library build may generate different predictions or run at a different speed. Report your hardware, server build, model revision, dataset revision, client dependencies, and any changed settings alongside new results. Do not overwrite archived historical files when adding a new experiment.
