# Reproduce the scores or run a small new test

The historical Typhoon/OpenAI Thai predictions already exist. Recomputing their WER uses text and does not rerun those models. OpenThai adds four new inference runs on the same selections. The added English benchmark is just **100 selected FLEURS clips per model**.

## Verify published data

From the repository root, use Python 3.12 to match Unicode 15.0.0:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-wer.txt -r requirements-validation.txt
make verify PYTHON=.venv/bin/python
```

This checks data hashes, manifests, reference text, recorded scores, paired comparisons, WER recomputation, JiWER agreement, and generated reports. It does not download audio or call a model.

## Recalculate WER from saved text

Write new derived results into fresh output directories:

```bash
.venv/bin/python benchmark/rescore_wer.py \
  --output-dir outputs/wer-thai

.venv/bin/python benchmark/rescore_wer.py \
  --language en \
  --input data/runs/2026-12-24/fleurs-en-us/typhoon-whisper-large-v3.json \
          data/runs/2026-12-24/fleurs-en-us/openai-whisper-large-v3.json \
  --output-dir outputs/wer-english
```

The first command reads the five original Thai sources. The second reads the published English pair. Existing outputs require `--overwrite`; `--check` recomputes and compares without writing. Profiles, tokens, S/D/I counts, source hashes, and paired comparisons are included.

Regenerate the readable WER tables with:

```bash
python3 scripts/summarize_wer.py
python3 scripts/summarize_wer.py --check
```

`scripts/summarize.py` separately retains the original Thai CER report.

## Optional: run the 100-clip English test

Install the inference client:

```bash
.venv/bin/pip install -r requirements.txt
```

Use a ready OpenAI-compatible endpoint and follow [the English protocol](english-benchmark-protocol.md). The manifest fixes 100 clips, request order, reference hashes, and a pinned dataset snapshot. New results go in `outputs/`, keeping published evidence unchanged.

The optional local serving configuration starts Typhoon with:

```bash
docker compose up -d --build whisper
curl --fail http://127.0.0.1:8000/v1/models
```

Wait until loading is complete. Run one model at a time. To switch to OpenAI:

```bash
docker compose down
MODEL_ID=openai/whisper-large-v3 docker compose up -d whisper
```

The included configuration is a convenience for new runs; hardware compatibility must be checked on your machine. Record actual model revisions, image/build, dependencies, numerical precision, and shared-host load with new measurements.

The original Thai runner options remain available (`--dataset fleurs`, `tvspeech`, or `lotusdis` with their manifests). The default Thai suite is separate from `scripts/run_suite.py --suite english`; recalculating saved Thai WER does not need either inference suite.

## OpenThai results

The [OpenThai protocol](openthai-benchmark.md) contains its raw paths and WER rescore commands. Verify its new paired WER/CER artifacts with:

```bash
.venv/bin/python scripts/compare_openthai.py --output-dir data/derived/openthai-comparisons --check
```

The legacy raw and derived files remain unchanged. The report generator requires all four OpenThai results and all seven new WER pairs before updating the published tables.
