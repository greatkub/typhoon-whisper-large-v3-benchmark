# A lightweight English benchmark

This is **one 100-clip English smoke benchmark**, comparing Typhoon Whisper Large v3, OpenAI Whisper Large v3, and OpenThai 2.1 on identical read speech. It is deliberately smaller than the upstream FLEURS `en_us/test` split, which contains 647 rows.

## Which clips?

The [manifest](../data/manifests/fleurs-en-us.json) preserves the first 100 indices after shuffling the test split with seed `20260816`. It pins dataset revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd` and hashes every selected reference. All three models use this exact order and `language=en`, with `temperature=0` and two excluded warm-up requests.

The published Typhoon file is an unchanged 100-row prefix of a completed 647-row run. Its top-level `selection_provenance` records the parent hash and selection method. OpenAI was run afresh on the same 100 clips. The larger Typhoon parent is retained locally outside the published benchmark collection; it is not counted as an additional dataset or another published result.

## Run the selected 100 clips

After [installing the client](reproduce.md), with Typhoon ready at your endpoint:

```bash
.venv/bin/python benchmark/run.py \
  --dataset fleurs-en --language en \
  --manifest data/manifests/fleurs-en-us.json --samples 100 \
  --model typhoon-ai/typhoon-whisper-large-v3 \
  --api-base http://127.0.0.1:8000/v1 \
  --output outputs/english/typhoon-whisper-large-v3.json
```

Load OpenAI Whisper separately and repeat with `--model openai/whisper-large-v3` and a fresh output filename. Keep hardware and server settings comparable. The English suite helper also uses the 100-row manifest; the default Thai suite remains separate.

To prepare this selection again into a new file:

```bash
.venv/bin/python scripts/prepare_manifest.py \
  --dataset fleurs-en \
  --dataset-revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd \
  --samples 100 --seed 20260816 \
  --output outputs/english/manifest.json
```

The runner checks every selected reference before any request. A wrong language hint, a Thai manifest, an inconsistent sample count, or an existing output path is rejected.

## Score and interpret it

```bash
.venv/bin/python benchmark/rescore_wer.py \
  --language en \
  --input outputs/english/typhoon-whisper-large-v3.json \
          outputs/english/openai-whisper-large-v3.json \
  --output-dir outputs/english/wer
```

English WER uses NFKC/lowercase, turns non-letter/mark/number characters into spaces, and splits normalized whitespace. Hyphens, apostrophes, and numeric punctuation create boundaries. Digits and spoken number words remain different. This is separate from CER, whose normalization removes boundaries.

The [measured results](wer-results.md) describe how often the actual English predictions contain Thai letters. A pipeline audit checked the English decoder prefix and found no forced Thai token. Interpret the result for this pinned checkpoint/backend, not every possible English deployment.

The [recorded environment](../data/runs/2026-12-24/fleurs-en-us/environment.json) identifies model revisions and serving settings. Timing is observational on a shared host. A 100-clip read-speech sample does not cover all accents, specialist vocabulary, or meetings.

## OpenThai on the same 100 clips

The new OpenThai English run uses the same manifest and English hint. It is a separate complete run of the selected 100 clips. Its [protocol](openthai-benchmark.md) describes matched greedy decoding, output paths, and scoring. The WER report calculates Thai-letter output counts separately for each model.
