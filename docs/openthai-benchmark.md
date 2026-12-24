# OpenThai 2.1 on our existing benchmarks

This adds **`iapp/OpenThai2.1-ASR-Offline-20261212`** as a third model, using the exact existing manifests and metrics. It does not add new source datasets or replace the historical Typhoon/OpenAI results.

| Selection | Rows | New raw result |
|---|---:|---|
| FLEURS Thai | 1,021 | `data/runs/2026-12-24/openthai-2.1/fleurs-th.json` |
| TVSpeech | 570 | `data/runs/2026-12-24/openthai-2.1/tvspeech.json` |
| LOTUSDIS sample | 1,000 | `data/runs/2026-12-24/openthai-2.1/lotusdis-1000.json` |
| FLEURS English smoke test | 100 | `data/runs/2026-12-24/openthai-2.1/fleurs-en-us.json` |

The [measured WER report](wer-results.md) reads all actual JSON sources. OpenThai adds 2,691 predictions, giving eleven represented runs and 7,503 scored predictions over the same 2,691 selected rows. TVSpeech has Typhoon and OpenThai results, with no saved OpenAI baseline.

## Keep the comparison policy fixed

The new runs use the selected Thai/English hint, transcription, `temperature=0`, and greedy decoding to match our established policy. The [publisher recommends beam 5](https://huggingface.co/iapp/OpenThai2.1-ASR-Offline-20261212#use); that recommendation is not the decoding policy evaluated here. Its official CER table uses another scoring protocol and is not a target reproduced by this experiment.

The recorded vLLM build uses `--generation-config auto`; it does not import the checkpoint's `num_beams=5` or `no_repeat_ngram_size=16` into its sampling parameters. Requests submit whole clips. The server's default 30-second audio chunking with one-second overlap handles longer clips rather than dropping or truncating them. These details describe the recorded backend, not every possible library configuration.

CER retains the original Unicode/case/character rules. Thai WER retains PyThaiNLP 5.3.5 `newmm`, its exact dictionary/flags, and Python 3.12 / Unicode 15.0.0. English WER uses the same normalized-whitespace profile as the two existing models. No extra number canonicalization or changed scoring rules are applied to OpenThai.

[Environment metadata](../data/runs/2026-12-24/openthai-2.1/environment.json) records the actual pinned model/runtime configuration. Request timing on a shared host is observational; it does not establish isolated serving capacity. The publisher reports using FLEURS and LOTUSDIS **training splits**. This does not establish test-set contamination; these public-test results still do not establish accuracy on every new recording.

## Recalculate WER from the saved OpenThai predictions

```bash
.venv/bin/python benchmark/rescore_wer.py \
  --language th \
  --input data/runs/2026-12-24/openthai-2.1/fleurs-th.json \
          data/runs/2026-12-24/openthai-2.1/tvspeech.json \
          data/runs/2026-12-24/openthai-2.1/lotusdis-1000.json \
  --output-dir outputs/wer-openthai-thai

.venv/bin/python benchmark/rescore_wer.py \
  --language en \
  --input data/runs/2026-12-24/openthai-2.1/fleurs-en-us.json \
  --output-dir outputs/wer-openthai-english
```

Published outputs live in `data/derived/wer-openthai-thai` and `wer-openthai-english`. The [comparison index](../data/derived/openthai-comparisons/summary.json) contains seven OpenThai-versus-baseline pairs for both WER and CER: four against Typhoon and three against OpenAI. Pair metadata documents reference checks and the handling of historical revision fields. Legacy raw and derived files are not rewritten.

## Source and license

OpenThai is published by **iApp Technology** under **OpenThai Community License 1.1**, which allows benchmark/testing use. See the [official model card and license links](https://huggingface.co/iapp/OpenThai2.1-ASR-Offline-20261212#licence) and [repository notices](../THIRD_PARTY_NOTICES.md). The weights are not bundled here or relicensed as MIT.
