# How to read WER, CER, and timing

WER counts **word edits**, CER counts **character edits**, and timing measures **request duration**. Lower error and shorter requests are separate goals.

## Word error rate

```text
WER = sum(substitutions + deletions + insertions) / sum(reference words)
```

A substitution replaces a word, a deletion misses one, and an insertion adds one. The corpus score adds errors over all clips before dividing by total reference words. It is not an average of clip percentages or a count of completely correct sentences. WER can exceed 100% when many extra words appear.

We compute WER from saved references and predictions. There is no direct conversion of CER percentages into WER, and recalculating WER does not require new inference.

### Declared word boundaries

Both references and predictions use NFKC/lowercase, retain Unicode letters/marks/numbers, replace other characters with spaces, and collapse whitespace. Digits stay different from spoken number words. Hyphens, apostrophes, and punctuation inside numbers create boundaries.

- **Thai:** PyThaiNLP 5.3.5 `newmm`, a pinned 62,101-word dictionary and SHA-256, `keep_whitespace=False`, and `join_broken_num=True`. Existing whitespace boundaries are preserved; each resulting non-whitespace chunk is segmented separately.
- **English:** split on normalized whitespace; no Thai tokenizer is applied.
- **Scoring runtime:** Python 3.12 / Unicode 15.0.0, recorded in the derived profiles.

Different tokenization defines a different measurement. JiWER independently checks edit counts after our tokens are fixed; it does not independently establish the linguistically correct Thai segmentation.

## Character error rate

CER uses character-level edit distance. Reference `cat` and prediction `car` need one substitution, so CER is `1/3 = 33.3%`. Unicode code points are counted; Thai combining marks can be separate units.

The historical raw CER applies NFKC, lowercase, and whitespace cleanup. Normalized CER additionally retains only letters, marks, and numbers, removing boundaries. For example, `สวัสดี ครับ!` and `สวัสดีครับ` match after this normalization, while `25` and `ยี่สิบห้า` remain different.

The original CER is retained in [its report](results.md). Its FLEURS ranking differs from the added WER profile. This is possible because the counted units and boundary handling differ; neither percentage can be substituted for the other.

## Clip wins and uncertainty

A clip win counts one result regardless of length or margin. Corpus error adds every edit and reference unit. Many narrow wins can be outweighed by a few large regressions.

Paired comparisons use matching clips, references, audio durations, language, and scoring profiles. WER intervals use 10,000 paired-bootstrap draws with seed `20260816`. The reduction is **baseline WER − candidate WER**: positive favors the candidate, negative favors the baseline named in that pair. An interval crossing zero does not establish a clear difference at 95% confidence.

These are clip-level intervals. Shared speakers, meetings, and microphones can create correlation that they do not model. The 100-clip English smoke test offers limited coverage. The Thai WER profile was added retrospectively. Read [the measured WER report](wer-results.md) for the actual intervals and source records.

## Request timing

| Metric | Meaning | Better direction |
|---|---|---|
| Median / p50 | Half the requests finish within this time | Lower |
| p95 | About 95% finish within this time | Lower |
| Real-time factor | Total timed request seconds / audio seconds | Lower |
| Audio seconds per wall second | Inverse of real-time factor | Higher |

If 60 seconds of audio takes 6 seconds to process, RTF is 0.10 and speed is 10× real time. It does not establish ten simultaneous users or a streaming first-word delay.

Requests were sequential and excluded warm-up. The sum does not include downloading datasets, model loading, or scoring. A faster median can coexist with a slower total if some requests take much longer. The English host was shared with other services, so latency is observational rather than an isolated capacity test.

The paired tools reject failed requests and mismatched selections rather than silently comparing different subsets. Hashes and [provenance](data-provenance.md) preserve the evidence, while the evaluation scope remains clip transcription rather than full-meeting diarization.

## Matched OpenThai comparison

OpenThai uses the same CER and language-specific WER profiles as the historical results. No canonical normalizer is added to lower its scores. New pairs verify selections, reference hashes, and durations; metadata explains that absent historical revision fields do not prove a historical pin. Decoder policy and timing conditions are documented in [the OpenThai protocol](openthai-benchmark.md).
