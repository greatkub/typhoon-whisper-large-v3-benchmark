# How to read the scores

Speech recognition turns audio into text. This repository checks both **how closely that text matches a reference** and **how long the requests took**. A low error rate and a short processing time answer different questions.

## Character error rate: how much text needed correcting?

Character error rate, or **CER**, counts the smallest number of character insertions, deletions, and substitutions needed to turn the predicted text into the reference text:

```text
CER = (insertions + deletions + substitutions) / reference characters
```

For example, reference `cat` and prediction `car` differ by one substitution: `1 / 3 = 33.3% CER`. The same calculation works on Thai text without needing to decide where each word starts and ends.

**Lower is better.** A CER of 10% means roughly ten character edits per hundred reference characters under this scorer. It does not mean exactly 90% of sentences are correct. CER can exceed 100% if the model inserts enough extra text.

The implementation counts Unicode characters after normalization. A Thai letter and its combining marks can occupy separate code points, so this is a character-based text score rather than a count of human-perceived syllables.

### Raw and normalized CER

Both models use the same processing rules:

| Score | Text processing before comparison | What it still penalizes |
|---|---|---|
| Raw CER | Unicode NFKC normalization, lowercase, and whitespace cleanup | Differences in spacing, punctuation, spelling, and content |
| Normalized CER | The raw processing, then retain Unicode letters, marks, and numbers | Spelling/content differences and different written forms of numbers |

For example, `สวัสดี ครับ!` and `สวัสดีครับ` become the same normalized text. However, `25` and `ยี่สิบห้า` remain different even when a person understands them as the same number. This scorer does not translate digits into spoken words or resolve meaning.

The original paired comparisons use these shared rules. A later experimental “Typhoon-like” normalizer was evaluated on 17 August 2026. It changed number and other formatting rules and lowered Typhoon's FLEURS score to 5.82%. The saved rescore does not include an OpenAI baseline. Comparing that 5.82% to OpenAI's original 8.684% would mix two scoring methods.

### Overall CER and clip wins answer different questions

The overall score is **corpus CER**: add the edits across all clips, then divide by the total number of reference characters. It is not the average of the clips' percentage error rates.

A clip win asks which model made fewer edits on one clip. Every clip contributes one win, tie, or loss, regardless of its length or the size of the difference. A model can win many clips narrowly and lose a few clips badly enough to have a higher overall CER. This happened in the full FLEURS comparison: Typhoon won 517 clips and lost 358, but its corpus CER was higher.

## Timing: how quickly were complete clips processed?

| Metric | Plain-language meaning | Better direction |
|---|---|---|
| Median latency / p50 | Half the measured requests finished within this time | Lower |
| p95 latency | About 95% of measured requests finished within this time | Lower |
| Total request time | Sum of the timed transcription requests | Lower for the same audio |
| Real-time factor / RTF | Request time divided by audio duration | Lower |
| Audio seconds per wall second | Audio duration divided by request time; the inverse of RTF | Higher |

Suppose 60 seconds of audio takes 6 seconds to process. Its RTF is `6 / 60 = 0.10`, and its processing speed is `60 / 6 = 10× real time`.

These measurements time sequential HTTP transcription requests, including the request and response. Warm-up requests are excluded. The total is not the elapsed time of downloading datasets, loading models, or scoring predictions. A “10× real time” result does not mean ten simultaneous users can be served or that a live stream produces its first word in one tenth of a second.

A model can have a lower median latency but a higher total request time. The median describes the middle request, while the total includes every request, including slow ones. Compare timing only on matching audio and serving conditions.

## Uncertainty: how much confidence should we put in a difference?

The paired comparisons resample matching clips **10,000 times** with bootstrap seed `20260816`. For each resample, they recompute corpus CER for both models. The reported interval summarizes the variation in their difference.

The sign convention is:

```text
Typhoon CER reduction = OpenAI CER - Typhoon CER
positive: Typhoon has lower error
negative: OpenAI has lower error
```

| Dataset | Observed Typhoon CER reduction | 95% bootstrap interval | Interpretation |
|---|---:|---:|---|
| FLEURS, 1,021 clips | −0.517 percentage points | −1.095 to +0.040 points | The interval crosses zero; this run does not establish a clear accuracy winner at 95% confidence |
| LOTUSDIS, 1,000 clips | +11.521 percentage points | +1.280 to +21.870 points | The interval supports lower Typhoon CER on the sampled clips |

These intervals describe variation when resampling the evaluated clips. They do not establish the result on every future recording. In particular, related LOTUSDIS microphone recordings and shared speakers can be correlated; this clip-level bootstrap does not model independent meetings or speakers.

The LOTUSDIS reduction is **11.52 percentage points** and about **18.97% relative** to OpenAI's error rate. Those are two ways to describe the same change:

```text
absolute reduction: 60.74% - 49.22% ≈ 11.52 percentage points
relative reduction: (60.74 - 49.22) / 60.74 ≈ 18.97%
```

## What makes these comparisons fair?

The historical paired runs were made on **16 August 2026**, with vLLM BF16 on **NVIDIA GB10 / DGX Spark**. Both used a local OpenAI-compatible transcription endpoint, `language=th`, and `temperature=0`. “OpenAI” identifies the locally served `openai/whisper-large-v3` checkpoint, not a hosted OpenAI API measurement.

FLEURS and LOTUSDIS use matching clip selections, reference transcripts, and audio durations for both models. The original requests all succeeded: 1,021 per model on FLEURS and 1,000 per model on LOTUSDIS. TVSpeech has 570 successful Typhoon requests and no saved OpenAI run. The [selection manifests](../data/manifests/) preserve the dataset row indices and order.

For a new comparison, use the same selected audio, reference text, scoring rules, serving configuration, and failure policy for both models. Run performance measurements with an otherwise comparable machine load. Keep failed requests visible; silently dropping different clips from each model changes the comparison.

The saved records do not preserve every detail required for bit-for-bit historical reproduction, such as a pinned original checkpoint revision. The manifests fix the selected row indices; dataset version changes can still change what an index means. Treat an inference rerun as a new measurement and record its dataset and model revisions.

## What these benchmarks leave for a separate test

The saved scores measure Thai clip transcription. They do not establish accuracy for your own microphone, vocabulary, speakers, or background noise. They also do not measure streaming time to first result, concurrent-user capacity, memory consumption, word error rate, speaker separation, or complete meeting diarization.

Choose recordings close to your intended use, agree on the scoring rules before looking at results, and report errors and speed together. The [dataset guide](benchmarks-explained.md) explains which of the three benchmarks is closest to each question; the [README](../README.md) contains the runnable workflow.
