# What does each benchmark tell us?

We use **three source datasets** and **four test selections**: the three existing Thai selections plus one small English selection from FLEURS. That is **2,691 selected rows across two languages**. The eleven represented model runs contain 7,503 scored predictions. OpenThai uses all four selections; TVSpeech compares it with Typhoon, with no saved OpenAI run.

| Selection | Clips | Question it helps answer |
|---|---:|---|
| FLEURS Thai | 1,021; full test split | Can the models transcribe people reading Thai sentences? |
| TVSpeech | 570; full test split | How do Typhoon and OpenThai handle Thai public videos, names, and technical terms? |
| LOTUSDIS | 1,000 sampled test rows | What happens with conversation, different microphones, and overlapping voices? |
| FLEURS English | 100 sampled test rows | What happens in a quick English read-speech check? |

A row means one dataset clip and its reference, not necessarily an independent speaker or utterance. LOTUSDIS contains related recordings from different microphones. Adding another model doubles predictions for its selection, not the number of datasets.

## FLEURS: a common read-speech baseline

[FLEURS](https://huggingface.co/datasets/google/fleurs) contains recorded reading in many languages. We retain all 1,021 Thai `th_th/test` rows and add a **100-row English `en_us/test` sample**. The complete upstream English test split has 647 rows; our published English benchmark uses only the fixed 100-row manifest.

This is like a controlled reading exercise. It helps compare recognition on a shared set of sentences. It does not reproduce long meetings, interruptions, or every accent. [The English protocol](english-benchmark-protocol.md) explains the lightweight sample and how the published Typhoon subset was selected.

## TVSpeech: public videos, names, and technical terms

[TVSpeech](https://huggingface.co/datasets/typhoon-ai/TVSpeech) supplies 570 clips, about 3.75 hours, from public YouTube material including finance, technology, and variety vlogs. The source was curated for names and specialist terms.

It adds a speech domain beyond reading. The original archive contains Typhoon only; the new OpenThai run adds a comparison on the same references. There is still no OpenAI TVSpeech baseline. A lower score than another dataset can reflect easier audio or different references rather than an improvement in the model.

## LOTUSDIS: conversational and microphone difficulties

[LOTUSDIS](https://huggingface.co/datasets/nectec/LOTUSDIS) is conversational meeting audio. Our selection uses 1,000 of 27,580 test rows, with seed `20260816`. It includes lavalier, condenser, JBL, and Bluetooth microphone conditions and both single-speaker and overlapping speech.

This helps reveal where recognition breaks down when microphones are distant or voices overlap. The labels are used to group errors; they are not supplied to the models. This is short-clip ASR, not a test of who spoke when or an entire speaker-attributed meeting transcript. Both models still have high error rates on difficult conditions.

## What should I compare?

Compare models **within the same selection and scoring profile**. [The WER report](wer-results.md) contains actual word-error results, counts, uncertainty, and the English output-language observation. [The original CER report](results.md) preserves the earlier character-error measurements. WER and CER answer different questions, so their rankings can differ.

The earlier 100-clip Thai FLEURS pilot reuses the Thai test split. A normalization rescore reuses predictions. The S010 diarization experiment comes from LOTUSDIS. None adds a new source dataset to the count above.

## Adding OpenThai without changing the test

[OpenThai 2.1](openthai-benchmark.md) is evaluated on the same four manifests. Its four new runs add predictions, not new audio selections. Word and character normalization remain frozen, and comparisons retain the original archived values.
