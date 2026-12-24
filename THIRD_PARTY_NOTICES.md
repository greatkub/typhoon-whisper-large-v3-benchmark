# Third-party notices

The benchmark software and documentation are copyright © 2026 greatkub and distributed under the [MIT License](LICENSE). Upstream reference text and other dataset-derived material keep their own terms. No dataset audio or model weights are bundled in this repository.

## Dataset reference material

### FLEURS

- **Source:** [Google FLEURS](https://huggingface.co/datasets/google/fleurs), Thai configuration `th_th`, `test` split.
- **Attribution:** Google; Alexis Conneau and coauthors, *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech* (2022). [Paper and full author list](https://arxiv.org/abs/2205.12446).
- **Declared license:** [Creative Commons Attribution 4.0 International — CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Material here:** Selected reference transcripts, benchmark predictions and measurements for 1,021 rows. References are preserved as recorded; audio is downloaded separately from upstream.

### TVSpeech

- **Source:** [Typhoon TVSpeech](https://huggingface.co/datasets/typhoon-ai/TVSpeech), `test` split.
- **Attribution:** Typhoon Team / SCB 10X; Warit Sirichotedumrong and coauthors, *Typhoon ASR Real-time: FastConformer-Transducer for Thai Automatic Speech Recognition* (2026). [Technical report](https://arxiv.org/abs/2601.13044).
- **Declared license:** Creative Commons Attribution (**CC BY**). The source card does not identify a license version; none is inferred here.
- **Material here:** Reference transcripts, Typhoon predictions and measurements for 570 rows. References are preserved as recorded. The source card describes public YouTube media with manual Thai transcriptions; audio is not redistributed here.

### LOTUSDIS

- **Source:** [NECTEC LOTUSDIS](https://huggingface.co/datasets/nectec/LOTUSDIS), sampled `test` rows.
- **Attribution:** NECTEC; Pattara Tipaksorn, Sumonmas Thatphithakkul, Vataya Chunwijitra, and Kwanchiva Thangthai, *LOTUSDIS: A Thai far-field meeting corpus for robust conversational ASR* (2025). [Paper](https://arxiv.org/abs/2509.18722).
- **Declared license:** [Creative Commons Attribution-ShareAlike 4.0 International — CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **Material here:** A 1,000-row reference selection, predictions, timings, microphone/speaker metadata, and analysis summaries. References are preserved as recorded. Any distributed adaptations of LOTUSDIS reference material remain under CC BY-SA 4.0; the software MIT license does not relicense that material.

The benchmark adds clip selections, model predictions, timing measurements, and score calculations. See [data provenance](docs/data-provenance.md) for original filenames, preserved artifacts, recovered revisions, and historical limitations. Preserve the relevant source attribution and license information when redistributing dataset material.

## Models downloaded separately

| Model | Upstream license declaration | Source |
|---|---|---|
| `typhoon-ai/typhoon-whisper-large-v3` | MIT in its model card | [Typhoon model card](https://huggingface.co/typhoon-ai/typhoon-whisper-large-v3) |
| `openai/whisper-large-v3` | Apache 2.0 in its Hugging Face model-card metadata | [OpenAI checkpoint card](https://huggingface.co/openai/whisper-large-v3) |

The [OpenAI Whisper source repository's license](https://github.com/openai/whisper/blob/main/LICENSE) is MIT. That is a separate upstream declaration from the Hugging Face checkpoint card. The Typhoon model card also links [OpenTyphoon terms](https://opentyphoon.ai/tac) and its [privacy notice](https://opentyphoon.ai/privacy). Consult the actual downloaded model distribution and its notices when using it.

The optional serving container and Python dependencies are obtained separately and retain their upstream licenses and notices. They are not included in the repository's MIT license grant.

## Additional scoring dependencies

Thai WER uses [PyThaiNLP 5.3.5](https://pypi.org/project/pythainlp/5.3.5/) and its packaged Thai word list. Independent word-edit validation uses [JiWER 4.0.0](https://pypi.org/project/jiwer/4.0.0/) and RapidFuzz 4.0.1. Packages are downloaded separately; their own licenses apply. This benchmark's declared normalization and Thai segmentation profile are documented alongside the results.
