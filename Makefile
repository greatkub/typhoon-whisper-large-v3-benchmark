PYTHON ?= python3

.PHONY: test verify verify-wer
test:
	$(PYTHON) -m unittest discover -s tests -v

verify: test
	$(PYTHON) scripts/verify_data.py
	$(PYTHON) scripts/summarize.py --check
	$(MAKE) verify-wer PYTHON="$(PYTHON)"

verify-wer:
	$(PYTHON) benchmark/rescore_wer.py --output-dir data/derived/wer-thai --check
	$(PYTHON) benchmark/rescore_wer.py --language en --input data/runs/2026-12-24/fleurs-en-us/typhoon-whisper-large-v3.json data/runs/2026-12-24/fleurs-en-us/openai-whisper-large-v3.json --output-dir data/derived/wer-english --check
	$(PYTHON) scripts/validate_wer_jiwer.py --require-english --check
	$(PYTHON) scripts/summarize_wer.py --check
