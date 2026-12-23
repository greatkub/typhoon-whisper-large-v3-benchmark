PYTHON ?= python3

.PHONY: test verify
test:
	$(PYTHON) -m unittest discover -s tests -v

verify: test
	$(PYTHON) scripts/verify_data.py
	$(PYTHON) scripts/summarize.py --check
