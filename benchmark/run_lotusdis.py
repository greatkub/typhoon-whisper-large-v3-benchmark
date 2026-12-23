#!/usr/bin/env python3
"""Compatibility entry point for LOTUSDIS; prefer run.py --dataset lotusdis."""
import sys

from run import main

if __name__ == "__main__":
    if "--dataset" in sys.argv:
        raise SystemExit("run_lotusdis.py fixes --dataset lotusdis; use run.py to choose a dataset")
    sys.argv.extend(["--dataset", "lotusdis"])
    main()
