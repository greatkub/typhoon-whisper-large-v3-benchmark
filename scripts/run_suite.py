#!/usr/bin/env python3
"""Run the three Thai selections or one light 100-clip English selection."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    "thai": (("fleurs", "fleurs-th"), ("tvspeech", "tvspeech"), ("lotusdis", "lotusdis-1000")),
    "english": (("fleurs-en", "fleurs-en-us"),),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--suite", choices=SUITES, default="thai", help="Thai keeps three historical selections; English uses the fixed 100-clip FLEURS en_us manifest")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    datasets = SUITES[args.suite]
    for dataset, slug in datasets:
        manifest = ROOT / "data/manifests" / f"{slug}.json"
        if not manifest.is_file():
            parser.error(f"Missing selection {manifest}; prepare a pinned manifest before inference")
        output = args.output_dir.resolve() / slug / "result.json"
        if output.exists():
            parser.error(f"Refusing to overwrite {output}; choose a fresh --output-dir")
    for dataset, slug in datasets:
        subprocess.run([
            sys.executable, str(ROOT / "benchmark/run.py"),
            "--dataset", dataset,
            "--manifest", str(ROOT / "data/manifests" / f"{slug}.json"),
            "--model", args.model, "--api-base", args.api_base,
            "--timeout", str(args.timeout), "--warmup", str(args.warmup),
            "--output", str(args.output_dir.resolve() / slug / "result.json"),
        ], check=True)


if __name__ == "__main__":
    main()
