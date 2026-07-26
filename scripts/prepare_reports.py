#!/usr/bin/env python3
"""Prepare de-identified structured reports from YAML configuration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make this source checkout executable before an editable package installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from report_voxtell.config import load_yaml, require_keys
from report_voxtell.reports.prepare import prepare_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML configuration file")
    arguments = parser.parse_args()
    try:
        config = load_yaml(arguments.config)
        require_keys(config, "manifest_path", "output_dir")
        seed = config.get("seed", 17)
        prepare_manifest(config["manifest_path"], config["output_dir"], seed=seed)
    except Exception:
        print("prepare_reports: unable to prepare reports", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
