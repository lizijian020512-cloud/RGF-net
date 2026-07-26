#!/usr/bin/env python3
"""Fine-tune VoxTell as a report-conditioned localizer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from report_voxtell.config import load_yaml, require_keys
from report_voxtell.localization.finetune import LocalizerConfig, finetune


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML configuration file")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()

    config = load_yaml(arguments.config)
    require_keys(config, "prepared_dir", "voxtell_weights", "text_model", "output_dir")
    finetune(LocalizerConfig.from_mapping(config), torch.device(arguments.device))


if __name__ == "__main__":
    main()
