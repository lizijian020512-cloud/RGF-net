#!/usr/bin/env python3
"""Export report-derived lesion similarity maps for the segmentation cohorts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from report_voxtell.config import load_yaml, require_keys
from report_voxtell.localization.export import export_similarity_maps, load_localizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML configuration file")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Localizer checkpoint")
    parser.add_argument("--similarity-dir", type=Path, required=True, help="Export destination")
    parser.add_argument("--cohort", action="append", default=[], help="Cohort to export")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()

    config = load_yaml(arguments.config)
    require_keys(config, "prepared_dir", "voxtell_weights", "text_model")
    device = torch.device(arguments.device)
    positional = tuple(config.get("positional_embedding_size", (6, 6, 6)))

    model = load_localizer(
        arguments.checkpoint,
        config["voxtell_weights"],
        device,
        positional_embedding_size=positional,  # type: ignore[arg-type]
    )
    exported = export_similarity_maps(
        config["prepared_dir"],
        arguments.similarity_dir,
        model,
        text_model=config["text_model"],
        device=device,
        cohorts=tuple(arguments.cohort) or ("picai", "ku"),
    )
    print(f"exported {len(exported)} similarity maps to {arguments.similarity_dir}")


if __name__ == "__main__":
    main()
