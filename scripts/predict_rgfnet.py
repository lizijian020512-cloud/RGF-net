#!/usr/bin/env python3
"""Segment a prepared cohort with the trained RGF-Net checkpoints.

Every checkpoint found in the run directory contributes to one ensemble; their
voxel probabilities are averaged and thresholded at 0.5. Use ``--checkpoint`` to
predict with a specific model instead.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from report_voxtell.config import load_yaml, require_keys
from report_voxtell.generation import open_generation
from report_voxtell.segmentation.inference import predict, save_predictions
from report_voxtell.segmentation.training import SegmentationConfig, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML configuration file")
    parser.add_argument("--output-dir", type=Path, required=True, help="Where to write masks")
    parser.add_argument("--cohort", help="Cohort to segment (defaults to the external cohort)")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=[],
        help="Checkpoint to use; repeatable. Defaults to every fold in output_dir.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()

    raw_config = load_yaml(arguments.config)
    require_keys(raw_config, "prepared_dir", "output_dir")
    config = SegmentationConfig.from_mapping(raw_config)
    device = torch.device(arguments.device)

    checkpoints = arguments.checkpoint or sorted(Path(config.output_dir).glob("fold*.pt"))
    if not checkpoints:
        raise SystemExit(f"no checkpoints found in {config.output_dir}")

    generation = open_generation(config.prepared_dir)
    cohort = arguments.cohort or config.external_cohort
    case_hashes = generation.cohort_hashes(cohort)
    if not case_hashes:
        raise SystemExit(f"prepared generation has no {cohort} cases")

    models = [load_model(path, config, device) for path in checkpoints]
    predictions = predict(models, generation, case_hashes, config, device)
    save_predictions(predictions, arguments.output_dir)
    print(
        f"segmented {len(predictions)} {cohort} cases with "
        f"{len(models)} model(s) into {arguments.output_dir}"
    )


if __name__ == "__main__":
    main()
