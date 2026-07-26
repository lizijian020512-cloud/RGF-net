#!/usr/bin/env python3
"""Evaluate the nested-CV ensemble internally and on the external cohort.

Internally, each outer fold is predicted by the five inner models trained on its
own pool, so no test case ever informed the models that predict it. Externally,
every trained model contributes to one ensemble over the whole cohort.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import nibabel as nib
import torch

from report_voxtell.config import load_yaml, require_keys
from report_voxtell.evaluation.report import evaluate_case, write_results
from report_voxtell.generation import open_generation
from report_voxtell.segmentation.nested_cv import (
    ENSEMBLE_THRESHOLD,
    ensemble_predict,
    nested_folds,
    save_predictions,
)
from report_voxtell.segmentation.training import SegmentationConfig, load_model


def _checkpoints(outer_dir: Path) -> list[Path]:
    return sorted(outer_dir.glob("inner*.pt"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML configuration file")
    parser.add_argument("--results-dir", type=Path, required=True, help="Where to write metrics")
    parser.add_argument("--save-maps", action="store_true", help="Also save probability maps")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()

    raw_config = load_yaml(arguments.config)
    require_keys(raw_config, "prepared_dir", "output_dir")
    config = SegmentationConfig.from_mapping(raw_config)
    device = torch.device(arguments.device)

    generation = open_generation(config.prepared_dir)
    output_root = Path(config.output_dir)
    folds = nested_folds(generation.cohort_hashes(config.cohort), seed=config.seed)

    internal_results = []
    all_checkpoints: list[Path] = []
    for outer_index, (outer, _) in enumerate(folds):
        outer_dir = output_root / f"outer{outer_index}"
        checkpoints = _checkpoints(outer_dir)
        if not checkpoints:
            raise SystemExit(f"no inner checkpoints in {outer_dir}")
        all_checkpoints.extend(checkpoints)

        models = [load_model(path, config, device) for path in checkpoints]
        predictions = ensemble_predict(models, generation, outer.held_out, config, device)
        if arguments.save_maps:
            save_predictions(
                predictions, arguments.results_dir / "internal" / f"outer{outer_index}"
            )
        for case_hash, (probability, reference) in predictions.items():
            spacing = nib.affines.voxel_sizes(generation.load(case_hash).affine)
            internal_results.append(
                evaluate_case(
                    case_hash,
                    probability,
                    reference,
                    threshold=ENSEMBLE_THRESHOLD,
                    spacing_mm=spacing,
                )
            )
        del models

    internal_summary = write_results(internal_results, arguments.results_dir, name="internal")
    print(json.dumps({"internal": internal_summary}, indent=2))

    external_hashes = generation.cohort_hashes(config.external_cohort)
    if not external_hashes:
        return

    models = [load_model(path, config, device) for path in all_checkpoints]
    predictions = ensemble_predict(models, generation, external_hashes, config, device)
    if arguments.save_maps:
        save_predictions(predictions, arguments.results_dir / "external")
    external_results = [
        evaluate_case(
            case_hash,
            probability,
            reference,
            threshold=ENSEMBLE_THRESHOLD,
            spacing_mm=nib.affines.voxel_sizes(generation.load(case_hash).affine),
        )
        for case_hash, (probability, reference) in predictions.items()
    ]
    external_summary = write_results(external_results, arguments.results_dir, name="external")
    print(json.dumps({"external": external_summary}, indent=2))


if __name__ == "__main__":
    main()
