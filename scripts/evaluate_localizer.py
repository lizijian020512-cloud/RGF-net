#!/usr/bin/env python3
"""Evaluate the exported similarity maps as a stand-alone segmenter and localizer.

Reproduces the two views of manuscript §4.2: thresholding the map gives voxel
and lesion metrics, while the distance from its global peak to the nearest
reference lesion gives Loc@5 mm and Loc@10 mm.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import nibabel as nib

from report_voxtell.config import load_yaml, require_keys
from report_voxtell.evaluation.metrics import localization_rate, peak_distance_mm
from report_voxtell.evaluation.report import evaluate_case, write_results
from report_voxtell.generation import open_generation
from report_voxtell.localization.export import load_similarity_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML configuration file")
    parser.add_argument("--similarity-dir", type=Path, required=True, help="Exported maps")
    parser.add_argument("--results-dir", type=Path, required=True, help="Where to write metrics")
    parser.add_argument("--cohort", action="append", default=[], help="Cohort to evaluate")
    parser.add_argument("--threshold", type=float, default=0.5)
    arguments = parser.parse_args()

    config = load_yaml(arguments.config)
    require_keys(config, "prepared_dir")
    generation = open_generation(config["prepared_dir"])

    for cohort in arguments.cohort or ["picai", "ku"]:
        case_hashes = generation.cohort_hashes(cohort)
        if not case_hashes:
            continue
        results = []
        distances = []
        for case_hash in case_hashes:
            case = generation.load(case_hash)
            similarity = load_similarity_map(arguments.similarity_dir, case_hash)
            spacing = nib.affines.voxel_sizes(case.affine)
            results.append(
                evaluate_case(
                    case_hash,
                    similarity,
                    case.lesion,
                    threshold=arguments.threshold,
                    spacing_mm=spacing,
                )
            )
            distances.append(peak_distance_mm(similarity, case.lesion, spacing_mm=spacing))

        summary = write_results(results, arguments.results_dir, name=f"localizer_{cohort}")
        summary["loc_at_5mm"] = localization_rate(distances, 5.0)
        summary["loc_at_10mm"] = localization_rate(distances, 10.0)
        (arguments.results_dir / f"localizer_{cohort}_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(json.dumps({cohort: summary}, indent=2))


if __name__ == "__main__":
    main()
