#!/usr/bin/env python3
"""Train RGF-Net, or one of its ablation variants, by nested five-fold CV.

Without ``--outer-fold``/``--inner-fold`` every one of the 25 models is trained
in sequence. Passing both trains exactly one model, so the folds can be spread
across several GPUs or jobs and later evaluated together.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from report_voxtell.config import load_yaml, require_keys
from report_voxtell.generation import open_generation
from report_voxtell.segmentation.nested_cv import fold_seed, nested_folds
from report_voxtell.segmentation.training import SegmentationConfig, train_fold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML configuration file")
    parser.add_argument("--outer-fold", type=int, help="Outer fold index (0-4)")
    parser.add_argument("--inner-fold", type=int, help="Inner fold index (0-4)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()

    if (arguments.outer_fold is None) != (arguments.inner_fold is None):
        parser.error("--outer-fold and --inner-fold must be given together")

    raw_config = load_yaml(arguments.config)
    require_keys(raw_config, "prepared_dir", "output_dir")
    config = SegmentationConfig.from_mapping(raw_config)
    device = torch.device(arguments.device)

    generation = open_generation(config.prepared_dir)
    cohort_hashes = generation.cohort_hashes(config.cohort)
    if not cohort_hashes:
        raise SystemExit(f"prepared generation has no {config.cohort} cases")
    folds = nested_folds(cohort_hashes, seed=config.seed)

    if arguments.outer_fold is None:
        requested = [
            (outer_index, inner_index)
            for outer_index in range(len(folds))
            for inner_index in range(len(folds[outer_index][1]))
        ]
    else:
        requested = [(arguments.outer_fold, arguments.inner_fold)]

    output_root = Path(config.output_dir)
    for outer_index, inner_index in requested:
        outer, inner_folds = folds[outer_index]
        inner = inner_folds[inner_index]
        seed = fold_seed(config.seed, outer_index, inner_index)
        torch.manual_seed(seed)
        np.random.seed(seed)

        outer_dir = output_root / f"outer{outer_index}"
        outer_dir.mkdir(parents=True, exist_ok=True)
        (outer_dir / "test_case_hashes.json").write_text(
            json.dumps(list(outer.held_out), indent=2), encoding="utf-8"
        )

        print(
            f"variant={config.variant} outer={outer_index} inner={inner_index} "
            f"train={len(inner.train)} validation={len(inner.held_out)} "
            f"test={len(outer.held_out)}",
            flush=True,
        )
        summary = train_fold(
            generation,
            inner.train,
            inner.held_out,
            config,
            device,
            outer_dir / f"inner{inner_index}.pt",
        )
        (outer_dir / f"inner{inner_index}_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
