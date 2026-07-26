#!/usr/bin/env python3
"""Train RGF-Net, or one of its ablation variants, by five-fold cross-validation.

Without ``--fold`` every fold is trained in sequence. Passing ``--fold`` trains
exactly one model, so the folds can be spread across several GPUs or jobs.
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
from report_voxtell.segmentation.folds import fold_seed, make_folds
from report_voxtell.segmentation.training import SegmentationConfig, train_fold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML configuration file")
    parser.add_argument("--fold", type=int, help="Train only this fold (0-4)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()

    raw_config = load_yaml(arguments.config)
    require_keys(raw_config, "prepared_dir", "output_dir")
    config = SegmentationConfig.from_mapping(raw_config)
    device = torch.device(arguments.device)

    generation = open_generation(config.prepared_dir)
    cohort_hashes = generation.cohort_hashes(config.cohort)
    if not cohort_hashes:
        raise SystemExit(f"prepared generation has no {config.cohort} cases")
    folds = make_folds(cohort_hashes, seed=config.seed)

    if arguments.fold is None:
        requested = list(range(len(folds)))
    elif 0 <= arguments.fold < len(folds):
        requested = [arguments.fold]
    else:
        parser.error(f"--fold must be in 0..{len(folds) - 1}")

    output_root = Path(config.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    for index in requested:
        fold = folds[index]
        seed = fold_seed(config.seed, index)
        torch.manual_seed(seed)
        np.random.seed(seed)

        print(
            f"variant={config.variant} fold={index} "
            f"train={len(fold.train)} validation={len(fold.held_out)}",
            flush=True,
        )
        summary = train_fold(
            generation,
            fold.train,
            fold.held_out,
            config,
            device,
            output_root / f"fold{index}.pt",
        )
        (output_root / f"fold{index}_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
