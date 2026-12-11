# Report-Guided csPCa Segmentation on Biparametric MRI

This repository contains code for RGF-Net: it validates de-identified
prostate MRI manifests, preprocesses images, perturbs lesion annotations, produces structured
reports, fine-tunes VoxTell as a report-conditioned localizer, and trains the report-guided
segmentation network. It contains no patient data, trained weights, or prepared outputs, and no
evaluation or metric code.

**The complete code is coming soon.**

## Installation

```bash
python -m pip install .
```

The report-preparation stage needs nothing further. Training and inference additionally need the
optional `train` extra; the localizer stage needs the `localizer` extra as well, together with
separately obtained VoxTell weights and a text encoder.

## Usage

Create a private manifest from the header-only template, set local relative paths in a copy of
`configs/report_generation.yaml`, and run:

```bash
python scripts/prepare_reports.py --config configs/report_generation.yaml
```

Every later stage reads the published generation that this command produces:

```bash
python scripts/finetune_localizer.py --config configs/localizer_finetune.yaml
python scripts/export_similarity_maps.py --config configs/localizer_finetune.yaml \
    --checkpoint outputs/localizer/localizer_best.pt --similarity-dir outputs/similarity
python scripts/train_rgfnet.py --config configs/rgfnet.yaml
python scripts/predict_rgfnet.py --config configs/rgfnet.yaml --output-dir outputs/masks
```

`configs/baseline.yaml`, `configs/rgfm.yaml`, and `configs/report.yaml` run the three ablations
of the same architecture. See [`docs/reproduction.md`](docs/reproduction.md) for the full
sequence and [`docs/code_manuscript_checklist.md`](docs/code_manuscript_checklist.md) for the
mapping to manuscript sections.

## Data sources

Data are not redistributed. Refer to
[Prostate-MRI-US-Biopsy (TCIA)](https://www.cancerimagingarchive.net/collection/prostate-mri-us-biopsy/)
and [PI-CAI public data](https://pi-cai.grand-challenge.org/DATA/) under their respective access
terms. KU is an institutional, restricted cohort; it is not provided here and has no public download
entry.

Pretrained VoxTell weights, text-encoder weights, and our trained checkpoints are not
distributed here. Obtain the backbone from the official
[VoxTell](https://github.com/MIC-DKFZ/VoxTell) repository. This link does not guarantee API compatibility
with the version used by the authors.

## Citation

See [`CITATION.cff`](CITATION.cff).

Copyright © 2026 Zijian Li. All rights reserved.
