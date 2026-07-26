# Structured Report Preparation for VoxTell

This repository contains the manuscript-aligned pipeline that validates de-identified prostate
MRI manifests, preprocesses images, perturbs lesion annotations, and produces structured
reports. It contains no patient data or prepared outputs.

## Installation

```bash
python -m pip install .
```

## Usage

Create a private manifest from the header-only template, set local relative paths in a copy of
`configs/report_generation.yaml`, and run:

```bash
python scripts/prepare_reports.py --config configs/report_generation.yaml
```

## Data sources

Data are not redistributed. Refer to
[Prostate-MRI-US-Biopsy (TCIA)](https://www.cancerimagingarchive.net/collection/prostate-mri-us-biopsy/)
and [PI-CAI public data](https://pi-cai.grand-challenge.org/DATA/) under their respective access
terms. KU is an institutional, restricted cohort; it is not provided here and has no public download
entry.

VoxTell fine-tuning code, trained weights or checkpoints, and inference export are intentionally
not distributed. For downstream model use, see the official
[VoxTell](https://github.com/MIC-DKFZ/VoxTell) repository. This link does not guarantee API compatibility
with the authors' private pipeline.

## Citation

See [`CITATION.cff`](CITATION.cff).

Copyright © 2026 Zijian Li. All rights reserved.
