# Code–Manuscript Checklist

This mapping is limited to the public implementation before model fine-tuning.

| Manuscript statement | Public implementation | Verification |
| --- | --- | --- |
| §3.1 uses de-identified study manifests for the stated cohorts. | `data/manifest.py`, `manifest.example.csv` | `test_manifest.py`, `test_public_repository.py` |
| §3.2 perturbs lesion annotations by 1–3 mm and preserves approximate location and multiplicity. | `targets/perturb.py`, `reports/prepare.py` | `test_perturb.py`, `test_prepare.py` |
| §3.2 derives physical-space location, zone, size, multiplicity, grade, and available clinical fields for a fixed report template. | `reports/lesions.py`, `reports/template.py` | `test_lesions.py`, `test_template.py` |
| §3.3 uses VoxTell downstream of report preparation. | Intentionally delegated to the official [VoxTell](https://github.com/MIC-DKFZ/VoxTell) repository; no local implementation is published. | Not applicable to this public code boundary. |
| §3.5 uses 1-mm isotropic data and a zero-padded 96³ prostate-centered crop. | `preprocessing/volume.py`, `reports/prepare.py` | `test_volume.py`, `test_prepare.py` |

Out of scope are fine-tuning, learned parameters, localization-map export, later fusion and
segmentation, cross-validation, performance tables, figures, clinical conclusions, patient
data, and prepared artifacts. This repository does not claim to reproduce those results.
