# Code–Manuscript Checklist

| Manuscript statement | Implementation | Verification |
| --- | --- | --- |
| §3.1 uses de-identified study manifests for the stated cohorts. | `data/manifest.py`, `manifest.example.csv` | `test_manifest.py`, `test_public_repository.py` |
| §3.2 perturbs lesion annotations by 1–3 mm and preserves approximate location and multiplicity. | `targets/perturb.py`, `reports/prepare.py` | `test_perturb.py`, `test_prepare.py` |
| §3.2 derives physical-space location, zone, size, multiplicity, grade, and available clinical fields for a fixed report template. | `reports/lesions.py`, `reports/template.py` | `test_lesions.py`, `test_template.py` |
| §3.3 fine-tunes VoxTell as a report-conditioned localizer and exports an image-aligned similarity map. | `localization/adapter.py`, `localization/finetune.py`, `localization/export.py` | `localization/test_adapter.py` |
| §3.3 constrains the localizer response to the prostate and to the zone named by the report. | `localization/support.py`, `localization/losses.py` | `localization/test_support.py`, `localization/test_localization_losses.py` |
| §3.4 inserts RGFM before the encoder: cross-modal gating, channel-then-spatial attention, and report-guided prior conditioning. | `segmentation/rgfm.py` | `segmentation/test_rgfm.py` |
| §3.4 uses a 3D nnU-Net encoder-decoder backbone; Table 2 ablates RGFM and the report prior. | `segmentation/network.py` | `segmentation/test_network.py` |
| §3.5 uses 1-mm isotropic data and a zero-padded 96³ prostate-centred crop for every channel. | `preprocessing/volume.py`, `reports/prepare.py`, `segmentation/dataset.py` | `preprocessing/test_volume.py`, `segmentation/test_dataset.py` |
| §3.5 applies geometric augmentation to all channels and intensity augmentation only to the MR sequences. | `segmentation/dataset.py` | `segmentation/test_dataset.py` |
| §3.5 optimises BCE plus soft Dice with AdamW, warm-up into cosine decay, and bfloat16 mixed precision. | `segmentation/losses.py`, `segmentation/training.py` | `segmentation/test_segmentation_losses.py`, `segmentation/test_training.py` |
| §3.5 uses five-fold cross-validation and ensembles checkpoints by averaging probabilities at a 0.5 threshold. | `segmentation/folds.py`, `segmentation/inference.py` | `segmentation/test_folds.py`, `segmentation/test_inference.py` |

This mapping covers the method up to trained models and their predicted masks. Evaluation is
deliberately out of scope: the repository ships no metric, statistics, or figure code, so §4 of
the manuscript has no counterpart here and its reported numbers cannot be produced from it.

Also out of scope are patient data, prepared artifacts, trained checkpoints, and third-party
model weights. Running these stages reproduces the method, not the manuscript's results, which
depend on cohorts this repository cannot distribute.