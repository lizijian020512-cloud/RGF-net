# Pipeline guide

**The complete code is coming soon.**

This guide covers the pipeline from structured report preparation through
localizer fine-tuning, segmentation training, and inference. It requires Linux/POSIX, Python
3.12, and separately obtained, de-identified local inputs. It does not download or redistribute
data or weights, and it contains no evaluation or metric code.

## Data and manifest

Consult [Prostate-MRI-US-Biopsy (TCIA)](https://www.cancerimagingarchive.net/collection/prostate-mri-us-biopsy/)
and [PI-CAI public data](https://pi-cai.grand-challenge.org/DATA/) for official public access
information. KU is governed as an institutional, restricted cohort and has no public download
entry. Follow every source's license, data-use agreement, and ethics requirements.

Keep all case files and private manifests outside version control. Start with the header-only
`examples/manifest.example.csv`; its columns are:

`case_key`, `cohort`, `t2w_path`, `adc_path`, `dwi_path`, `zonal_mask_path`,
`lesion_mask_path`, `additional_lesion_mask_paths`, `urethra_mask_path`, `grade_group`,
`psa`, `psa_density`, `prostate_volume`, and `age`.

The three image channels, zonal mask, and primary lesion mask are required. Additional lesion
masks are separated by `|`; urethra and clinical values other than Grade Group may be empty.
Use de-identified case keys and paths relative to the manifest directory. The `cohort` column
drives every later stage: `prostate_mri_us_biopsy` trains the localizer, `picai` trains the
segmentation network, and `ku` is the held-out institutional cohort.

## Stage 1 — Prepare

Copy `configs/report_generation.yaml`, set `manifest_path` and `output_dir`, and run:

```bash
python scripts/prepare_reports.py --config <report-config.yaml>
```

The pipeline checks MRI values, affine invertibility, physical field-of-view overlap, and exact
T2/mask geometry before processing. It resamples MRI to 1-mm isotropic spacing, applies the
zero-padded 96³ prostate-centred crop, perturbs each lesion by 1–3 mm, derives RAS-space lesion
descriptors, and renders the fixed report template.

The immutable schema-v3 generation contains prepared arrays, reports, and hash-only
provenance. It binds outputs to the source manifest digest and canonical per-case record
digests; regenerate older schema versions. Each `prepared.npz` holds the three MRI channels,
the zonal labels, the unperturbed reference lesion used as segmentation supervision, the
perturbed coarse target used as localization supervision, the anatomical support, and the crop
affine.

## Stage 2a — Localizer fine-tuning

Install the optional dependencies with `python -m pip install .[train,localizer]` and obtain the
VoxTell weights and text encoder yourself; neither is redistributed here. Copy
`configs/localizer_finetune.yaml`, set `prepared_dir`, `voxtell_weights`, and `text_model`, then:

```bash
python scripts/finetune_localizer.py --config <localizer-config.yaml>
```

Only the biopsy cohort is used, so no PI-CAI or KU case informs the localizer. The VoxTell
backbone stays frozen apart from its text-conditioning parameters; the learnable channel
adapter, initialised to pass T2W through unchanged, admits ADC, DWI, and zonal anatomy.
Checkpoints are selected on validation loss.

## Stage 2b — Similarity-map export

```bash
python scripts/export_similarity_maps.py --config <localizer-config.yaml> \
    --checkpoint outputs/localizer/localizer_best.pt --similarity-dir outputs/similarity
```

One `float32` map per case is written on the same 1-mm, 96³ crop as the prepared arrays, so it
needs no further resampling.

## Stage 3 — Segmentation training and inference

```bash
python scripts/train_rgfnet.py --config configs/rgfnet.yaml
python scripts/predict_rgfnet.py --config configs/rgfnet.yaml --output-dir outputs/masks
```

Training runs five-fold cross-validation over the PI-CAI cohort: each fold trains one model and
selects its checkpoint on that fold's held-out cases. All five are trained in sequence by
default; passing `--fold` trains exactly one, so the folds can be spread across GPUs or jobs.

Inference averages the voxel probabilities of every checkpoint in the run directory and
thresholds at 0.5, writing `probability.npy` and `segmentation.npy` per case. `--cohort` selects
which prepared cohort to segment and `--checkpoint` restricts the ensemble to specific models.

Scoring the resulting masks is left to you; this repository deliberately ships no metric code,
so the manuscript's reported numbers cannot be produced from it.

The three ablations run the same commands against `configs/baseline.yaml`, `configs/rgfm.yaml`,
and `configs/report.yaml`. The similarity channel is zeroed rather than removed in the no-report
variants, so the input shape is identical across the grid.

Trained weights, prepared artifacts, and third-party model weights are outside this repository.
The official [VoxTell](https://github.com/MIC-DKFZ/VoxTell) project is the backbone reference;
its public API is not asserted to match the version used by the authors.
