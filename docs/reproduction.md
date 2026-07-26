# Reproduction

This repository reproduces the manuscript stages up to structured report preparation. It
requires Linux/POSIX, Python 3.12, and separately obtained, de-identified local inputs. It does
not download or redistribute data.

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
Use de-identified case keys and paths relative to the manifest directory.

## Prepare

Copy `configs/report_generation.yaml`, set `manifest_path` and `output_dir`, and run:

```bash
python scripts/prepare_reports.py --config <report-config.yaml>
```

The pipeline checks MRI values, affine invertibility, physical field-of-view overlap, and exact
T2/mask geometry before processing. It resamples MRI to 1-mm isotropic spacing, applies the
zero-padded 96³ prostate-centred crop, perturbs each lesion by 1–3 mm, derives RAS-space lesion
descriptors, and renders the fixed report template.

The immutable schema-v2 generation contains prepared arrays, reports, and hash-only
provenance. It binds outputs to the source manifest digest and canonical per-case record
digests; regenerate older schema versions.

Model fine-tuning, learned parameters, and localization-map export are outside this public
repository. The official [VoxTell](https://github.com/MIC-DKFZ/VoxTell) project is the downstream
reference; its public API is not asserted to match the authors' private integration.
