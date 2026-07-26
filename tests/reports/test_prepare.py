from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import report_voxtell.reports.prepare as prepare_module
from report_voxtell.data.manifest import Cohort, ManifestError
from report_voxtell.reports.prepare import (
    PreparationResult,
    prepare_manifest,
    resolve_current_generation,
)

_FIELDS = [
    "case_key",
    "cohort",
    "t2w_path",
    "adc_path",
    "dwi_path",
    "zonal_mask_path",
    "lesion_mask_path",
    "additional_lesion_mask_paths",
    "urethra_mask_path",
    "grade_group",
    "psa",
    "psa_density",
    "prostate_volume",
    "age",
]


def _image(path: Path, values: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(values.astype(np.float32), np.diag((1.5, 1.25, 2.0, 1.0))), path)


def _manifest(
    tmp_path: Path, *, cohort: Cohort = Cohort.BIOPSY, case_key: str = "synthetic-case"
) -> Path:
    images = tmp_path / "images"
    images.mkdir(parents=True)
    shape = (20, 20, 16)
    grid = np.indices(shape).sum(axis=0).astype(np.float32)
    for name, multiplier in (("t2", 1), ("adc", 2), ("dwi", 3)):
        _image(images / f"{name}.nii.gz", grid * multiplier + 1)
    zonal = np.zeros(shape, dtype=np.uint8)
    zonal[4:16, 4:16, 3:13] = 1
    zonal[8:13, 8:13, 5:11] = 2
    _image(images / "zonal.nii.gz", zonal)
    primary = np.zeros(shape, dtype=np.uint8)
    primary[5:8, 5:8, 5:8] = 1
    additional = np.zeros(shape, dtype=np.uint8)
    additional[12:15, 12:15, 8:11] = 1
    urethra = np.zeros(shape, dtype=np.uint8)
    urethra[10, 10, 3:13] = 1
    _image(images / "primary.nii.gz", primary)
    _image(images / "additional.nii.gz", additional)
    _image(images / "urethra.nii.gz", urethra)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "case_key": case_key,
                "cohort": cohort.value,
                "t2w_path": "images/t2.nii.gz",
                "adc_path": "images/adc.nii.gz",
                "dwi_path": "images/dwi.nii.gz",
                "zonal_mask_path": "images/zonal.nii.gz",
                "lesion_mask_path": "images/primary.nii.gz",
                "additional_lesion_mask_paths": "images/additional.nii.gz",
                "urethra_mask_path": "images/urethra.nii.gz",
                "grade_group": "2",
                "psa": "7.5",
                "psa_density": "0.1",
                "prostate_volume": "45",
                "age": "63",
            }
        )
    return manifest


def test_prepare_manifest_writes_deidentified_arrays_reports_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "prepared"
    monkeypatch.chdir(tmp_path.parent)

    result = prepare_manifest(manifest, output, seed=17)

    expected_hash = hashlib.sha256(b"synthetic-case").hexdigest()
    assert result == PreparationResult(case_count=1, case_hashes=(expected_hash,))
    metadata = json.loads(
        (resolve_current_generation(output) / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["schema_version"] == 3
    with (output / "reports.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        assert tuple(rows[0]) == ("case_key", "cohort", "report_text")
    assert rows[0]["case_key"] == "synthetic-case"
    assert "Grade Group 2" in rows[0]["report_text"]
    with np.load(output / "cases" / expected_hash / "prepared.npz", allow_pickle=False) as values:
        assert set(values.files) == {"mri", "zonal", "lesion", "coarse_target", "support", "affine"}
        assert values["mri"].shape == (3, 96, 96, 96)
        assert values["coarse_target"].dtype == np.uint8
        assert values["support"].dtype == np.uint8
        assert np.count_nonzero(values["coarse_target"]) > 0
    provenance = json.loads((output / "provenance.jsonl").read_text(encoding="utf-8"))
    encoded = json.dumps(provenance, sort_keys=True)
    assert provenance["case_hash"] == expected_hash
    assert provenance["preprocessing_version"]
    assert provenance["report_template_version"]
    assert len(provenance["perturbation"]["components"]) == 2
    assert "synthetic-case" not in encoded
    assert str(tmp_path) not in encoded
    assert "path" not in encoded.lower()


def test_write_npz_expands_support_to_include_coarse_target(tmp_path: Path) -> None:
    target = tmp_path / "prepared.npz"
    zonal = np.zeros((4, 4, 4), dtype=np.uint8)
    zonal[1, 1, 1] = 1
    coarse_target = np.zeros_like(zonal)
    coarse_target[2, 2, 2] = 1

    prepare_module._write_npz(
        target,
        mri=np.zeros((3, 4, 4, 4), dtype=np.float32),
        zonal=zonal,
        lesion=coarse_target,
        coarse_target=coarse_target,
        affine=np.eye(4),
    )

    with np.load(target, allow_pickle=False) as values:
        expected = ((zonal > 0) | (coarse_target > 0)).astype(np.uint8)
        np.testing.assert_array_equal(values["support"], expected)


@pytest.mark.parametrize("cohort", [Cohort.PICAI, Cohort.KU])
def test_prepare_manifest_allows_supported_cohorts(tmp_path: Path, cohort: Cohort) -> None:
    manifest = _manifest(tmp_path, cohort=cohort)
    assert prepare_manifest(manifest, tmp_path / "output").case_count == 1


def test_prepare_manifest_is_deterministic_and_derives_distinct_case_seeds(tmp_path: Path) -> None:
    first = _manifest(tmp_path / "first", case_key="case-one")
    second = _manifest(tmp_path / "second", case_key="case-two")
    first_output, second_output = tmp_path / "out-one", tmp_path / "out-two"
    prepare_manifest(first, first_output, seed=17)
    prepare_manifest(first, tmp_path / "repeat", seed=17)
    prepare_manifest(second, second_output, seed=17)
    assert (first_output / "reports.csv").read_bytes() == (
        tmp_path / "repeat" / "reports.csv"
    ).read_bytes()
    with (
        np.load(
            first_output / "cases" / hashlib.sha256(b"case-one").hexdigest() / "prepared.npz",
            allow_pickle=False,
        ) as left,
        np.load(
            tmp_path
            / "repeat"
            / "cases"
            / hashlib.sha256(b"case-one").hexdigest()
            / "prepared.npz",
            allow_pickle=False,
        ) as right,
    ):
        np.testing.assert_equal(left["coarse_target"], right["coarse_target"])
    first_seed = json.loads((first_output / "provenance.jsonl").read_text())["per_case_seed"]
    second_seed = json.loads((second_output / "provenance.jsonl").read_text())["per_case_seed"]
    assert first_seed != second_seed


@pytest.mark.parametrize("seed", [True, -1, 1.5])
def test_prepare_manifest_rejects_invalid_seed_without_leaving_output(
    tmp_path: Path, seed: object
) -> None:
    manifest = _manifest(tmp_path)
    with pytest.raises(ValueError, match="seed"):
        prepare_manifest(manifest, tmp_path / "output", seed=seed)  # type: ignore[arg-type]


def test_prepare_manifest_preserves_empty_manifest_error(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_FIELDS)
        writer.writeheader()
    with pytest.raises(ManifestError, match="empty"):
        prepare_manifest(manifest, tmp_path / "output")


def test_manifest_snapshot_closes_the_temporary_descriptor_when_fchmod_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    temporary_descriptors: list[int] = []
    closed_descriptors: list[int] = []
    real_close = prepare_module.os.close

    def fail_fchmod(descriptor: int, mode: int) -> None:
        temporary_descriptors.append(descriptor)
        raise OSError("injected fchmod failure")

    def track_close(descriptor: int) -> None:
        closed_descriptors.append(descriptor)
        real_close(descriptor)

    monkeypatch.setattr(prepare_module.os, "fchmod", fail_fchmod)
    monkeypatch.setattr(prepare_module.os, "close", track_close)

    with pytest.raises(ManifestError, match="unable to read manifest"):
        prepare_module._manifest_snapshot_records(manifest)

    assert len(temporary_descriptors) == 1
    assert temporary_descriptors[0] in closed_descriptors


def test_manifest_snapshot_closes_the_temporary_descriptor_when_fdopen_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    temporary_descriptors: list[int] = []
    closed_descriptors: list[int] = []
    real_close = prepare_module.os.close

    def fail_fdopen(descriptor: int, mode: str) -> object:
        temporary_descriptors.append(descriptor)
        raise OSError("injected fdopen failure")

    def track_close(descriptor: int) -> None:
        closed_descriptors.append(descriptor)
        real_close(descriptor)

    monkeypatch.setattr(prepare_module.os, "fdopen", fail_fdopen)
    monkeypatch.setattr(prepare_module.os, "close", track_close)

    with pytest.raises(ManifestError, match="unable to read manifest"):
        prepare_module._manifest_snapshot_records(manifest)

    assert len(temporary_descriptors) == 1
    assert temporary_descriptors[0] in closed_descriptors


def test_prepare_manifest_rejects_lesion_component_loss_during_roi_crop(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    images = tmp_path / "images"
    shape = (120, 20, 20)
    zonal = np.zeros(shape, dtype=np.uint8)
    zonal[:, 2:18, 2:18] = 1
    primary = np.zeros(shape, dtype=np.uint8)
    primary[2:5, 8:11, 8:11] = 1  # Outside the eventual 96 mm crop.
    additional = np.zeros(shape, dtype=np.uint8)
    additional[58:62, 8:12, 8:12] = 1
    for name, values in (("zonal", zonal), ("primary", primary), ("additional", additional)):
        _image(images / f"{name}.nii.gz", values)
    for name in ("t2", "adc", "dwi"):
        _image(images / f"{name}.nii.gz", np.ones(shape, dtype=np.float32))
    _image(images / "urethra.nii.gz", np.zeros(shape, dtype=np.uint8))

    with pytest.raises(ManifestError, match=r"before=2.*after=1") as error:
        prepare_manifest(manifest, tmp_path / "output")

    assert str(tmp_path) not in str(error.value)


def test_prepare_manifest_publishes_a_single_generation_with_stable_root_aliases(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"

    prepare_manifest(manifest, output)

    assert (output / "current").is_symlink()
    assert (output / "cases").is_symlink()
    assert (output / "reports.csv").is_symlink()
    assert (output / "provenance.jsonl").is_symlink()
    assert os.readlink(output / "cases") == "current/cases"
    assert os.readlink(output / "reports.csv") == "current/reports.csv"
    assert os.readlink(output / "provenance.jsonl") == "current/provenance.jsonl"
    generation = (output / "current").resolve()
    assert generation.parent == (output / "generations").resolve()
    metadata = json.loads((generation / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["case_count"] == 1
    assert [entry.name for entry in (output / "cases").iterdir()] == [
        entry.name for entry in (generation / "cases").iterdir()
    ]


def test_successful_subset_rerun_switches_generation_without_stale_cases(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    second = rows[0].copy()
    second["case_key"] = "second-case"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows([rows[0], second])
    output = tmp_path / "output"
    prepare_manifest(manifest, output)
    first_generation = (output / "current").resolve()
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerow(rows[0])

    prepare_manifest(manifest, output)

    assert (output / "current").resolve() != first_generation
    assert [entry.name for entry in (output / "cases").iterdir()] == [
        hashlib.sha256(b"synthetic-case").hexdigest()
    ]


def test_failed_pointer_switch_leaves_previous_generation_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"
    prepare_manifest(manifest, output)
    before = (output / "current").resolve()
    report_before = (output / "reports.csv").read_bytes()
    original_replace = prepare_module.os.replace

    def fail_current_switch(
        source: str | bytes | os.PathLike[str], destination: str | bytes | os.PathLike[str]
    ) -> None:
        if Path(destination) == output / "current":
            raise OSError("switch interrupted")
        original_replace(source, destination)

    monkeypatch.setattr(prepare_module.os, "replace", fail_current_switch)
    with pytest.raises(OSError, match="switch interrupted"):
        prepare_manifest(manifest, output, seed=18)

    assert (output / "current").resolve() == before
    assert (output / "reports.csv").read_bytes() == report_before
    assert not list((output / "generations").glob(".stage-*"))


def test_failed_generation_rename_leaves_previous_generation_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"
    prepare_manifest(manifest, output)
    before = (output / "current").resolve()
    original_replace = prepare_module.os.replace

    def fail_stage_publish(
        source: str | bytes | os.PathLike[str], destination: str | bytes | os.PathLike[str]
    ) -> None:
        if Path(source).name.startswith(".stage-"):
            raise OSError("generation rename interrupted")
        original_replace(source, destination)

    monkeypatch.setattr(prepare_module.os, "replace", fail_stage_publish)
    with pytest.raises(OSError, match="generation rename interrupted"):
        prepare_manifest(manifest, output, seed=18)

    assert (output / "current").resolve() == before
    assert not list((output / "generations").glob(".stage-*"))


def test_failed_provenance_construction_leaves_previous_generation_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"
    prepare_manifest(manifest, output)
    before = (output / "current").resolve()

    def fail_provenance(*args: object, **kwargs: object) -> dict[str, object]:
        raise OSError("provenance interrupted")

    monkeypatch.setattr(prepare_module, "_provenance", fail_provenance)
    with pytest.raises(OSError, match="provenance interrupted"):
        prepare_manifest(manifest, output, seed=18)

    assert (output / "current").resolve() == before
    assert not list((output / "generations").glob(".stage-*"))


@pytest.mark.parametrize(
    "case_key",
    [
        "=formula",
        "+formula",
        "-formula",
        "@formula",
        "  =formula",
        "\tformula",
        "safe\nkey",
        "safe\x00key",
        "safe\x1bkey",
        "safe\x07key",
        "safe\x7fkey",
        "safe\u202ekey",
    ],
)
def test_prepare_manifest_rejects_csv_formula_or_control_case_key(
    tmp_path: Path, case_key: str
) -> None:
    manifest = _manifest(tmp_path, case_key=case_key)

    with pytest.raises(ManifestError, match="case_key") as error:
        prepare_manifest(manifest, tmp_path / "output")

    assert case_key not in str(error.value)


def test_prepare_manifest_rejects_managed_output_symlink_without_writing_outside(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path)
    output, outside = tmp_path / "output", tmp_path / "outside"
    output.mkdir()
    outside.mkdir()
    os.symlink(outside, output / "cases")

    with pytest.raises((ManifestError, ValueError), match="output"):
        prepare_manifest(manifest, output)

    assert list(outside.iterdir()) == []


def test_prepare_manifest_reclaims_only_owned_crashed_stages(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"
    generations = output / "generations"
    owned = generations / f".stage-{'a' * 32}"
    owned.mkdir(parents=True)
    (owned / ".owner.json").write_text(
        '{"owner":"report_voxtell_prepare","schema_version":3}', encoding="utf-8"
    )
    unowned = generations / f".stage-{'b' * 32}"
    unowned.mkdir()

    prepare_manifest(manifest, output)

    assert not owned.exists()
    assert unowned.is_dir()


def test_prepare_manifest_never_follows_a_malicious_stage_symlink(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    output, outside = tmp_path / "output", tmp_path / "outside"
    generations = output / "generations"
    generations.mkdir(parents=True)
    outside.mkdir()
    malicious = generations / f".stage-{'c' * 32}"
    os.symlink(outside, malicious)

    prepare_manifest(manifest, output)

    assert malicious.is_symlink()
    assert list(outside.iterdir()) == []


def test_successful_reruns_retain_current_and_at_most_one_previous_generation(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"
    for seed in range(5):
        prepare_manifest(manifest, output, seed=seed)

    generations = output / "generations"
    owned = [entry for entry in generations.iterdir() if entry.name.startswith("generation-")]
    current = resolve_current_generation(output)
    assert current in owned
    assert len(owned) <= 2
    assert (current / "reports.csv").is_file()


def test_cleanup_failure_keeps_current_generation_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"
    prepare_manifest(manifest, output, seed=1)
    prepare_manifest(manifest, output, seed=2)
    original_rmtree = prepare_module.shutil.rmtree

    def fail_generation_cleanup(path: str | os.PathLike[str]) -> None:
        if Path(path).name.startswith("generation-"):
            raise OSError("cleanup interrupted")
        original_rmtree(path)

    monkeypatch.setattr(prepare_module.shutil, "rmtree", fail_generation_cleanup)
    prepare_manifest(manifest, output, seed=3)

    current = resolve_current_generation(output)
    assert (current / "reports.csv").is_file()
    assert (current / "provenance.jsonl").is_file()


def test_failed_stage_cleanup_is_conservative_and_does_not_break_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"
    owned = output / "generations" / f".stage-{'d' * 32}"
    owned.mkdir(parents=True)
    (owned / ".owner.json").write_text(
        '{"owner":"report_voxtell_prepare","schema_version":3}', encoding="utf-8"
    )
    original_rmtree = prepare_module.shutil.rmtree

    def fail_stage_cleanup(path: str | os.PathLike[str]) -> None:
        if Path(path) == owned:
            raise OSError("cleanup interrupted")
        original_rmtree(path)

    monkeypatch.setattr(prepare_module.shutil, "rmtree", fail_stage_cleanup)
    prepare_manifest(manifest, output)

    assert owned.is_dir()
    assert (resolve_current_generation(output) / "reports.csv").is_file()


def test_first_publication_pointer_failure_removes_new_dangling_root_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"
    original_replace = prepare_module.os.replace

    def fail_current_switch(
        source: str | bytes | os.PathLike[str], destination: str | bytes | os.PathLike[str]
    ) -> None:
        if Path(destination) == output / "current":
            raise OSError("switch interrupted")
        original_replace(source, destination)

    monkeypatch.setattr(prepare_module.os, "replace", fail_current_switch)
    with pytest.raises(OSError, match="switch interrupted"):
        prepare_manifest(manifest, output)

    assert not (output / "current").exists()
    assert not (output / "current").is_symlink()
    for alias in ("cases", "reports.csv", "provenance.jsonl"):
        assert not (output / alias).exists()
        assert not (output / alias).is_symlink()


@pytest.mark.parametrize("alias_index", [0, 1, 2])
@pytest.mark.parametrize("operation", ["symlink", "replace", "fsync"])
def test_alias_creation_failure_rolls_back_every_new_managed_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias_index: int, operation: str
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"
    aliases = ("cases", "reports.csv", "provenance.jsonl")

    if operation == "symlink":
        original = prepare_module.os.symlink
        count = 0

        def fail_symlink(
            target: str, link_name: str | bytes | os.PathLike[str], *args: object
        ) -> None:
            nonlocal count
            if target.startswith("current/"):
                if count == alias_index:
                    raise OSError("alias symlink interrupted")
                count += 1
            original(target, link_name, *args)

        monkeypatch.setattr(prepare_module.os, "symlink", fail_symlink)
        expected = "alias symlink interrupted"
    elif operation == "replace":
        original = prepare_module.os.replace
        count = 0

        def fail_replace(
            source: str | bytes | os.PathLike[str], destination: str | bytes | os.PathLike[str]
        ) -> None:
            nonlocal count
            if Path(destination).name in aliases:
                if count == alias_index:
                    raise OSError("alias replace interrupted")
                count += 1
            original(source, destination)

        monkeypatch.setattr(prepare_module.os, "replace", fail_replace)
        expected = "alias replace interrupted"
    else:
        original = prepare_module._fsync_directory

        def fail_fsync(directory: Path) -> None:
            if (
                directory == output
                and sum((output / name).is_symlink() for name in aliases) == alias_index + 1
            ):
                raise OSError("alias fsync interrupted")
            original(directory)

        monkeypatch.setattr(prepare_module, "_fsync_directory", fail_fsync)
        expected = "alias fsync interrupted"

    with pytest.raises(OSError, match=expected):
        prepare_manifest(manifest, output)

    assert not (output / "current").exists()
    assert not (output / "current").is_symlink()
    assert not list((output / "generations").glob("generation-*"))
    assert not list((output / "generations").glob(".stage-*"))
    for alias in aliases:
        assert not (output / alias).exists()
        assert not (output / alias).is_symlink()
        assert not list(output.glob(f".{alias}.*.tmp"))


def test_alias_failure_preserves_a_preexisting_valid_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    os.symlink("current/cases", output / "cases")
    original = prepare_module.os.symlink

    def fail_reports_alias(
        target: str, link_name: str | bytes | os.PathLike[str], *args: object
    ) -> None:
        if target == "current/reports.csv":
            raise OSError("alias symlink interrupted")
        original(target, link_name, *args)

    monkeypatch.setattr(prepare_module.os, "symlink", fail_reports_alias)
    with pytest.raises(OSError, match="alias symlink interrupted"):
        prepare_manifest(manifest, output)

    assert (output / "cases").is_symlink()
    assert os.readlink(output / "cases") == "current/cases"
    for alias in ("reports.csv", "provenance.jsonl"):
        assert not (output / alias).exists()
        assert not (output / alias).is_symlink()


@pytest.mark.parametrize("writer_name", ["_write_npz", "_write_csv", "_write_jsonl"])
def test_failed_atomic_replacement_keeps_existing_complete_output_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer_name: str
) -> None:
    target_name = {
        "_write_npz": "prepared.npz",
        "_write_csv": "reports.csv",
        "_write_jsonl": "provenance.jsonl",
    }[writer_name]
    target = tmp_path / target_name
    target.write_bytes(b"complete-before-interruption")
    original_replace = Path.replace

    def interrupted_replace(source: Path, destination: Path) -> Path:
        if destination == target:
            raise OSError("interrupted")
        return original_replace(source, destination)

    monkeypatch.setattr(Path, "replace", interrupted_replace)
    writer = getattr(prepare_module, writer_name)
    with pytest.raises(OSError, match="interrupted"):
        if writer_name == "_write_npz":
            writer(
                target,
                mri=np.zeros((3, 2, 2, 2)),
                zonal=np.ones((2, 2, 2)),
                lesion=np.ones((2, 2, 2)),
                coarse_target=np.ones((2, 2, 2)),
                affine=np.eye(4),
            )
        elif writer_name == "_write_csv":
            writer(target, [{"case_key": "x", "cohort": "picai", "report_text": "report"}])
        else:
            writer(target, [{"case_hash": "hash"}])
    assert target.read_bytes() == b"complete-before-interruption"
    assert list(tmp_path.glob(f".{target.name}.*.tmp")) == []
