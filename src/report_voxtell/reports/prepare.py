"""De-identified, generation-atomic structured report preparation."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import operator
import os
import re
import shutil
import stat
import tempfile
import unicodedata
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import BinaryIO, SupportsIndex, TypeVar, cast

import nibabel as nib
import numpy as np
from scipy import ndimage

from report_voxtell.constants import PREPROCESSING_VERSION, REPORT_TEMPLATE_VERSION
from report_voxtell.data.manifest import (
    CaseRecord,
    ManifestError,
    case_record_sha256,
    load_manifest,
    validate_case_files,
)
from report_voxtell.preprocessing import preprocess_arrays
from report_voxtell.reports.lesions import describe_lesions
from report_voxtell.reports.template import ClinicalFields, build_report
from report_voxtell.targets import PerturbationConfig, PerturbationProvenance, perturb_lesions

_T = TypeVar("_T")
_SEED_ALGORITHM = "sha256_utf8_global_seed_colon_case_key_first_8_bytes_big_endian_uint64"
_GENERATION_SCHEMA_VERSION = 3
_OWNER = "report_voxtell_prepare"
_STAGE_OWNER_FILENAME = ".owner.json"
_STAGE_NAME = re.compile(r"\.stage-[0-9a-f]{32}\Z")
_GENERATION_NAME = re.compile(r"generation-[0-9a-f]{32}\Z")
_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
_ROOT_LINKS = {
    "cases": "current/cases",
    "reports.csv": "current/reports.csv",
    "provenance.jsonl": "current/provenance.jsonl",
}
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class PreparationResult:
    """The de-identified identities of prepared cases, in manifest order."""

    case_count: int
    case_hashes: tuple[str, ...]


def _global_seed(seed: object) -> int:
    if isinstance(seed, bool | np.bool_):
        raise ValueError("seed must be a nonnegative integer")
    try:
        value = operator.index(cast(SupportsIndex, seed))
    except TypeError as error:
        raise ValueError("seed must be a nonnegative integer") from error
    if value < 0:
        raise ValueError("seed must be a nonnegative integer")
    return int(value)


def _case_seed(global_seed: int, case_key: str) -> int:
    digest = hashlib.sha256(f"{global_seed}:{case_key}".encode()).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _manifest_snapshot_records(path: Path) -> tuple[list[CaseRecord], str]:
    """Hash and parse the exact no-follow manifest bytes once."""
    descriptor = -1
    temporary_descriptor = -1
    temporary_name: str | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode) or not 0 < status.st_size <= _MAX_MANIFEST_BYTES:
            raise OSError
        digest = hashlib.sha256()
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1024 * 1024):
            digest.update(chunk)
            chunks.append(chunk)
        temporary_descriptor, temporary_name = tempfile.mkstemp(prefix=".manifest-", suffix=".csv")
        os.fchmod(temporary_descriptor, 0o600)
        with os.fdopen(temporary_descriptor, "wb") as handle:
            temporary_descriptor = -1
            handle.write(b"".join(chunks))
            handle.flush()
            os.fsync(handle.fileno())
        return load_manifest(temporary_name), digest.hexdigest()
    except OSError:
        raise ManifestError("manifest error: unable to read manifest") from None
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary_descriptor >= 0:
            os.close(temporary_descriptor)
        if temporary_name is not None:
            with suppress(OSError):
                os.unlink(temporary_name)


def _validate_report_case_key(case_key: str) -> None:
    if any(unicodedata.category(character) in {"Cc", "Cf"} for character in case_key):
        raise ManifestError("manifest error: case_key is unsafe for CSV output")
    if case_key.lstrip().startswith(("=", "+", "-", "@")):
        raise ManifestError("manifest error: case_key is unsafe for CSV output")


def _component_count(mask: np.ndarray) -> int:
    return int(ndimage.label(mask != 0, structure=_CONNECTIVITY)[1])


def _resolved_record(record: CaseRecord, manifest_directory: Path) -> CaseRecord:
    def resolve(value: str | None) -> str | None:
        if value is None:
            return None
        path = Path(value)
        return str(path if path.is_absolute() else manifest_directory / path)

    return replace(
        record,
        t2w_path=resolve(record.t2w_path) or "",
        adc_path=resolve(record.adc_path) or "",
        dwi_path=resolve(record.dwi_path) or "",
        zonal_mask_path=resolve(record.zonal_mask_path) or "",
        lesion_mask_path=resolve(record.lesion_mask_path) or "",
        additional_lesion_mask_paths=tuple(
            resolve(path) or "" for path in record.additional_lesion_mask_paths
        ),
        urethra_mask_path=resolve(record.urethra_mask_path),
    )


def _load_case_images(
    record: CaseRecord,
) -> tuple[
    tuple[
        nib.spatialimages.SpatialImage,
        nib.spatialimages.SpatialImage,
        nib.spatialimages.SpatialImage,
    ],
    nib.spatialimages.SpatialImage,
    nib.spatialimages.SpatialImage,
    nib.spatialimages.SpatialImage | None,
]:
    """Load validated images and OR every lesion in its original compatible geometry."""
    try:

        def load(path: str) -> nib.spatialimages.SpatialImage:
            image = nib.load(path)
            if not isinstance(image, nib.spatialimages.SpatialImage):
                raise TypeError
            return image

        t2w, adc, dwi = (load(path) for path in (record.t2w_path, record.adc_path, record.dwi_path))
        zonal = load(record.zonal_mask_path)
        lesion_images = tuple(load(path) for path in record.lesion_mask_paths)
        urethra = None if record.urethra_mask_path is None else load(record.urethra_mask_path)
        merged = np.zeros(lesion_images[0].shape, dtype=np.uint8)
        for lesion_image in lesion_images:
            merged |= (np.asanyarray(lesion_image.dataobj) != 0).astype(np.uint8)
        lesion = nib.Nifti1Image(merged, lesion_images[0].affine)
    except Exception:
        raise ManifestError("case file error: validated case became unreadable") from None
    return (t2w, adc, dwi), zonal, lesion, urethra


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _is_symlink(path: Path) -> bool:
    try:
        return stat.S_ISLNK(os.lstat(path).st_mode)
    except FileNotFoundError:
        return False


def _require_directory_not_link(path: Path, *, message: str) -> None:
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return
    if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
        raise ValueError(message)


def _assert_within(path: Path, root: Path) -> None:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=True))
    except ValueError:
        raise ValueError("output path escapes output_dir") from None


def _create_output_root(output_dir: str | Path) -> Path:
    root = Path(output_dir).absolute()
    probe = root.anchor and Path(root.anchor) or Path(".")
    for component in root.parts[1:]:
        probe /= component
        if probe.exists() or _is_symlink(probe):
            _require_directory_not_link(probe, message="output path contains an unsafe component")
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise ValueError("output_dir could not be created") from None
    _require_directory_not_link(root, message="output_dir must be a directory")
    return root


def _managed_generation_directory(root: Path) -> Path:
    generations = root / "generations"
    _assert_within(generations, root)
    _require_directory_not_link(generations, message="output managed entry is unsafe")
    if not generations.exists():
        generations.mkdir()
        _fsync_directory(root)
    return generations


def _generation_target(root: Path, current: Path) -> Path:
    if not _is_symlink(current):
        raise ValueError("output managed entry is unsafe")
    target = os.readlink(current)
    target_path = Path(target)
    if (
        target_path.is_absolute()
        or target_path.parts[:1] != ("generations",)
        or len(target_path.parts) != 2
    ):
        raise ValueError("output managed entry is unsafe")
    generation = root / target_path
    if not generation.name.startswith("generation-"):
        raise ValueError("output managed entry is unsafe")
    _assert_within(generation, root)
    _require_directory_not_link(generation, message="output managed entry is unsafe")
    if not generation.exists():
        raise ValueError("output managed entry is unsafe")
    return generation


def _validate_root_entries(root: Path, generations: Path) -> Path | None:
    current = root / "current"
    current_generation = None
    if current.exists() or _is_symlink(current):
        current_generation = _generation_target(root, current)
        _verify_generation(current_generation, generations)
    for name, target in _ROOT_LINKS.items():
        entry = root / name
        if entry.exists() or _is_symlink(entry):
            if not _is_symlink(entry) or os.readlink(entry) != target:
                raise ValueError("output managed entry is unsafe")
            _assert_within(entry, root)
    return current_generation


def _temporary_symlink(root: Path, name: str, target: str) -> None:
    destination = root / name
    temporary = root / f".{name}.{uuid.uuid4().hex}.tmp"
    try:
        os.symlink(target, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _ensure_root_aliases(root: Path) -> set[str]:
    created: list[str] = []
    try:
        for name, target in _ROOT_LINKS.items():
            entry = root / name
            if entry.exists() or _is_symlink(entry):
                if not _is_symlink(entry) or os.readlink(entry) != target:
                    raise ValueError("output managed entry is unsafe")
                continue
            _temporary_symlink(root, name, target)
            created.append(name)
            _fsync_directory(root)
    except Exception:
        for name in reversed(created):
            entry = root / name
            if _is_symlink(entry) and os.readlink(entry) == _ROOT_LINKS[name]:
                entry.unlink()
        with suppress(OSError):
            _fsync_directory(root)
        raise
    return set(created)


def _atomic_write(path: Path, writer: Callable[[BinaryIO], _T]) -> _T:
    """Write a complete sibling temporary file, fsync it, then replace *path*."""
    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, raw_temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        temporary = Path(raw_temporary)
        with os.fdopen(descriptor, "wb") as handle:
            result = writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        temporary = None
        return result
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_npz(
    path: Path,
    *,
    mri: np.ndarray,
    zonal: np.ndarray,
    lesion: np.ndarray,
    coarse_target: np.ndarray,
    affine: np.ndarray,
) -> None:
    support = ((zonal > 0) | (coarse_target != 0)).astype(np.uint8, copy=False)

    def write(handle: BinaryIO) -> None:
        np.savez_compressed(
            handle,
            mri=np.asarray(mri, dtype=np.float32),
            zonal=np.asarray(zonal),
            lesion=np.asarray(lesion, dtype=np.uint8),
            coarse_target=np.asarray(coarse_target, dtype=np.uint8),
            support=support,
            affine=np.asarray(affine, dtype=np.float64),
        )

    _atomic_write(path, write)
    _fsync_directory(path.parent)


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    def write(raw_handle: BinaryIO) -> None:
        handle = io.TextIOWrapper(raw_handle, encoding="utf-8", newline="", write_through=True)
        writer = csv.DictWriter(handle, fieldnames=("case_key", "cohort", "report_text"))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        handle.detach()

    _atomic_write(path, write)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    def write(raw_handle: BinaryIO) -> None:
        for row in rows:
            raw_handle.write(
                (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            )

    _atomic_write(path, write)


@contextmanager
def _generation_streams(stage: Path) -> Iterator[tuple[csv.DictWriter, BinaryIO]]:
    reports_descriptor = os.open(
        stage / "reports.csv", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
    )
    provenance_descriptor = os.open(
        stage / "provenance.jsonl", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
    )
    with (
        os.fdopen(reports_descriptor, "wb") as reports_binary,
        os.fdopen(provenance_descriptor, "wb") as provenance_binary,
    ):
        reports_text = io.TextIOWrapper(
            reports_binary, encoding="utf-8", newline="", write_through=True
        )
        writer = csv.DictWriter(reports_text, fieldnames=("case_key", "cohort", "report_text"))
        writer.writeheader()
        try:
            yield writer, provenance_binary
        finally:
            reports_text.flush()
            reports_text.detach()
            reports_binary.flush()
            provenance_binary.flush()
            os.fsync(reports_binary.fileno())
            os.fsync(provenance_binary.fileno())


def _provenance(
    record: CaseRecord,
    *,
    case_hash: str,
    global_seed: int,
    per_case_seed: int,
    affine: np.ndarray,
    shape: tuple[int, ...],
    perturbation: PerturbationProvenance,
    record_sha256: str,
) -> dict[str, object]:
    components = [
        {
            "component_index": item.component_index,
            "operation": item.operation,
            "radius_mm": item.radius_mm,
            "fallback": item.fallback,
            "changed": item.changed,
        }
        for item in perturbation.components
    ]
    return {
        "case_hash": case_hash,
        "record_sha256": record_sha256,
        "cohort": record.cohort.value,
        "global_seed": global_seed,
        "per_case_seed": per_case_seed,
        "seed_algorithm": _SEED_ALGORITHM,
        "preprocessing_version": PREPROCESSING_VERSION,
        "report_template_version": REPORT_TEMPLATE_VERSION,
        "affine": np.asarray(affine, dtype=float).tolist(),
        "spacing": [float(value) for value in nib.affines.voxel_sizes(affine)],
        "shape": list(shape),
        "perturbation": {"components": components},
    }


def _write_metadata(stage: Path, hashes: list[str], source_manifest_sha256: str) -> None:
    metadata = {
        "owner": _OWNER,
        "schema_version": _GENERATION_SCHEMA_VERSION,
        "case_count": len(hashes),
        "case_hashes": hashes,
        "source_manifest_sha256": source_manifest_sha256,
    }

    def write(handle: BinaryIO) -> None:
        handle.write(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    _atomic_write(stage / "metadata.json", write)


def _verify_generation(generation: Path, generations: Path) -> None:
    _require_directory_not_link(generation, message="output generation is unsafe")
    if not generation.is_dir() or generation.parent != generations:
        raise ValueError("output generation is unsafe")
    try:
        metadata = json.loads((generation / "metadata.json").read_text(encoding="utf-8"))
        hashes = metadata["case_hashes"]
        source_manifest_sha256 = metadata["source_manifest_sha256"]
        if (
            metadata["owner"] != _OWNER
            or metadata["schema_version"] != _GENERATION_SCHEMA_VERSION
            or metadata["case_count"] != len(hashes)
        ):
            raise ValueError
        if not isinstance(hashes, list) or not all(isinstance(item, str) for item in hashes):
            raise ValueError
        if not isinstance(source_manifest_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", source_manifest_sha256
        ):
            raise ValueError
        with (generation / "reports.csv").open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != ("case_key", "cohort", "report_text"):
                raise ValueError
            reports = list(reader)
        if (
            len(reports) != len(hashes)
            or [hashlib.sha256(row["case_key"].encode("utf-8")).hexdigest() for row in reports]
            != hashes
        ):
            raise ValueError
        provenance = [
            json.loads(line) for line in (generation / "provenance.jsonl").read_text().splitlines()
        ]
        if [row["case_hash"] for row in provenance] != hashes or any(
            not isinstance(row.get("record_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", row["record_sha256"])
            for row in provenance
        ):
            raise ValueError
        cases = generation / "cases"
        _require_directory_not_link(cases, message="output generation is unsafe")
        if sorted(entry.name for entry in cases.iterdir()) != sorted(hashes):
            raise ValueError
        for case_hash in hashes:
            prepared = cases / case_hash / "prepared.npz"
            _assert_within(prepared, generation)
            if not prepared.is_file() or _is_symlink(prepared):
                raise ValueError
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, csv.Error):
        raise ValueError("output generation consistency check failed") from None


def _stage_is_owned(stage: Path) -> bool:
    if not _STAGE_NAME.fullmatch(stage.name) or _is_symlink(stage):
        return False
    try:
        if not stat.S_ISDIR(os.lstat(stage).st_mode):
            return False
        marker = stage / _STAGE_OWNER_FILENAME
        if _is_symlink(marker) or not stat.S_ISREG(os.lstat(marker).st_mode):
            return False
        return json.loads(marker.read_text(encoding="utf-8")) == {
            "owner": _OWNER,
            "schema_version": _GENERATION_SCHEMA_VERSION,
        }
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def _generation_is_owned(generation: Path, generations: Path) -> bool:
    if generation.parent != generations or not _GENERATION_NAME.fullmatch(generation.name):
        return False
    try:
        _verify_generation(generation, generations)
    except ValueError:
        return False
    return True


def _remove_owned_stage(stage: Path, generations: Path) -> bool:
    if stage.parent != generations or not _stage_is_owned(stage):
        return False
    shutil.rmtree(stage)
    return True


def _cleanup_owned_stages(generations: Path, *, exclude: Path | None = None) -> None:
    removed = False
    for entry in generations.iterdir():
        if entry == exclude:
            continue
        try:
            removed = _remove_owned_stage(entry, generations) or removed
        except OSError:
            continue
    if removed:
        with suppress(OSError):
            _fsync_directory(generations)


def _remove_owned_generation(generation: Path, generations: Path) -> bool:
    if not _generation_is_owned(generation, generations):
        return False
    shutil.rmtree(generation)
    return True


def _prune_generations(root: Path, generations: Path) -> None:
    try:
        current = _generation_target(root, root / "current")
    except ValueError:
        return
    candidates = [
        entry
        for entry in generations.iterdir()
        if entry != current and _generation_is_owned(entry, generations)
    ]
    candidates.sort(key=lambda entry: entry.stat().st_mtime_ns, reverse=True)
    removed = False
    for generation in candidates[1:]:
        try:
            removed = _remove_owned_generation(generation, generations) or removed
        except OSError:
            continue
    if removed:
        with suppress(OSError):
            _fsync_directory(generations)


def _publish_generation(root: Path, generations: Path, stage: Path) -> None:
    name = f"generation-{uuid.uuid4().hex}"
    generation = generations / name
    published = False
    aliases_created: set[str] = set()
    had_current = _is_symlink(root / "current")
    try:
        os.replace(stage, generation)
        published = True
        _fsync_directory(generations)
        _verify_generation(generation, generations)
        aliases_created = _ensure_root_aliases(root)
        _temporary_symlink(root, "current", f"generations/{name}")
        _fsync_directory(root)
        _prune_generations(root, generations)
    except Exception:
        if published and (
            not _is_symlink(root / "current") or (root / "current").resolve() != generation
        ):
            _remove_owned_generation(generation, generations)
            _fsync_directory(generations)
        if not had_current and not _is_symlink(root / "current"):
            for name in aliases_created:
                (root / name).unlink(missing_ok=True)
            if aliases_created:
                _fsync_directory(root)
        raise


def resolve_current_generation(output_dir: str | Path) -> Path:
    """Safely resolve the current immutable generation for downstream readers.

    Consumers should call this once and use the returned directory for all three
    artifacts, preventing a pointer change from mixing generations mid-read. The
    path is immutable, but it can be pruned after the retention window if several
    concurrent ``prepare_manifest`` calls publish newer generations; Task9 should
    resolve once immediately before its bounded read rather than retaining it.
    """
    root = Path(output_dir).absolute()
    _require_directory_not_link(root, message="output_dir must be a directory")
    if not root.exists():
        raise ValueError("output_dir must be a directory")
    generations = root / "generations"
    _require_directory_not_link(generations, message="output managed entry is unsafe")
    generation = _generation_target(root, root / "current")
    _verify_generation(generation, generations)
    return generation


def prepare_manifest(
    manifest_path: str | Path, output_dir: str | Path, *, seed: int = 17
) -> PreparationResult:
    """Prepare and atomically publish one complete de-identified generation."""
    global_seed = _global_seed(seed)
    manifest = Path(manifest_path)
    records, source_manifest_sha256 = _manifest_snapshot_records(manifest)
    for record in records:
        _validate_report_case_key(record.case_key)

    root = _create_output_root(output_dir)
    generations = _managed_generation_directory(root)
    _cleanup_owned_stages(generations)
    _validate_root_entries(root, generations)
    stage = generations / f".stage-{uuid.uuid4().hex}"
    _assert_within(stage, root)
    stage.mkdir(mode=0o700)
    _write_jsonl(
        stage / _STAGE_OWNER_FILENAME,
        [{"owner": _OWNER, "schema_version": _GENERATION_SCHEMA_VERSION}],
    )
    (stage / "cases").mkdir(mode=0o700)
    hashes: list[str] = []
    try:
        with _generation_streams(stage) as (report_writer, provenance_handle):
            for original_record in records:
                record = _resolved_record(original_record, manifest.parent)
                validate_case_files(record)
                images, zonal, merged_lesion, urethra = _load_case_images(record)
                original_components = _component_count(np.asanyarray(merged_lesion.dataobj))
                try:
                    prepared = preprocess_arrays(images, zonal, merged_lesion, urethra)
                    preprocessed_components = _component_count(prepared.lesion)
                    if preprocessed_components != original_components:
                        raise ManifestError(
                            "report preparation error: lesion component count changed "
                            f"before={original_components}; after={preprocessed_components}"
                        )
                    per_case_seed = _case_seed(global_seed, record.case_key)
                    coarse_target, perturbation = perturb_lesions(
                        prepared.lesion,
                        nib.affines.voxel_sizes(prepared.affine),
                        seed=per_case_seed,
                        config=PerturbationConfig(1.0, 3.0),
                    )
                    descriptors = describe_lesions(
                        coarse_target, prepared.zonal, prepared.affine, prepared.urethra
                    )
                    report = build_report(
                        ClinicalFields(
                            age=record.age,
                            psa=record.psa,
                            psa_density=record.psa_density,
                            prostate_volume=record.prostate_volume,
                            grade_group=record.grade_group,
                        ),
                        descriptors,
                    )
                except ManifestError:
                    raise
                except Exception:
                    raise ManifestError(
                        "report preparation error: case could not be prepared"
                    ) from None

                case_hash = hashlib.sha256(record.case_key.encode("utf-8")).hexdigest()
                case_directory = stage / "cases" / case_hash
                _assert_within(case_directory, stage)
                case_directory.mkdir(mode=0o700)
                _write_npz(
                    case_directory / "prepared.npz",
                    mri=prepared.mri,
                    zonal=prepared.zonal,
                    lesion=prepared.lesion,
                    coarse_target=coarse_target,
                    affine=prepared.affine,
                )
                report_writer.writerow(
                    {
                        "case_key": record.case_key,
                        "cohort": record.cohort.value,
                        "report_text": report,
                    }
                )
                provenance_handle.write(
                    (
                        json.dumps(
                            _provenance(
                                record,
                                case_hash=case_hash,
                                global_seed=global_seed,
                                per_case_seed=per_case_seed,
                                affine=prepared.affine,
                                shape=tuple(prepared.mri.shape),
                                perturbation=perturbation,
                                record_sha256=case_record_sha256(original_record),
                            ),
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                        + "\n"
                    ).encode("utf-8")
                )
                hashes.append(case_hash)
        _write_metadata(stage, hashes, source_manifest_sha256)
        _fsync_directory(stage / "cases")
        _fsync_directory(stage)
        _cleanup_owned_stages(generations, exclude=stage)
        _publish_generation(root, generations, stage)
    except Exception:
        try:
            removed = _remove_owned_stage(stage, generations)
            if removed:
                _fsync_directory(generations)
        except OSError:
            pass
        raise
    return PreparationResult(case_count=len(hashes), case_hashes=tuple(hashes))
