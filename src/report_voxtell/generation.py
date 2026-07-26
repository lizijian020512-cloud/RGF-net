"""Read-only access to a published, immutable preparation generation.

Both training stages consume the same generation: the localizer is fitted against
the perturbed coarse target, and the segmentation network is supervised by the
unperturbed reference lesion.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from report_voxtell.constants import CENTRAL_GLAND_LABEL, PERIPHERAL_ZONE_LABEL
from report_voxtell.reports.prepare import resolve_current_generation

_ARRAY_NAMES = ("mri", "zonal", "lesion", "coarse_target", "support", "affine")


class GenerationError(RuntimeError):
    """A prepared generation is unusable for training."""


@dataclass(frozen=True)
class PreparedCase:
    """One prepared case in the 1 mm, 96³ prostate-centred crop."""

    case_hash: str
    case_key: str
    cohort: str
    report_text: str
    mri: np.ndarray
    zonal: np.ndarray
    lesion: np.ndarray
    coarse_target: np.ndarray
    support: np.ndarray
    affine: np.ndarray


@dataclass(frozen=True)
class CaseIndexEntry:
    """The de-identified identity and report of one prepared case."""

    case_hash: str
    case_key: str
    cohort: str
    report_text: str


class PreparedGeneration:
    """A resolved generation directory with lazily loaded case arrays."""

    def __init__(self, directory: Path, entries: tuple[CaseIndexEntry, ...]) -> None:
        self.directory = directory
        self.entries = entries
        self._by_hash = {entry.case_hash: entry for entry in entries}

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[CaseIndexEntry]:
        return iter(self.entries)

    @property
    def case_hashes(self) -> tuple[str, ...]:
        return tuple(entry.case_hash for entry in self.entries)

    def entry(self, case_hash: str) -> CaseIndexEntry:
        try:
            return self._by_hash[case_hash]
        except KeyError:
            raise GenerationError(f"unknown case hash: {case_hash}") from None

    def cohort_hashes(self, cohort: str) -> tuple[str, ...]:
        return tuple(entry.case_hash for entry in self.entries if entry.cohort == cohort)

    def load(self, case_hash: str) -> PreparedCase:
        """Load every array of one case from its immutable ``prepared.npz``."""
        entry = self.entry(case_hash)
        path = self.directory / "cases" / case_hash / "prepared.npz"
        try:
            with np.load(path) as archive:
                missing = [name for name in _ARRAY_NAMES if name not in archive]
                if missing:
                    raise GenerationError(
                        f"prepared case {case_hash} is missing arrays: {', '.join(missing)}"
                    )
                arrays = {name: np.asarray(archive[name]) for name in _ARRAY_NAMES}
        except OSError:
            raise GenerationError(f"prepared case {case_hash} could not be read") from None

        return PreparedCase(
            case_hash=entry.case_hash,
            case_key=entry.case_key,
            cohort=entry.cohort,
            report_text=entry.report_text,
            mri=arrays["mri"].astype(np.float32, copy=False),
            zonal=arrays["zonal"],
            lesion=(arrays["lesion"] > 0).astype(np.float32),
            coarse_target=(arrays["coarse_target"] > 0).astype(np.float32),
            support=(arrays["support"] > 0).astype(np.float32),
            affine=arrays["affine"].astype(np.float64, copy=False),
        )


def open_generation(output_dir: str | Path) -> PreparedGeneration:
    """Resolve the current generation of *output_dir* and index its reports."""
    directory = resolve_current_generation(output_dir)
    try:
        with (directory / "reports.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        raise GenerationError("prepared generation reports could not be read") from None

    entries = tuple(
        CaseIndexEntry(
            case_hash=hashlib.sha256(row["case_key"].encode("utf-8")).hexdigest(),
            case_key=row["case_key"],
            cohort=row["cohort"],
            report_text=row["report_text"],
        )
        for row in rows
    )
    if not entries:
        raise GenerationError("prepared generation contains no cases")
    return PreparedGeneration(directory, entries)


def zonal_channel(zonal: np.ndarray) -> np.ndarray:
    """Merge the zonal labels into one channel with PZ at 0.5 and CG at 1.0."""
    labels = np.asarray(zonal)
    channel = np.zeros(labels.shape, dtype=np.float32)
    channel[labels == PERIPHERAL_ZONE_LABEL] = 0.5
    channel[labels == CENTRAL_GLAND_LABEL] = 1.0
    return channel
