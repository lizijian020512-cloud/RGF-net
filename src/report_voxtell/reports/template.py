"""Render deterministic, manuscript-aligned lesion reports."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

from report_voxtell.reports.lesions import LesionDescriptor


@dataclass(frozen=True)
class ClinicalFields:
    age: float | None
    psa: float | None
    psa_density: float | None
    prostate_volume: float | None
    grade_group: int

    def __post_init__(self) -> None:
        for field, strictly_positive in (
            ("age", True),
            ("psa", False),
            ("psa_density", False),
            ("prostate_volume", True),
        ):
            object.__setattr__(
                self,
                field,
                _validate_optional_number(
                    getattr(self, field), field, strictly_positive=strictly_positive
                ),
            )
        if (
            isinstance(self.grade_group, bool)
            or not isinstance(self.grade_group, Integral)
            or not 0 <= self.grade_group <= 5
        ):
            raise ValueError("grade_group must be an integer from 0 through 5")


def _validate_optional_number(value: object, name: str, *, strictly_positive: bool) -> float | None:
    if value is None:
        return None
    number = _finite_real_scalar(value, name)
    if (strictly_positive and number <= 0) or (not strictly_positive and number < 0):
        comparator = "positive" if strictly_positive else "nonnegative"
        raise ValueError(f"{name} must be {comparator}")
    return 0.0 if number == 0 else number


def _finite_real_scalar(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{name} must be a finite real scalar") from None
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite real scalar")
    return number


def _diagnosis(grade_group: int) -> str:
    if grade_group >= 4:
        return f"consistent with high-risk prostate adenocarcinoma (Grade Group {grade_group})"
    if grade_group >= 2:
        return (
            f"consistent with intermediate-risk prostate adenocarcinoma (Grade Group {grade_group})"
        )
    if grade_group == 1:
        return (
            "consistent with low-grade prostate cancer (Grade Group 1), not clinically significant"
        )
    return "negative for malignancy at targeted biopsy"


_ALLOWED_ANATOMY = {
    "laterality": frozenset(("left", "midline", "right")),
    "anteroposterior": frozenset(("anterior", "central", "posterior")),
    "level": frozenset(("apex", "mid-gland", "base")),
    "zone": frozenset(("peripheral zone", "central gland")),
}


def _validate_lesion(lesion: LesionDescriptor) -> float:
    for field, allowed in _ALLOWED_ANATOMY.items():
        if getattr(lesion, field) not in allowed:
            raise ValueError(f"invalid anatomical {field}")
    size_mm = _finite_real_scalar(lesion.size_mm, "size_mm")
    if size_mm <= 0:
        raise ValueError("size_mm must be positive")
    if (
        isinstance(lesion.voxel_count, bool)
        or not isinstance(lesion.voxel_count, Integral)
        or lesion.voxel_count <= 0
    ):
        raise ValueError("voxel_count must be a positive integer")
    return size_mm


def build_report(clinical: ClinicalFields, lesions: Sequence[LesionDescriptor]) -> str:
    """Build a report from clinical fields and lesion descriptors."""
    if not lesions:
        raise ValueError("at least one lesion is required")
    validated_lesions: list[tuple[LesionDescriptor, float]] = []
    for lesion in lesions:
        if not isinstance(lesion, LesionDescriptor):
            raise ValueError("lesions must contain LesionDescriptor values")
        validated_lesions.append((lesion, _validate_lesion(lesion)))
    clinical_parts: list[str] = []
    if clinical.age is not None:
        clinical_parts.append(f"age of {clinical.age} years")
    if clinical.psa is not None:
        clinical_parts.append(f"PSA of {clinical.psa} ng/mL")
    if clinical.psa_density is not None:
        clinical_parts.append(f"PSA density of {clinical.psa_density} ng/mL^2")
    if clinical.prostate_volume is not None:
        clinical_parts.append(f"prostate volume of {clinical.prostate_volume} mL")

    sentences: list[str] = []
    if clinical_parts:
        sentences.append(f"Clinical findings: {', '.join(clinical_parts)}")
    ordered_lesions = sorted(validated_lesions, key=lambda item: item[1], reverse=True)
    for index, (lesion, size_mm) in enumerate(ordered_lesions, start=1):
        label = "Lesion" if len(ordered_lesions) == 1 else f"Lesion {index}"
        sentences.append(
            f"{label}: {size_mm:g} mm lesion in the {lesion.laterality} {lesion.zone} "
            f"at the {lesion.level} level, {lesion.anteroposterior} aspect"
        )
    sentences.append(f"Diagnosis: {_diagnosis(clinical.grade_group)}")
    return ". ".join(sentences) + "."
