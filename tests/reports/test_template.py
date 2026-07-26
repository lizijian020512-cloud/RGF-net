from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

import report_voxtell.reports as reports
from report_voxtell.reports.lesions import LesionDescriptor
from report_voxtell.reports.template import ClinicalFields, build_report


def _lesion(size_mm: float = 12.0) -> LesionDescriptor:
    return LesionDescriptor("right", "posterior", "mid-gland", "peripheral zone", size_mm, 100)


def test_builds_planned_single_lesion_report() -> None:
    clinical = ClinicalFields(None, 12.1, 0.24, 51.0, 3)
    report = build_report(clinical, [_lesion()])

    assert "PSA of 12.1 ng/mL" in report
    assert "right peripheral zone at the mid-gland level" in report
    assert "posterior aspect" in report
    assert "12 mm" in report
    assert "Grade Group 3" in report


def test_exports_report_template_public_api() -> None:
    assert reports.ClinicalFields is ClinicalFields
    assert reports.build_report is build_report


@pytest.mark.parametrize(
    ("grade_group", "diagnosis"),
    [
        (0, "negative for malignancy at targeted biopsy"),
        (
            1,
            "consistent with low-grade prostate cancer (Grade Group 1), not clinically significant",
        ),
        (2, "consistent with intermediate-risk prostate adenocarcinoma (Grade Group 2)"),
        (4, "consistent with high-risk prostate adenocarcinoma (Grade Group 4)"),
        (5, "consistent with high-risk prostate adenocarcinoma (Grade Group 5)"),
    ],
)
def test_uses_exact_single_diagnosis_branch(grade_group: int, diagnosis: str) -> None:
    report = build_report(ClinicalFields(None, None, None, None, grade_group), [_lesion()])

    assert report.count(diagnosis) == 1
    assert report.endswith(f"{diagnosis}.")


@pytest.mark.parametrize(
    ("clinical", "expected"),
    [
        (ClinicalFields(68.0, None, None, None, 0), "age of 68.0 years"),
        (ClinicalFields(None, 12.1, None, None, 0), "PSA of 12.1 ng/mL"),
        (ClinicalFields(None, None, 0.24, None, 0), "PSA density of 0.24 ng/mL^2"),
        (ClinicalFields(None, None, None, 51.0, 0), "prostate volume of 51.0 mL"),
    ],
)
def test_omits_missing_clinical_fields_without_malformed_punctuation(
    clinical: ClinicalFields, expected: str
) -> None:
    report = build_report(clinical, [_lesion()])

    assert expected in report
    assert "None" not in report
    assert ",," not in report


def test_omits_clinical_prefix_when_all_optional_fields_are_missing() -> None:
    report = build_report(ClinicalFields(None, None, None, None, 0), [_lesion()])

    assert "Clinical findings" not in report
    assert "None" not in report


def test_orders_multiple_lesions_by_size_stably_without_changing_input() -> None:
    lesions = [
        LesionDescriptor("left", "anterior", "apex", "central gland", 8.0, 10),
        LesionDescriptor("right", "posterior", "base", "peripheral zone", 15.0, 20),
        LesionDescriptor("midline", "central", "mid-gland", "central gland", 8.0, 30),
    ]
    original = list(lesions)

    report = build_report(ClinicalFields(None, None, None, None, 2), lesions)

    assert lesions == original
    assert report.index("Lesion 1: 15 mm") < report.index("Lesion 2: 8 mm lesion in the left")
    assert report.index("Lesion 2:") < report.index("Lesion 3: 8 mm lesion in the midline")
    assert report.count("Diagnosis:") == 1


def test_rejects_empty_lesion_sequence() -> None:
    with pytest.raises(ValueError, match="lesion"):
        build_report(ClinicalFields(None, None, None, None, 0), [])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("age", True),
        ("age", float("nan")),
        ("age", float("inf")),
        ("age", 0.0),
        ("psa", False),
        ("psa", float("nan")),
        ("psa", float("-inf")),
        ("psa", -0.1),
        ("psa_density", True),
        ("psa_density", float("inf")),
        ("psa_density", -0.1),
        ("prostate_volume", False),
        ("prostate_volume", float("nan")),
        ("prostate_volume", 0.0),
    ],
)
def test_rejects_invalid_optional_clinical_numbers(field: str, value: object) -> None:
    values: dict[str, object] = {
        "age": None,
        "psa": None,
        "psa_density": None,
        "prostate_volume": None,
        "grade_group": 0,
    }
    values[field] = value

    with pytest.raises(ValueError):
        ClinicalFields(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("grade_group", [False, 1.0, -1, 6])
def test_rejects_non_integer_or_out_of_range_grade_group(grade_group: object) -> None:
    with pytest.raises(ValueError, match="grade_group"):
        ClinicalFields(None, None, None, None, grade_group)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("laterality", "left"),
        ("laterality", "midline"),
        ("laterality", "right"),
        ("anteroposterior", "anterior"),
        ("anteroposterior", "central"),
        ("anteroposterior", "posterior"),
        ("level", "apex"),
        ("level", "mid-gland"),
        ("level", "base"),
        ("zone", "peripheral zone"),
        ("zone", "central gland"),
    ],
)
def test_all_allowed_anatomical_terms_are_rendered(field: str, value: str) -> None:
    report = build_report(
        ClinicalFields(None, None, None, None, 0), [replace(_lesion(), **{field: value})]
    )

    assert value in report


@pytest.mark.parametrize("term", ["ventral", "intermediate", "dorsal", "unknown"])
def test_rejects_historical_and_unknown_anatomical_terms(term: str) -> None:
    with pytest.raises(ValueError, match="anatomical"):
        build_report(
            ClinicalFields(None, None, None, None, 0),
            [replace(_lesion(), laterality=term)],
        )


_CLINICAL_FIELD_SPECS = (
    ("age", 68.0, "age of 68.0 years"),
    ("psa", 12.1, "PSA of 12.1 ng/mL"),
    ("psa_density", 0.24, "PSA density of 0.24 ng/mL^2"),
    ("prostate_volume", 51.0, "prostate volume of 51.0 mL"),
)


@pytest.mark.parametrize(
    "present",
    tuple(product((False, True), repeat=4)),
    ids=lambda values: "-".join(
        field if is_present else f"no-{field}"
        for (field, _, _), is_present in zip(_CLINICAL_FIELD_SPECS, values, strict=True)
    ),
)
def test_renders_every_clinical_field_presence_combination_deterministically(
    present: tuple[bool, bool, bool, bool],
) -> None:
    values = {
        field: value if is_present else None
        for (field, value, _), is_present in zip(_CLINICAL_FIELD_SPECS, present, strict=True)
    }
    clinical = ClinicalFields(**values, grade_group=0)

    report = build_report(clinical, [_lesion()])

    assert report == build_report(clinical, [_lesion()])
    assert "None" not in report
    assert ",," not in report
    assert ",." not in report
    assert ": ." not in report

    selected_positions: list[int] = []
    for (_, _, rendered), is_present in zip(_CLINICAL_FIELD_SPECS, present, strict=True):
        if is_present:
            assert report.count(rendered) == 1
            selected_positions.append(report.index(rendered))
        else:
            assert rendered not in report
    assert selected_positions == sorted(selected_positions)
    assert ("Clinical findings:" in report) is any(present)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("laterality", "unknown"),
        ("anteroposterior", "ventral"),
        ("anteroposterior", "intermediate"),
        ("anteroposterior", "dorsal"),
        ("anteroposterior", "unknown"),
        ("level", "unknown"),
        ("zone", "unknown"),
    ],
)
def test_rejects_invalid_anatomy_in_its_own_field(field: str, value: str) -> None:
    lesion = replace(_lesion(), **{field: value})

    with pytest.raises(ValueError, match=field):
        build_report(ClinicalFields(None, None, None, None, 0), [lesion])


@pytest.mark.parametrize("field", tuple(spec[0] for spec in _CLINICAL_FIELD_SPECS))
@pytest.mark.parametrize(
    "value",
    ["not a number", True, 1 + 2j, [1.0], np.array([1.0])],
)
def test_rejects_non_numeric_optional_clinical_values(field: str, value: object) -> None:
    values: dict[str, object] = {
        "age": None,
        "psa": None,
        "psa_density": None,
        "prostate_volume": None,
        "grade_group": 0,
    }
    values[field] = value

    with pytest.raises((TypeError, ValueError)):
        ClinicalFields(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", tuple(spec[0] for spec in _CLINICAL_FIELD_SPECS))
def test_optional_clinical_fields_accept_none(field: str) -> None:
    values: dict[str, float | None] = {
        "age": 68.0,
        "psa": 12.1,
        "psa_density": 0.24,
        "prostate_volume": 51.0,
    }
    values[field] = None

    clinical = ClinicalFields(**values, grade_group=0)

    assert getattr(clinical, field) is None


@pytest.mark.parametrize(
    "size_mm",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        0.0,
        -1.0,
        True,
        "12",
        1 + 2j,
        [12.0],
        np.array([12.0]),
    ],
)
def test_rejects_invalid_lesion_size_before_rendering_or_sorting(size_mm: object) -> None:
    lesions = [_lesion(), replace(_lesion(8.0), size_mm=size_mm)]

    with pytest.raises(ValueError, match="size_mm"):
        build_report(ClinicalFields(None, None, None, None, 0), lesions)


@pytest.mark.parametrize("voxel_count", [0, -1, True, 1.0, "1"])
def test_rejects_invalid_lesion_voxel_count(voxel_count: object) -> None:
    lesion = replace(_lesion(), voxel_count=voxel_count)

    with pytest.raises(ValueError, match="voxel_count"):
        build_report(ClinicalFields(None, None, None, None, 0), [lesion])


@pytest.mark.parametrize(
    ("field", "is_rendered"),
    [
        ("age", False),
        ("psa", True),
        ("psa_density", True),
        ("prostate_volume", False),
    ],
)
def test_normalizes_negative_zero_without_rendering_negative_zero(
    field: str, is_rendered: bool
) -> None:
    values: dict[str, float | None] = {
        "age": None,
        "psa": None,
        "psa_density": None,
        "prostate_volume": None,
    }
    values[field] = -0.0

    if not is_rendered:
        with pytest.raises(ValueError, match=field):
            ClinicalFields(**values, grade_group=0)
        return

    report = build_report(ClinicalFields(**values, grade_group=0), [_lesion()])

    assert "-0.0" not in report
    assert "0.0" in report


@pytest.mark.parametrize("field", tuple(spec[0] for spec in _CLINICAL_FIELD_SPECS))
def test_rejects_huge_optional_integer_without_overflow_or_rendering(field: str) -> None:
    values: dict[str, object] = {
        "age": None,
        "psa": None,
        "psa_density": None,
        "prostate_volume": None,
        "grade_group": 0,
    }
    values[field] = 10**5000

    with pytest.raises(ValueError, match=field):
        ClinicalFields(**values)  # type: ignore[arg-type]
