from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from report_voxtell.evaluation.report import (
    CaseResult,
    evaluate_case,
    summarise_results,
    write_results,
)


def _result(**overrides: float) -> CaseResult:
    fields: dict[str, float] = {
        "dice": 0.5,
        "iou": 0.4,
        "recall": 0.6,
        "hausdorff": 8.0,
        "hausdorff95": 4.0,
        "hits": 1,
        "reference_lesions": 1,
        "false_positives": 0,
    }
    fields.update(overrides)
    return CaseResult(case_hash="a" * 64, **fields)  # type: ignore[arg-type]


def test_evaluate_case_thresholds_the_probability_map() -> None:
    reference = np.zeros((12, 12, 12), dtype=np.uint8)
    reference[3:7, 3:7, 3:7] = 1
    probability = reference.astype(np.float32) * 0.9

    result = evaluate_case("case", probability, reference)

    assert result.dice == pytest.approx(1.0, abs=1e-4)
    assert result.hits == 1
    assert result.false_positives == 0


def test_summarise_pools_lesion_counts_across_cases() -> None:
    results = [
        _result(hits=1, reference_lesions=2, false_positives=1),
        _result(hits=2, reference_lesions=2, false_positives=0),
    ]

    summary = summarise_results(results)

    assert summary["cases"] == 2
    assert summary["hit_rate"] == pytest.approx(0.75)
    assert summary["false_positives_per_case"] == pytest.approx(0.5)
    assert summary["dice_mean"] == pytest.approx(0.5)
    assert summary["dice_sd"] == pytest.approx(0.0)


def test_summary_hit_rate_is_undefined_without_reference_lesions() -> None:
    summary = summarise_results([_result(hits=0, reference_lesions=0)])

    assert math.isnan(summary["hit_rate"])


def test_summarise_rejects_an_empty_cohort() -> None:
    with pytest.raises(ValueError):
        summarise_results([])


def test_write_results_persists_cases_and_summary(tmp_path: Path) -> None:
    summary = write_results([_result()], tmp_path, name="internal")

    cases = json.loads((tmp_path / "internal_cases.json").read_text(encoding="utf-8"))
    written = json.loads((tmp_path / "internal_summary.json").read_text(encoding="utf-8"))

    assert len(cases) == 1
    assert cases[0]["case_hash"] == "a" * 64
    assert written == summary
