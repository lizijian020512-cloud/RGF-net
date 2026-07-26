from __future__ import annotations

import pytest

from report_voxtell.segmentation.folds import fold_seed, make_folds

_CASES = tuple(f"case-{index:02d}" for index in range(20))


def test_folds_partition_the_cohort_exactly_once() -> None:
    folds = make_folds(_CASES, seed=42)

    assert len(folds) == 5
    held_out = [case for fold in folds for case in fold.held_out]
    assert sorted(held_out) == sorted(_CASES)
    assert len(held_out) == len(set(held_out))


def test_train_and_held_out_sets_are_disjoint_and_complete() -> None:
    for fold in make_folds(_CASES, seed=42):
        assert not set(fold.train) & set(fold.held_out)
        assert set(fold.train) | set(fold.held_out) == set(_CASES)


def test_folds_are_deterministic_for_a_seed() -> None:
    assert make_folds(_CASES, seed=7) == make_folds(_CASES, seed=7)
    assert make_folds(_CASES, seed=7) != make_folds(_CASES, seed=8)


def test_fold_membership_ignores_the_input_order() -> None:
    assert make_folds(_CASES, seed=42) == make_folds(tuple(reversed(_CASES)), seed=42)


def test_fold_seed_is_unique_per_fold() -> None:
    assert len({fold_seed(42, fold) for fold in range(5)}) == 5


def test_make_folds_rejects_degenerate_requests() -> None:
    with pytest.raises(ValueError):
        make_folds(_CASES, n_folds=1)
    with pytest.raises(ValueError):
        make_folds(_CASES[:3], n_folds=5)
