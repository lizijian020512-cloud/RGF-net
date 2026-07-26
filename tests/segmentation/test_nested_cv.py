from __future__ import annotations

import pytest

from report_voxtell.segmentation.nested_cv import fold_seed, make_folds, nested_folds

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


def test_nested_inner_folds_never_touch_the_outer_test_set() -> None:
    for outer, inner_folds in nested_folds(_CASES, seed=42):
        assert len(inner_folds) == 5
        for inner in inner_folds:
            assert not set(inner.train) & set(outer.held_out)
            assert not set(inner.held_out) & set(outer.held_out)
            assert set(inner.train) | set(inner.held_out) == set(outer.train)


def test_fold_seed_is_unique_per_model() -> None:
    seeds = [fold_seed(42, outer, inner) for outer in range(5) for inner in range(5)]

    assert len(set(seeds)) == 25


def test_make_folds_rejects_degenerate_requests() -> None:
    with pytest.raises(ValueError):
        make_folds(_CASES, n_folds=1)
    with pytest.raises(ValueError):
        make_folds(_CASES[:3], n_folds=5)
