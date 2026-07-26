"""Cross-validation splits over a prepared cohort.

Each of the five folds holds out one fifth of the cohort and trains on the
rest, so the held-out predictions together cover the cohort exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_FOLDS = 5


@dataclass(frozen=True)
class Fold:
    """One train/held-out split, given as ordered case hashes."""

    train: tuple[str, ...]
    held_out: tuple[str, ...]


def make_folds(
    case_hashes: tuple[str, ...], *, n_folds: int = N_FOLDS, seed: int = 42
) -> list[Fold]:
    """Partition cases into *n_folds* disjoint held-out sets.

    Cases are sorted before shuffling, so the split depends on the seed and the
    set of cases but not on the order they arrive in.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    if len(case_hashes) < n_folds:
        raise ValueError("fewer cases than folds")
    ordered = sorted(case_hashes)
    permutation = np.random.default_rng(seed).permutation(len(ordered))

    folds = []
    for chunk in np.array_split(permutation, n_folds):
        held_out = {ordered[index] for index in chunk}
        folds.append(
            Fold(
                train=tuple(name for name in ordered if name not in held_out),
                held_out=tuple(name for name in ordered if name in held_out),
            )
        )
    return folds


def fold_seed(base_seed: int, fold: int) -> int:
    """Derive a distinct seed per fold so the trained models differ."""
    return base_seed + fold
