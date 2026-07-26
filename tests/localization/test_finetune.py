from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from report_voxtell.localization.finetune import (  # noqa: E402
    LocalizationDataset,
    LocalizerConfig,
    split_case_hashes,
)
from report_voxtell.localization.losses import LocalizationLossWeights  # noqa: E402

_CASES = tuple(f"case-{index:02d}" for index in range(10))


def _config(**overrides: object) -> LocalizerConfig:
    settings: dict[str, object] = {
        "prepared_dir": "prepared",
        "voxtell_weights": "weights",
        "text_model": "encoder",
        "output_dir": "runs",
    }
    settings.update(overrides)
    return LocalizerConfig.from_mapping(settings)


def test_config_reads_nested_loss_weights() -> None:
    config = _config(loss_weights={"zonal": 0.25}, positional_embedding_size=[4, 4, 4])

    assert config.loss_weights.zonal == 0.25
    assert config.loss_weights.tversky == LocalizationLossWeights().tversky
    assert config.positional_embedding_size == (4, 4, 4)


def test_config_rejects_unknown_settings() -> None:
    with pytest.raises(ValueError, match="unknown localizer settings"):
        _config(learning_rates=1e-5)


def test_split_partitions_the_cohort() -> None:
    train, validation = split_case_hashes(_CASES, 0.2, seed=17)

    assert len(validation) == 2
    assert len(train) == 8
    assert set(train) | set(validation) == set(_CASES)
    assert not set(train) & set(validation)


def test_split_is_deterministic_for_a_seed() -> None:
    assert split_case_hashes(_CASES, 0.2, seed=1) == split_case_hashes(_CASES, 0.2, seed=1)
    assert split_case_hashes(_CASES, 0.2, seed=1) != split_case_hashes(_CASES, 0.2, seed=2)


def test_zero_fraction_keeps_every_case_for_training() -> None:
    train, validation = split_case_hashes(_CASES, 0.0, seed=17)

    assert validation == ()
    assert set(train) == set(_CASES)


def test_split_rejects_fractions_outside_the_unit_interval() -> None:
    with pytest.raises(ValueError):
        split_case_hashes(_CASES, 1.0, seed=17)
    with pytest.raises(ValueError):
        split_case_hashes(_CASES, -0.1, seed=17)


def test_split_rejects_a_fraction_that_leaves_no_training_cases() -> None:
    with pytest.raises(ValueError, match="no training cases"):
        split_case_hashes(("only",), 0.9, seed=17)


def test_dataset_requires_one_embedding_per_case(prepared_generation: object) -> None:
    with pytest.raises(ValueError, match="same length"):
        LocalizationDataset(
            prepared_generation,  # type: ignore[arg-type]
            ("a", "b"),
            torch.zeros(1, 4),
            support_margin_mm=5.0,
        )


def test_dataset_yields_the_four_channel_volume_and_its_targets(
    prepared_generation: object,
) -> None:
    hashes = prepared_generation.cohort_hashes("prostate_mri_us_biopsy")  # type: ignore[attr-defined]
    dataset = LocalizationDataset(
        prepared_generation,  # type: ignore[arg-type]
        hashes,
        torch.zeros(len(hashes), 4),
        support_margin_mm=5.0,
    )

    item = dataset[0]

    assert item["image"].shape == (4, 96, 96, 96)
    assert item["target"].shape == (1, 96, 96, 96)
    assert item["support"].shape == (1, 96, 96, 96)
    assert item["target"].sum() > 0
    assert item["support"].sum() >= item["target"].sum()
