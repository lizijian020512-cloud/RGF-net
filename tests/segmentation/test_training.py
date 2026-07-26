from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("dynamic_network_architectures")

from report_voxtell.generation import PreparedGeneration  # noqa: E402
from report_voxtell.segmentation.training import (  # noqa: E402
    SegmentationConfig,
    build_scheduler,
    dice_score,
    load_model,
    train_fold,
)


def _config(tmp_path: Path, similarity_dir: Path | None, **overrides: object) -> SegmentationConfig:
    settings: dict[str, object] = {
        "prepared_dir": str(tmp_path / "prepared"),
        "output_dir": str(tmp_path / "runs"),
        "similarity_dir": None if similarity_dir is None else str(similarity_dir),
        "epochs": 1,
        "batch_size": 2,
        "warmup_epochs": 0,
        "num_workers": 0,
        "amp": False,
        "embed_dim": 8,
        "deep_supervision": False,
    }
    settings.update(overrides)
    return SegmentationConfig.from_mapping(settings)


def test_config_rejects_unknown_settings(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown segmentation settings"):
        SegmentationConfig.from_mapping(
            {"prepared_dir": "a", "output_dir": "b", "learning_rates": 1}
        )


def test_report_variants_require_similarity_maps(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires similarity_dir"):
        _config(tmp_path, None, variant="rgfnet")


def test_ablation_variants_need_no_similarity_maps(tmp_path: Path) -> None:
    config = _config(tmp_path, None, variant="baseline")

    assert config.use_report is False


def test_dice_score_handles_empty_predictions_and_references() -> None:
    reference = np.zeros((4, 4, 4), dtype=np.float32)
    reference[1:3, 1:3, 1:3] = 1.0

    assert dice_score(reference, reference) == pytest.approx(1.0)
    assert dice_score(np.zeros_like(reference), reference) == pytest.approx(0.0)
    assert np.isnan(dice_score(np.zeros_like(reference), np.zeros_like(reference)))


@pytest.mark.filterwarnings("ignore:Detected call of:UserWarning")
@pytest.mark.filterwarnings("ignore:The epoch parameter:UserWarning")
def test_scheduler_warms_up_then_decays(tmp_path: Path, similarity_dir: Path) -> None:
    config = _config(tmp_path, similarity_dir, epochs=10, warmup_epochs=2)
    parameter = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.AdamW([parameter], lr=config.learning_rate)
    scheduler = build_scheduler(optimizer, config, steps_per_epoch=4)

    start = optimizer.param_groups[0]["lr"]
    for _ in range(8):
        scheduler.step()
    peak = optimizer.param_groups[0]["lr"]
    for _ in range(30):
        scheduler.step()
    end = optimizer.param_groups[0]["lr"]

    assert start < peak
    assert peak == pytest.approx(config.learning_rate, rel=1e-3)
    assert end < peak


@pytest.mark.filterwarnings("ignore:Detected call of:UserWarning")
@pytest.mark.filterwarnings("ignore:The epoch parameter:UserWarning")
def test_train_fold_writes_a_loadable_checkpoint(
    tmp_path: Path, prepared_generation: PreparedGeneration, similarity_dir: Path
) -> None:
    config = _config(tmp_path, similarity_dir)
    hashes = prepared_generation.cohort_hashes("picai")
    checkpoint = tmp_path / "runs" / "outer0" / "inner0.pt"

    summary = train_fold(
        prepared_generation,
        hashes[:4],
        hashes[4:],
        config,
        torch.device("cpu"),
        checkpoint,
    )

    assert checkpoint.is_file()
    assert len(summary["history"]) == 1
    assert summary["best_validation_dice"] >= 0.0
    assert load_model(checkpoint, config, torch.device("cpu")) is not None


@pytest.mark.filterwarnings("ignore:Detected call of:UserWarning")
@pytest.mark.filterwarnings("ignore:The epoch parameter:UserWarning")
def test_loading_a_checkpoint_of_another_variant_is_rejected(
    tmp_path: Path, prepared_generation: PreparedGeneration, similarity_dir: Path
) -> None:
    config = _config(tmp_path, similarity_dir)
    hashes = prepared_generation.cohort_hashes("picai")
    checkpoint = tmp_path / "runs" / "outer0" / "inner0.pt"
    train_fold(prepared_generation, hashes[:4], hashes[4:], config, torch.device("cpu"), checkpoint)

    other = _config(tmp_path, similarity_dir, variant="report")
    with pytest.raises(ValueError, match="does not match"):
        load_model(checkpoint, other, torch.device("cpu"))
