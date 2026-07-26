from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("dynamic_network_architectures")

from report_voxtell.generation import PreparedGeneration  # noqa: E402
from report_voxtell.segmentation.inference import predict, save_predictions  # noqa: E402
from report_voxtell.segmentation.training import SegmentationConfig  # noqa: E402


def _config(tmp_path: Path, similarity_dir: Path) -> SegmentationConfig:
    return SegmentationConfig.from_mapping(
        {
            "prepared_dir": str(tmp_path / "prepared"),
            "output_dir": str(tmp_path / "runs"),
            "similarity_dir": str(similarity_dir),
            "batch_size": 2,
            "num_workers": 0,
            "amp": False,
            "embed_dim": 8,
            "deep_supervision": False,
        }
    )


def test_prediction_averages_probabilities_over_models(
    tmp_path: Path, prepared_generation: PreparedGeneration, similarity_dir: Path
) -> None:
    config = _config(tmp_path, similarity_dir)
    device = torch.device("cpu")
    hashes = prepared_generation.cohort_hashes("picai")[:2]
    models = [config.build_model().eval() for _ in range(2)]

    ensemble = predict(models, prepared_generation, hashes, config, device)
    single = predict(models[:1], prepared_generation, hashes, config, device)

    assert set(ensemble) == set(hashes)
    for case_hash in hashes:
        probability = ensemble[case_hash]
        assert probability.shape == (96, 96, 96)
        assert probability.min() >= 0.0 and probability.max() <= 1.0
        assert not np.allclose(probability, single[case_hash])


def test_prediction_requires_at_least_one_model(
    tmp_path: Path, prepared_generation: PreparedGeneration, similarity_dir: Path
) -> None:
    with pytest.raises(ValueError):
        predict(
            [],
            prepared_generation,
            prepared_generation.case_hashes[:1],
            _config(tmp_path, similarity_dir),
            torch.device("cpu"),
        )


def test_saved_segmentation_is_thresholded_at_one_half(tmp_path: Path) -> None:
    probability = np.linspace(0.0, 1.0, 8, dtype=np.float32).reshape(2, 2, 2)

    save_predictions({"case": probability}, tmp_path / "masks")

    saved = np.load(tmp_path / "masks" / "case" / "probability.npy")
    segmentation = np.load(tmp_path / "masks" / "case" / "segmentation.npy")
    np.testing.assert_allclose(saved, probability)
    np.testing.assert_array_equal(segmentation, (probability > 0.5).astype(np.uint8))
