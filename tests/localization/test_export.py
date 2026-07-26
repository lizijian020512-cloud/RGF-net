from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from report_voxtell.localization.export import SIMILARITY_MAP_FILENAME, load_similarity_map


def test_loading_clips_a_map_to_the_unit_interval(tmp_path: Path) -> None:
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    np.save(case_dir / SIMILARITY_MAP_FILENAME, np.array([-0.5, 0.25, 1.5], dtype=np.float32))

    similarity = load_similarity_map(tmp_path, "case")

    assert similarity.dtype == np.float32
    assert similarity.tolist() == [0.0, 0.25, 1.0]


def test_loading_a_missing_map_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_similarity_map(tmp_path, "absent")
