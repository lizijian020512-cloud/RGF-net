from __future__ import annotations

import pytest

from report_voxtell import __version__
from report_voxtell.config import load_yaml, require_keys


def test_package_version_and_yaml_loading(tmp_path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("seed: 17\n", encoding="utf-8")

    assert __version__ == "0.2.0"
    assert load_yaml(str(config_path)) == {"seed": 17}


def test_require_keys_reports_missing_keys_as_value_error() -> None:
    with pytest.raises(ValueError, match="output_dir"):
        require_keys({"seed": 17}, "seed", "output_dir")
