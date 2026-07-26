from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


def test_prepare_reports_help_runs_from_a_source_checkout() -> None:
    repository = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "scripts/prepare_reports.py", "--help"],
        cwd=repository,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--config" in result.stdout


def _script_module() -> object:
    path = Path(__file__).resolve().parents[2] / "scripts" / "prepare_reports.py"
    specification = importlib.util.spec_from_file_location("prepare_reports_script", path)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_prepare_reports_hides_missing_required_config_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _script_module()
    monkeypatch.setattr(
        sys, "argv", ["prepare_reports.py", "--config", str(tmp_path / "config.yml")]
    )
    monkeypatch.setattr(module, "load_yaml", lambda path: {"seed": 17})
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert "prepare reports" in capsys.readouterr().err


def test_prepare_reports_forwards_configured_paths_and_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = _script_module()
    config = {"manifest_path": "manifest.csv", "output_dir": "prepared", "seed": 99}
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        sys, "argv", ["prepare_reports.py", "--config", str(tmp_path / "config.yml")]
    )
    monkeypatch.setattr(module, "load_yaml", lambda path: config)
    monkeypatch.setattr(
        module,
        "prepare_manifest",
        lambda manifest, output, *, seed: captured.update(
            {"manifest": manifest, "output": output, "seed": seed}
        ),
    )

    module.main()

    assert captured == {"manifest": "manifest.csv", "output": "prepared", "seed": 99}


def test_prepare_reports_hides_missing_config_path_from_subprocess_error(tmp_path: Path) -> None:
    repository = Path(__file__).resolve().parents[2]
    missing = tmp_path / "private" / "missing.yml"
    result = subprocess.run(
        [sys.executable, "scripts/prepare_reports.py", "--config", str(missing)],
        cwd=repository,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert str(missing) not in result.stderr
    assert str(repository) not in result.stderr


def test_prepare_reports_hides_manifest_path_from_subprocess_error(tmp_path: Path) -> None:
    repository = Path(__file__).resolve().parents[2]
    manifest = tmp_path / "private" / "missing.csv"
    config = tmp_path / "config.yml"
    config.write_text(
        f"manifest_path: {manifest}\noutput_dir: {tmp_path / 'output'}\n", encoding="utf-8"
    )
    result = subprocess.run(
        [sys.executable, "scripts/prepare_reports.py", "--config", str(config)],
        cwd=repository,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert str(manifest) not in result.stderr
    assert str(repository) not in result.stderr


@pytest.mark.parametrize(
    "script",
    [
        "finetune_localizer.py",
        "export_similarity_maps.py",
        "train_rgfnet.py",
        "evaluate_rgfnet.py",
        "evaluate_localizer.py",
    ],
)
def test_training_scripts_expose_a_config_option(script: str) -> None:
    pytest.importorskip("torch")
    repository = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, f"scripts/{script}", "--help"],
        cwd=repository,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--config" in result.stdout
