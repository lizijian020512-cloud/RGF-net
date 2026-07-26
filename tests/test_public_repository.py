from __future__ import annotations

import csv
import os
import shutil
import subprocess
import tomllib
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PREPARE_COMMAND = "python scripts/prepare_reports.py --config configs/report_generation.yaml"
VOXTELL_LINK = "[VoxTell](https://github.com/MIC-DKFZ/VoxTell)"
BIOPSY_LINK = (
    "[Prostate-MRI-US-Biopsy (TCIA)]"
    "(https://www.cancerimagingarchive.net/collection/prostate-mri-us-biopsy/)"
)
PICAI_LINK = "[PI-CAI public data](https://pi-cai.grand-challenge.org/DATA/)"
EXPECTED_AUTHORS = (
    ("Li", "Zijian"),
    ("Arimura", "Hidetaka"),
    ("Takayama", "Yukihisa"),
    ("Lin", "Qijing"),
    ("Kobayashi", "Satoshi"),
    ("Matsumoto", "Takashi"),
    ("Shiota", "Masaki"),
    ("Eto", "Masatoshi"),
    ("Oda", "Yoshinao"),
    ("Ishigami", "Kousei"),
)
EXPECTED_MANIFEST_HEADER = (
    "case_key",
    "cohort",
    "t2w_path",
    "adc_path",
    "dwi_path",
    "zonal_mask_path",
    "lesion_mask_path",
    "additional_lesion_mask_paths",
    "urethra_mask_path",
    "grade_group",
    "psa",
    "psa_density",
    "prostate_volume",
    "age",
)
PRIVATE_TEXT = (
    "/" + "mnt/" + "pc45fast/" + "Lee",
    "/" + "home/" + "Lee",
    "Patient" + "Name",
    "Patient" + "ID",
    "Medical" + "Record" + "Number",
    "RG" + "F-Net",
    "RG" + "FM",
)
OUT_OF_SCOPE_PATH_PARTS = {
    "train" + "ing",
    "mo" + "dels",
    "infer" + "ence",
}
OUT_OF_SCOPE_FILENAMES = {
    "train_" + "voxtell.py",
    "export_" + "heatmaps.py",
    "voxtell_" + "finetune.yaml",
    "infer" + "ence.yaml",
}
OUT_OF_SCOPE_PYTHON_TEXT = (
    "report_voxtell." + "training",
    "report_voxtell." + "models",
    "report_voxtell." + "inference",
    "import " + "torch",
    "from " + "torch",
    "check" + "point_path",
)
FORBIDDEN_ARTIFACT_SUFFIXES = (
    ".safetensors",
    ".bin",
    ".npz",
    ".npy",
    ".jsonl",
    ".pth",
    ".pt",
    ".ckpt",
    ".nii",
    ".nii.gz",
    ".dcm",
    ".dicom",
    ".mha",
    ".mhd",
    ".zip",
    ".tar",
    ".tgz",
)
FORBIDDEN_ARTIFACT_DIRECTORIES = {
    "prepared",
    "outputs",
    "checkpoints",
    "weights",
    "cache",
    ".cache",
    "logs",
    "runs",
    "artifacts",
    "predictions",
    "heatmaps",
}
MAX_PUBLIC_FILE_BYTES = 1024 * 1024


def _git_executable() -> str:
    configured = os.environ.get("GIT_EXECUTABLE")
    if configured is not None:
        if not configured or "\0" in configured or not Path(configured).is_absolute():
            raise AssertionError("repository audit requires a working git executable")
        return configured
    discovered = shutil.which("git")
    if discovered is None:
        raise AssertionError("repository audit requires a working git executable")
    return discovered


def _tracked_paths(root: Path) -> tuple[Path, ...]:
    try:
        result = subprocess.run(
            [_git_executable(), "ls-files", "-z"],
            cwd=root,
            check=True,
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        raise AssertionError("repository audit requires a working git executable") from None
    try:
        return tuple(Path(raw.decode("utf-8")) for raw in result.stdout.split(b"\0") if raw)
    except UnicodeDecodeError:
        raise AssertionError("repository audit received invalid git ls-files output") from None


def _is_approved_public_path(relative: Path) -> bool:
    parts = relative.parts
    if len(parts) == 1:
        return relative.name in {".gitignore", "README.md", "CITATION.cff", "pyproject.toml"}
    if parts[:2] == (".github", "workflows"):
        return parts == (".github", "workflows", "ci.yml")
    if parts[0] == "configs":
        return len(parts) == 2 and relative.name in {
            "preprocessing.yaml",
            "report_generation.yaml",
        }
    if parts[0] == "docs":
        return len(parts) == 2 and relative.name in {
            "reproduction.md",
            "code_manuscript_checklist.md",
        }
    if parts[0] == "examples":
        return parts == ("examples", "manifest.example.csv")
    if parts[0] == "scripts":
        return parts == ("scripts", "prepare_reports.py")
    if parts[:2] == ("src", "report_voxtell"):
        if len(parts) == 3:
            return relative.name in {"__init__.py", "config.py", "constants.py"}
        return (
            len(parts) == 4
            and parts[2]
            in {
                "data",
                "preprocessing",
                "reports",
                "targets",
            }
            and relative.suffix == ".py"
        )
    if parts[0] == "tests":
        if len(parts) == 2:
            return relative.name in {"test_package.py", "test_public_repository.py"}
        return (
            len(parts) == 3
            and parts[1]
            in {
                "data",
                "preprocessing",
                "reports",
                "scripts",
                "targets",
            }
            and relative.suffix == ".py"
        )
    return False


def _boundary_offenders(tracked: Sequence[Path], *, root: Path) -> tuple[str, ...]:
    offenders: list[str] = []
    for relative in tracked:
        name = relative.as_posix()
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or any(part in OUT_OF_SCOPE_PATH_PARTS for part in relative.parts)
            or relative.name in OUT_OF_SCOPE_FILENAMES
            or any(part in FORBIDDEN_ARTIFACT_DIRECTORIES for part in relative.parts[:-1])
            or name.endswith(FORBIDDEN_ARTIFACT_SUFFIXES)
            or relative.name == "LICENSE"
            or not _is_approved_public_path(relative)
        ):
            offenders.append(name)
            continue
        path = root / relative
        if path.is_symlink() or not path.is_file():
            offenders.append(name)
            continue
        try:
            payload = path.read_bytes()
            if len(payload) > MAX_PUBLIC_FILE_BYTES or b"\0" in payload:
                raise ValueError
            content = payload.decode("utf-8")
        except (OSError, UnicodeError, ValueError):
            offenders.append(name)
            continue
        if any(token in content for token in PRIVATE_TEXT) or (
            relative.suffix == ".py" and any(token in content for token in OUT_OF_SCOPE_PYTHON_TEXT)
        ):
            offenders.append(name)
    return tuple(offenders)


def test_boundary_helper_rejects_out_of_scope_code_and_artifacts(tmp_path: Path) -> None:
    tracked = (
        Path("src/report_voxtell") / ("train" + "ing") / "engine.py",
        Path("src/report_voxtell") / ("mo" + "dels") / "provider.py",
        Path("src/report_voxtell") / ("infer" + "ence") / "exporter.py",
        Path("scripts") / ("train_" + "voxtell.py"),
        Path("scripts") / ("export_" + "heatmaps.py"),
        Path("configs") / ("voxtell_" + "finetune.yaml"),
        Path("state.ckpt"),
        Path("case.nii.gz"),
        Path("data.zip"),
    )

    assert set(_boundary_offenders(tracked, root=tmp_path)) == {path.as_posix() for path in tracked}


def test_boundary_helper_allows_documented_exclusions_but_rejects_python_implementation(
    tmp_path: Path,
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "Fine-tuning, checkpoints, and inference export are not distributed.\n",
        encoding="utf-8",
    )
    source = tmp_path / "src" / "report_voxtell" / "config.py"
    source.parent.mkdir(parents=True)
    source.write_text("import " + "torch\n", encoding="utf-8")

    assert _boundary_offenders((Path("README.md"),), root=tmp_path) == ()
    assert _boundary_offenders((Path("src/report_voxtell/config.py"),), root=tmp_path) == (
        "src/report_voxtell/config.py",
    )


def test_tracked_paths_uses_explicit_git_executable_as_one_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    executable = os.path.abspath("/tool path/git")
    monkeypatch.setenv("GIT_EXECUTABLE", executable)

    def complete(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout=b"README.md\0")

    monkeypatch.setattr(subprocess, "run", complete)

    assert _tracked_paths(ROOT) == (Path("README.md"),)
    assert calls == [[executable, "ls-files", "-z"]]


def test_public_manifest_is_header_only() -> None:
    path = ROOT / "examples" / "manifest.example.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))

    assert rows == [list(EXPECTED_MANIFEST_HEADER)]


def test_readme_describes_the_public_boundary_and_official_sources_concisely() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert readme.count("python -m pip install .") == 1
    assert readme.count(PREPARE_COMMAND) == 1
    assert VOXTELL_LINK in readme
    assert BIOPSY_LINK in readme
    assert PICAI_LINK in readme
    assert "KU" in readme and "no public download" in readme
    assert "fine-tuning code" in readme
    assert "checkpoints" in readme
    assert "inference export" in readme
    assert "does not guarantee API compatibility" in readme
    assert "All rights reserved." in readme
    assert len(readme.splitlines()) <= 65


def test_package_metadata_has_only_report_preparation_dependencies() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

    assert project["name"] == "voxtell-report-preparation"
    assert project["dependencies"] == [
        "nibabel==5.4.2",
        "numpy==2.3.5",
        "PyYAML==6.0.3",
        "scipy==1.17.1",
    ]
    assert set(project["optional-dependencies"]) == {"dev"}
    assert project["optional-dependencies"]["dev"] == [
        "mypy==1.15.0",
        "pytest==9.0.3",
        "ruff==0.11.13",
        "types-PyYAML==6.0.12.20241230",
    ]


def test_citation_matches_the_manuscript_byline_and_release_contract() -> None:
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))

    assert citation["cff-version"] == "1.2.0"
    assert citation["type"] == "software"
    assert citation["version"] == "0.1.0"
    assert (
        tuple((author["family-names"], author["given-names"]) for author in citation["authors"])
        == EXPECTED_AUTHORS
    )
    assert "doi" not in citation
    assert "url" not in citation


def test_ci_runs_the_cpu_public_quality_suite_without_deep_learning_dependencies() -> None:
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    assert 'python-version: "3.12"' in workflow
    assert "permissions:\n  contents: read" in workflow
    assert "actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683" in workflow
    assert "actions/setup-python@42375524e23c412d93fb67b49958b491fce71c38" in workflow
    assert "pip install .[dev]" in workflow
    assert "pytorch.org" not in workflow
    assert "ruff format --check ." in workflow
    assert "ruff check ." in workflow
    assert "mypy src" in workflow
    assert "pytest -q -W error" in workflow


def test_tracked_public_boundary_contains_no_private_or_out_of_scope_material() -> None:
    tracked = _tracked_paths(ROOT)

    assert tracked
    assert _boundary_offenders(tracked, root=ROOT) == ()


def test_public_branch_has_one_root_commit() -> None:
    result = subprocess.run(
        [_git_executable(), "rev-list", "--count", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "1"
