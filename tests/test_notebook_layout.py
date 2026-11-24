"""Guards for the published notebook layout, saved outputs and site-specific text."""
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = REPO / "notebooks"

NUMBERED = [
    "00_pretest_segmentation",
    "01_figure2_beam_hardening",
    "02_figure4_segmentation",
    "03_figure6_segmentation_stages",
    "04_figure9_gaussian_detail",
    "05_register_four_scans",
    "06_fluid_comparison",
    "07_figure7_registration",
    "08_figure5_ring_comparison",
    "09_ct_inventory",
    "10_ct_cylinder_crop",
    "11_ct_porespace_analysis",
    "12_pump_resistance_permeability",
    "13_timeline_tables",
]

# Site-specific strings that must not be published (this file is excluded from the scan).
FORBIDDEN = ("xfil1", "ngi.no", "PBm", "NGI_NT_DOMAIN1", "C:\\Users", "D:\\basalt")


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _notebook_text(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            for mime in [key for key in data if key.startswith("image/")]:
                data[mime] = ""
    return "\n".join(_strings(notebook))


def _tracked_files(repo=REPO):
    """Tracked files of a git checkout, or None when ``repo`` is not one (for example an unpacked archive)."""
    try:
        listing = subprocess.run(
            ["git", "ls-files", "-z"], cwd=repo, capture_output=True, check=True
        ).stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError):
        return None
    return [repo / name for name in listing.split("\0") if name]


def test_notebook_set_is_start_here_plus_00_to_13():
    expected = sorted(["START_HERE.ipynb", *(f"{name}.ipynb" for name in NUMBERED)])

    assert sorted(path.name for path in NOTEBOOKS.glob("*.ipynb")) == expected


@pytest.mark.parametrize("name", NUMBERED)
def test_numbered_notebooks_keep_saved_outputs(name):
    notebook = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))

    assert any(
        cell["cell_type"] == "code" and cell.get("outputs") for cell in notebook["cells"]
    )


def test_no_site_specific_text_in_tracked_files():
    skipped = {"uv.lock", "CITATION.cff", "test_notebook_layout.py"}
    tracked = _tracked_files()
    if tracked is None:
        pytest.skip("not a git checkout, so the tracked files cannot be listed")
    offenders = []
    for path in tracked:
        if path.name in skipped or not path.is_file():
            continue
        if path.suffix == ".ipynb":
            text = _notebook_text(path)
        else:
            raw = path.read_bytes()
            if b"\0" in raw:
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
        offenders += [
            f"{path.relative_to(REPO)}: {needle}" for needle in FORBIDDEN if needle in text
        ]

    assert not offenders, offenders


@pytest.mark.parametrize("folder", ["unified", "src", "reference"])
def test_notebooks_do_not_use_the_old_layout(folder):
    assert not (NOTEBOOKS / folder).exists()


def test_data_base_raises_a_clear_error_when_unset(monkeypatch, tmp_path):
    monkeypatch.delenv("BASALT_DATA_BASE", raising=False)
    spec = importlib.util.spec_from_file_location(
        "package_paths_under_test", NOTEBOOKS / "package_paths.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "CONFIG_FILE", tmp_path / "absent.toml")
    monkeypatch.delenv("BASALT_DATA_BASE", raising=False)

    with pytest.raises(RuntimeError, match=r"basalt\.config\.toml"):
        module.data_base()


def test_tracked_files_is_none_outside_a_git_checkout(tmp_path):
    assert _tracked_files(tmp_path) is None


def test_notebooks_do_not_mention_the_removed_viz_extra():
    offenders = [
        path.name
        for path in NOTEBOOKS.glob("*.ipynb")
        if "extra viz" in _notebook_text(path)
    ]

    assert not offenders, offenders
