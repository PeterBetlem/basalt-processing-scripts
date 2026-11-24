"""Guards for README.md: the notebook map, the configuration instructions and the old-name mapping."""
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text(encoding="utf-8")

OLD_TO_NEW = [
    ("01_ct_conversion_and_scan_inventory", "09_ct_inventory"),
    ("02_ct_cylinder_crop_examples", "10_ct_cylinder_crop"),
    ("03_ct_porosity_analysis_and_visualisation", "11_ct_porespace_analysis"),
    ("04_ct_global_registration", "05_register_four_scans"),
    ("05_ct_combined_volume_and_difference_visualisation", "06_fluid_comparison"),
    ("06_pump_resistance_permeability_processing", "12_pump_resistance_permeability"),
    ("07_timeline_and_key_tables", "13_timeline_tables"),
]


def test_readme_lists_every_notebook_and_console_script():
    scripts = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    notebooks = sorted(path.name for path in (REPO / "notebooks").glob("*.ipynb"))

    missing = [name for name in [*notebooks, *scripts] if name not in README]

    assert not missing, missing


def test_readme_explains_the_config_file_and_where_to_start_jupyter():
    for text in ("basalt.config.toml", "basalt.config.template.toml", "start Jupyter in notebooks/"):
        assert text in README


@pytest.mark.parametrize(("old", "new"), OLD_TO_NEW)
def test_readme_maps_the_old_reference_notebooks(old, new):
    assert any(old in line and new in line for line in README.splitlines())


@pytest.mark.parametrize("stale", ["notebooks/reference", "unified"])
def test_readme_does_not_point_at_removed_paths(stale):
    assert stale not in README
