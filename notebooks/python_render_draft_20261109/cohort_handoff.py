"""Resolve the completed notebook 04 cohort for later figure notebooks."""
from __future__ import annotations

import json
import os
from pathlib import Path


DEFAULT_OUTPUT_ROOT = Path(os.environ.get("BASALT_OUTPUT_ROOT", str(Path(__file__).resolve().parents[1] / "outputs"))) / "cohort"


def resolve_cohort_run(output_root: str | Path | None = None) -> Path:
    direct = os.environ.get("BASALT_COHORT_RUN")
    if direct:
        run = Path(direct)
    else:
        root = Path(output_root or os.environ.get("BASALT_COHORT_OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))
        pointer = root / "latest_cohort.json"
        if not pointer.exists():
            raise FileNotFoundError(f"Notebook 04 handoff is missing: {pointer}")
        run = Path(json.loads(pointer.read_text(encoding="utf-8"))["run_dir"])
    manifest = run / "registered_cohort.json"
    if not manifest.exists() or not json.loads(manifest.read_text(encoding="utf-8")).get("complete"):
        raise ValueError(f"Notebook 04 cohort is incomplete: {run}")
    return run


def fluid_settings_path(run_dir: str | Path) -> Path:
    output_root = Path(os.environ.get("BASALT_OUTPUT_ROOT", str(Path(__file__).resolve().parents[1] / "outputs")))
    packaged = output_root / "figures" / "fluid" / "baseline_settings.json"
    settings = packaged if packaged.exists() else Path(run_dir) / "manuscript_figures" / "baseline_settings.json"
    if not settings.exists():
        raise FileNotFoundError(f"Notebook 05 baseline settings are missing: {settings}")
    figure = json.loads(settings.read_text(encoding="utf-8"))
    cohort = json.loads((Path(run_dir) / "registered_cohort.json").read_text(encoding="utf-8"))
    expected = [(r["scan"], str(Path(r["global_hdf5"]).resolve()))
                for r in cohort["records"]]
    actual = [(r["scan"], str(Path(r["global_hdf5"]).resolve()))
              for r in figure.get("source_records", [])]
    if actual != expected:
        raise ValueError("Notebook 05 figure settings do not match the selected notebook 04 cohort")
    return settings


def s3_config_from_run(run_dir: str | Path) -> dict:
    manifest = json.loads((Path(run_dir) / "registered_cohort.json").read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise ValueError("Notebook 04 cohort is incomplete")
    records = manifest["records"]
    if len(records) != 4 or len({r["scan"] for r in records}) != 4:
        raise ValueError("Expected the four registered fluid-comparison scans")
    z0, z1 = map(int, manifest["z_roi_global"])
    size_x, size_y, size_z = map(int, manifest["grid"]["size_xyz"])
    if not 0 <= z0 < z1 <= size_z:
        raise ValueError("Invalid rock-only Z interval in notebook 04 cohort")
    return {
        "source_run": str(Path(run_dir)),
        "reference_scan": records[0]["scan"],
        "reference_registered_hdf5": records[0]["global_hdf5"],
        "original_hdf5": {r["scan"]: r["source_hdf5"] for r in records},
        "moving_registered_hdf5": {r["scan"]: r["global_hdf5"] for r in records[1:]},
        "global_axial_z": (z0 + z1) // 2,
        "global_coronal_y": size_y // 2,
        "global_coronal_z_half_open": [z0, z1],
    }
