"""Recreate the S2 display ROI cache from the deposited-derived pre-test HDF5."""
from __future__ import annotations

import json
import os
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "S2_Gaussian_visual_comparison_BETA_20261109" / "assessment_config.json"


def prepare(run: Path, output: Path | None = None) -> Path:
    run = Path(run)
    output = Path(output or Path(os.environ.get("BASALT_OUTPUT_ROOT", str(ROOT / "outputs"))) / "pretest" / "s2_roi")
    output.mkdir(parents=True, exist_ok=True)
    rois = json.loads(CONFIG.read_text(encoding="utf-8"))["rois"]
    arrays = {}
    with h5py.File(run / "inputs.hdf5") as raw_h5, h5py.File(run / "gaussian.hdf5") as gauss_h5, h5py.File(run / "stages_central900.hdf5") as stages:
        raw = raw_h5["raw_view"]
        filtered = gauss_h5["gaussian_sigma05"]
        specimen = stages["specimen"]
        for roi in rois:
            if roi["id"] not in ("R2", "R3", "R4"):
                continue
            label = roi["id"]
            x0, y0, x1, y1 = roi["xyxy"]
            z = int(roi["raw_z"])
            ys, xs = slice(y0, y1), slice(x0, x1)
            arrays[f"{label}_sigma0_gray"] = np.asarray(raw[z-4:z+5, ys, xs])
            arrays[f"{label}_sigma0.5_gray"] = np.asarray(filtered[z-4:z+5, ys, xs])
            # Read the full XY frame and a three-voxel Z halo, then retain the
            # central nine sections. This prevents ROI-edge filter artefacts.
            slab = np.asarray(raw[z-7:z+8], dtype=np.float32)
            sigma1 = gaussian_filter(slab, sigma=1.0, truncate=3.0, mode="reflect")
            arrays[f"{label}_sigma1_gray"] = np.rint(sigma1[3:12, ys, xs]).astype(np.uint16)
            arrays[f"{label}_support"] = np.asarray(specimen[z-61-4:z-61+5, ys, xs])
    target = output / "ROI_slabs_and_masks.npz"
    np.savez_compressed(target, **arrays)
    return target
