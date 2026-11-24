"""Matched pre-test and cross-scan ring comparison from uncorrected HDF5."""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(HERE / "numba_cache"))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
from algotom.post.postprocessing import remove_ring_based_fft, remove_ring_based_wavelet_fft
from scipy import ndimage as ndi


sys.path.insert(0, str(HERE.parent))
from package_paths import data_base, pretest_zip  # noqa: E402

PRETEST_ZIP = pretest_zip()
DATA_BASE = data_base()
TIMESTAMPS = ("20230204-183650", "20230204-194149", "20230208-120350")
PRETEST_Z = (600, 1000)  # A–C and G–I of the pre-test central-zoom figure
PRETEST_TIMESTAMP = "20230125-162258"
CROSS_Z = 500
CROSS_XY = (627, 620)
PRETEST_VOXEL_MM = 0.0405326
CROSS_VOXEL_MM = 0.0312523
SCALE_LABEL_OFFSET_PT = 6
METHODS = ("Original", "FFT", "Wavelet–FFT", "FFT change", "Wavelet change")


def _pretest_rows():
    with zipfile.ZipFile(PRETEST_ZIP) as archive:
        entry = next(name for name in archive.namelist() if name.endswith("with_foam.hdf5"))
        with archive.open(entry) as stream, h5py.File(stream, "r", driver="fileobj") as h5:
            for z in PRETEST_Z:
                original = np.asarray(h5["data"][z], dtype=np.float32)
                candidate = original > 20000
                components, _ = ndi.label(candidate)
                counts = np.bincount(components.ravel())
                counts[0] = 0
                support = components == counts.argmax()
                limits = np.percentile(original[support], (1, 99))
                yield f"{PRETEST_TIMESTAMP}\nraw Z{z}", original, np.s_[880:1120, 880:1120], PRETEST_VOXEL_MM, limits


def _cross_rows():
    cx, cy = CROSS_XY
    window = np.s_[cy-120:cy+120, cx-120:cx+120]
    for timestamp in TIMESTAMPS:
        matches = sorted((DATA_BASE / "BagIt" / "CT" / "processed" / timestamp / "data").glob("*.hdf5"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one HDF5 for {timestamp}; found {len(matches)}")
        path = matches[0]
        with h5py.File(path, "r") as h5:
            original = np.asarray(h5["data"][CROSS_Z], dtype=np.float32)
            support = np.asarray(h5["cylinder_mask"][CROSS_Z]) != 0
        limits = np.percentile(original[support], (1, 99))
        yield f"{timestamp}\nraw Z{CROSS_Z}", original, window, CROSS_VOXEL_MM, limits


def _scale_bar(ax, voxel_mm):
    length = 1.0 / voxel_mm
    x, y = 12, 13
    ax.plot((x, x+length), (y, y), color="white", lw=3.3, zorder=10)
    ax.plot((x, x+length), (y, y), color="black", lw=1.7, zorder=11)
    ax.annotate("1 mm", xy=(x, y), xycoords="data", xytext=(0, SCALE_LABEL_OFFSET_PT),
                textcoords="offset points", ha="left", va="bottom", fontsize=7.2,
                bbox=dict(facecolor="white", edgecolor="#333333", lw=.45, pad=.7),
                zorder=12)


def render(output_dir: Path = HERE):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                         "pdf.fonttype": 42, "axes.linewidth": .65})
    # Explicit square axes keep all 25 panels identical; shared scales sit below.
    fig = plt.figure(figsize=(6.35, 6.85), facecolor="white")
    left, right, top, bottom = .072, .896, .971, .125
    gap_x, gap_y = .009, .032
    cell_w = (right-left-4*gap_x)/5
    cell_h = (top-bottom-4*gap_y)/5
    axes = [[fig.add_axes((left+c*(cell_w+gap_x),
                           top-(r+1)*cell_h-r*gap_y, cell_w, cell_h))
             for c in range(5)] for r in range(5)]
    last_difference = None
    labels = []
    for row, (row_label, original, window, voxel_mm, limits) in enumerate(
            [*_pretest_rows(), *_cross_rows()]):
        fft = np.asarray(remove_ring_based_fft(original), dtype=np.float32)
        wavelet = np.asarray(remove_ring_based_wavelet_fft(original), dtype=np.float32)
        images = (original[window], fft[window], wavelet[window],
                  (fft-original)[window], (wavelet-original)[window])
        lo, hi = limits
        labels.append(row_label)
        first = axes[row][0].get_position()
        fig.text(.053, first.y0+first.height/2, row_label, rotation=90,
                 ha="center", va="center", fontsize=7.5)
        for col, panel in enumerate(images):
            ax = axes[row][col]
            if col < 3:
                ax.imshow(panel, cmap="gray", origin="lower", vmin=lo, vmax=hi)
            else:
                last_difference = ax.imshow(panel, cmap="coolwarm", origin="lower",
                                            vmin=-2500, vmax=2500)
            ax.set_xlim(-.5, 239.5)
            ax.set_ylim(-.5, 239.5)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            panel = f"{chr(ord('A') + row)}{col + 1}"
            ax.set_title(f"{panel}  {METHODS[col]}", loc="left", fontsize=7.4, pad=2.5)
            _scale_bar(ax, voxel_mm)
    bar_y, bar_h = .071, .018
    intensity_ax = fig.add_axes((left, bar_y, 3*cell_w+2*gap_x, bar_h))
    intensity_map = ScalarMappable(norm=Normalize(0, 1), cmap="gray")
    intensity_bar = fig.colorbar(intensity_map, cax=intensity_ax, orientation="horizontal")
    intensity_bar.set_ticks((0, .5, 1))
    intensity_bar.set_label("Relative CT intensity (within row)", fontsize=7.5, labelpad=2)
    difference_ax = fig.add_axes((left+3*(cell_w+gap_x), bar_y,
                                  2*cell_w+gap_x, bar_h))
    difference_bar = fig.colorbar(last_difference, cax=difference_ax,
                                  orientation="horizontal", extend="both")
    difference_bar.set_ticks((-2000, 0, 2000))
    difference_bar.set_label("Intensity difference (CT units)", fontsize=7.5, labelpad=2)
    for bar in (difference_bar, intensity_bar):
        bar.ax.tick_params(axis="x", labelsize=7, length=2, pad=2)
    stem = output_dir / "S8_merged_ring_comparison_DRAFT"
    for ext in ("png", "pdf"):
        target = stem.with_suffix(f".{ext}")
        staged = stem.with_name(f"{stem.name}_rendering").with_suffix(f".{ext}")
        fig.savefig(staged, dpi=600, facecolor="white",
                    bbox_inches="tight", pad_inches=.04)
        staged.replace(target)
    plt.close(fig)
    return stem.with_suffix(".png"), labels


if __name__ == "__main__":
    print(render())
