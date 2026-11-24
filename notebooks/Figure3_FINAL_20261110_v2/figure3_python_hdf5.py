"""Build a complete Figure 3 draft from Python-derived HDF5 and PyVista renders."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
from scipy import ndimage as ndi

from figure3b_hdf5 import (HERE, RUN, PALETTE, SPACING, SETTINGS, render,
                           specimen_centre_pixels, colour_lut)


CASES = ("stored_manual_smoothed", "python_sigma05_manual_smoothed",
         "python_sigma05_otsu3_smoothed")
# Okabe–Ito categorical hues: distinct on grayscale without cyan/blue outlines.
CONTOURS = ("#009E73", "#D55E00", "#CC79A7")
SCALE_LABEL_OFFSET_PT = 6


def top_panels(run: Path = RUN):
    output = {}
    for letter, mode in (("A", "rock"), ("B", "overlay"), ("C", "pores")):
        name = HERE / f"Figure3{letter}_Python_HDF5_DRAFT.png"
        render(name, run, mode=mode)
        output[letter] = name
    return output


def section_geometry(run: Path = RUN):
    """Express the saved 3D frame planes in source and displayed pixel coordinates."""
    saved = json.loads(SETTINGS.read_text(encoding="utf-8"))["geometry"]
    orientation = saved["axial_display_orientation"]
    if not orientation["transpose"] or orientation["flip_horizontal"] or orientation["flip_vertical"]:
        raise ValueError("Figure 3 section code needs the saved transposed, unflipped camera orientation")
    if saved["longitudinal_fixed_axis"] != "X" or not saved["longitudinal_flip_z"]:
        raise ValueError("Figure 3 section code needs the saved central Y–Z plane")
    cx_mm, cy_mm, z_mid_mm = saved["centre_xyz_mm"]
    xmin, xmax, ymin, ymax, zmin, _ = saved["bounds_xyz_mm"]
    cx_px, cy_px = specimen_centre_pixels(Path(run))
    raw_z_mid = 61 + (z_mid_mm - zmin) / SPACING
    local_z_mid = raw_z_mid - 61
    mask_z_local = int(np.floor(local_z_mid + .5))
    fixed_x_pixel = int(np.floor(cx_px + .5))
    display_centre = 499.5
    axial_xlim = (display_centre + (ymin-cy_mm)/SPACING,
                   display_centre + (ymax-cy_mm)/SPACING)
    axial_ylim = (display_centre + (xmin-cx_mm)/SPACING,
                   display_centre + (xmax-cx_mm)/SPACING)
    xy_shift = (cx_px-display_centre, cy_px-display_centre)
    return dict(raw_z_mid=raw_z_mid, mask_z_local=mask_z_local,
                fixed_x_pixel=fixed_x_pixel, axial_xlim=axial_xlim,
                axial_ylim=axial_ylim, xy_shift=xy_shift,
                axial_orientation=orientation, saved_geometry=saved)


def sections(run: Path = RUN):
    frame = section_geometry(run)
    z_float = frame["raw_z_mid"]
    z0 = int(np.floor(z_float)); weight = z_float-z0
    x = frame["fixed_x_pixel"]
    local = frame["mask_z_local"]
    row, col = np.indices((1000, 1000), dtype=np.float32)
    x_source = row + frame["xy_shift"][0]
    y_source = col + frame["xy_shift"][1]
    upper_coordinates = [y_source, x_source]
    long_y_source = np.broadcast_to(
        (np.arange(1000, dtype=np.float32) + frame["xy_shift"][1])[None, :],
        (944, 1000))
    long_z_source = np.broadcast_to(
        np.arange(944, dtype=np.float32)[:, None], (944, 1000))
    long_coordinates = [long_z_source, long_y_source]
    def upper_sample(image, order):
        return ndi.map_coordinates(image, upper_coordinates, order=order,
                                   mode="constant", cval=0, prefilter=False)
    def long_sample(image, order):
        return ndi.map_coordinates(image, long_coordinates, order=order,
                                   mode="constant", cval=0, prefilter=False)
    with h5py.File(run / "inputs.hdf5", "r") as source, \
         h5py.File(run / "stages_central900.hdf5", "r") as stages, \
         h5py.File(run / f"{CASES[2]}.hdf5", "r") as pore:
        d = source["raw_view"]
        upper = upper_sample((1-weight)*np.asarray(d[z0], np.float64) +
                             weight*np.asarray(d[z0+1], np.float64), 1)
        raw_long = long_sample(np.asarray(d[61:1005, :, x], np.float32), 1)
        specimen_upper = upper_sample(stages["specimen"][local], 0)
        specimen_long = long_sample(stages["specimen"][:, :, x], 0)
        phase_upper = upper_sample(stages["python_sigma05_otsu3_phases"][local], 0)
        phase_long = long_sample(stages["python_sigma05_otsu3_phases"][:, :, x], 0)
        mask_upper = [upper_sample(stages[c]["matrix"][local], 0) for c in CASES]
        mask_long = [long_sample(stages[c]["matrix"][:, :, x], 0) for c in CASES]
        labels_upper = upper_sample(pore["components_26"][local], 0)
        labels_long = long_sample(pore["components_26"][:, :, x], 0)
    return locals()


def mask_image(ax, gray, specimen, limits, origin):
    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad((1, 1, 1, 0))
    ax.imshow(np.ma.masked_where(specimen == 0, gray), cmap=cmap,
              vmin=limits[0], vmax=limits[1], origin=origin, interpolation="nearest")
    ax.contour(specimen, levels=[.5], colors="#252525", linewidths=.6)


def region_overlay(ax, labels, phases, specimen, origin, lut=None):
    valid = (labels > 0) & (specimen != 0)
    rgba = np.zeros((*labels.shape, 4), float)
    colour_ids = np.maximum(labels, 1)
    if lut is not None:
        colour_ids = lut[colour_ids]
    rgb = PALETTE[(colour_ids - 1) % len(PALETTE)]
    rgb = np.where((phases == 0)[..., None], .62*rgb, rgb)
    rgba[valid, :3] = rgb[valid]
    rgba[valid, 3] = .97
    ax.imshow(rgba, origin=origin, interpolation="nearest")


def contours(ax, masks, specimen, origin):
    pores = [(matrix == 0) & (specimen != 0) for matrix in masks]
    for pore in pores:
        ax.contour(pore, levels=[.5], colors=["white"], linewidths=1.8)
    artists = [None] * len(pores)
    for index in reversed(range(len(pores))):
        artists[index] = ax.contour(pores[index], levels=[.5],
                                    colors=[CONTOURS[index]], linewidths=.95)
    return artists


def add_boundary_pins(ax, contour_sets):
    """Pin each named workflow to its actual contour within the E inset."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    w, h = x1 - x0, y1 - y0
    specs = (("Unfiltered\nmanual", (.98, .94), (.60, .75), "right"),
             ("Gaussian\nmanual", (.98, .34), (.75, .40), "right"),
             ("Gaussian\nthree-class", (.05, .77), (.30, .25), "left"))
    for contour_set, colour, (name, label, target, align) in zip(contour_sets, CONTOURS, specs):
        segments = [segment for segment in contour_set.allsegs[0] if len(segment) > 2]
        if not segments:
            raise ValueError(f"No contour in E inset for {name}")
        vertices = np.concatenate(segments)
        desired = [x0 + target[0]*w, y0 + target[1]*h]
        point = vertices[np.argmin(np.sum((vertices-desired)**2, axis=1))]
        ax.plot(*point, marker="o", ms=2.7, color=colour,
                markeredgecolor="#222222", markeredgewidth=.35, zorder=12)
        ax.annotate(name, xy=point, xytext=(x0+label[0]*w, y0+label[1]*h),
                    ha=align, va="top" if label[1] > .5 else "bottom",
                    fontsize=7, color="#202020",
                    bbox=dict(facecolor="white", edgecolor=colour,
                              linewidth=.8, pad=1.5, alpha=.97),
                    arrowprops=dict(arrowstyle="-", color=colour, linewidth=1.15),
                    zorder=12)


def add_class_pins(ax, phases, labels, pins):
    """Pin the two internal CT classes; reject a misplaced or exterior pin."""
    if len(pins) != 2 or {p[2] for p in pins} != {0, 1}:
        raise ValueError("Expected one pin for each retained internal class")
    region_ids = []
    for y, x, class_code in pins:
        if phases[y, x] != class_code or labels[y, x] == 0:
            raise ValueError(f"Class pin does not land in retained class {class_code}: {(y, x)}")
        region_ids.append(int(labels[y, x]))
    if region_ids[0] != region_ids[1]:
        raise ValueError("The two class pins must identify one retained region")
    for y, x, class_code in pins:
        label_y = y + (65 if class_code == 0 else -60)
        ax.plot(x, y, marker="o", ms=3.0, color="#222222", zorder=15)
        ax.annotate(f"Class {class_code}", xy=(x, y), xytext=(x+105, label_y),
                    ha="left", va="center", fontsize=7.5,
                    bbox=dict(fc="white", ec="#444444", lw=.6, pad=1.5, alpha=.98),
                    arrowprops=dict(arrowstyle="-", color="#252525", lw=.9), zorder=15)


def scale_bar(ax, length_mm: float, *, display_width_mm: float):
    """Use E's lower-right bar and label layout in every 2D panel."""
    fraction = length_mm / display_width_mm
    x, y = .95-fraction, .06
    ax.plot([x, .95], [y, y], transform=ax.transAxes,
            c="white", lw=4, zorder=25)
    ax.plot([x, .95], [y, y], transform=ax.transAxes,
            c="black", lw=2, zorder=26)
    ax.annotate(f"{length_mm:g} mm", xy=(x, y), xycoords=ax.transAxes,
                xytext=(0, SCALE_LABEL_OFFSET_PT), textcoords="offset points",
                ha="left", va="bottom", fontsize=8,
                bbox=dict(fc="white", ec="#333333", lw=.4, pad=1), zorder=27)


def style_axis(ax, title, frame, *, length_mm=5, axial=False, zoom=False,
               dashed=False):
    ax.set_title(title, loc="left", fontsize=8, pad=3)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(frame); spine.set_linewidth(1.3)
        if dashed:
            spine.set_linestyle("--")
    scale_bar(ax, 1 if zoom else length_mm,
              display_width_mm=129*SPACING if zoom else 28)
    if axial:
        # Circled cross denotes viewing into the cyan axial plane.
        cx, cy = .065, .075
        ax.add_patch(Circle((cx, cy), .026, transform=ax.transAxes,
                            fill=True, fc="white", ec=frame, lw=2.1, zorder=25))
        ax.plot([cx-.012, cx+.012], [cy-.012, cy+.012],
                transform=ax.transAxes, c=frame, lw=2.1, zorder=26)
        ax.plot([cx-.012, cx+.012], [cy+.012, cy-.012],
                transform=ax.transAxes, c=frame, lw=2.1, zorder=26)


def compose(run: Path = RUN, *, create_top=True):
    run = Path(run)
    provenance = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
    if "2048-bin" not in provenance.get("threshold_method", ""):
        raise ValueError(f"Manuscript Figure 4 requires the 2048-bin multi-Otsu run: {run}")
    top = top_panels(run) if create_top else {
        letter: HERE / f"Figure3{letter}_Python_HDF5_DRAFT.png" for letter in "ABC"}
    s = sections(run)
    lut = colour_lut(run)
    specimen_upper, specimen_long = s["specimen_upper"], s["specimen_long"]
    limits = np.percentile(s["upper"][specimen_upper != 0], [1, 99])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42})
    fig = plt.figure(figsize=(6.3, 7.5), facecolor="white")
    grid = fig.add_gridspec(3, 3, left=.045, right=.99, top=.985,
                            bottom=.025, wspace=.035, hspace=.10,
                            height_ratios=[1.25, 1.0, 1.35])
    axs = [[fig.add_subplot(grid[i, j]) for j in range(3)] for i in range(3)]
    fig.text(.014, .52, "Mid-Z axial", rotation=90, ha="center", va="center", fontsize=7.5)
    fig.text(.014, .18, "Central Y–Z section", rotation=90,
             ha="center", va="center", fontsize=7.5)
    for col, letter in enumerate("ABC"):
        axs[0][col].imshow(plt.imread(top[letter])[140:980, 120:780])
        axs[0][col].set_axis_off()
        axs[0][col].set_title(f"{letter}  " + ("Rock matrix" if col == 0 else
                              "Matrix + regions" if col == 1 else "Retained regions"),
                              loc="left", fontsize=8, pad=2)
    mask_image(axs[1][0], s["upper"], specimen_upper, limits, "lower")
    contours(axs[1][0], s["mask_upper"], specimen_upper, "lower")
    style_axis(axs[1][0], "D  Matrix-mask boundaries", "#00a3c7", axial=True)
    y0, y1, x0, x1 = 620, 749, 256, 385
    subsection = np.s_[y0:y1, x0:x1]
    axs[1][0].add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False,
                                ec="#252525", lw=1.7, ls="--", zorder=10))
    detail = axs[1][1]
    mask_image(detail, s["upper"][subsection], specimen_upper[subsection], limits, "lower")
    detail_contours = contours(detail, [m[subsection] for m in s["mask_upper"]],
                             specimen_upper[subsection], "lower")
    detail.set_xlim(0, x1-x0); detail.set_ylim(0, y1-y0)
    add_boundary_pins(detail, detail_contours)
    style_axis(detail, "E  Boundary detail from D", "#252525",
               zoom=True, dashed=True)
    mask_image(axs[1][2], s["upper"], specimen_upper, limits, "lower")
    region_overlay(axs[1][2], s["labels_upper"], s["phase_upper"],
                   specimen_upper, "lower", lut=lut)
    style_axis(axs[1][2], "F  3-class regions", "#00a3c7", axial=True)
    class_pins = [(376, 366, 0), (339, 386, 1)]
    add_class_pins(axs[1][2], s["phase_upper"], s["labels_upper"], class_pins)
    for ax in (axs[1][0], axs[1][2]):
        ax.set_xlim(*s["frame"]["axial_xlim"])
        ax.set_ylim(*s["frame"]["axial_ylim"])
    for col, (title, overlay) in enumerate((("G  Grayscale CT", None),
                                           ("H  Matrix-mask boundaries", "contours"),
                                           ("I  3-class regions", "regions"))):
        ax = axs[2][col]
        mask_image(ax, s["raw_long"], specimen_long, limits, "upper")
        if overlay == "contours":
            contours(ax, s["mask_long"], specimen_long, "upper")
        elif overlay == "regions":
            region_overlay(ax, s["labels_long"], s["phase_long"], specimen_long, "upper", lut=lut)
        style_axis(ax, title, "#cf008f")
        ax.set_xlim(*s["frame"]["axial_xlim"])
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"Figure3_FINAL_20261110_v2.{ext}", dpi=350,
                    facecolor="white")
    plt.close(fig)
    return HERE / "Figure3_FINAL_20261110_v2.png"


if __name__ == "__main__":
    print(compose())
