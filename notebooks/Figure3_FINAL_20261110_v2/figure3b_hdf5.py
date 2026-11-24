"""Python/HDF5 Figure 3B visual mockup; display smoothing never alters data."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pyvista as pv


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = ROOT / "outputs" / "pretest" / "current"
SETTINGS = HERE / "figure3b_camera_geometry.json"
SPACING = 0.040532561751815225
STEP = 2
PALETTE = np.array([
    [0.56, 0.52, 0.81], [0.23, 0.63, 0.43], [0.84, 0.66, 0.22],
    [0.23, 0.65, 0.69], [0.83, 0.39, 0.67], [0.35, 0.45, 0.85],
    [0.66, 0.64, 0.21], [0.30, 0.74, 0.73],
])


COLOUR_MAP = HERE / "region_colour_map_2048bin.csv"
_COLOUR_CACHE: dict = {}


def colour_lut(run: Path = RUN):
    """Region-ID -> palette-ID table that keeps the manuscript region colours.

    Colour only: labels, masks and statistics are never altered. The table
    pairs each 2048-bin region with the colour ID of the 65,536-bin region it
    overlaps most (the earlier manuscript run). It is applied only when this
    run's region voxel counts match the saved table exactly; otherwise the
    component IDs colour the regions directly (None is returned).
    """
    run = Path(run).resolve()
    if run in _COLOUR_CACHE:
        return _COLOUR_CACHE[run]
    lut = None
    if COLOUR_MAP.is_file():
        table = np.loadtxt(COLOUR_MAP, delimiter=",", skiprows=1, dtype=np.int64)
        size = len(table) + 1
        counts = np.zeros(size, np.int64)
        matches = True
        with h5py.File(run / "python_sigma05_otsu3_smoothed.hdf5", "r") as pores:
            labels = pores["components_26"]
            for z in range(0, labels.shape[0], 32):
                found = np.bincount(np.asarray(labels[z:z + 32]).ravel().astype(np.int64),
                                    minlength=size)
                if len(found) > size:
                    matches = False
                    break
                counts += found
        if matches and np.array_equal(counts[1:], table[:, 2]):
            lut = np.concatenate(([0], table[:, 1]))
        else:
            import warnings
            warnings.warn(f"{COLOUR_MAP.name} does not match the region sizes in {run}; "
                          "regions use their own component IDs for colour.")
    _COLOUR_CACHE[run] = lut
    return lut


def sampled_hdf5(run: Path = RUN, step: int = STEP):
    """Read only the display-resolution samples, never an Avizo .am volume."""
    with h5py.File(run / "inputs.hdf5", "r") as source, \
         h5py.File(run / "stages_central900.hdf5", "r") as stages, \
         h5py.File(run / "python_sigma05_otsu3_smoothed.hdf5", "r") as pores:
        raw = source["raw_view"][61:1005:step, ::step, ::step]
        specimen = stages["specimen"][::step, ::step, ::step]
        matrix = stages["python_sigma05_otsu3_smoothed"]["matrix"][::step, ::step, ::step]
        labels = pores["components_26"][::step, ::step, ::step]
    if raw.shape != specimen.shape or labels.shape != specimen.shape or matrix.shape != specimen.shape:
        raise ValueError("The Python-derived HDF5 arrays do not share the expected geometry")
    return raw, matrix & specimen, labels


def specimen_centre_pixels(run: Path = RUN, view_z: int = 550):
    """Recover the native section-box anchor from the deposited-derived mask."""
    with h5py.File(run / "stages_central900.hdf5", "r") as stages:
        section = stages["specimen"][view_z - 61]
    yy, xx = np.where(section != 0)
    return (float((xx.min() + xx.max()) / 2),
            float((yy.min() + yy.max()) / 2))


def image_grid(raw, matrix, labels, *, step=STEP, run: Path = RUN):
    geometry = json.loads(SETTINGS.read_text(encoding="utf-8"))["geometry"]
    cx, cy, _ = geometry["centre_xyz_mm"]
    centre_x_px, centre_y_px = specimen_centre_pixels(run)
    zmin = geometry["bounds_xyz_mm"][4]
    nz, ny, nx = raw.shape
    grid = pv.ImageData(dimensions=(nx, ny, nz),
                        spacing=(SPACING * step,) * 3,
                        origin=(cx - centre_x_px * SPACING,
                                cy - centre_y_px * SPACING, zmin))
    # VTK uses X as its fastest changing axis.
    for name, array in (("ct", raw), ("matrix", matrix), ("label", labels)):
        grid.point_data[name] = np.ascontiguousarray(array).ravel(order="C")
    return grid, geometry


def display_surfaces(grid, *, smooth_iterations=32):
    """Extract and smooth display meshes; original HDF5 arrays are untouched."""
    rock = grid.contour([0.5], scalars="matrix", method="flying_edges")
    rock = rock.smooth_taubin(n_iter=smooth_iterations, pass_band=0.06,
                             boundary_smoothing=False, feature_smoothing=False).compute_normals(
                           cell_normals=False, point_normals=True, auto_orient_normals=True)
    label_grid = grid.copy(deep=False)
    label_grid.set_active_scalars("label")
    pore = label_grid.contour_labels(scalars="label", boundary_style="external",
                                     smoothing=True, smoothing_iterations=16)
    rock = rock.sample(grid)
    return rock, pore


def stable_region_colours(pore, palette, lut=None):
    """Colour label-aware surface faces by the same HDF5 IDs as sections."""
    ids = np.asarray(pore.cell_data["boundary_labels"], dtype=np.int64)
    if ids.ndim == 2:
        ids = ids[:, 0]
    if np.any(ids <= 0):
        raise ValueError("External pore surfaces must have positive component IDs")
    if lut is not None:
        ids = lut[ids]
    return np.rint(palette[(ids - 1) % len(palette)] * 255).astype(np.uint8)


def render(output: str | Path = HERE / "Figure3B_PyVista_HDF5_DRAFT.png",
           run: str | Path = RUN, *, step: int = STEP,
           mode: str = "overlay"):
    if mode not in ("rock", "overlay", "pores"):
        raise ValueError(f"Unknown display mode: {mode}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    raw, matrix, labels = sampled_hdf5(Path(run), step)
    grid, geometry = image_grid(raw, matrix, labels, step=step, run=Path(run))
    rock, pore = display_surfaces(grid)
    camera = json.loads(SETTINGS.read_text(encoding="utf-8"))["camera"]
    plotter = pv.Plotter(off_screen=True, window_size=(900, 1060), lighting="none")
    plotter.set_background("white")
    plotter.add_light(pv.Light(position=(-80, 80, -45), focal_point=geometry["centre_xyz_mm"],
                               color="white", intensity=0.8))
    plotter.add_light(pv.Light(position=(90, -20, 100), focal_point=geometry["centre_xyz_mm"],
                               color="white", intensity=0.5))
    if mode != "pores":
        plotter.add_mesh(rock, scalars="ct", cmap="gray", clim=(13000, 33000),
                         smooth_shading=True, opacity=1.0, ambient=0.46, diffuse=0.48,
                         specular=0.08, specular_power=12, show_scalar_bar=False)
    rgb = stable_region_colours(pore, PALETTE, colour_lut(run))
    pore.cell_data["region_rgb"] = rgb
    if mode != "rock":
        pore_appearance = ({"ambient": 0.52, "diffuse": 0.43,
                            "specular": 0.07, "opacity": 1.0}
                           if mode == "pores" else
                           {"ambient": 0.55, "diffuse": 0.43,
                            "specular": 0.08, "opacity": 0.98})
        plotter.add_mesh(pore, scalars="region_rgb", rgb=True, preference="cell",
                         smooth_shading=True, specular_power=14,
                         **pore_appearance)
    for key, colour in (("axial_frame_xyz", "#00a9c5"),
                        ("longitudinal_frame_xyz", "#cf008f")):
        pts = np.asarray(geometry[key], dtype=float)
        for a, b in zip(pts[:-1], pts[1:]):
            plotter.add_mesh(pv.Line(a, b), color=colour, line_width=7,
                             render_lines_as_tubes=True, lighting=False)
    orientation = geometry["axial_display_orientation"]
    direction = np.asarray(orientation["view_direction_xyz"], float)
    right = np.asarray(orientation["screen_right_xyz"], float)
    up = np.asarray(orientation["screen_up_xyz"], float)
    corner = np.asarray(geometry["centre_xyz_mm"], float) - 13*right - 13*up
    arrow = pv.Arrow(start=corner-2.1*direction, direction=direction,
                     scale=3.3, shaft_radius=.045, tip_radius=.14,
                     tip_length=.28)
    plotter.add_mesh(arrow, color="#00a9c5", lighting=False,
                     smooth_shading=True)
    plotter.camera_position = (camera["camera_position_xyz"],
                               geometry["centre_xyz_mm"], geometry["camera_up_xyz"])
    plotter.camera.view_angle = camera["camera_height_angle_degrees"]
    plotter.camera.zoom(1.15)
    plotter.show(screenshot=str(output), auto_close=True)
    return output


if __name__ == "__main__":
    print(render())
