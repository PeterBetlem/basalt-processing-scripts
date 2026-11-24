"""Reproducible Python/HDF5 pre-test segmentation sensitivity workflow.

The deposited HDF5 is read-only. All outputs are written to a new run folder.
This is a Python implementation, not a claim of bitwise Avizo equivalence.
"""
from __future__ import annotations

import csv
import gc
import json
import shutil
import sys
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_multiotsu

VIEW_START_ZYX = (350, 500, 500)
VIEW_SHAPE_ZYX = (1100, 1000, 1000)
ANALYSIS_Z = (61, 1005)
SIGMA_VOXELS = 0.5
GAUSSIAN_TRUNCATE = 3.0
MANUAL_THRESHOLD = 21000
SMOOTH_KERNEL_RADIUS = 3  # Avizo's saved kernel-size port is a radius.
SMOOTH_KERNEL = (7, 7, 7)
SMALL_COMPONENT_MAX = 8
CIRCLE = {
    "radius_pixels": 305.0,
    "mean_xyz": [447.9956043956044, 480.7362637362637, 510.1175824175824],
    "direction_xyz": [-0.0025790166178820445, -0.013117600924867578, -0.9999106346165442],
}
TOP_PLANE = [0.015762054912595618, 0.020219474650235575, 31.729658739616195]
BASE_PLANE = [-0.017931635632022616, 0.018409374282295055, 1016.2130385989896]
SPACING_MM_XYZ = [0.040532561751815225, 0.040532561751815225, 0.040532562249189125]
CASES = ("stored_manual_smoothed", "python_sigma05_manual_smoothed", "python_sigma05_otsu3_smoothed")


def specimen_slice(z: int, shape_yx=(1000, 1000)) -> np.ndarray:
    """Reproduce the documented original-circle inset and fitted end-face crop."""
    y, x = np.ogrid[:shape_yx[0], :shape_yx[1]]
    mean = np.asarray(CIRCLE["mean_xyz"])
    direction = np.asarray(CIRCLE["direction_xyz"])
    t = (z - mean[2]) / direction[2]
    cx, cy = np.floor((mean + t * direction)[:2])
    radial = (x - cx) ** 2 + (y - cy) ** 2 <= (CIRCLE["radius_pixels"] - 2) ** 2
    top = TOP_PLANE[0] * x + TOP_PLANE[1] * y + TOP_PLANE[2] + 20
    base = BASE_PLANE[0] * x + BASE_PLANE[1] * y + BASE_PLANE[2] - 20
    return radial & (z >= top) & (z <= base)


def smooth_binary(matrix: np.ndarray) -> np.ndarray:
    local_mean = ndi.uniform_filter(matrix.astype(np.float32), size=SMOOTH_KERNEL, mode="constant", cval=0)
    return local_mean >= 0.5


def gaussian_uint16(raw: np.ndarray) -> np.ndarray:
    filtered = ndi.gaussian_filter(raw.astype(np.float32), sigma=SIGMA_VOXELS, truncate=GAUSSIAN_TRUNCATE, mode="reflect")
    return np.rint(filtered).astype(np.uint16)


@contextmanager
def deposited_member(archive: zipfile.ZipFile, suffix: str):
    matches = [name for name in archive.namelist() if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one {suffix!r} member; found {matches}")
    with archive.open(matches[0]) as stream, h5py.File(stream, "r", driver="fileobj") as h5:
        yield h5, matches[0]


def create_dataset(h5: h5py.File, name: str, shape, dtype, *, chunk_z=8):
    return h5.create_dataset(name, shape=shape, dtype=dtype, chunks=(min(chunk_z, shape[0]), 256, 256), compression="lzf")


def copy_inputs(source_zip: Path, out: Path):
    """Copy only the full-view grayscale crop and stored matrix mask to HDF5."""
    with zipfile.ZipFile(source_zip) as archive, h5py.File(out, "w") as target:
        raw = create_dataset(target, "raw_view", VIEW_SHAPE_ZYX, np.uint16)
        stored = create_dataset(target, "stored_matrix", VIEW_SHAPE_ZYX, np.uint8)
        with deposited_member(archive, "with_foam.hdf5") as (source, name):
            d = source["data"]
            if d.shape != (2000, 2000, 2000) or d.dtype != np.uint16:
                raise ValueError(f"Unexpected full grayscale dataset: {d.shape}, {d.dtype}")
            for z in range(0, VIEW_SHAPE_ZYX[0], 8):
                stop = min(z + 8, VIEW_SHAPE_ZYX[0])
                raw[z:stop] = d[z + 350:stop + 350, 500:1500, 500:1500]
            target.attrs["raw_source_member"] = name
        with deposited_member(archive, "with_foam(2).hdf5") as (source, name):
            d = source["threshold_mask"]
            if d.shape != VIEW_SHAPE_ZYX:
                raise ValueError(f"Unexpected stored threshold-mask shape: {d.shape}")
            for z in range(0, VIEW_SHAPE_ZYX[0], 8):
                stop = min(z + 8, VIEW_SHAPE_ZYX[0])
                stored[z:stop] = d[z:stop]
            target.attrs["stored_mask_source_member"] = name
        target.attrs["source_zip"] = str(source_zip)
        target.attrs["crop_start_zyx"] = VIEW_START_ZYX


def create_gaussian(inputs: Path, output: Path):
    with h5py.File(inputs, "r") as source, h5py.File(output, "w") as target:
        raw = source["raw_view"]
        dst = create_dataset(target, "gaussian_sigma05", raw.shape, np.uint16)
        hist = np.zeros(65536, dtype=np.int64)
        halo = 2  # ceil(3 * sigma 0.5)
        for z in range(0, len(raw), 8):
            stop = min(z + 8, len(raw))
            lo, hi = max(0, z - halo), min(len(raw), stop + halo)
            block = gaussian_uint16(raw[lo:hi])
            core = block[z - lo:stop - lo]
            dst[z:stop] = core
            # The historical 900-plane pore ROI excludes the hardware-rich end
            # sections. Select Otsu thresholds from that fixed population.
            centre_lo, centre_hi = max(z, 100), min(stop, 1000)
            if centre_lo < centre_hi:
                hist += np.bincount(core[centre_lo-z:centre_hi-z].ravel(), minlength=65536)
        target.create_dataset("histogram", data=hist)
        target.attrs["sigma_zyx_voxels"] = [SIGMA_VOXELS] * 3
        target.attrs["truncate"] = GAUSSIAN_TRUNCATE
        target.attrs["rounding"] = "numpy.rint to uint16"
        target.attrs["otsu_histogram_view_z_half_open"] = (100, 1000)
    return tuple(int(t) for t in threshold_multiotsu(hist=(hist, np.arange(65536)), classes=3))


def create_specimen_and_cases(inputs: Path, gaussian: Path, output: Path, thresholds):
    """Save common specimen mask, phase IDs and unsmoothed/smoothed matrix masks."""
    with h5py.File(inputs, "r") as source, h5py.File(gaussian, "r") as gauss, h5py.File(output, "w") as target:
        shape = (ANALYSIS_Z[1] - ANALYSIS_Z[0], 1000, 1000)
        specimen = create_dataset(target, "specimen", shape, np.uint8)
        phases = create_dataset(target, "python_sigma05_otsu3_phases", shape, np.uint8)
        for case in CASES:
            group = target.create_group(case)
            create_dataset(group, "matrix_before_smoothing", shape, np.uint8)
            create_dataset(group, "matrix", shape, np.uint8)
        # Three-voxel Z halo gives the same 7x7x7 result at slab boundaries.
        for local in range(0, shape[0], 8):
            stop = min(local + 8, shape[0])
            z0, z1 = ANALYSIS_Z[0] + local, ANALYSIS_Z[0] + stop
            lo, hi = max(0, z0 - SMOOTH_KERNEL_RADIUS), min(VIEW_SHAPE_ZYX[0], z1 + SMOOTH_KERNEL_RADIUS)
            stored_block = source["stored_matrix"][z0:z1]
            raw_gauss = gauss["gaussian_sigma05"][lo:hi]
            phase_block = np.digitize(raw_gauss, thresholds).astype(np.uint8)
            manual = raw_gauss >= MANUAL_THRESHOLD
            auto = phase_block == 2
            for case, before, after in (
                (CASES[0], stored_block != 0, stored_block != 0),
                (CASES[1], manual[z0-lo:z1-lo], smooth_binary(manual)[z0-lo:z1-lo]),
                (CASES[2], auto[z0-lo:z1-lo], smooth_binary(auto)[z0-lo:z1-lo]),
            ):
                target[case]["matrix_before_smoothing"][local:stop] = before
                target[case]["matrix"][local:stop] = after
            phases[local:stop] = phase_block[z0-lo:z1-lo]
            for index, z in enumerate(range(z0, z1)):
                specimen[local + index] = specimen_slice(z)
        target.attrs["thresholds_otsu3"] = thresholds
        target.attrs["analysis_z_half_open_view"] = ANALYSIS_Z
        target.attrs["side_inset_pixels"] = 2
        target.attrs["end_inset_slices"] = 20
        target.attrs["manual_threshold"] = MANUAL_THRESHOLD
        target.attrs["smoothing"] = "Avizo kernel-size port 3 = radius 3 = 7x7x7 binary mean >= 0.5; constant zero boundary"
        target.attrs["spacing_mm_xyz"] = SPACING_MM_XYZ


def create_full_matrix_cases(inputs: Path, gaussian: Path, output: Path, thresholds):
    """Construct whole-view matrix masks so size cleanup precedes cropping."""
    with h5py.File(inputs, "r") as source, h5py.File(gaussian, "r") as filtered, h5py.File(output, "w") as target:
        for case in CASES:
            create_dataset(target, case, VIEW_SHAPE_ZYX, np.uint8)
        for z in range(0, VIEW_SHAPE_ZYX[0], 8):
            stop = min(z + 8, VIEW_SHAPE_ZYX[0])
            lo, hi = max(0, z - SMOOTH_KERNEL_RADIUS), min(VIEW_SHAPE_ZYX[0], stop + SMOOTH_KERNEL_RADIUS)
            gaussian_block = filtered["gaussian_sigma05"][lo:hi]
            manual = gaussian_block >= MANUAL_THRESHOLD
            auto = gaussian_block >= thresholds[1]
            target[CASES[0]][z:stop] = source["stored_matrix"][z:stop]
            target[CASES[1]][z:stop] = smooth_binary(manual)[z-lo:stop-lo]
            target[CASES[2]][z:stop] = smooth_binary(auto)[z-lo:stop-lo]
        target.attrs["analysis"] = "Full 1100-plane view, before specimen crop"
        target.attrs["thresholds_otsu3"] = thresholds
        target.attrs["size_cleanup_order"] = "26-neighbour <=8 on full view, then fixed specimen crop and 26-neighbour relabel"


def measure_case_precrop(stages: Path, full_matrix: Path, case: str, output: Path):
    """Match the retained cleanup order: full-source size filter, crop, relabel."""
    with h5py.File(stages, "r") as stage, h5py.File(full_matrix, "r") as full:
        specimen = stage["specimen"]
        shape = specimen.shape
        full_shape = full[case].shape
        raw_binary_path = output / f"{case}_full_binary_work.raw"
        full_labels_path = output / f"{case}_full_labels_work.raw"
        crop_binary_path = output / f"{case}_cropped_binary_work.raw"
        crop_labels_path = output / f"{case}_cropped_labels_work.raw"
        raw_binary = np.memmap(raw_binary_path, dtype=np.uint8, mode="w+", shape=full_shape)
        for z in range(0, full_shape[0], 8):
            stop = min(z + 8, full_shape[0])
            raw_binary[z:stop] = full[case][z:stop] == 0
        raw_binary.flush()
        full_labels = np.memmap(full_labels_path, dtype=np.uint32, mode="w+", shape=full_shape)
        n_full = int(ndi.label(raw_binary, structure=np.ones((3, 3, 3), np.uint8), output=full_labels))
        full_counts = np.zeros(n_full + 1, dtype=np.int64)
        for z in range(0, full_shape[0], 8):
            stop = min(z + 8, full_shape[0])
            full_counts += np.bincount(full_labels[z:stop].ravel(), minlength=n_full + 1)
        full_counts[0] = 0
        keep = full_counts > SMALL_COMPONENT_MAX
        keep[0] = False
        crop_binary = np.memmap(crop_binary_path, dtype=np.uint8, mode="w+", shape=shape)
        z0 = ANALYSIS_Z[0]
        for local in range(0, shape[0], 8):
            stop = min(local + 8, shape[0])
            crop_binary[local:stop] = keep[full_labels[z0+local:z0+stop]] & (specimen[local:stop] != 0)
        crop_binary.flush()
        del raw_binary, full_labels
        gc.collect()
        raw_binary_path.unlink()
        full_labels_path.unlink()
        crop_labels = np.memmap(crop_labels_path, dtype=np.uint32, mode="w+", shape=shape)
        n = int(ndi.label(crop_binary, structure=np.ones((3, 3, 3), np.uint8), output=crop_labels))
        counts = np.zeros(n + 1, dtype=np.int64)
        for z in range(0, shape[0], 8):
            stop = min(z + 8, shape[0])
            counts += np.bincount(crop_labels[z:stop].ravel(), minlength=n + 1)
        counts[0] = 0
        denominator = int(sum(np.count_nonzero(specimen[z:min(z+8, shape[0])]) for z in range(0, shape[0], 8)))
        pore_count = int(counts.sum())
        with h5py.File(output / f"{case}.hdf5", "w") as target:
            pore_out = create_dataset(target, "pore_mask", shape, np.uint8)
            label_out = create_dataset(target, "components_26", shape, np.uint32)
            for z in range(0, shape[0], 8):
                stop = min(z + 8, shape[0])
                pore_out[z:stop] = crop_binary[z:stop]
                label_out[z:stop] = crop_labels[z:stop]
            target.attrs["case"] = case
            target.attrs["connectivity"] = 26
            target.attrs["removed_component_size_max_voxels"] = SMALL_COMPONENT_MAX
            target.attrs["size_cleanup_before_crop"] = True
            target.attrs["specimen_voxels"] = denominator
            target.attrs["pore_voxels"] = pore_count
        voxel_volume = float(np.prod(SPACING_MM_XYZ))
        sizes = counts[1:]
        equivalents = 2 * np.cbrt(3 * sizes * voxel_volume / (4 * np.pi))
        with (output / f"{case}_components.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["component_voxels", "equivalent_sphere_diameter_mm"])
            writer.writerows(zip(sizes.tolist(), equivalents.tolist()))
        result = {
            "case": case, "specimen_voxels": denominator, "non_matrix_voxels": pore_count,
            "non_matrix_fraction": pore_count / denominator, "component_count_26": n,
            "largest_component_voxels": int(sizes.max(initial=0)),
            "largest_component_fraction": float(sizes.max(initial=0) / pore_count) if pore_count else 0.0,
            "component_equivalent_diameter_p50_mm": float(np.median(equivalents)) if n else 0.0,
        }
        del crop_binary, crop_labels
        gc.collect()
        crop_binary_path.unlink()
        crop_labels_path.unlink()
        return result


def read_completed_case(out: Path, case: str):
    """Recover a completed case for a resumed run without recomputing it."""
    case_h5 = out / f"{case}.hdf5"
    components = out / f"{case}_components.csv"
    if not case_h5.is_file() or not components.is_file():
        raise FileNotFoundError(f"Incomplete case {case}; review its files before resuming")
    with h5py.File(case_h5, "r") as h5:
        denominator = int(h5.attrs["specimen_voxels"])
        pore_count = int(h5.attrs["pore_voxels"])
    sizes = []
    diameters = []
    with components.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            sizes.append(int(row["component_voxels"]))
            diameters.append(float(row["equivalent_sphere_diameter_mm"]))
    return {
        "case": case, "specimen_voxels": denominator, "non_matrix_voxels": pore_count,
        "non_matrix_fraction": pore_count / denominator,
        "component_count_26": len(sizes),
        "largest_component_voxels": max(sizes, default=0),
        "largest_component_fraction": max(sizes, default=0) / pore_count if pore_count else 0.0,
        "component_equivalent_diameter_p50_mm": float(np.median(diameters)) if diameters else 0.0,
    }


def run(source_zip: str | Path | None = None, output_root: str | Path | None = None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from package_paths import pretest_zip
    source_zip = Path(source_zip) if source_zip else pretest_zip()
    if not source_zip.is_file():
        raise FileNotFoundError(source_zip)
    output_root = Path(output_root or Path(__file__).parent / "runs")
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = output_root / f"python_hdf5_{stamp}"
    out.mkdir(exist_ok=False)
    metadata = {"source_zip": str(source_zip), "source_size_bytes": source_zip.stat().st_size,
                "implementation": "Python notebook-native HDF5; not bitwise Avizo-equivalent",
                "analysis_view_z_half_open": ANALYSIS_Z, "cases": CASES}
    (out / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    inputs, gauss, stages = (out / name for name in ("inputs.hdf5", "gaussian.hdf5", "stages_central900.hdf5"))
    print("Copying deposited HDF5 inputs", flush=True)
    copy_inputs(source_zip, inputs)
    print("Computing Python Gaussian and three-class Otsu cutoffs", flush=True)
    thresholds = create_gaussian(inputs, gauss)
    print("Otsu cutoffs:", thresholds, flush=True)
    create_specimen_and_cases(inputs, gauss, stages, thresholds)
    return finish_precrop(out, thresholds)


def run_binned_otsu_control_from_existing(source_run: str | Path, output_root: str | Path | None = None):
    """Test a full-view 2048-bin Otsu rule inferred from Avizo's cutoffs."""
    source_run = Path(source_run)
    output_root = Path(output_root or source_run.parent)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = output_root / f"python_hdf5_binned2048_radius3_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    for name in ("inputs.hdf5", "gaussian.hdf5"):
        shutil.copyfile(source_run / name, out / name)
    full_histogram = np.zeros(65536, dtype=np.int64)
    with h5py.File(out / "gaussian.hdf5", "r") as h5:
        data = h5["gaussian_sigma05"]
        for z in range(0, len(data), 8):
            full_histogram += np.bincount(data[z:min(z+8, len(data))].ravel(), minlength=65536)
    bin_counts = full_histogram.reshape(2048, 32).sum(axis=1)
    selected_bins = tuple(int(v) for v in threshold_multiotsu(hist=(bin_counts, np.arange(2048)), classes=3))
    thresholds = tuple((index + 1) * 32 + 1 for index in selected_bins)
    metadata = json.loads((source_run / "provenance.json").read_text(encoding="utf-8"))
    metadata.update(reanalysis_of=str(source_run), otsu_cutoffs=list(thresholds),
        threshold_method="Exploratory full-view 2048-bin Otsu on uint16 range; selected-bin upper boundary + 1",
        selected_histogram_bins=list(selected_bins),
        threshold_method_status="inferred Avizo-matching control, not verified Avizo internal implementation",
        size_cleanup_order="full 1100-plane source, then fixed crop and 26-neighbour relabel",
        binary_smoothing_kernel="Avizo port 3 interpreted as radius 3, 7x7x7 local mean >=0.5")
    (out / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    create_specimen_and_cases(out / "inputs.hdf5", out / "gaussian.hdf5", out / "stages_central900.hdf5", thresholds)
    return finish_precrop(out, thresholds)


def finish_precrop(out: str | Path, thresholds):
    out = Path(out)
    inputs, gauss, stages = (out / name for name in ("inputs.hdf5", "gaussian.hdf5", "stages_central900.hdf5"))
    with h5py.File(stages, "r") as stage_file:
        if tuple(stage_file.attrs["thresholds_otsu3"]) != tuple(thresholds):
            raise ValueError("Otsu thresholds do not match saved stages")
    full_matrix = out / "full_matrix_masks.hdf5"
    if not full_matrix.is_file():
        print("Building full-view matrix masks for pre-crop cleanup", flush=True)
        create_full_matrix_cases(inputs, gauss, full_matrix, thresholds)
    rows = []
    for case in CASES:
        print("Full-source size cleanup and cropped relabel:", case, flush=True)
        rows.append(read_completed_case(out, case) if (out / f"{case}.hdf5").is_file()
                    else measure_case_precrop(stages, full_matrix, case, out))
    if len({row["specimen_voxels"] for row in rows}) != 1:
        raise AssertionError("Common specimen denominator changed across cases")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    metadata = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    metadata["otsu_cutoffs"] = list(thresholds)
    metadata["otsu_histogram_view_z_half_open"] = [100, 1000]
    metadata["size_cleanup_order"] = "full 1100-plane source, then fixed crop and 26-neighbour relabel"
    metadata["summary"] = rows
    (out / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Complete:", out, flush=True)
    return out
