"""Render an S1 candidate from deposited-derived HDF5, without Avizo files or NPZ caches."""
from __future__ import annotations

import json
import os
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgb
import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / 'outputs' / 'pretest'
RECORDED_RUN = RUNS / 'current'


def resolve_run() -> Path:
    override = os.environ.get('BASALT_PRETEST_RUN')
    if override:
        return Path(override)
    if (RECORDED_RUN / 'inputs.hdf5').exists():
        return RECORDED_RUN
    complete = [p for p in RUNS.glob('python_hdf5_binned2048_*')
                if (p / 'inputs.hdf5').exists() and (p / 'stages_central900.hdf5').exists()]
    if not complete:
        raise FileNotFoundError('No completed 2048-bin Python/HDF5 run found; create it from the upstream pre-test run')
    return max(complete, key=lambda p: p.stat().st_mtime)


RUN = resolve_run()
PALETTE = ['#999933', '#AA4499', '#44AA99', '#332288', '#88CCEE',
           '#117733', '#DDCC77', '#CC6677', '#882255']
SPACING_MM = 0.04053256175181522
ROI = np.s_[400:550, 480:650]
Z_VIEW = 550
Z_LOCAL = Z_VIEW - 61
HALO = 8  # A <=8-voxel 26-connected component cannot reach beyond this halo.


def remove_small_components(pores: np.ndarray, maximum_size: int = 8) -> np.ndarray:
    """Retain 26-connected pore components larger than maximum_size."""
    labels, _ = ndi.label(pores, structure=np.ones((3, 3, 3), dtype=np.uint8))
    counts = np.bincount(labels.ravel())
    keep = counts > maximum_size
    keep[0] = False
    return keep[labels]


def load_panels(run: Path = RUN) -> dict[str, np.ndarray]:
    """Read only the CT section, retained masks and a halo around the displayed ROI."""
    provenance = json.loads((run / 'provenance.json').read_text(encoding='utf-8'))
    if '2048-bin' not in provenance.get('threshold_method', ''):
        raise ValueError(f'S1 requires the 2048-bin multi-Otsu run: {run}')
    y, x = ROI
    ys = slice(y.start - HALO, y.stop + HALO)
    xs = slice(x.start - HALO, x.stop + HALO)
    with h5py.File(run / 'inputs.hdf5') as inp, \
         h5py.File(run / 'gaussian.hdf5') as gaussian, \
         h5py.File(run / 'stages_central900.hdf5') as stages, \
         h5py.File(run / 'stored_manual_smoothed.hdf5') as stored, \
         h5py.File(run / 'python_sigma05_manual_smoothed.hdf5') as manual, \
         h5py.File(run / 'python_sigma05_otsu3_smoothed.hdf5') as automatic:
        raw = inp['raw_view'][Z_VIEW, y, x]
        filtered = gaussian['gaussian_sigma05'][Z_VIEW, y, x]
        phases = stages['python_sigma05_otsu3_phases'][Z_LOCAL, y, x]
        phase_halo = stages['python_sigma05_otsu3_phases'][
            Z_LOCAL-HALO:Z_LOCAL+HALO+1, ys, xs]
        kept_halo = remove_small_components(phase_halo < 2)
        cleaned_pores = kept_halo[HALO, HALO:-HALO, HALO:-HALO]
        cleaned_labels, _ = ndi.label(kept_halo, structure=np.ones((3, 3, 3), np.uint8))
        cleaned_labels = cleaned_labels[HALO, HALO:-HALO, HALO:-HALO]
        return {
            'raw': raw, 'gaussian': filtered,
            'stored_before': raw >= 21000,
            'stored_after': stages['stored_manual_smoothed']['matrix'][Z_LOCAL, y, x].astype(bool),
            'manual_before': stages['python_sigma05_manual_smoothed']['matrix_before_smoothing'][Z_LOCAL, y, x].astype(bool),
            'manual_after': stages['python_sigma05_manual_smoothed']['matrix'][Z_LOCAL, y, x].astype(bool),
            'classes': phases,
            'auto_after': stages['python_sigma05_otsu3_smoothed']['matrix'][Z_LOCAL, y, x].astype(bool),
            'auto_size_mask': ~cleaned_pores,
            'original': stored['components_26'][Z_LOCAL, y, x],
            'manual': manual['components_26'][Z_LOCAL, y, x],
            'auto_on': automatic['components_26'][Z_LOCAL, y, x],
            'auto_size_labels': cleaned_labels,
        }


def component_colours(fields: dict[str, np.ndarray]) -> dict[str, dict[int, str]]:
    """Match visible components by overlap so the same pore keeps its colour."""
    keys = ('original', 'manual', 'auto_on', 'auto_size_labels')
    reference = fields['auto_size_labels']
    visible, counts = np.unique(reference[reference > 0], return_counts=True)
    ordered = visible[np.argsort(-counts)]
    reference_colours = {int(ident): PALETTE[i % len(PALETTE)] for i, ident in enumerate(ordered)}
    result: dict[str, dict[int, str]] = {}
    for key in keys:
        result[key] = {}
        for ident in np.unique(fields[key]):
            if ident == 0:
                continue
            matching, overlaps = np.unique(reference[fields[key] == ident], return_counts=True)
            valid = matching > 0
            if valid.any():
                best = int(matching[valid][np.argmax(overlaps[valid])])
                result[key][int(ident)] = reference_colours[best]
            else:
                result[key][int(ident)] = PALETTE[(int(ident) * 7 + 3) % len(PALETTE)]
    return result


def render(run: Path = RUN, output: Path = HERE / 'S1_Python_HDF5_CANDIDATE_20261110') -> Path:
    fields = load_panels(Path(run))
    colours = component_colours(fields)
    rows = [('raw', 'stored_before', 'stored_after', 'original'),
            ('gaussian', 'manual_before', 'manual_after', 'manual'),
            ('gaussian', 'classes', 'auto_after', 'auto_on'),
            ('gaussian', 'classes', 'auto_size_mask', 'auto_size_labels')]
    stages = [('Unfiltered CT', 'Manual threshold', 'Binary smoothing', 'Connected regions'),
              ('Gaussian σ0.5', 'Manual threshold', 'Binary smoothing', 'Connected regions'),
              ('Gaussian σ0.5', '3-class segment', 'Binary smoothing', 'Connected regions'),
              ('Gaussian σ0.5', '3-class segment', '3D speckle removal', 'Connected regions')]
    limits = np.percentile(fields['raw'], [1, 99])
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(4, 4, figsize=(6.30, 6.25))
    fig.subplots_adjust(left=.025, right=.99, top=.97, bottom=.025, hspace=.25, wspace=.08)
    for row, keys in enumerate(rows):
        gray = fields[keys[0]]
        for col, key in enumerate(keys):
            ax = axes[row, col]
            if col in (0, 3):
                ax.imshow(gray, cmap='gray', vmin=limits[0], vmax=limits[1], origin='lower')
            if col in (1, 2):
                if key == 'classes':
                    ax.imshow(fields[key], cmap=ListedColormap(['#007F86', '#40E0D0', '#EAEAEA']),
                              vmin=0, vmax=2, origin='lower')
                else:
                    ax.imshow(fields[key], cmap=ListedColormap(['#222222', '#F1F1F1']),
                              vmin=0, vmax=1, origin='lower')
            if col == 3:
                rgba = np.zeros((*gray.shape, 4), dtype=float)
                for ident, colour in colours[key].items():
                    rgba[fields[key] == ident] = (*to_rgb(colour), .96)
                ax.imshow(rgba, origin='lower', interpolation='nearest')
            ax.set_title(f'{chr(65+row)}{col+1} {stages[row][col]}', loc='left', fontsize=8, pad=3)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color('#333333'); spine.set_linewidth=.9
            length = 1 / SPACING_MM
            ax.plot([7, 7+length], [8, 8], c='white', lw=3.4, zorder=5)
            ax.plot([7, 7+length], [8, 8], c='black', lw=1.8, zorder=6)
            ax.annotate('1 mm', xy=(7, 8), xycoords='data', xytext=(0, 6),
                        textcoords='offset points', ha='left', va='bottom', fontsize=8,
                        zorder=7, bbox=dict(facecolor='white', edgecolor='#333333', lw=.5, pad=1))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(output.with_suffix('.' + ext), dpi=600, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return output.with_suffix('.png')


if __name__ == '__main__':
    print(render())
