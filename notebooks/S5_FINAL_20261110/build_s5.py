"""Build the S5 draft using the centre of each stored specimen-mask section."""
from pathlib import Path
import os
import sys
import zipfile

HERE = Path(__file__).resolve().parent
os.environ['NUMBA_CACHE_DIR'] = str(HERE / 'numba_cache')
(HERE / 'numba_cache').mkdir(exist_ok=True)

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy import ndimage as ndi

sys.path.insert(0, str(HERE.parent))
from package_paths import pretest_zip  # noqa: E402

SOURCE_ZIP = pretest_zip()
PLANES = (250, 550, 850)
FULL_Z_OFFSET = 350
SCALE_LABEL_OFFSET_PT = 6


def build():
    with zipfile.ZipFile(SOURCE_ZIP) as archive:
        names = archive.namelist()
        full_member = next(name for name in names if name.endswith('with_foam.hdf5'))
        cropped_member = next(name for name in names if name.endswith('with_foam(2).hdf5'))
        with archive.open(full_member) as stream, h5py.File(stream, 'r', driver='fileobj') as h5:
            data = h5['data']
            dx = float(data.attrs['voxel_size_xyz'][0])
            # The 1000 x 1000 x 1100 view starts at full-volume X/Y=500, Z=350.
            images = np.stack([data[z+FULL_Z_OFFSET, 500:1500, 500:1500] for z in PLANES])
        with archive.open(cropped_member) as stream, h5py.File(stream, 'r', driver='fileobj') as h5:
            masks = np.stack([h5['threshold_mask'][z] != 0 for z in PLANES])
            supports = np.stack([h5['cylinder_mask'][z] != 0 for z in PLANES])
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.subplots_adjust(hspace=.35, bottom=.10, wspace=.30)
    yy, xx = np.indices(images[0].shape)
    # Use one display scale across the three complete reconstruction windows.
    # This retains the CT intensity step across the specimen, membrane, and sleeve.
    lo, hi = np.percentile(images[:, 130:830, 100:800], [1, 99])
    data, surroundings_data, centres = [], [], []
    first_image = None

    for col, (z, img, mask, support) in enumerate(zip(PLANES, images, masks, supports)):
        full_z = z + FULL_Z_OFFSET
        sy, sx = np.nonzero(support)
        cx, cy = float(sx.mean()), float(sy.mean())
        centres.append({'raw_z': full_z, 'view_z': z,
                        'sample_centre_x_px': cx, 'sample_centre_y_px': cy,
                        'support_pixels': len(sx), 'method': 'centroid of deposited cylinder_mask HDF5 section'})
        radius = np.hypot(xx-cx, yy-cy)

        ax = axes[0, col]
        displayed = ax.imshow(img, cmap='gray', origin='lower', vmin=lo, vmax=hi)
        if col == 0:
            first_image = displayed
        ax.plot(cx, cy, '+', c='#ff8c00', ms=8)
        ax.set_xlim(100, 800)
        ax.set_ylim(130, 830)
        ax.set_title(f'{chr(65+col)}  Reconstructed CT section, raw Z{full_z}', loc='left', fontsize=10)
        ax.plot([150, 150+5/dx], [170, 170], c='white', lw=4, zorder=10)
        ax.plot([150, 150+5/dx], [170, 170], c='black', lw=2, zorder=11)
        ax.annotate('5 mm', xy=(150, 170), xycoords='data',
                    xytext=(0, SCALE_LABEL_OFFSET_PT), textcoords='offset points',
                    ha='left', va='bottom', fontsize=8, color='black', zorder=12,
                    bbox=dict(fc='white', ec='#333333', lw=.4, pad=1))
        ax.set_xticks([])
        ax.set_yticks([])

        fixed = ndi.binary_erosion(mask & support, iterations=3)
        rows = []
        for r in range(10, 305, 5):
            select = fixed & (radius >= r) & (radius < r+5)
            values = img[select]
            if len(values) < 20:
                continue
            q = np.percentile(values, [25, 50, 75])
            rows.append((dx*(r+2.5), *q))
            data.append({'raw_z': full_z, 'view_z': z,
                         'radius_mm': dx*(r+2.5), 'q25': q[0],
                         'median': q[1], 'q75': q[2], 'matrix_pixels': len(values)})
        a = np.asarray(rows)
        surrounding_rows = []
        for r in range(305, 356, 5):
            # The saved circle mask defines the material boundary. Keep the
            # surrounding reconstruction separate from the matrix-only series.
            select = ~support & (radius >= r) & (radius < r+5)
            values = img[select]
            q = np.percentile(values, [25, 50, 75])
            surrounding_rows.append((dx*(r+2.5), *q))
            surroundings_data.append({'raw_z': full_z, 'view_z': z,
                                      'radius_mm': dx*(r+2.5),
                                      'q25': q[0], 'median': q[1], 'q75': q[2],
                                      'pixels': len(values)})
        b = np.asarray(surrounding_rows)
        ax = axes[1, col]
        ax.set_box_aspect(1)
        ax.plot(a[:, 0], a[:, 2], c='#0072b2')
        ax.fill_between(a[:, 0], a[:, 1], a[:, 3], color='#0072b2', alpha=.15)
        ax.plot(b[:, 0], b[:, 2], c='#b35c00')
        ax.fill_between(b[:, 0], b[:, 1], b[:, 3], color='#f2a84a', alpha=.34)
        ax.axvline(305*dx, color='#777777', linestyle=':', lw=1)
        ax.set_ylim(8000, 31000)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value/1000:g}'))
        ax.set_title(f'{chr(68+col)}  Radial CT profile, raw Z{full_z}', loc='left', fontsize=10)
        ax.set_xlabel('Radius from sample centre (mm)')
        ax.set_ylabel('Reconstructed intensity (k CT units)')
        ax.grid(alpha=.2)
        if col == 0:
            blue_x, orange_x = 8.0, 13.45
            blue_y = float(np.interp(blue_x, a[:, 0], a[:, 2]))
            orange_y = float(np.interp(orange_x, b[:, 0], b[:, 2]))
            ax.annotate('Sample matrix\nmedian; shade: IQR', xy=(blue_x, blue_y),
                        xytext=(3.5, 23500), color='#005b91', fontsize=8,
                        arrowprops={'arrowstyle': '-', 'color': '#005b91', 'lw': 1.3},
                        bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .85})
            ax.plot(blue_x, blue_y, 'o', color='#005b91', ms=3)
            ax.annotate('Outside sample\nmedian; shade: IQR', xy=(orange_x, orange_y),
                        xytext=(5.5, 14800), color='#9a4d00', fontsize=8,
                        arrowprops={'arrowstyle': '-', 'color': '#9a4d00', 'lw': 1.3},
                        bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .85})
            ax.plot(orange_x, orange_y, 'o', color='#9a4d00', ms=3)

    # Put the common CT gray-value scale in the margin occupied by D's y-axis.
    # An explicit colorbar axes leaves all six square panel boxes unchanged.
    top_left = axes[0, 0].get_position()
    scale_ax = fig.add_axes([top_left.x0-.065, top_left.y0, .012, top_left.height])
    scale = fig.colorbar(first_image, cax=scale_ax, ticks=np.arange(10000, 30001, 5000))
    scale.ax.yaxis.set_ticks_position('left')
    scale.ax.yaxis.set_label_position('left')
    scale.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value/1000:g}'))
    scale.set_label('CT intensity (k CT units)', fontsize=9, labelpad=6)
    scale.ax.tick_params(labelsize=8, length=2)
    for ext in ('png', 'pdf'):
        fig.savefig(HERE / f'Draft_S5_sample_centred.{ext}', dpi=220,
                    bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(pd.DataFrame(centres).to_string(index=False))
    print('Wrote the Figure 2 draft.')


if __name__ == '__main__':
    build()
