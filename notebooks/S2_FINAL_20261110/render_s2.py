"""Rebuild the grayscale-only S2 Gaussian comparison at 160 mm."""
from pathlib import Path
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get('BASALT_OUTPUT_ROOT', str(HERE.parent / 'outputs'))) / 'pretest' / 's2_roi'
SPACING = 0.04053256175181522
CROPS = {'R2': (0, 140, 0, 140), 'R3': (20, 160, 0, 140), 'R4': (0, 150, 10, 160)}
FEATURES = ['Small pores', 'Narrow throats', 'Rim and infill']
FILTER_LABELS = ('Unfiltered', 'σ=0.5 voxel; 5³ window', 'σ=1 voxel; 7³ window')
SCALE_LABEL_OFFSET_PT=6

def render():
    arrays = np.load(SOURCE / 'ROI_slabs_and_masks.npz')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'pdf.fonttype': 42, 'axes.linewidth': .8})
    fig, axes = plt.subplots(3, 3, figsize=(6.30, 6.55))
    fig.subplots_adjust(left=.035, right=.985, top=.965, bottom=.03,
                        hspace=.21, wspace=.08)
    for row, roi in enumerate(('R2', 'R3', 'R4')):
        y0,y1,x0,x1 = CROPS[roi]
        view = np.s_[y0:y1,x0:x1]
        raw = arrays[f'{roi}_sigma0_gray'][4]
        lo,hi = np.percentile(raw,[1,99])
        support = arrays[f'{roi}_support'][4][view].astype(bool)
        for col,sigma in enumerate((0,.5,1)):
            ax=axes[row,col]
            gray=arrays[f'{roi}_sigma{sigma:g}_gray'][4][view]
            ax.imshow(np.ma.masked_where(~support,gray),cmap='gray',vmin=lo,vmax=hi,
                      origin='lower',interpolation='nearest')
            label = f'{FEATURES[row]} · {FILTER_LABELS[col]}' if col == 0 else FILTER_LABELS[col]
            ax.set_title(f'{chr(65+row)}{col+1}  {label}',
                         loc='left',fontsize=8.5,pad=3)
            ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color('#333333');spine.set_linewidth(.9)
            ax.plot([7,7+1/SPACING],[7,7],color='white',lw=3.4,zorder=5)
            ax.plot([7,7+1/SPACING],[7,7],color='black',lw=1.8,zorder=6)
            ax.annotate('1 mm',xy=(7,7),xycoords='data',
                        xytext=(0,SCALE_LABEL_OFFSET_PT),textcoords='offset points',
                        ha='left',va='bottom',fontsize=8,color='black',zorder=7,
                        bbox=dict(facecolor='white',edgecolor='#333333',linewidth=.5,pad=1))
    for ext in ('pdf','png'):
        fig.savefig(HERE/f'S2_FINAL_20261110.{ext}',dpi=600,
                    bbox_inches='tight',facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    render()
