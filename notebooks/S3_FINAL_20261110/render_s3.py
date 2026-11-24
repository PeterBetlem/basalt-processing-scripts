"""Rebuild S3 and its validation statistics from the notebook 04 HDF5 cohort."""
from pathlib import Path
import csv
import json
import h5py
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import canny

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'python_render_draft_20261109'))
from cohort_handoff import fluid_settings_path, resolve_cohort_run, s3_config_from_run

HERE=Path(__file__).resolve().parent
SCANS=[('20230209-111213','09 Feb'),('20230211-131521','11 Feb'),
       ('20230213-165354','13 Feb')]
CROPS={'axial':(510,710,160,360),'coronal':(340,740,300,700)}
EDGE_COLOR='#E69F00'
SCALE_LABEL_OFFSET_PT=6

def export_statistics(run):
    """Export notebook 04's existing retrospective checks without recomputing them."""
    source=Path(run)/'registration'/'registration_metrics.json'
    settings=json.loads((Path(run)/'registration'/'registration_settings.json').read_text())
    metrics=json.loads(source.read_text())
    records=[]
    for item in metrics:
        records.append({
            'scan':item['scan'], 'reference_scan':item['reference_scan'],
            'nmi_before':item['before']['nmi'], 'nmi_after':item['after']['nmi'],
            'mutual_information_bits_before':item['before']['histogram_mi_bits'],
            'mutual_information_bits_after':item['after']['histogram_mi_bits'],
            'pearson_r_before':item['before']['pearson_r'],
            'pearson_r_after':item['after']['pearson_r'],
            'specimen_dice_before':item['specimen_dice_before'],
            'specimen_dice_after':item['specimen_dice_after'],
            'validation_histogram_bins':item['before']['histogram_bins'],
            'registration_objective':settings['registration_objective'],
        })
    output=HERE/'S3_notebook04_registration_statistics.csv'
    with output.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
    return output


def load_cohort_sections(run, cfg):
    """Read notebook 04's saved before/after sections and its HDF5 reference."""
    with h5py.File(cfg['reference_registered_hdf5']) as source:
        data=source['data_masked']
        z=cfg['global_axial_z'];y=cfg['global_coronal_y']
        z0,z1=cfg['global_coronal_z_half_open']
        reference={'axial':np.asarray(data[z],dtype=np.float32),
                   'coronal':np.asarray(data[z0:z1,y,:],dtype=np.float32)}
        spacing=float(data.attrs['global_spacing_xyz_mm'][0])
    moving={}
    for scan,_ in SCANS:
        source=run/'registration'/scan/'sections.npz'
        with np.load(source) as fields:
            moving[scan]={key:np.asarray(fields[key],dtype=np.float32)
                          for key in ('axial_before','axial_after','coronal_before','coronal_after')}
        for plane in reference:
            for when in ('before','after'):
                if moving[scan][f'{plane}_{when}'].shape != reference[plane].shape:
                    raise ValueError(f'Notebook 04 section grid mismatch: {scan} {plane} {when}')
    return reference,moving,spacing


def render(run=None):
    run=Path(run) if run is not None else resolve_cohort_run()
    fluid_settings_path(run)  # Verify this is the notebook 05 fluid figure's cohort.
    cfg=s3_config_from_run(run)
    details=json.loads((run/'registration'/'figure_details.json').read_text())
    cfg['global_axial_z']=int(details['axial_global_z'])
    cfg['global_coronal_y']=int(details['coronal_global_y'])
    cfg['global_coronal_z_half_open']=details['coronal_global_z_roi']
    reference,moving,spacing=load_cohort_sections(run,cfg)
    edges={}
    for plane in CROPS:
        data=reference[plane]
        valid=(data>0)&np.isfinite(data)
        lo,hi=np.percentile(data[valid],[1,99])
        edges[plane]=canny(np.clip((data-lo)/(hi-lo),0,1),sigma=3,
                           low_threshold=.15,high_threshold=.3,mask=valid)
    ay0,ay1,ax0,ax1=CROPS['axial']
    sl=np.s_[ay0:ay1,ax0:ax1]
    local=edges['axial'][sl].copy()
    components,count=ndi.label(local,structure=np.ones((3,3)))
    assert count>0
    sizes=np.bincount(components.ravel());sizes[0]=0
    outer=components==np.argmax(sizes)
    local[ndi.binary_fill_holes(outer)&~outer]=False
    edges['axial'][sl]=local
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
    fig,axes=plt.subplots(3,4,figsize=(6.30,4.75))
    fig.subplots_adjust(left=.105,right=.985,top=.965,bottom=.025,hspace=.15,wspace=.09)
    for row,(scan,date) in enumerate(SCANS):
        sections=moving[scan]
        limits={}
        for plane,(y0,y1,x0,x1) in CROPS.items():
            pool=np.concatenate([sections[f'{plane}_{when}'][y0:y1,x0:x1].ravel()
                                 for when in ('before','after')])
            pool=pool[(pool>0)&np.isfinite(pool)]
            limits[plane]=np.percentile(pool,[1,99])
        for col,(plane,when) in enumerate((('axial','before'),('axial','after'),
                                           ('coronal','before'),('coronal','after'))):
            y0,y1,x0,x1=CROPS[plane];sl=np.s_[y0:y1,x0:x1]
            image=sections[f'{plane}_{when}'][sl]
            edge=edges[plane][sl]
            ax=axes[row,col]
            ax.imshow(image,cmap='gray',vmin=limits[plane][0],vmax=limits[plane][1],
                      interpolation='nearest')
            # A black underlay preserves a bright reference edge over pale CT.
            halo=ndi.binary_dilation(edge,iterations=1)
            rgba=np.zeros((*edge.shape,4));rgba[...,3]=halo*.9
            ax.imshow(rgba,interpolation='nearest')
            rgba2=np.zeros((*edge.shape,4));rgba2[...,:3]=(.90,.62,0)
            rgba2[...,3]=edge*.85
            ax.imshow(rgba2,interpolation='nearest')
            title=f'{chr(65+row)}{col+1}  {plane.capitalize()} {when}'
            ax.set_title(title,loc='left',fontsize=8.1,pad=3)
            ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color('#333333');spine.set_linewidth=.9
            length=1 if plane=='axial' else 2
            fraction=length/(spacing*image.shape[1])
            ax.plot([.93-fraction,.93],[.08,.08],transform=ax.transAxes,
                    color='white',lw=3.4)
            ax.plot([.93-fraction,.93],[.08,.08],transform=ax.transAxes,
                    color='black',lw=1.8)
            ax.annotate(f'{length} mm',xy=(.93,.08),xycoords=ax.transAxes,
                        xytext=(0,SCALE_LABEL_OFFSET_PT),textcoords='offset points',
                        ha='right',va='bottom',fontsize=8,
                        bbox=dict(facecolor='white',edgecolor='#333333',pad=1,lw=.5))
        row_box=axes[row,0].get_position()
        fig.text(.093,(row_box.y0+row_box.y1)/2,scan,rotation=90,
                 ha='center',va='center',fontsize=8.1)
    for ext in ('pdf','png'):
        fig.savefig(HERE/f'S3_FINAL_20261110.{ext}',dpi=600,
                    bbox_inches='tight',facecolor='white')
    plt.close(fig)
    statistics=export_statistics(run)
    return HERE/'S3_FINAL_20261110.png',statistics

if __name__=='__main__':
    print(render())
