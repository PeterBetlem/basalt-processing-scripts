"""Executable reviewer notebook stages, with explicit input/output handoffs."""
from pathlib import Path
import contextlib
import hashlib
import json
import uuid

import h5py
import numpy as np

from .workflow_common import save_json, FLUID_SCANS, Tee


# Physical interval of legacy global Z[600:1700], with an exclusive upper edge.
LEGACY_ROCK_Z_MM=(13.35229834930033,47.73081837610335)
LEGACY_X_MM=4.519440724871266+490*.03125320002436638
LEGACY_Y_MM=3.342672113219395+440*.03125320002436638


def physical_z_roi(bounds,*,origin_z,spacing_z,depth):
    if spacing_z<=0 or len(bounds)!=2 or not np.all(np.isfinite(bounds)) or bounds[0]>=bounds[1]:
        raise ValueError('Invalid physical Z interval or spacing')
    start,stop=np.ceil((np.asarray(bounds)-origin_z)/spacing_z-1e-6).astype(int)
    if not 0<=start<stop<=depth:raise ValueError('Rock interval is outside this grid; no silent truncation')
    return int(start),int(stop)


def analysis_roi(run_dir,origin_z,spacing_z,depth):
    config=Path(run_dir)/'analysis_config.json'
    if not config.exists():return 491,1591  # Preserved legacy diagnostic runs.
    data=json.loads(config.read_text())
    return physical_z_roi(data['rock_z_mm'],origin_z=origin_z,spacing_z=spacing_z,depth=depth)


def create_workflow_run(output_root,data_base,kind='cohort'):
    import datetime
    output_root=Path(output_root).resolve();base=Path(data_base).resolve()
    if output_root==base or output_root.is_relative_to(base):raise ValueError('Outputs must be outside the source dataset tree')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run=output_root/(kind+'_'+stamp+'_'+uuid.uuid4().hex[:8]);run.mkdir(parents=True)
    save_json(run/'reviewer_config.json',{'data_base':str(base),'kind':kind})
    return run


def discover_inputs(data_base):
    records=[]
    for scan in FLUID_SCANS:
        matches=sorted((Path(data_base)/'BagIt/CT/processed'/scan/'data').glob('*.hdf5'))
        if len(matches)!=1:raise FileNotFoundError(f'Expected one original HDF5 for {scan}, found {len(matches)}')
        records.append(matches[0])
    return records


def _source_id(path):
    p=Path(path).resolve();s=p.stat()
    return {'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns}


def register_cohort(run_dir,inputs,scan_ids=FLUID_SCANS,rock_z_mm=LEGACY_ROCK_Z_MM,
                    registration_max_voxels=256_000_000,threads=20):
    """Estimate original-method registration and transfer every scan's binary mask."""
    import SimpleITK as sitk
    from . import registration as reg
    run=Path(run_dir).resolve();inputs=[Path(p).resolve() for p in inputs]
    if len(inputs)!=4 or len(scan_ids)!=4 or len(set(scan_ids))!=4:raise ValueError('Exactly four unique scans are required')
    if any(Path(s).name!=s or s in ('.','..') for s in scan_ids):raise ValueError('Scan IDs must be single path components')
    config={'inputs':[_source_id(p) for p in inputs],'scan_ids':list(scan_ids),'rock_z_mm':list(rock_z_mm),
            'registration_max_voxels':registration_max_voxels,'threads':threads,
            'registration_code_sha256':hashlib.sha256(Path(reg.__file__).read_bytes()).hexdigest()}
    manifest_path=run/'registered_cohort.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest['configuration']!=config:raise ValueError('Completed cohort configuration differs; create a new run')
        for record in manifest['records']:
            with h5py.File(record['global_hdf5'],'r') as h:
                if not all(k in h for k in ('data_masked','mask','threshold_mask_global')):raise ValueError('Incomplete cohort output')
        return manifest
    outputs=[run/'registered_cohort'/scan/(p.stem+'._global.hdf5') for scan,p in zip(scan_ids,inputs)]
    if set(outputs)&set(inputs):raise ValueError('Output collides with an input')
    configuration_path=run/'cohort_configuration.json'
    if configuration_path.exists():
        if json.loads(configuration_path.read_text())!=config:raise ValueError('Registration attempt configuration differs; use a new run')
    elif any(p.exists() for p in outputs):raise FileExistsError('Existing outputs have no matching attempt provenance')
    else:save_json(configuration_path,config)
    complete_intensities=all(p.exists() for p in outputs)
    if complete_intensities:
        for path in outputs:
            with h5py.File(path,'r') as h:
                complete_intensities &= all(k in h for k in ('data_masked','mask','transforms/to_reference'))
                if 'mask' in h and 'data_masked' in h:complete_intensities &= h['mask'].shape==h['data_masked'].shape
    if any(p.exists() for p in outputs) and not complete_intensities:
        raise FileExistsError('Incomplete intensity export exists; use a new run directory')
    for p in outputs:p.parent.mkdir(parents=True,exist_ok=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(threads))
    with (run/'registration_estimation.log').open('a',encoding='utf-8') as stream:
        import sys
        with contextlib.redirect_stdout(Tee(sys.stdout,stream)):
            if not complete_intensities:
                reg.align_cohort_to_global_grid(inputs,outputs,vol_key='data_masked',reference_index=0,
                    pad_mm=2.,registration_max_voxels=registration_max_voxels,resample_slab_depth=128)
            for source,target in zip(inputs,outputs):
                with h5py.File(target,'r') as h:
                    if 'threshold_mask_global' in h:
                        if h['threshold_mask_global'].shape!=h['data_masked'].shape:raise ValueError('Transferred mask extent differs')
                        if all(k in h['threshold_mask_global'].attrs for k in ('global_origin_xyz_mm','global_spacing_xyz_mm','global_size_xyz')):continue
                reg.transform_dataset_to_global_grid(original_inp_h5=source,aligned_out_h5=target,
                    dataset_key='threshold_mask',out_key='threshold_mask_global')
    records=[];grid=None
    for scan,source,target in zip(scan_ids,inputs,outputs):
        with h5py.File(target,'r') as h:
            d=h['data_masked'];a=d.attrs
            current={'origin_xyz_mm':list(map(float,a['global_origin_xyz_mm'])),
                'spacing_xyz_mm':list(map(float,a['global_spacing_xyz_mm'])),'size_xyz':list(map(int,a['global_size_xyz']))}
            if grid is None:grid=current
            if current!=grid:raise ValueError('Cohort global grids do not match')
            if 'threshold_mask_global' not in h:raise ValueError('Missing transferred matrix mask')
        with h5py.File(source,'r') as h:spacing=list(map(float,h['data'].attrs['voxel_size_xyz']))
        records.append({'scan':scan,'source_hdf5':str(source),'global_hdf5':str(target),'spacing_xyz':spacing})
    roi=physical_z_roi(rock_z_mm,origin_z=grid['origin_xyz_mm'][2],spacing_z=grid['spacing_xyz_mm'][2],depth=grid['size_xyz'][2])
    manifest={'configuration':config,'records':records,'grid':grid,'z_roi_global':list(roi),'complete':True,
        'method':'New unfiltered Euler3D plus affine registration with the distributed ITK implementation; not archived transform reuse'}
    save_json(run/'analysis_config.json',{'rock_z_mm':list(rock_z_mm),'manuscript_x_mm':LEGACY_X_MM,'manuscript_y_mm':LEGACY_Y_MM})
    save_json(run/'fluid_inputs.json',records)
    save_json(manifest_path,manifest)
    return manifest


def publish_cohort(output_root,run_dir):
    run=Path(run_dir).resolve();manifest=run/'registered_cohort.json'
    if not manifest.exists() or not json.loads(manifest.read_text()).get('complete'):raise ValueError('Cohort is not complete')
    save_json(Path(output_root)/'latest_cohort.json',{'run_dir':str(run),'manifest':str(manifest)})


def load_cohort_run(output_root):
    pointer=Path(output_root)/'latest_cohort.json'
    if not pointer.exists():raise FileNotFoundError('Run reviewer notebook04 first, or set RUN_DIR to its completed output directory')
    run=Path(json.loads(pointer.read_text())['run_dir'])
    if not json.loads((run/'registered_cohort.json').read_text()).get('complete'):raise ValueError('Incomplete cohort handoff')
    return run


def matrix_normalise(data,reference_mask):
    a=np.asarray(data,dtype=np.float32);m=np.asarray(reference_mask)
    if a.shape!=m.shape:raise ValueError('Data and shared reference mask grids differ')
    if not np.all(np.isin(m,[0,1])):raise ValueError('Explicit binary reference mask required')
    values=a[(m==1)&np.isfinite(a)].astype(np.float64)
    if len(values)<2 or values.std()==0:raise ValueError('Insufficient matrix intensity variation')
    mean=float(values.mean());std=float(values.std())
    return ((a-mean)/std).astype(np.float32),{'mean':mean,'std':std,'n_matrix':len(values)}


def manuscript_figure(run_dir,variant='baseline',dpi=200,output_dir=None):
    """Recreate notebook05's combined 2D/3D figure from notebook04 outputs."""
    from .visual_checks import plot_combined_orthogonal_comparison
    import matplotlib.pyplot as plt
    run=Path(run_dir);records=json.loads((run/'fluid_inputs.json').read_text())
    config=json.loads((run/'analysis_config.json').read_text())
    with h5py.File(records[0]['global_hdf5'],'r') as h:
        d=h['data_masked'];origin=np.asarray(d.attrs['global_origin_xyz_mm']);spacing=np.asarray(d.attrs['global_spacing_xyz_mm']);size=d.shape
        z0,z1=analysis_roi(run,origin[2],spacing[2],size[0])
        matrix=np.asarray(h['threshold_mask_global'][z0:z1],dtype=np.uint8)
    if variant!='baseline':raise ValueError('Only the baseline comparison is supported')
    reference=None;differences=[];statistics=[]
    for record in records:
        with h5py.File(record['global_hdf5'],'r') as h:
            d=h['data_masked']
            if d.shape!=size or not np.allclose(d.attrs['global_origin_xyz_mm'],origin) or not np.allclose(d.attrs['global_spacing_xyz_mm'],spacing):raise ValueError('Different physical grid')
            data=np.asarray(d[z0:z1])
        normalized,stats=matrix_normalise(data,matrix);statistics.append({'scan':record['scan'],**stats})
        if reference is None:reference=normalized
        else:differences.append(normalized-reference)
        del data,normalized
    x=int(round((config['manuscript_x_mm']-origin[0])/spacing[0]));y=int(round((config['manuscript_y_mm']-origin[1])/spacing[1]))
    if not 0<=x<size[2] or not 0<=y<size[1]:raise ValueError('Manuscript physical section outside grid')
    z_indices=[n for n in (100,400,700,1000) if n<z1-z0]
    if not z_indices:z_indices=[(z1-z0)//2]
    fig,axes=plot_combined_orthogonal_comparison(reference,differences,labels=[x['scan'] for x in records],
        z_indices=z_indices,x_index=x,y_index=y,voxel_size_zyx=spacing[::-1],reference_limits=(-15,5),difference_limits=(-5,5),dpi=dpi)
    out=Path(output_dir) if output_dir is not None else run/'manuscript_figures'
    out.mkdir(parents=True,exist_ok=True)
    image=out/f'combined_orthogonal_{variant}.png';fig.savefig(image,dpi=dpi);plt.close(fig)
    save_json(out/f'{variant}_settings.json',{'variant':variant,'z_roi_global':[z0,z1],'rock_z_mm':config['rock_z_mm'],
        'x_index':x,'y_index':y,'z_indices_local':z_indices,'matrix_statistics':statistics,'source_records':records,
        'interpretation':'Same combined orthogonal plotting recipe and limits as notebook05; new registration and rock-only ROI can change pixels from the archived manuscript figure.'})
    return image
