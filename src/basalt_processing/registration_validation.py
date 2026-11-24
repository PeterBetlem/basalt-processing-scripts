"""Retrospective checks of stored registration, without refitting transforms."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import h5py
import numpy as np

from .workflow_common import save_json,log


def mask_dice(a,b):
    a=np.asarray(a)!=0;b=np.asarray(b)!=0
    if a.shape!=b.shape:raise ValueError('Mask shapes differ')
    denominator=int(a.sum())+int(b.sum())
    return 2*int(np.count_nonzero(a&b))/denominator if denominator else 1.


def pair_metrics(fixed,moving,mask=None,bins=64,ranges=None):
    f=np.asarray(fixed);m=np.asarray(moving)
    if f.shape!=m.shape:raise ValueError('Image grids differ')
    valid=np.isfinite(f)&np.isfinite(m)
    if mask is not None:valid&=np.asarray(mask,dtype=bool)
    f=f[valid].astype(np.float64);m=m[valid].astype(np.float64)
    if len(f)<2:raise ValueError('Too few common finite voxels')
    hist,xedges,yedges=np.histogram2d(f,m,bins=bins,range=ranges)
    if hist.sum()!=len(f):raise ValueError('Histogram ranges excluded evaluation samples')
    p=hist/hist.sum()
    def entropy(p):
        p=p[p>0];return float(-np.sum(p*np.log2(p)))
    hf=entropy(p.sum(axis=1));hm=entropy(p.sum(axis=0));hj=entropy(p)
    corr=float(np.corrcoef(f,m)[0,1]) if f.std()>0 and m.std()>0 else None
    return {'voxel_count':len(f),'histogram_mi_bits':hf+hm-hj,'nmi':(hf+hm)/hj if hj else None,
        'pearson_r':corr,'histogram_bins':bins,'histogram_ranges':[[float(xedges[0]),float(xedges[-1])],[float(yedges[0]),float(yedges[-1])]],
        'nmi_definition':'(H_fixed + H_moving) / H_joint; base-2 histogram entropies. Retrospective diagnostic, not the optimizer metric.'}


def registration_validation(run_dir,step=4):
    import SimpleITK as sitk
    from . import registration as reg
    run=Path(run_dir);out=run/'registration';out.mkdir(exist_ok=True)
    records=json.loads((run/'fluid_inputs.json').read_text())
    with h5py.File(records[0]['global_hdf5'],'r') as h:
        a=h['data_masked'].attrs
        size=tuple(map(int,a['global_size_xyz']));origin=tuple(map(float,a['global_origin_xyz_mm']));spacing=tuple(map(float,a['global_spacing_xyz_mm']))
    from .reviewer_workflows import analysis_roi
    z0,z1=analysis_roi(run,origin[2],spacing[2],size[2])
    eval_size=((size[0]+step-1)//step,(size[1]+step-1)//step,(z1-z0+step-1)//step)
    eval_ref=sitk.Image(list(eval_size),sitk.sitkFloat32)
    eval_ref.SetSpacing(tuple(v*step for v in spacing));eval_ref.SetOrigin((origin[0],origin[1],origin[2]+z0*spacing[2]))
    identity=sitk.Transform(3,sitk.sitkIdentity)
    # Full-resolution cross-sections at exactly the same physical coordinates.
    axial_z=(z0+z1)//2;coronal_y=size[1]//2
    axial=sitk.Image([size[0],size[1],1],sitk.sitkFloat32)
    axial.SetSpacing(spacing);axial.SetOrigin((origin[0],origin[1],origin[2]+axial_z*spacing[2]))
    coronal=sitk.Image([size[0],1,z1-z0],sitk.sitkFloat32)
    coronal.SetSpacing(spacing);coronal.SetOrigin((origin[0],origin[1]+coronal_y*spacing[1],origin[2]+z0*spacing[2]))

    def source_images(record):
        # The former reviewer workflow exported these two HDF5 datasets to
        # Amira first. Read the deposited arrays directly in this package.
        with h5py.File(record['source_hdf5'],'r') as source:
            mask=np.asarray(source['cylinder_mask'])
            cropped,slices,offset=reg.crop_zero_planes(mask)
            raw=np.asarray(source['data'][slices])
        filled=np.where(cropped,raw,0).astype(np.float32)
        image=reg.to_sitk(filled,record['spacing_xyz'],reg.crop_offset_to_origin_xyz_mm(offset,record['spacing_xyz']))
        support=reg.to_sitk((filled!=0).astype(np.uint8),record['spacing_xyz'],image.GetOrigin(),True)
        return image,support,slices,offset
    def array(image,reference,transform,is_mask=False):
        return sitk.GetArrayFromImage(reg.resample(image,reference,transform,is_mask,0))

    # Validate the actual registered images. Reprojection of source
    # support is a separate provenance diagnostic, not a substitute for them.
    with h5py.File(records[0]['global_hdf5'],'r') as h:
        fixed=np.asarray(h['data_masked'][z0:z1:step,::step,::step],dtype=np.float32)
        fixed_mask=np.asarray(h['mask'][z0:z1:step,::step,::step])!=0
        fixed_matrix=np.asarray(h['threshold_mask_global'][z0:z1:step,::step,::step])==1
    results=[]
    for record in records[1:]:
        log('Registration before/after validation '+record['scan'])
        image,support,slices,offset=source_images(record)
        with h5py.File(record['global_hdf5'],'r') as h:
            group=h['/transforms/to_reference']
            legacy_recovery=any(isinstance(v,h5py.Group) and str(v.attrs.get('type'))=='CompositeTransform' and not len(v) and len(v.attrs.get('parameters',[])) for v in group.values())
            transform=reg.read_transform_h5(h,'/transforms/to_reference',recover_legacy=True)
            archived_mask=np.asarray(h['mask'][z0:z1:step,::step,::step])!=0
            after=np.asarray(h['data_masked'][z0:z1:step,::step,::step],dtype=np.float32)
            archived_sections={'axial':h['data_masked'][axial_z], 'coronal':h['data_masked'][z0:z1,coronal_y,:]}
            attrs=h['data_masked'].attrs
            if tuple(map(int,attrs['global_size_xyz']))!=size or not np.allclose(attrs['global_origin_xyz_mm'],origin) or not np.allclose(attrs['global_spacing_xyz_mm'],spacing):
                raise ValueError('Registration validation requires identical archived physical grids')
        before=array(image,eval_ref,identity)
        bm=array(support,eval_ref,identity,True)!=0
        projected_mask=array(support,eval_ref,transform,True)!=0
        reproduction=float(np.mean(projected_mask==archived_mask))
        projected_intensity=array(image,eval_ref,transform)
        projection_valid=fixed_matrix&archived_mask&projected_mask&np.isfinite(after)
        projection_difference=(projected_intensity[projection_valid]-after[projection_valid]).astype(np.float64)
        projection_mae=float(np.mean(np.abs(projection_difference)))
        projection_rmse=float(np.sqrt(np.mean(projection_difference**2)))
        common=fixed_matrix&fixed_mask&bm&archived_mask&np.isfinite(fixed)&np.isfinite(after)
        result={'scan':record['scan'],'reference_scan':records[0]['scan'],'before':pair_metrics(fixed,before,common,64,((0,65535),(0,65535))),
                'after':pair_metrics(fixed,after,common,64,((0,65535),(0,65535))),
                'specimen_dice_before':mask_dice(fixed_mask,bm),'specimen_dice_after':mask_dice(fixed_mask,archived_mask),
                'archived_support_reproduction_agreement':reproduction,'source_crop_offset_zyx':list(map(int,offset)),
                'legacy_transform_type_recovery':legacy_recovery,'reprojected_intensity_mae':projection_mae,'reprojected_intensity_rmse':projection_rmse,
                'transform_description':str(transform),'sample_step_native_grid':step,
                 'comparison':'Deposited HDF5 source in identity physical placement versus actual registered image, using a fixed common matrix/support intersection',
                'after_source':record['global_hdf5']+'::data_masked',
                'support_reproduction_note':'Independent current-source/stored-transform reprojection diagnostic; it is not a landmark registration-error estimate.'}
        results.append(result)
        if (run/'registered_cohort.json').exists():result['comparison']='Deposited HDF5 source in identity physical placement versus the fresh registered cohort produced by notebook 05'
        stage=out/record['scan'];stage.mkdir(exist_ok=True)
        transform_path=stage/('validated_cohort_transform.tfm' if (run/'registered_cohort.json').exists() else 'recovered_original_transform.tfm')
        if not transform_path.exists():
            flat=sitk.CompositeTransform(transform);flat.FlattenTransform();sitk.WriteTransform(flat,str(transform_path))
        save_json(stage/'transform_recovery.json',{'legacy_type_recovery':legacy_recovery,
            'rule':'Explicit known pipeline: first legacy leaf = Euler3D (6 parameters, 4 fixed); second = affine (12 parameters, 3 fixed)',
            'registration_reestimated':False,'source_hdf5':record['global_hdf5'],'output_transform':str(transform_path),
            'support_reproduction_agreement':reproduction,'intensity_reprojection_mae':projection_mae,'intensity_reprojection_rmse':projection_rmse,
            'transform_description':str(transform)})
        sections={}
        for name,reference in [('axial',axial),('coronal',coronal)]:
            b=array(image,reference,identity);bm_plane=array(support,reference,identity,True)!=0
            b[~bm_plane]=np.nan
            sections[name]=(b[0],archived_sections[name]) if name=='axial' else (b[:,0,:],archived_sections[name])
        np.savez_compressed(stage/'sections.npz',**{name+'_'+which:fields[i] for name,fields in sections.items() for i,which in enumerate(('before','after'))})
        save_json(out/'registration_metrics.json',results)
        del before,after,image,support,bm,projected_mask,projected_intensity,projection_difference,common

    settings={'registration_objective':'Mattes mutual information (SimpleITK), 50 histogram bins; not normalized mutual information',
        'sampling':{'strategy':'RANDOM','percentage':.2,'seed':123},'interpolator':'linear',
        'initialisation':'geometry-centred Euler3D','stages':['rigid','affine refinement with rigid moving pre-transform'],
        'optimizer':{'name':'RegularStepGradientDescent','rigid_learning_rate':2.,'affine_learning_rate':1.,'min_step':1e-4,'max_iterations_per_stage':300,'gradient_magnitude_tolerance':1e-8,'scales':'physical shift'},
        'multiresolution':{'shrink_factors':[4,2,1],'smoothing_sigmas':[2,1,0],'sigma_units':'physical (mm)'},
        'intensity_preprocessing':'float32 conversion; exterior excluded by nonzero-volume metric masks. No per-scan CT-number window, histogram clipping or z-score normalization in transform estimation.',
        'optional_pre_shrink':'Notebook current registration_max_voxels=256000000; historical per-file optimizer logs were not archived, so this is implementation configuration, not recovered run metadata.',
        'retrospective_validation':{'regular_grid_step':step,'global_z_roi':[z0,z1],'histogram_bins':64,'intensity_histogram_bounds':[0,65535],'metric_mask':'same reference matrix and before/after support intersection for each pair'},
        'provenance_limit':'Archived moving files retain rigid/affine parameter arrays but old serialization omitted nested child type structure. Explicit known-pipeline type recovery is used and checked against archived images; no transform estimation is rerun. Optimizer histories/final Mattes values were not archived. Validation metrics here are newly computed.',
        'interpretation_limit':'No landmark target-registration error or subvoxel accuracy is inferred. CT-fluid changes can affect intensity metrics; inspect internal features and boundary alignment together.'}
    code=Path(inspect.getsourcefile(reg)).read_bytes()
    settings['code_sha256']=hashlib.sha256(code).hexdigest()
    if (run/'registered_cohort.json').exists():
        settings['input_kind']='Fresh cohort generated by reviewer notebook04'
        settings['optional_pre_shrink']=json.loads((run/'registered_cohort.json').read_text())['configuration']['registration_max_voxels']
        settings['provenance_limit']='Transforms were newly estimated in this run. See registered_cohort.json and registration_estimation.log for inputs, configuration and optimizer output. No legacy type recovery is required for these recursively serialized transforms.'
    (out/'registration_code_snapshot.py').write_bytes(code)
    save_json(out/'registration_settings.json',settings)
    import pandas as pd
    pd.json_normalize(results).to_csv(out/'registration_metrics.csv',index=False)
    render_registration_figures(run)
    return results


def render_registration_figures(run_dir):
    """Render cached full-resolution sections without repeating 3D metrics."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from skimage.feature import canny
    from scipy.ndimage import label,find_objects
    run=Path(run_dir);out=run/'registration'
    records=json.loads((run/'fluid_inputs.json').read_text())
    with h5py.File(records[0]['global_hdf5'],'r') as h:
        d=h['data_masked'];spacing=tuple(d.attrs['global_spacing_xyz_mm'])
        xsize,ysize,zsize=tuple(d.attrs['global_size_xyz'])
        from .reviewer_workflows import analysis_roi
        z0,z1=analysis_roi(run,float(d.attrs['global_origin_xyz_mm'][2]),spacing[2],zsize);z=(z0+z1)//2;y=ysize//2
        planes={'axial':np.asarray(d[z]),'coronal':np.asarray(d[z0:z1,y,:])}
        pore=(h['threshold_mask_global'][z]==0)&(h['mask'][z]!=0)
    lab,n=label(pore);counts=np.bincount(lab.ravel());counts[0]=0
    bounds=find_objects(lab,max_label=n)[int(np.argmax(counts))-1]
    ys=slice(max(0,bounds[0].start-35),min(planes['axial'].shape[0],bounds[0].stop+35))
    xs=slice(max(0,bounds[1].start-35),min(planes['axial'].shape[1],bounds[1].stop+35))
    sections=[np.load(out/r['scan']/'sections.npz') for r in records[1:]]
    for name in ('axial','coronal','axial_detail'):
        plane='axial' if name=='axial_detail' else name
        reference=planes[plane];valid=np.isfinite(reference)&(reference>0)
        lo,hi=np.percentile(reference[valid],[1,99])
        normal=np.nan_to_num(np.clip((reference-lo)/(hi-lo),0,1),nan=0.)
        edges=canny(normal,sigma=3.,low_threshold=.15,high_threshold=.3,mask=valid)
        if name=='axial_detail':reference=reference[ys,xs];edges=edges[ys,xs]
        fig,axes=plt.subplots(2,4,figsize=(16,9),layout='constrained')
        for row,which in enumerate(('before','after')):
            axes[row,0].imshow(reference,cmap='gray',vmin=lo,vmax=hi)
            axes[row,0].set_title('Reference '+records[0]['scan'])
            for j,values in enumerate(sections,1):
                moving=values[plane+'_'+which]
                if name=='axial_detail':moving=moving[ys,xs]
                axes[row,j].imshow(moving,cmap='gray',vmin=lo,vmax=hi)
                layer=np.zeros((*edges.shape,4));layer[...,1:3]=1;layer[...,3]=edges*.85
                axes[row,j].imshow(layer,interpolation='nearest');axes[row,j].set_title(records[j]['scan'])
            axes[row,0].set_ylabel('Before stored transform' if row==0 else 'After stored transform')
            length=1. if name=='axial_detail' else 5.
            for ax in axes[row]:
                ax.set_xticks([]);ax.set_yticks([])
                xbar=8 if name=='axial_detail' else 40;ybar=reference.shape[0]-15 if name=='axial_detail' else reference.shape[0]-35
                ax.plot([xbar,xbar+length/spacing[0]],[ybar,ybar],color='black',lw=2)
                ax.text(xbar,ybar-5,f'{length:g} mm',color='black',fontsize=8)
        position=f'global Z={z}' if plane=='axial' else f'global Y={y}; Z[{z0}:{z1}]'
        if name=='axial_detail':position+=f'; detail Y[{ys.start}:{ys.stop}], X[{xs.start}:{xs.stop}]'
        fig.suptitle(f'Registration before/after | {position}\nCyan: stable reference CT edges (display-only smoothing); shared greyscale limits')
        fig.savefig(out/f'registration_{name}_before_after.png',dpi=180);plt.close(fig)
    for file in sections:file.close()
    save_json(out/'figure_details.json',{'axial_global_z':int(z),'coronal_global_y':int(y),'coronal_global_z_roi':[z0,z1],
        'detail_y':[ys.start,ys.stop],'detail_x':[xs.start,xs.stop],
        'reference_edge_display':{'canny_sigma_pixels':3,'low_threshold':.15,'high_threshold':.3,'note':'Display guide only; not used for registration or metrics'}})
