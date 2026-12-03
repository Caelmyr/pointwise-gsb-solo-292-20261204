"""Portable numeric detector evidence paired with physically explicit support."""

from __future__ import annotations

from io import BytesIO
import math

import numpy as np
from PIL import Image
from PIL.TiffImagePlugin import ImageFileDirectory_v2

from .contracts import array_of, box, canonical, choice, digest, require
from .director_gradient import distortion_field, gradient_field
from .native import write_zip
from .polarimetry import fit_field, quantiles
from .render import bytes_png


LABELS={
 'phase':'measured angular phase', 'axis':'principal equivalent director axis',
 'positive_q':'in-phase channel coefficient','quadrature_u':'signed quadrature channel coefficient',
 'modulation':'signed angular signal amplitude','baseline':'mean optical intensity fraction',
 'residual':'maximum measured same-angle residual','uncertainty':'calibrated phase precision',
 'physical_gradient':'local material axis gradient','matter_distortion':'total local director distortion',
 'absolute_error_bound':'native derivative uncertainty radius',
}
UNITS={
 'phase':'degrees','axis':'degrees in the selected optical equivalence','positive_q':'calibrated fraction','quadrature_u':'calibrated fraction',
 'modulation':'calibrated fraction','baseline':'calibrated fraction','residual':'relative fraction','uncertainty':'degrees',
 'physical_gradient':'radians per micron','matter_distortion':'radians per micron','absolute_error_bound':'radians per micron',
}


def tiff_payload(values,pitch,description):
    array=np.ascontiguousarray(values,dtype=np.float32)
    frame=Image.fromarray(array)
    metadata=ImageFileDirectory_v2()
    metadata[270]=str(description)
    metadata[296]=3
    count=max(1,min(int(round(10000/pitch)),2**30))
    output=BytesIO()
    frame.save(output,format='TIFF',compression='tiff_deflate',tiffinfo=metadata,resolution_unit='cm',dpi=(count,count))
    return output.getvalue()


def support_png(support):
    return bytes_png(Image.fromarray((support.astype(np.uint8)*255)))


def native_layers(field,names,controls):
    phase=np.angle(field.direction)
    ordered={
        'phase':np.rad2deg(phase),'axis':np.rad2deg(field.axial_radians),'positive_q':field.q,'quadrature_u':field.u,
        'modulation':field.magnitude,'baseline':field.base,'residual':field.residual,'uncertainty':np.rad2deg(field.phase_error),
    }
    support={name:field.supported for name in ordered}
    if any(key not in ordered for key in names):
        gradient=gradient_field(field,controls)
        matter=distortion_field(field,gradient)
        ordered.update(physical_gradient=gradient.total,matter_distortion=matter.strain_intensity,
                       absolute_error_bound=matter.native_error)
        support.update(physical_gradient=gradient.valid,matter_distortion=matter.direction_valid,absolute_error_bound=gradient.valid)
    return [(name,ordered[name],support[name]) for name in names]


def quantitative_layers(acquisition, controls):
    require(acquisition.microscope in ('crossed','biased'),'Quantitative native layers require polarized microscope exposure frames.')
    allowed=tuple(LABELS)
    names=array_of(controls.get('numeric_layer_names',['axis','modulation','uncertainty']), 'Measured numeric layers',1,len(allowed))
    requested=[choice(name,allowed,'Detector quantity') for name in names]
    require(len(set(requested))==len(requested),'Retain each quantitative camera layer at most once.')
    field=fit_field(acquisition,controls)
    shape=field.acquisition.shape
    x0,y0,x1,y1=box(controls.get('native_bounds',[0,0,shape[1],shape[0]]),shape[1],shape[0],'Original quantitative map region')
    crop=np.s_[y0:y1,x0:x1]
    maximum=(x1-x0)*(y1-y0)*len(requested)
    require(maximum<=3_000_000,'Export fewer measured layers or use a smaller native region.',413)
    payload={}
    layers=[]
    for name,values,available in native_layers(field,requested,controls):
        support=available[crop]&np.isfinite(values[crop])
        selected=np.where(support,values[crop],np.nan)
        image_path=f'{name}.tiff';mask_path=f'{name}-native-support.png'
        description=f'NematicWeave measured {LABELS[name]} ({UNITS[name]}); original {acquisition.fingerprint}; native origin {x0},{y0}'
        payload[image_path]=tiff_payload(selected,acquisition.pitch,description)
        payload[mask_path]=support_png(support)
        layers.append({'measured_dimension':name,'physical_units':UNITS[name],'actual_measurement_plane':image_path,
                       'native_visible_source_mask':mask_path,'native_valid_detector_positions':int(support.sum()),
                       'recorded_numeric_bounds':quantiles(selected[support]),'field_sha256':digest(payload[image_path]),
                       'native_support_sha256':digest(payload[mask_path]),'file_format':'float32 single-channel TIFF'})
    index={'rule_version':'nematicweave-numeric-1','original_source_archive_sha256':acquisition.fingerprint,
           'detector_position_offset':[x0,y0],'physical_tissue_pitch_um':acquisition.pitch,'native_data_shape':[y1-y0,x1-x0],
           'optical_phase_harmonic':field.harmonic,'retained_native_analyzer_ids':[lane.identity for lane in field.planes],
           'native_bundle_layers':layers,'synthetic':acquisition.synthetic}
    payload['numeric-evidence.json']=canonical(index)
    return write_zip(payload),index


def continuous_common_native_points(reference, current, controls):
    require(reference.acquisition.shape==current.acquisition.shape and reference.acquisition.pitch==current.acquisition.pitch,
            'The numeric maps must already share the same measured detector grid.')
    require(reference.acquisition.material==current.acquisition.material and reference.harmonic==current.harmonic,
            'Choose the same physical material and angular convention.')
    rows,cols=reference.acquisition.shape
    x0,y0,x1,y1=box(controls.get('native_bounds',[0,0,cols,rows]),cols,rows,'Original comparison grid')
    chosen=np.s_[y0:y1,x0:x1]
    correct=reference.supported[chosen]&current.supported[chosen]
    observed=reference.direction[chosen]
    return_seen=current.direction[chosen]
    phase=np.angle(return_seen*np.conj(observed))
    band=(reference.phase_error[chosen]+current.phase_error[chosen])/(2*reference.harmonic)
    displacement=np.abs(phase)/(2*reference.harmonic)
    narrow=np.maximum(displacement-band,0.)
    wide=np.minimum(displacement+band,np.pi/(2*reference.harmonic))
    requires=float(controls.get('actual_comparison_axis_limit_deg',8.))
    require(math.isfinite(requires) and .02<=requires<=85,'Choose a finite native axis threshold in degrees.')
    threshold=np.deg2rad(requires)
    no_change=correct&(wide<=threshold)
    certain_change=correct&(narrow>threshold)
    undecidable=correct&~no_change&~certain_change
    detail={'original_reference_sha256':reference.acquisition.fingerprint,'own_independent_revisit_sha256':current.acquisition.fingerprint,
            'same_material_grid_box_xyxy':[x0,y0,x1,y1],'conservative_axis_change_tolerance_deg':requires,
            'quantified_native_pixels':int(correct.sum()),'native_guaranteed_axis_matches':int(no_change.sum()),
            'native_guaranteed_axis_changed':int(certain_change.sum()),'unsupported_current_axis_decisions':int(undecidable.sum()),
            'qualified_axis_motion_deg':quantiles(np.rad2deg(displacement[correct])),
            'independent_pair_noise_lower_bound':quantiles(np.rad2deg(narrow[correct])),
            'independent_pair_noise_upper_bound':quantiles(np.rad2deg(wide[correct]))}
    layers={'angle-change-degrees':np.rad2deg(displacement),'conservative-change-lower-degrees':np.rad2deg(narrow),
            'conservative-change-upper-degrees':np.rad2deg(wide)}
    files={key+'.tiff':tiff_payload(np.where(correct,array,np.nan),reference.acquisition.pitch,key) for key,array in layers.items()}
    flags=np.select((no_change,certain_change,undecidable),(1,2,3),default=0)
    files['native-observed-change-status.png']=bytes_png(Image.fromarray(flags.astype(np.uint8)))
    detail['native_change_status_codes']={0:'missing evidence',1:'under actual optical limit',2:'over actual optical limit',3:'ambiguous actual optical change'}
    detail['file_list']={name:digest(value) for name,value in files.items()}
    files['verified-change.json']=canonical(detail)
    return write_zip(files),detail
